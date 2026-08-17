# Experiment 11: Diversity-Driven Clipped-Logit Stack

This document explains what `11_diversity_logit_stack.ipynb` is designed to do, how its local utility implements that design, what it writes, and what the current saved run actually completed.

The short version: the notebook trains several different binary classifiers, creates out-of-fold (OOF) probabilities for each one, keeps models that are both accurate and behaviorally different, and combines their probabilities with a regularized logistic-regression meta-model. The final full-mode prediction is the average of that stack after five seeded base-model refits.

## Source map

| Path | Role |
| --- | --- |
| [DS_Agent/11_diversity_logit_stack.ipynb](11_diversity_logit_stack.ipynb) | Orchestrates configuration, model registration, diagnostics, stacking, and persistence. |
| [DS_Agent/diversity_stack_utils.py](diversity_stack_utils.py) | Implements data loading, feature variants, fold generation, OOF predictions, model selection, stacking, diagnostics, and validation. |
| [DS_Agent/test_diversity_stack_utils.py](test_diversity_stack_utils.py) | Synthetic end-to-end and progress-reporting tests for the utility layer. |
| [varun/write_up.md](../varun/write_up.md) | Design reference for the broader diversity-stack idea; it is not imported by the notebook. |
| [data/train.csv](../data/train.csv) | Competition training rows with `PitNextLap` and `id`. |
| [data/test.csv](../data/test.csv) | Competition test rows with `id`. |
| [data/sample_submission.csv](../data/sample_submission.csv) | Expected test ID order and submission columns. |
| [data/f1_strategy_dataset_v4.csv](../data/f1_strategy_dataset_v4.csv) | Optional external training data, disabled in the notebook. |

No project-level dependency or lock file was found. The runtime therefore depends on the active Python environment and its installed packages.

## End-to-end flow

```mermaid
flowchart TD
    A[Start notebook] --> B[Set environment flags]
    B --> C[Find project root and import utilities]
    C --> D[Load train test and sample submission CSVs]
    D --> E{External data enabled?}
    E -- Yes --> F[Load external CSV and check feature alignment]
    E -- No --> G[Use competition train and test data]
    F --> H{Smoke mode?}
    G --> H
    H -- Yes --> I[Sample up to 4000 train rows and first 1000 test rows]
    H -- No --> J[Use all rows]
    I --> K[Register feature variants and available models]
    J --> K
    K --> L[Generate fold-honest OOF predictions]
    L --> L1[Fit each model on fold training rows]
    L1 --> L2[Encode features using fit-fold values]
    L2 --> L3[Predict held-out rows and average fold test predictions]
    L3 --> M[Compute base metrics and diagnostics]
    M --> N[Greedy AUC plus diversity model ordering]
    N --> O[Nested outer/inner clipped-logit evaluation]
    N --> P[Fit full OOF clipped-logit stack]
    N --> Q[Compare hill-climbing and rank-average candidates]
    N --> R[Repeat OOF and full test refits for each seed]
    R --> S[Average seeded stack predictions]
    O --> T[Persist artifacts and diagnostics]
    P --> T
    Q --> T
    S --> U{Full mode?}
    U -- No --> T
    U -- Yes --> V[Validate submission IDs columns rows and probabilities]
    V --> W[Write submission_diversity_stack.csv]
```

The important distinction is between the validation branches and the final inference branch. Nested evaluation estimates how a meta-model behaves on held-out rows. The final submitted prediction is produced by the seeded refit path, not by the nested prediction.

## Configuration and execution modes

The first executable notebook cell sets these environment variables directly:

| Variable | Current notebook value | Meaning |
| --- | --- | --- |
| `DIVERSITY_STACK_VERBOSE` | `1` | Print progress messages. |
| `DIVERSITY_STACK_SMOKE` | `0` | Run the full data path. |
| `DIVERSITY_STACK_GPU` | `1` | Request GPU-capable backends and allow runtime fallback. |

The introductory Markdown says the notebook starts in smoke mode, but the setup cell overrides that and starts the current execution in full mode. If the setup cell is not run, the later code defaults `DIVERSITY_STACK_SMOKE` to smoke mode.

`StackConfig` uses these main values:

| Setting | Smoke mode | Full mode |
| --- | ---: | ---: |
| Outer folds (`n_splits`) | 2 | 5 |
| Inner folds (`inner_splits`) | 2 | 3 |
| Seeds | `(42,)` | `(42, 43, 44, 45, 46)` |
| Tree estimator scale | 100 to 120 | 300 to 900 |
| Maximum selected models | 99 | 99 |
| Diversity weight | 0.25 | 0.25 |
| Top-K fraction for diagnostics | 0.05 | 0.05 |
| External data | Disabled | Disabled |

`max_models=99` is only a selection cap. It does not create 99 models. With the optional packages installed, this notebook registers seven models.

GPU handling is deliberately defensive. The notebook probes `nvidia-smi`, asks LightGBM, XGBoost, and CatBoost for GPU execution, confirms backend configuration where possible, and retries on CPU when initialization or fitting fails. The recorded manifest reports that CUDA was detected but all seven models ran on CPU.

## Notebook walk-through

### Cell 1: experiment description

The Markdown cell names the experiment and describes smoke mode, verbosity, and GPU flags. It frames the notebook as a local implementation of the approach in `varun/write_up.md`.

### Cell 2: runtime flags

The code sets the three environment variables above. Because these assignments happen in the notebook, they take precedence over values that may already exist in the process environment.

### Cell 3: imports, configuration, and data

This cell:

1. Imports standard-library, NumPy, pandas, and scikit-learn dependencies.
2. Walks upward from the current working directory until it finds `data/train.csv`.
3. Adds the project root to `sys.path` and imports the local utility API.
4. Probes for CUDA and determines whether GPU execution is requested.
5. Creates `StackConfig`.
6. Calls `load_data`, which reads the three competition CSVs, removes `id` and `PitNextLap` from model features, and checks train/test feature alignment and sample-submission ID order.
7. In smoke mode, randomly samples up to 4,000 training rows and takes the first 1,000 test rows. In full mode, it keeps all rows.

The full run recorded in the notebook reports 439,140 training rows and 188,165 test rows. The training target is `PitNextLap`, a binary indicator of whether the next lap is a pit-stop lap.

### Cell 4: feature variants and model registry

Three `FeatureVariant` objects are declared:

- `engineered_codes`: engineered features, categorical values encoded as integer codes, numeric values left on their raw scale.
- `engineered_ranked`: engineered features, categorical values encoded as codes, numeric values converted to fit-data percentile-like ranks.
- `raw_codes`: no engineered features, categorical values encoded as codes, numeric values left raw.

The registry then adds these model specifications when their optional packages are importable:

| Name | Family | Feature variant | Main settings |
| --- | --- | --- | --- |
| `lightgbm_engineered` | Gradient-boosted tree | `engineered_codes` | 120/900 estimators, learning rate 0.04, 63 leaves |
| `xgboost_engineered` | Gradient-boosted tree | `engineered_codes` | 120/900 estimators, depth 7, learning rate 0.04 |
| `catboost_engineered` | Gradient-boosted tree | `engineered_codes` | 120/900 iterations, depth 8, learning rate 0.04 |
| `hist_gradient_boosting_engineered` | Gradient-boosted tree | `engineered_codes` | 120/500 iterations, 31 leaf nodes, learning rate 0.05 |
| `extra_trees_engineered` | Randomized tree | `engineered_codes` | 120/500 trees, minimum leaf size 2 |
| `random_forest_raw` | Randomized tree | `raw_codes` | 100/300 trees, minimum leaf size 2 |
| `logistic_engineered_ranked` | Classical | `engineered_ranked` | `C=1.0`, `liblinear`, 1,000 iterations |

LightGBM, XGBoost, and CatBoost are skipped if their packages are unavailable. The saved manifest shows all seven models available and selected.

### Cell 5: fold-honest base predictions

`generate_oof_predictions` creates one prediction column per model. For every model and every stratified fold it:

1. Uses all non-validation rows as the fit set.
2. Builds the feature transformation from the fit rows only.
3. Fits the model with a fold-specific seed.
4. Predicts the held-out rows to fill the OOF column.
5. Predicts the test rows and averages those fold predictions.

The result is an `OOFResult` containing:

- `oof`: one probability per training row and model, generated without fitting that row's model on the row.
- `test`: fold-averaged test probabilities for every model.
- `fold_ids`: the shared stratified fold assignment.
- `metrics`: AUC, log loss, Brier score, and per-fold AUC statistics.
- `model_manifest`: model and feature-variant metadata.

The split is row-level `StratifiedKFold` with shuffling. It is not grouped by race, driver, or time.

### Cell 6: diversity diagnostics and selection

The notebook computes:

- Pearson and Spearman prediction correlations.
- Top-5%-prediction Jaccard overlap.
- Train/test prediction drift using means, standard deviations, and upper quantiles.
- A greedy diversity-aware model ordering.

The selection starts with the highest-AUC model. Each next candidate receives this score:

$$
(1 - w) \cdot \operatorname{normalized\_AUC}
+ w \cdot \left(1 - \operatorname{mean\_absolute\_Spearman\_correlation}\right)
$$

where $w=0.25$. Thus, standalone quality dominates, but a model can move ahead of a similar model when its predictions add a different ranking signal. The selected names are used to build `selected_specs` for later stacking.

The notebook displays the correlation and drift diagnostics, but the correlation matrices and Jaccard table are not included in the final manifest. The persisted diagnostics file contains base metrics, drift, selection rows, and nested metrics.

### Cell 7: nested evaluation and stack candidates

This cell runs four related paths.

**Nested evaluation.** `nested_logit_stack_oof` creates five outer folds. For each outer fold it creates three-fold inner OOF predictions on the outer training rows, fits a clipped-logit meta-model on those inner OOF values, and predicts the untouched outer validation rows. The concatenated outer predictions provide a less optimistic estimate of stack performance.

**Clipped-logit stack.** `fit_logit_meta_model` clips each base probability away from 0 and 1, converts it using

$$
\operatorname{logit}(p) = \log\left(\frac{p}{1-p}\right),
$$

then clips the resulting value to `[-30, 30]`. It fits L2 logistic regression with `C=1.0`, `class_weight=None`, the `lbfgs` solver, and up to 2,000 iterations. The model is then applied to OOF and test base predictions.

**Hill-climbing blend.** `hill_climbing_ensemble` starts with the best standalone OOF model and greedily adds models. For every candidate it searches blend weights from 0.1 through 0.9 and keeps a step only when OOF AUC improves.

**Rank-average comparison.** The notebook rank-averages the logit-stack test prediction and the hill-climbing test prediction. This is a comparison artifact in memory; it is not the full-mode submission path.

Finally, `fit_seeded_logit_stack` repeats the expensive base-model OOF generation and full-test refit for every configured seed. For each seed it fits a fresh clipped-logit meta-model and predicts the full test set. The mean across seed columns is the final stack prediction used for submission in full mode.

### Cell 8: artifact persistence and submission

This cell selects the chosen base columns and writes:

| Path | Contents |
| --- | --- |
| `DS_Agent/diversity_stack_oof.npz` | OOF probabilities, test probabilities, fold IDs, and optional train/test IDs. |
| `DS_Agent/diversity_stack_oof.json` | Model names, metrics, and model manifests written as the sidecar for the NPZ file. |
| `DS_Agent/diversity_stack_test.npz` | Selected base test predictions, seeded logit-stack prediction, hill-climbing prediction, and rank-average prediction. |
| `DS_Agent/diversity_stack_manifest.json` | Configuration, data fingerprints, model metadata, runtime mode, selection, base metrics, nested metrics, and hill-climbing trace. |
| `DS_Agent/diversity_stack_diagnostics.csv` | Concatenated base metrics, train/test drift, selection trace, and nested metrics. |
| `DS_Agent/submission_diversity_stack.csv` | Full-mode submission with `id` and `PitNextLap`, after schema/order/range validation. |

Smoke mode deliberately skips submission writing. Full mode calls `validate_submission` before writing the submission CSV. The final prediction is constrained to finite probabilities in `[0, 1]`.

### Cell 9: empty cell

This cell contains no code and has no effect.

## What the utility module owns

[DS_Agent/diversity_stack_utils.py](diversity_stack_utils.py) is the reusable implementation boundary.

### Data and features

- `load_data` reads and validates the competition files.
- `make_folds` creates the shared stratified fold assignment.
- `engineer_current_row_features` adds current-row nonlinearities and interactions, including squared lap/progress/tyre-life terms, progress and tyre-life interactions, absolute deltas, compound tire-life estimates, and driver/compound and race/compound interaction keys.
- `_add_sorted_prior_lap_feature` can add a previous-three-lap average when a variant enables trends. The notebook sets `include_trend=False`, so this path is not active.
- `build_feature_variant` learns category mappings, rank references, and numeric medians from a fit frame, then applies them to validation and test frames. Unknown categories map to `-1`; non-finite numeric values are replaced with a fit-frame median.

### Model and prediction mechanics

- `predict_probability` accepts `predict_proba`, `decision_function`, or `predict` model interfaces and returns finite probabilities clipped to `[0, 1]`.
- `_fit_frame` optionally appends external labeled rows to each base-model fit set.
- `generate_oof_predictions` creates honest OOF predictions and fold-averaged test predictions.
- `fit_full_test_predictions` refits selected base models on all available training rows and predicts the test rows.
- `fit_seeded_logit_stack` combines those two operations across seeds.

### Stack and diagnostics

- `probabilities_to_clipped_logits`, `fit_logit_meta_model`, and `predict_logit_stack` implement the meta-model.
- `nested_logit_stack_oof` supplies outer-fold stack predictions from inner-fold base predictions.
- `evaluate_prediction_matrix` calculates AUC, log loss, Brier score, and fold-level AUC summaries.
- `prediction_correlations`, `top_k_jaccard`, and `prediction_drift` measure similarity and train/test consistency.
- `select_diverse_models` applies the AUC/diversity greedy rule.
- `hill_climbing_ensemble` searches a small set of convex blend weights; `rank_average` averages normalized ranks.

### Persistence and validation

- `save_prediction_artifact` writes a compressed NPZ plus JSON sidecar.
- `load_prediction_artifact` reloads and validates that artifact.
- `validate_prediction_artifact` checks dimensions, fold coverage, finite values, and probability ranges.
- `validate_submission` checks exact column order, row count, test ID order, finite values, and probability range.
- `json_safe_manifest` adds configuration, model metadata, and SHA-256 fingerprints for the declared data files.

## Dependency map

### Required runtime dependencies

The notebook and utility module use:

- Python standard library: `os`, `subprocess`, `json`, `sys`, `importlib`, `dataclasses`, `pathlib`, `hashlib`, and typing helpers.
- `numpy` for arrays, sampling, clipping, ranking support, and compressed artifacts.
- `pandas` for tabular data, feature transformation, metrics tables, and CSV I/O.
- `scipy` for `scipy.stats.rankdata` in rank averaging.
- `scikit-learn` for logistic regression, tree models, stratified folds, and AUC/log-loss/Brier metrics.

`display` is supplied by the notebook/IPython runtime rather than imported in the notebook.

### Optional runtime dependencies

- `lightgbm` enables `lightgbm_engineered`.
- `xgboost` enables `xgboost_engineered`.
- `catboost` enables `catboost_engineered`.
- `nvidia-smi` is used only as a CUDA availability probe; the individual model libraries still determine whether GPU execution actually works.

### Test dependencies

The test module uses `unittest`, `tempfile`, `contextlib`, `io`, NumPy, pandas, scikit-learn, and the local utility module. It uses a small synthetic dataset rather than the competition CSVs.

## Current run state and caveats

These points matter when interpreting the notebook and its artifacts:

1. **The notebook has seven implemented model slots, not 99.** The broader write-up describes a 99-model stack and reports metrics for model families that are absent from this notebook, including neural, sequence, graph, factorization-machine, and AutoML models. Those claims are not reproduced by this file.
2. **The saved artifacts are from smoke mode.** `diversity_stack_manifest.json` records two folds, one seed, seven models, and smoke mode. It should not be mistaken for a completed full run.
3. **The saved full-mode execution was interrupted.** The notebook output completes nested evaluation and begins the five-seed stack, then stops with `KeyboardInterrupt` during seed 44 OOF generation while fitting an ExtraTrees forest implementation. The persistence cell was not executed in that saved execution.
4. **The setup text and setup code disagree.** The opening text says the notebook starts in smoke mode, while Cell 2 sets `DIVERSITY_STACK_SMOKE=0`.
5. **Model selection is outside nested evaluation.** The selected model set is chosen from all-model OOF predictions before `nested_logit_stack_oof` runs. The nested function protects meta-model fitting, but it does not repeat model selection inside each outer fold.
6. **Some diagnostics are exploratory rather than decision inputs.** Pearson correlation, Spearman correlation, and top-K Jaccard are computed, but only the Spearman correlation enters model selection. The notebook does not call the utility's `calibration_slope` function.
7. **OOF hill-climbing scores are optimistic.** Hill-climbing chooses its blend using the same OOF target values used for the search. It is useful as a comparison, but its AUC should not be treated as an independent estimate.
8. **The optional external path is currently disabled and needs schema work.** The external CSV shown in the workspace includes `Normalized_TyreLife`, which is not in `train.csv`, while `load_data` requires exact feature-column alignment. Enabling it as-is raises a column-alignment error.
9. **Validation is row-level.** Laps from the same race, driver, or sequence can be split across folds. This may make the estimate optimistic if those relationships are part of the prediction problem.
10. **The smoke training IDs are positional.** The smoke subset stores `np.arange(len(train_features))` rather than the original source IDs. The full submission still uses the original test IDs from `bundle.test_ids`.
11. **Runtime metadata is authoritative for acceleration.** The current manifest reports `cuda_available=true` but `gpu_enabled=false` and CPU runtime modes for every model. Requesting GPU does not prove that a backend trained on GPU.

## Progress output and ETA

When verbose output is enabled, the utility reports progress at model-fold, outer-fold, full-refit, and seed boundaries. Messages include completed work units, elapsed duration, an approximate remaining duration, and a local estimated finish time. The estimate is based on the average duration of completed units in the current stage, so it is reported as `eta=estimating` until the first unit finishes and can change as later models take more or less time.

The notebook's stage messages still describe the high-level handoff between nested evaluation, stack comparisons, seeded inference, and persistence. The utility messages provide the lower-level progress and timing inside those stages.

## Tests and practical verification

The utility tests cover:

- End-to-end OOF generation on a synthetic dataset.
- Diversity selection output shape.
- Nested stack output shape.
- Seeded stack output shape and seed columns.
- Probability-to-logit clipping bounds.
- Artifact save/load round-tripping.
- Verbose fold-progress messages.

They do not cover the real CSV schemas, GPU fallback behavior, external-data loading, submission validation, or a full-scale run. A focused utility check is:

```powershell
python -m unittest DS_Agent.test_diversity_stack_utils
```

Before treating a new full run as final, verify that the manifest says `smoke=false`, all intended seeds completed, the runtime modes are understood, the input fingerprints are current, and `submission_diversity_stack.csv` passes the sample-submission ID check.
