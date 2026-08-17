# F1 Pit-Stop Competition: A Diversity-Driven Model Stack

## Overview

The final approach used a logistic-regression meta-model to combine predictions from
99 diverse base models. The main idea was not simply to select the models with the
highest individual AUC. Instead, the solution also kept weaker models when they
provided predictions that differed from the stronger models.

The final stack achieved:

| Metric | Value |
|---|---:|
| OOF AUC | 0.95536 |
| Log loss | 0.2119 |
| Brier score | 0.0660 |
| Mean per-fold AUC | 0.95537 |
| Per-fold AUC standard deviation | 0.00081 |
| Per-fold AUC range | 0.0021 |

## Final Model

Each of the 99 base models produced an out-of-fold probability for every training
row. Each probability was converted to a logit:

$$
\operatorname{logit}(p) = \log\left(\frac{p}{1-p}\right)
$$

The values were clipped to the interval `[-30, 30]`. These 99 logit values became
the features for a logistic-regression meta-model.

The meta-model was trained fold by fold to create honest out-of-fold predictions.
It was then retrained on the complete training set. Test predictions were averaged
over five random seeds.

The main settings were:

- `class_weight=None`
- `C=1.0`
- L2 regularization
- No post-processing or probability calibration

Because the competition metric was AUC, the ordering of predictions mattered more
than their absolute probability values.

## Base-Model Families

| Family | OOF AUC range | Examples |
|---|---:|---|
| Gradient-boosted trees | 0.946–0.954 | LightGBM, XGBoost, CatBoost, HistGradientBoosting |
| MLP models | 0.950–0.954 | RealMLP and other neural networks |
| Attention-based tabular models | 0.944–0.952 | FT-Transformer, SAINT, TabM, TabTransformer |
| Other neural models | 0.918–0.948 | ResNet, GANDALF, VSN, DANet |
| Sequence models | 0.941–0.945 | GRU, BiLSTM, causal TCN |
| Graph models | 0.940–0.946 | GraphSAGE and other GNNs |
| Factorization machines | 0.918–0.936 | Deep FFM and xLearn FFM |
| Kernel and classical models | 0.925–0.948 | SVM, Random Forest, ExtraTrees, BART, EBM |
| AutoML and meta-models | 0.951–0.955 | AutoGluon and H2O AutoML |

The tree-based models provided the strongest individual performance. MLP models
were also competitive. However, weaker models such as factorization machines,
kernel models, sequence models, and graph models were useful because their
predictions were less correlated with the main tree-model group.

## Diversity of Predictions

The 99 models produced highly correlated predictions:

| Correlation measure | Mean value |
|---|---:|
| Spearman correlation | 0.950 |
| Pearson correlation | 0.957 |
| Top-K Jaccard similarity | 0.82 |

Several LightGBM models were nearly duplicates, with pairwise Spearman correlations
above `0.998`. These models provided some insurance but not much new information.

The most diverse models included:

- Deep FFM: mean Spearman correlation `0.852`
- BART: `0.851`
- Nyström kernel: `0.884`
- GNN, GRU, EBM, and xLearn FFM: approximately `0.85–0.91`

A model with lower standalone AUC can still improve a blend if it contributes a
ranking signal that the other models do not contain.

## Feature Engineering

The dataset did not contain missing values. Several feature-engineering ideas
were tested:

| Feature idea | Result |
|---|---|
| Original F1 strategy data as additional training rows | Reliable improvement |
| Arithmetic interactions | Small improvement, approximately `+0.0005` |
| Year-aware and race-aware target encoding | Small, consistent improvement |
| Frequency encoding | Useful baseline |
| Generator-fingerprint features | No meaningful improvement |
| Lag and sequence features | Mainly useful for sequence models |

Additional feature variants were also created to increase model diversity. These
included numeric-as-categorical features, quantile-rank encoding, multiple target
encoding schemes, KNN-target features, and self-supervised embeddings.

These variants did not always improve an individual model’s AUC. Their purpose was
to produce different errors and rankings for the final stack.

## Validation and Diagnostics

All meta-model training used out-of-fold predictions. This prevented the
meta-model from learning from predictions generated on rows that the corresponding
base model had already seen during training.

The OOF calibration slope was `0.082`. This indicates that the stack was
overconfident in its absolute probability values. Since AUC depends on ranking,
this did not directly reduce the AUC score, but it was treated as a warning against
using unnecessarily aggressive post-processing.

A train-versus-test consistency check identified tail-distribution differences in
three models:

- Deep FFM
- GRU
- LNN

The models did not show meaningful mean drift, but their upper quantiles differed
between training and test data.

## Rank Averaging

Two strong ensembles were compared:

- Logit stack, abbreviated as LS
- Hill-climbing ensemble, abbreviated as HC

Their predictions had a Spearman correlation of approximately `0.996`, but their
probability scales were different. A direct probability average could therefore
give more influence to the model with the wider numerical range.

Rank averaging placed both predictions on the same scale:

```python
from scipy.stats import rankdata

rank_avg = 0.5 * (
    rankdata(hc) / len(hc) +
    rankdata(ls) / len(ls)
)