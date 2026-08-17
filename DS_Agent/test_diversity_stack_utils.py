from contextlib import redirect_stdout
from io import StringIO
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

from DS_Agent.diversity_stack_utils import (
    BaseModelSpec,
    FeatureVariant,
    StackConfig,
    evaluate_prediction_matrix,
    fit_logit_meta_model,
    fit_seeded_logit_stack,
    generate_oof_predictions,
    load_prediction_artifact,
    nested_logit_stack_oof,
    probabilities_to_clipped_logits,
    save_prediction_artifact,
    select_diverse_models,
)


class DiversityStackUtilityTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        row_count = 60
        self.train = pd.DataFrame(
            {
                "Driver": rng.choice(["A", "B", "C"], row_count),
                "Compound": rng.choice(["SOFT", "HARD"], row_count),
                "Race": rng.choice(["R1", "R2"], row_count),
                "Year": 2024,
                "LapNumber": rng.integers(1, 50, row_count),
                "TyreLife": rng.integers(1, 30, row_count).astype(float),
                "Position": rng.integers(1, 20, row_count),
                "PitStop": rng.integers(0, 2, row_count),
                "RaceProgress": rng.uniform(0, 1, row_count),
                "LapTime (s)": rng.normal(95, 4, row_count),
                "LapTime_Delta": rng.normal(0, 2, row_count),
                "Cumulative_Degradation": rng.normal(0, 5, row_count),
                "Position_Change": rng.integers(-2, 3, row_count),
            }
        )
        self.target = pd.Series(
            (
                self.train["TyreLife"]
                + self.train["PitStop"]
                + rng.normal(0, 5, row_count)
                > 15
            ).astype(int)
        )
        self.test = self.train.iloc[:12].copy()
        variant = FeatureVariant("engineered_codes")
        self.specs = [
            BaseModelSpec(
                "logistic",
                "linear",
                variant,
                lambda seed: LogisticRegression(max_iter=1000, random_state=seed),
                {"max_iter": 1000},
            ),
            BaseModelSpec(
                "extra_trees",
                "trees",
                variant,
                lambda seed: ExtraTreesClassifier(
                    n_estimators=20,
                    min_samples_leaf=2,
                    random_state=seed,
                    n_jobs=1,
                ),
                {"n_estimators": 20},
            ),
        ]
        self.config = StackConfig(
            n_splits=3,
            inner_splits=2,
            seeds=(1, 2),
            max_models=2,
        )

    def test_end_to_end_stack_and_artifact(self) -> None:
        result = generate_oof_predictions(
            self.train,
            self.target,
            self.test,
            self.specs,
            self.config,
        )
        metrics = evaluate_prediction_matrix(self.target, result.oof, result.fold_ids)
        selected, selection = select_diverse_models(result.oof, result.metrics, self.config)
        nested_prediction, _, nested_metrics = nested_logit_stack_oof(
            self.train,
            self.target,
            self.specs,
            self.config,
        )
        meta_model = fit_logit_meta_model(result.oof, self.target, self.config)
        seeded = fit_seeded_logit_stack(
            self.train,
            self.target,
            self.test,
            self.specs,
            self.config,
        )

        self.assertEqual(result.oof.shape, (len(self.train), len(self.specs)))
        self.assertEqual(result.test.shape, (len(self.test), len(self.specs)))
        self.assertEqual(len(selected), len(self.specs))
        self.assertEqual(len(selection), len(self.specs))
        self.assertEqual(len(metrics), len(self.specs))
        self.assertEqual(len(nested_prediction), len(self.train))
        self.assertEqual(len(nested_metrics), self.config.n_splits)
        self.assertEqual(len(seeded.mean_prediction), len(self.test))
        self.assertEqual(sorted(seeded.seed_predictions.columns), ["1", "2"])
        self.assertEqual(meta_model.get_params()["C"], 1.0)
        self.assertIsNone(meta_model.get_params()["class_weight"])

        logits = probabilities_to_clipped_logits(result.oof, self.config)
        self.assertTrue(np.isfinite(logits).all())
        self.assertGreaterEqual(float(logits.min()), -30.0)
        self.assertLessEqual(float(logits.max()), 30.0)

        with tempfile.TemporaryDirectory() as temp_dir:
            artifact_path = Path(temp_dir) / "artifact.npz"
            save_prediction_artifact(artifact_path, result)
            loaded = load_prediction_artifact(artifact_path)
            pd.testing.assert_frame_equal(loaded.oof, result.oof)
            pd.testing.assert_frame_equal(loaded.test, result.test)

    def test_verbose_oof_status_reports_fold_progress(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            generate_oof_predictions(
                self.train,
                self.target,
                self.test,
                self.specs[:1],
                self.config,
                verbose=True,
            )

        status = output.getvalue()
        self.assertIn("OOF generation started", status)
        self.assertIn("fold 1/3 complete", status)
        self.assertIn("OOF generation complete", status)


if __name__ == "__main__":
    unittest.main()
