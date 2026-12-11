import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ai_services.gemini.service import prioritize_report_checks
from ml_engine.evaluation.report import build_metrics_interpretation, build_report, suggested_checks


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.iris = SimpleNamespace(
            task_type="classification", model_name="random_forest", target_col="target_name",
            feature_cols=["petal width (cm)"], cv_scores=[0.9333, 0.95, 0.9667],
            metrics={"accuracy": 0.9, "f1_macro": 0.8997, "auc_roc": 0.9933, "log_loss": 0.1204,
                     "confusion_matrix": [[10, 0, 0], [0, 9, 1], [0, 2, 8]]},
        )
        self.artifact = {
            "dataset_filename": "iris.csv", "dataset_rows": 150,
            "dataset_columns": ["petal width (cm)", "target_name"],
            "recipe": [{"type": "scale_standard"}], "split_strategy": "random",
        }

    def test_iris_report_keeps_validation_and_holdout_separate(self):
        report = build_report(self.iris, self.artifact, {"petal width (cm)": 0.4372}, [])
        validation, holdout = report.split("## Held-out evaluation (test partition)")
        self.assertIn("**95.0%** across 3 folds", validation)
        self.assertNotIn("90.0%", validation)
        self.assertIn("| Accuracy | 90.0% |", holdout)
        self.assertIn("**27 of 30 held-out rows**", holdout)
        self.assertIn("| Log loss | 0.1204 |", holdout)
        self.assertIn("Probability calibration remains unverified", holdout)
        self.assertNotIn("well-calibrated", report)
        self.assertNotIn("threshold", report)

    def test_iris_metrics_card_keeps_training_and_test_scores_separate(self):
        options = suggested_checks(self.iris, {})
        interpretation = build_metrics_interpretation(self.iris, options["errors"])
        validation, heldout = interpretation.split("**Held-out evaluation (test partition)**")
        self.assertIn("**Cross-validation (training partition)**", validation)
        self.assertIn("**95.0%** across 3 folds", validation)
        self.assertNotIn("90.0%", validation)
        self.assertIn("Held-out accuracy was **90.0%** (27 of 30 predictions correct)", heldout)
        self.assertIn("Probability calibration remains unverified", heldout)
        self.assertIn("Inspect holdout misclassifications", heldout)
        self.assertNotIn("well-calibrated", interpretation)
        self.assertNotIn("threshold", interpretation)

    def test_metrics_card_reports_zero_accuracy_and_missing_cv(self):
        self.iris.cv_scores = []
        self.iris.metrics = {"accuracy": 0.0}
        interpretation = build_metrics_interpretation(self.iris, "Inspect holdout misclassifications.")
        self.assertIn("Cross-validation scores are unavailable", interpretation)
        self.assertIn("Held-out accuracy was **0.0%**", interpretation)
        self.assertNotIn("calibration", interpretation)

    def test_next_checks_only_accept_known_ids(self):
        options = suggested_checks(self.iris, {})
        with patch("config.get_settings", return_value=SimpleNamespace(gemini_api_key="configured")):
            with patch("ai_services.gemini.service._safe_call", return_value={
                "ok": True, "text": '["calibration", "accuracy will reach 100%", "baseline", "calibration"]',
            }):
                ids, error = prioritize_report_checks("classification", options, 0.95, 0.9)
        self.assertEqual(ids, ["calibration", "baseline"])
        self.assertIsNone(error)
        report = build_report(self.iris, self.artifact, {}, [options[key] for key in ids])
        self.assertIn("Use a reliability diagram", report)
        self.assertNotIn("100%", report)

    def test_unconfigured_gemini_keeps_a_factual_report(self):
        with patch("config.get_settings", return_value=SimpleNamespace(gemini_api_key="")):
            with patch("ai_services.gemini.service._safe_call") as provider:
                ids, error = prioritize_report_checks("classification", {}, None, None)
        provider.assert_not_called()
        self.assertEqual(ids, [])
        self.assertIn("unconfigured", error)
        self.assertIn("| Accuracy | 90.0% |", build_report(self.iris, self.artifact, {}, []))

    def test_regression_reports_r2_without_classification_claims(self):
        run = SimpleNamespace(
            task_type="regression", model_name="ridge", target_col="price",
            feature_cols=["size"], cv_scores=[0.6, 0.8], metrics={"r2": -0.1, "rmse": 5.5},
        )
        report = build_report(run, {}, {}, [])
        self.assertIn("**Mean cross-validation R²** was **0.7000**", report)
        self.assertIn("| R² | -0.1000 |", report)
        self.assertNotIn("Accuracy", report)
        self.assertNotIn("calibration", report)
        interpretation = build_metrics_interpretation(run, "Inspect holdout residuals.")
        self.assertIn("Mean R² was **0.7000**", interpretation)
        self.assertIn("Held-out R² was **-0.1000**", interpretation)
