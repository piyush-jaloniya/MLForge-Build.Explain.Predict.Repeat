import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.metrics import get_scorer
from sklearn.model_selection import KFold

from ai_services.gemini import service
from ai_services.rl_advisor.bandit import ThompsonBandit
from config import Settings
from ml_engine.models.classical import build_model
from ml_engine.models.experiment import build_pipeline, prepare_split, score_fold
from ml_engine.models.hyperopt import run_hyperopt
from ml_engine.models.trainer import train_classical


class ExperimentIntegrityTest(unittest.TestCase):
    def test_group_and_chronological_boundaries(self):
        frame = pd.DataFrame({
            "x": range(48), "target": range(48),
            "group": np.repeat(range(12), 4),
            "date": np.repeat(pd.date_range("2025-01-01", periods=12), 4),
        })
        for strategy, column in (("group", "group"), ("time", "date")):
            with self.subTest(strategy=strategy):
                train, test, _, _, _, folds = prepare_split(
                    frame, ["x"], "target", "regression", 0.25, 42, 3, strategy, column,
                )
                self.assertFalse(set(frame.loc[train.index, column]) & set(frame.loc[test.index, column]))
                for left, right in folds:
                    left_values = frame.loc[train.iloc[left].index, column]
                    right_values = frame.loc[train.iloc[right].index, column]
                    self.assertFalse(set(left_values) & set(right_values))
                    if strategy == "time":
                        self.assertLess(left_values.max(), right_values.min())

    def test_unlabeled_rows_keep_original_indices(self):
        frame = pd.DataFrame({"x": range(20), "y": [None if i in (0, 4) else i for i in range(20)]})
        train, test, _, _, _, _ = prepare_split(frame, ["x"], "y", "regression", 0.25, 42, 3)
        self.assertEqual(set(train.index) | set(test.index), set(range(20)) - {0, 4})

    def test_failed_trial_cannot_beat_negative_r2(self):
        X = pd.DataFrame({"x": range(12)})
        y = pd.Series(range(12))
        with patch("ml_engine.models.experiment.score_fold", side_effect=[
            ValueError("bad fit"), -0.2, -0.4,
        ]):
            result = run_hyperopt(X, y, "ridge", "regression", n_trials=2, cv_folds=KFold(2))
        self.assertEqual(result["best_score"], -0.3)
        self.assertEqual(result["history"][0]["state"], "fail")
        self.assertIsNone(result["history"][0]["score"])

    def test_knn_uses_a_feasible_default_and_checks_explicit_neighbors(self):
        frame = pd.DataFrame({"x": range(6), "y": range(6)})
        args = (frame, ["x"], "y", "regression", "knn")
        result = train_classical(*args, {}, cv_folds=2, test_size=0.2, random_state=42)
        self.assertEqual(result["params"], {"n_neighbors": 2})
        self.assertEqual(result["model"].named_steps["model"].n_neighbors, 2)
        self.assertEqual(len(result["cv_scores"]), 2)

        with self.assertRaisesRegex(ValueError, "n_neighbors must be between 1 and 2"):
            train_classical(*args, {"n_neighbors": 5}, cv_folds=2, test_size=0.2, random_state=42)

        tuning = run_hyperopt(frame[["x"]].iloc[:4], frame["y"].iloc[:4], "knn", "regression",
                              n_trials=2, cv_folds=KFold(2))
        self.assertEqual(tuning["best_params"]["n_neighbors"], 2)
        self.assertTrue(all(trial["state"] == "complete" for trial in tuning["history"]))

    def test_xgboost_scores_fold_predictions_in_original_class_ids(self):
        X = pd.DataFrame({"x": [0, 10] * 12 + [0, 10, 5]})
        y = pd.Series([0, 2] * 12 + [0, 2, 1])
        pipeline = build_pipeline("xgboost", "classification", {"n_estimators": 10}, (), ["x"], 42)
        score = score_fold(pipeline, X, y, range(24), range(24, 27), get_scorer("accuracy"))
        # The fold can predict 0 and 2 correctly, while it never learned class 1.
        self.assertAlmostEqual(score, 2 / 3)
        with self.assertRaisesRegex(ValueError, "fewer than two training classes"):
            score_fold(pipeline, X, y, range(0, 24, 2), range(24, 27), get_scorer("accuracy"))

    def test_xgboost_rejects_unknown_parameter_names(self):
        for task in ("classification", "regression"):
            with self.subTest(task=task):
                with self.assertRaisesRegex(ValueError, "Unknown XGBoost parameter.*max_dept"):
                    build_model("xgboost", task, {"max_dept": 2})
                model = build_model("xgboost", task, {"max_depth": 2, "booster": "dart", "rate_drop": 0.1})
                self.assertEqual(model.get_params()["max_depth"], 2)
                self.assertEqual(model.get_params()["rate_drop"], 0.1)

    def test_advisor_queries_do_not_change_evidence(self):
        advisor = ThompsonBandit("classification")
        advisor.update("decision_tree", 0.8)
        priors = advisor.alpha.copy()
        for _ in range(3):
            advisor.recommend(150, 4)
        self.assertEqual(advisor.alpha, priors)
        self.assertEqual(advisor.state_dict()["history_len"], 1)

    def test_gemini_budget_and_output_limit(self):
        client = Mock()
        client.models.generate_content.return_value.text = "A response"
        with patch.object(service, "_get_client", return_value=client):
            with patch("config.get_settings", return_value=Settings(gemini_max_context_bytes=512)):
                self.assertEqual(service._call("測試" * 3000, system="ML assistant", max_tokens=145), "A response")
        request = client.models.generate_content.call_args.kwargs
        size = len(request["contents"].encode()) + len(request["config"].system_instruction.encode())
        self.assertLessEqual(size, 512)
        self.assertEqual(request["config"].max_output_tokens, 145)
