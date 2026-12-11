import csv
import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from backend.main import app
from ml_engine.models import trainer
from ml_engine.models.artifact import read_artifact
from ml_engine.models.registry import registry


class PipelineWorkflowTest(unittest.TestCase):
    def read_powerbi_export(self, client, run_id):
        response = client.get(f"/api/export/powerbi/{run_id}/evaluation")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["content-type"], "application/zip")
        self.assertEqual(response.headers["content-length"], str(len(response.content)))
        self.assertIn(f"powerbi_evaluation_{run_id[:8]}.zip", response.headers["content-disposition"])
        with ZipFile(io.BytesIO(response.content)) as archive:
            self.assertIsNone(archive.testzip())
            guide = archive.read("POWER_BI_GUIDE.txt").decode("utf-8")
            for text in ("runs[run_id]", "cv_folds[run_id]", "predictions[prediction_key]",
                         "class_probabilities[prediction_key]", "Cross-filter", "Single"):
                self.assertIn(text, guide)
            return {
                name: list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))
                for name in archive.namelist() if name.endswith(".csv")
            }

    def test_raw_training_scoring_and_reload(self):
        work = Path(".tmp")
        work.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as artifacts, TestClient(app) as client:
            with patch.object(trainer, "settings") as settings, patch.object(trainer, "_track_run"):
                settings.experiments_path = Path(artifacts)
                self.run_workflow(client)

    def test_regression_charts_use_saved_holdout_after_reload(self):
        work = Path(".tmp")
        work.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as artifacts, TestClient(app, raise_server_exceptions=False) as client:
            sample = client.post("/api/data/load-sample", params={"name": "iris"})
            self.assertEqual(sample.status_code, 200, sample.text)
            dataset = sample.json()
            sid = dataset["session_id"]
            target, *features = dataset["column_names"][:4]
            scaled = client.post("/api/preprocess/apply", json={
                "session_id": sid, "step_type": "scale_standard", "params": {"columns": features},
            })
            self.assertEqual(scaled.status_code, 200, scaled.text)
            with patch.object(trainer, "settings") as settings, patch.object(trainer, "_track_run"):
                settings.experiments_path = Path(artifacts)
                started = client.post("/api/train/start", json={
                    "session_id": sid, "model_name": "ridge", "feature_cols": features,
                    "target_col": target, "task_type": "regression", "cv_folds": 3,
                })
                self.assertEqual(started.status_code, 200, started.text)
                run_id = started.json()["run_id"]
                run = self.wait_for_status(client, f"/api/train/status/{run_id}")
                self.assertEqual(run["status"], "complete", run.get("error_message"))
            metrics = run["metrics"]
            actual, predicted = metrics["y_test"], metrics["y_pred"]
            self.assertEqual(len(actual), 30)

            # Drop a feature from the live preview. The saved run must still be plottable.
            changed = client.post("/api/preprocess/apply", json={
                "session_id": sid, "step_type": "drop_column", "params": {"columns": features[:1]},
            })
            self.assertEqual(changed.status_code, 200, changed.text)
            self.assertNotIn(features[0], changed.json()["column_names"])
            other = client.post("/api/data/load-sample", params={"name": "iris"})
            self.assertEqual(other.status_code, 200, other.text)
            other_sid = other.json()["session_id"]

            for reloaded in (False, True):
                if reloaded:
                    registry.recover_interrupted()
                    self.assertIsNone(registry.get(run_id).model_object)
                for endpoint, x, y in (
                    ("residuals", predicted, np.subtract(actual, predicted)),
                    ("actual-vs-predicted", actual, predicted),
                ):
                    with self.subTest(endpoint=endpoint, reloaded=reloaded):
                        response = client.get(f"/api/viz/{endpoint}/{run_id}", params={"session_id": sid})
                        self.assertEqual(response.status_code, 200, response.text)
                        trace = response.json()["chart"]["data"][0]
                        np.testing.assert_allclose(trace["x"], x, atol=1e-9)
                        np.testing.assert_allclose(trace["y"], y, atol=1e-9)
                        wrong_session = client.get(f"/api/viz/{endpoint}/{run_id}", params={"session_id": other_sid})
                        self.assertEqual(wrong_session.status_code, 404, wrong_session.text)

            tables = self.read_powerbi_export(client, run_id)
            self.assertEqual(set(tables), {"runs.csv", "cv_folds.csv", "predictions.csv"})
            summary, = tables["runs.csv"]
            self.assertEqual(summary["holdout_rows"], "30")
            original_holdout = read_artifact(registry.get(run_id).evaluation_path)
            self.assertEqual([int(row["source_row"]) for row in tables["predictions.csv"]], original_holdout["test_rows"])
            self.assertEqual([(row["fold"], row["metric_name"]) for row in tables["cv_folds.csv"]],
                             [("1", "r2"), ("2", "r2"), ("3", "r2")])
            rows = tables["predictions.csv"]
            np.testing.assert_allclose([float(row["actual_value"]) for row in rows], actual)
            np.testing.assert_allclose([float(row["predicted_value"]) for row in rows], predicted)
            residuals = np.array([float(row["residual"]) for row in rows])
            np.testing.assert_allclose(residuals, np.subtract(actual, predicted))
            self.assertAlmostEqual(np.abs(residuals).mean(), float(summary["heldout_mae"]), places=4)
            self.assertAlmostEqual(np.sqrt(np.mean(residuals ** 2)), float(summary["heldout_rmse"]), places=4)

            # A run with legacy summary data can still use the original CSV.
            registry.update(run_id, evaluation_path=None)
            unavailable = client.get(f"/api/export/powerbi/{run_id}/evaluation")
            self.assertEqual(unavailable.status_code, 409, unavailable.text)
            self.assertIn("Retrain", unavailable.json()["detail"])
            original_csv = client.get(f"/api/export/powerbi/{run_id}")
            self.assertEqual(original_csv.status_code, 200, original_csv.text)
            old_row, = csv.DictReader(io.StringIO(original_csv.text))
            self.assertEqual(float(old_row["mae"]), metrics["mae"])

    def test_rl_advisor_profiles_raw_features_after_one_hot_encoding(self):
        with TestClient(app, raise_server_exceptions=False) as client:
            source = client.post("/api/data/upload", files={
                "file": ("categories.csv", "color,size,label\nred,2,yes\nblue,3,no\ngreen,4,yes\n", "text/csv"),
            })
            self.assertEqual(source.status_code, 200, source.text)
            sid = source.json()["session_id"]
            encoded = client.post("/api/preprocess/apply", json={
                "session_id": sid, "step_type": "encode_onehot", "params": {"columns": ["color"]},
            })
            self.assertEqual(encoded.status_code, 200, encoded.text)
            self.assertNotIn("color", encoded.json()["column_names"])
            features = client.post("/api/preprocess/select-features", params={
                "session_id": sid, "target_col": "label", "task_type": "classification",
            }, json=["color", "size"])
            self.assertEqual(features.status_code, 200, features.text)

            result = client.get("/api/train/rl-recommend", params={"session_id": sid, "task_type": "classification"})
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(result.json()["session_id"], sid)
            self.assertTrue(result.json()["recommendations"])

    def wait_for_status(self, client, path):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            response = client.get(path)
            self.assertEqual(response.status_code, 200, response.text)
            value = response.json()
            if value["status"] not in {"queued", "running"}:
                return value
            time.sleep(0.05)
        self.fail(f"Job still running after 30 seconds: {path}")

    def run_workflow(self, client):
        data = pd.read_csv("data/samples/iris.csv")
        data["location"] = ["north", "south"] * 75
        data = data.rename(columns={"sepal length (cm)": "length"})
        data.loc[0, "length"] = None
        split = {"test_size": 0.2, "random_state": 42}
        train_rows, holdout_rows = train_test_split(data.index, stratify=data["target_name"], **split)
        # Change only the holdout so fitting on all rows would learn a different median.
        data.loc[holdout_rows, "length"] = data["length"].max() + 1
        training_median = data.loc[train_rows, "length"].median()
        self.assertNotEqual(training_median, data["length"].median(),
                            "The fixture must distinguish train-only imputation from leakage.")
        response = client.post("/api/data/upload", files={"file": ("mixed.csv", data.to_csv(index=False), "text/csv")})
        self.assertEqual(response.status_code, 200, response.text)
        sid = response.json()["session_id"]
        for kind, columns in (("fill_median", ["length"]), ("encode_onehot", ["location"])):
            response = client.post("/api/preprocess/apply", json={
                "session_id": sid, "step_type": kind, "params": {"columns": columns},
            })
            self.assertEqual(response.status_code, 200, response.text)
        payload = {
            "session_id": sid, "model_name": "random_forest", "feature_cols": ["length", "location"],
            "target_col": "target_name", "task_type": "classification", "cv_folds": 3,
            **split,
        }
        response = client.post("/api/train/start", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        run_id = response.json()["run_id"]
        self.assertEqual(self.wait_for_status(client, f"/api/train/status/{run_id}")["status"], "complete")
        rec = registry.get(run_id)
        self.assertEqual(rec.status, "complete", rec.error_message)
        self.assertEqual(rec.feature_types, {"length": "number", "location": "text"})
        evaluation = read_artifact(rec.evaluation_path)
        self.assertCountEqual(evaluation["train_rows"], train_rows)
        self.assertCountEqual(evaluation["test_rows"], holdout_rows)
        preprocess = rec.model_object.named_steps["preprocess"]
        missing_length = pd.DataFrame({"length": [None], "location": ["north"]})
        imputed_length = preprocess.transform(missing_length)["length"].iloc[0]
        self.assertEqual(imputed_length, training_median, "Holdout rows influenced the fitted imputer.")
        tuning = client.post("/api/hyperopt/start", json={
            **payload, "model_name": "decision_tree", "n_trials": 3,
        })
        self.assertEqual(tuning.status_code, 200, tuning.text)
        job_id = tuning.json()["job_id"]
        self.assertEqual(self.wait_for_status(client, f"/api/hyperopt/status/{job_id}")["status"], "complete")
        tuning_result = client.get(f"/api/hyperopt/results/{job_id}")
        self.assertEqual(tuning_result.status_code, 200, tuning_result.text)
        trained = client.post("/api/train/start", json={**payload, "tuning_job_id": job_id})
        self.assertEqual(trained.status_code, 200, trained.text)
        tuned_id = trained.json()["run_id"]
        self.assertEqual(self.wait_for_status(client, f"/api/train/status/{tuned_id}")["status"], "complete")
        tuned = registry.get(tuned_id)
        self.assertEqual(tuned.status, "complete", tuned.error_message)
        self.assertEqual(tuned.evaluation_id, rec.evaluation_id)
        self.assertEqual(tuned.params, tuning_result.json()["best_params"])
        state = client.get('/api/train/rl-state', params={'session_id': sid, 'task_type': 'classification'})
        self.assertEqual(state.json()['history_len'], 2)
        inputs = {"length": None, "location": "previously unseen"}
        request = {"session_id": sid, "run_id": run_id, "inputs": inputs}
        before = client.post("/api/predict/single", json=request)
        self.assertEqual(before.status_code, 200, before.text)
        from backend.session_store import session_store

        with TestClient(app) as different_browser:
            self.assertEqual(different_browser.get(f"/api/data/sessions/{sid}").status_code, 404)
            self.assertEqual(different_browser.get(f"/api/eval/metrics/{run_id}").status_code, 404)
            self.assertEqual(different_browser.get(f"/api/export/model/{run_id}").status_code, 404)
            self.assertEqual(different_browser.get(f"/api/export/powerbi/{run_id}/evaluation").status_code, 404)
            self.assertEqual(different_browser.get(f"/api/hyperopt/results/{job_id}").status_code, 404)
        session_store.evict_cached()
        self.assertEqual(client.get("/api/preprocess/steps", params={"session_id": sid}).json()["step_count"], 2)
        self.assertEqual(client.get(f"/api/hyperopt/results/{job_id}").status_code, 200)
        self.assertIsNone(registry.get(run_id).model_object)
        with patch("ml_engine.models.artifact.read_artifact", wraps=read_artifact) as reload_artifact:
            after = client.post("/api/predict/single", json=request)
        reload_artifact.assert_called_once_with(rec.artifact_path)
        self.assertEqual(after.status_code, 200, after.text)
        self.assertEqual(after.json(), before.json())
        tables = self.read_powerbi_export(client, run_id)
        self.assertEqual(set(tables), {"runs.csv", "cv_folds.csv", "predictions.csv", "class_probabilities.csv"})
        summary, = tables["runs.csv"]
        self.assertEqual(summary["evaluation_id"], rec.evaluation_id)
        self.assertEqual(summary["dataset_filename"], "mixed.csv")
        self.assertEqual((summary["train_rows"], summary["holdout_rows"]), ("120", "30"))
        self.assertEqual([float(row["score"]) for row in tables["cv_folds.csv"]], rec.cv_scores)
        self.assertTrue(all(row["metric_name"] == "accuracy" for row in tables["cv_folds.csv"]))
        rows = tables["predictions.csv"]
        self.assertEqual([int(row["source_row"]) for row in rows], evaluation["test_rows"])
        self.assertEqual(len({row["prediction_key"] for row in rows}), 30)
        expected_actual = [rec.class_label_map[str(value)] for value in evaluation["y_test"]]
        self.assertEqual([row["actual_label"] for row in rows], expected_actual)
        rendered_predictions = [row["predicted_label"] for row in rows]
        self.assertAlmostEqual(np.mean(np.equal(expected_actual, rendered_predictions)),
                               float(summary["heldout_accuracy"]), places=4)
        matrix = confusion_matrix(expected_actual, rendered_predictions, labels=rec.metrics["classes"])
        self.assertEqual(matrix.tolist(), rec.metrics["confusion_matrix"])
        probability_rows = tables["class_probabilities.csv"]
        self.assertEqual(len(probability_rows), 90)
        for row, probabilities in zip(rows, np.array(probability_rows).reshape(30, 3), strict=True):
            self.assertTrue(all(item["prediction_key"] == row["prediction_key"] for item in probabilities))
            self.assertEqual([item["class_label"] for item in probabilities], rec.metrics["classes"])
            self.assertAlmostEqual(sum(float(item["probability"]) for item in probabilities), 1.0)
        params = {"session_id": sid}
        roc = client.get(f"/api/viz/roc-curve/{run_id}", params=params)
        self.assertEqual(roc.status_code, 200, roc.text)
        self.assertEqual(roc.json()["chart"]["data"][0]["name"].split(" (")[0], "setosa")
        importance = client.get(f"/api/xai/permutation/{run_id}", params={**params, "n_repeats": 2})
        self.assertEqual(importance.status_code, 200, importance.text)
        waterfall = client.get(f"/api/xai/charts/{run_id}/shap-waterfall", params={
            **params, "row_index": 2, "class_index": 1,
        })
        self.assertEqual(waterfall.status_code, 200, waterfall.text)
        explanation = waterfall.json()
        self.assertEqual(explanation["source_row"], int(evaluation["X_test"].index[2]))
        self.assertEqual(explanation["class_label"], "versicolor")
        self.assertAlmostEqual(explanation["expected_value"] + sum(explanation["contributions"].values()),
                               explanation["model_output"], places=4)
        batch = client.post("/api/predict/batch", data={"session_id": sid, "run_id": run_id},
                            files={"file": ("test.csv", "length,location\n,previously unseen\n", "text/csv")})
        self.assertEqual(batch.status_code, 200, batch.text)
        scored = next(csv.DictReader(io.StringIO(batch.text)))
        self.assertEqual(scored["prediction_label"], before.json()["prediction_label"])
        self.assertEqual(client.post("/api/predict/single", json={
            **request, "inputs": {"location": "north"},
        }).status_code, 400)
        self.assertEqual(client.post("/api/train/start", json={
            **payload, "feature_cols": ["length", "target_name"],
        }).status_code, 400)
        response = client.post("/api/preprocess/reset", params={"session_id": sid})
        self.assertEqual(response.status_code, 200)
        with patch("ai_services.gemini.service.prioritize_report_checks", return_value=(["baseline"], None)) as prioritize:
            response = client.get(f"/api/ai/report/{run_id}", params={"session_id": sid})
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        self.assertTrue(report["ai_prioritized"])
        self.assertEqual(report["run_id"], run_id)
        self.assertIn("mixed.csv", report["report"])
        self.assertIn("1. **Median imputation**", report["report"])
        self.assertIn("2. **One-hot encoding**", report["report"])
        self.assertIn("## Cross-validation (training partition)", report["report"])
        self.assertIn("## Held-out evaluation (test partition)", report["report"])
        expected_cv = sum(rec.cv_scores) / len(rec.cv_scores)
        self.assertIn(f"**{expected_cv:.1%}** across 3 folds", report["report"])
        self.assertIn(f"| Accuracy | {rec.metrics['accuracy']:.1%} |", report["report"])
        self.assertAlmostEqual(prioritize.call_args.args[2], expected_cv)
        self.assertEqual(prioritize.call_args.args[3], rec.metrics["accuracy"])

        with patch("ai_services.gemini.service.prioritize_report_checks", return_value=([], "Gemini unavailable.")):
            response = client.get(f"/api/ai/interpret-metrics/{run_id}")
        self.assertEqual(response.status_code, 200, response.text)
        insight = response.json()
        self.assertEqual(insight["run_id"], run_id)
        self.assertTrue(insight["ok"])
        self.assertFalse(insight["ai_prioritized"])
        self.assertIn(f"Mean accuracy was **{expected_cv:.1%}** across 3 folds", insight["interpretation"])
        self.assertIn(f"Held-out accuracy was **{rec.metrics['accuracy']:.1%}**", insight["interpretation"])
        self.assertIn("Inspect holdout misclassifications", insight["interpretation"])


if __name__ == "__main__":
    unittest.main()
