"""
ml_engine/models/trainer.py
Unified training interface. Wraps all model types with progress callbacks.
Logs to MLflow. Used as a FastAPI BackgroundTask.
"""
from __future__ import annotations

import logging
import pickle
import time
from datetime import datetime
from numbers import Integral

import numpy as np
from sklearn.metrics import get_scorer

from config import get_settings
from ml_engine.evaluation.metrics import compute_metrics
from ml_engine.models.experiment import build_pipeline, evaluation_id, prepare_split, score_fold, validate_selection
from ml_engine.models.registry import registry

settings = get_settings()
logger = logging.getLogger(__name__)


class TrainingCancelled(Exception):
    """Causes the worker to discard a cancelled run."""


def _clean_json_value(value):
    if isinstance(value, float):
        if np.isnan(value) or np.isinf(value):
            return None
        return value
    if isinstance(value, np.floating):
        f = float(value)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, dict):
        return {k: _clean_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean_json_value(v) for v in value]
    if isinstance(value, tuple):
        return [_clean_json_value(v) for v in value]
    return value


def train_classical(
    df, feature_cols, target_col, task_type, model_name, params, cv_folds,
    test_size, random_state, callback=None, recipe=(), split_strategy="random",
    split_column=None, dataset_id=None,
):
    """Split raw data, cross-validate the recipe and estimator, then score held-out rows."""
    notify = callback or (lambda progress, eta: None)
    notify(0.05, None)
    validate_selection(df, feature_cols, target_col, task_type, model_name)
    X_train, X_test, y_train, y_test, encoder, folds = prepare_split(
        df, feature_cols, target_col, task_type, test_size, random_state, cv_folds,
        split_strategy, split_column,
    )
    numeric_columns = list(X_train.select_dtypes(include=["number", "bool"]).columns)
    if model_name == "knn":
        fold_limit = min(len(fit_rows) for fit_rows, _ in folds)
        neighbors = params.get("n_neighbors", min(5, fold_limit))
        if isinstance(neighbors, bool) or not isinstance(neighbors, Integral) or not 1 <= neighbors <= fold_limit:
            raise ValueError(
                f"KNN n_neighbors must be between 1 and {fold_limit} for these folds. "
                f"The smallest fold trains on {fold_limit} rows."
            )
        params = {**params, "n_neighbors": neighbors}
    model = build_pipeline(model_name, task_type, params, recipe, numeric_columns, random_state)
    score_name = "accuracy" if task_type == "classification" else "r2"
    started = time.monotonic()
    notify(0.15, None)
    scorer = get_scorer(score_name)
    scores = []
    for fold, (fit_rows, validation_rows) in enumerate(folds):
        notify(0.15 + 0.35 * fold / len(folds), None)
        score = score_fold(model, X_train, y_train, fit_rows, validation_rows, scorer)
        if not np.isfinite(score):
            raise ValueError("Cross-validation produced an undefined score. Adjust the folds or split.")
        scores.append(round(float(score), 4))
    notify(0.50, None)
    model.fit(X_train, y_train)
    notify(0.80, None)
    metrics = compute_metrics(model, X_test, y_test, task_type, encoder)
    metrics["training_time_s"] = round(time.monotonic() - started, 2)
    notify(0.95, None)
    classes = {str(i): str(v) for i, v in enumerate(encoder.classes_)} if encoder is not None else {}
    return {
        "model": model, "metrics": _clean_json_value(metrics), "params": params,
        "cv_scores": scores, "label_encoder": encoder,
        "class_label_map": classes, "feature_types": {
            col: "number" if col in numeric_columns else "text" for col in feature_cols
        },
        "X_test": X_test, "y_test": y_test,
        "background": X_train.sample(min(100, len(X_train)), random_state=random_state),
        "evaluation_id": evaluation_id(dataset_id, target_col, task_type, X_test),
        "train_rows": X_train.index.tolist(), "test_rows": X_test.index.tolist(),
    }


def run_training_job(
    run_id, df, feature_cols, target_col, task_type, model_name, model_type,
    params, cv_folds, test_size, random_state, session_id, recipe=(),
    split_strategy="random", split_column=None, dataset_id=None, dataset_filename=None,
):
    started = time.monotonic()

    def callback(progress, eta):
        if not registry.update(run_id, progress=progress, eta_seconds=eta, status="running"):
            raise TrainingCancelled()

    try:
        callback(0.02, None)
        result = train_classical(
            df, feature_cols, target_col, task_type, model_name, params, cv_folds,
            test_size, random_state, callback, recipe, split_strategy, split_column, dataset_id,
        )
        params = result["params"]
        artifact_dir = settings.experiments_path / session_id / run_id
        artifact_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = artifact_dir / "model.pkl"
        holdout_path = artifact_dir / "evaluation.pkl"
        with artifact_path.open("wb") as stream:
            pickle.dump({
                "artifact_version": 2, "model": result["model"], "feature_cols": feature_cols,
                "target_col": target_col, "task_type": task_type, "recipe": recipe,
                "feature_types": result["feature_types"], "label_encoder": result["label_encoder"],
                "class_label_map": result["class_label_map"], "dataset_id": dataset_id,
                "split_strategy": split_strategy, "split_column": split_column,
                "dataset_rows": len(df), "dataset_columns": list(df.columns), "dataset_filename": dataset_filename,
                "input_summary": [{"name": col, "dtype": str(df[col].dtype)} for col in feature_cols],
                "test_size": test_size, "random_state": random_state, "cv_folds": cv_folds,
            }, stream)
        with holdout_path.open("wb") as stream:
            pickle.dump({key: result[key] for key in ("X_test", "y_test", "background", "train_rows", "test_rows")}, stream)
        if not registry.update(
            run_id, status="complete", progress=1.0, eta_seconds=0,
            metrics=result["metrics"], cv_scores=result["cv_scores"], artifact_path=str(artifact_path),
            evaluation_path=str(holdout_path), evaluation_id=result["evaluation_id"],
            model_object=result["model"], completed_at=datetime.utcnow(),
            training_time_s=time.monotonic() - started, params=params,
            class_label_map=result["class_label_map"], feature_types=result["feature_types"],
        ):
            artifact_path.unlink(missing_ok=True)
            holdout_path.unlink(missing_ok=True)
            return
    except TrainingCancelled:
        return
    except Exception as exc:
        registry.update(run_id, status="failed", progress=0, error_message=str(exc), completed_at=datetime.utcnow())
        logger.exception("Training run %s failed", run_id)
        return

    _track_run(run_id, model_name, params, result["metrics"], artifact_path)


def _track_run(run_id, model_name, params, metrics, artifact_path):
    try:
        import mlflow

        client = mlflow.MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        experiment = client.get_experiment_by_name("Default")
        run = client.create_run(experiment.experiment_id, run_name=f"{model_name}_{run_id[:8]}")
        tracking_id = run.info.run_id
        try:
            for key, value in {"model": model_name, **params}.items():
                client.log_param(tracking_id, key, value)
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    client.log_metric(tracking_id, key, value)
            client.log_artifact(tracking_id, str(artifact_path))
        except Exception:
            client.set_terminated(tracking_id, status="FAILED")
            raise
        client.set_terminated(tracking_id)
        registry.update(run_id, mlflow_run_id=tracking_id)
    except Exception as exc:
        logger.warning("MLflow tracking failed for run %s: %s", run_id, exc)
        registry.update(run_id, tracking_error="MLflow could not record this run. Check the tracking service and server logs.")
