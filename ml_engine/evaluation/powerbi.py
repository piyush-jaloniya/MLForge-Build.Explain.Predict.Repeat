"""Write Power BI tables from a completed run's saved evaluation."""

import csv
import io
import pickle
from datetime import timezone
from zipfile import ZIP_DEFLATED, ZipFile

from ml_engine.models.artifact import read_artifact

HELDOUT_METRICS = {
    "accuracy": "accuracy", "f1_weighted": "f1_weighted", "f1_macro": "f1_macro",
    "precision_weighted": "precision_weighted", "recall_weighted": "recall_weighted",
    "mcc": "mcc", "auc_roc": "auc_roc", "log_loss": "log_loss", "r2": "r2",
    "mae": "mae", "rmse": "rmse", "mse": "mse", "mape_pct": "mape",
}
PREDICTION_KEYS = ("run_id", "source_row", "prediction_key")


class EvaluationExportUnavailable(Exception):
    """The run does not have the artifacts needed for a detailed export."""


def _load_run_artifacts(record):
    try:
        model_artifact = read_artifact(record.artifact_path)
        evaluation = read_artifact(record.evaluation_path)
    except (OSError, EOFError, pickle.UnpicklingError, ValueError) as exc:
        raise EvaluationExportUnavailable from exc

    if not isinstance(model_artifact, dict) or not isinstance(evaluation, dict):
        raise EvaluationExportUnavailable
    if "model" not in model_artifact or not {"X_test", "y_test", "train_rows", "test_rows"} <= evaluation.keys():
        raise EvaluationExportUnavailable
    return model_artifact, evaluation


def _write_csv(archive, filename, columns, rows):
    with archive.open(filename, "w") as entry:
        with io.TextIOWrapper(entry, encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(rows)


def _run_summary(record, model_artifact, evaluation):
    completed = record.completed_at
    if completed is not None:
        completed = completed.replace(tzinfo=timezone.utc) if completed.tzinfo is None else completed.astimezone(timezone.utc)
    return {
        "run_id": record.run_id,
        "evaluation_id": record.evaluation_id,
        "dataset_id": record.dataset_id,
        "dataset_filename": model_artifact.get("dataset_filename"),
        "model_name": record.model_name,
        "task_type": record.task_type,
        "target_col": record.target_col,
        "split_strategy": model_artifact.get("split_strategy"),
        "completed_at_utc": completed.isoformat() if completed else None,
        "train_rows": len(evaluation["train_rows"]),
        "holdout_rows": len(evaluation["test_rows"]),
        "training_job_seconds": record.training_time_s,
        **{f"heldout_{name}": record.metrics.get(key) for name, key in HELDOUT_METRICS.items()},
    }


def _classification_rows(keys, actual, predicted, labels):
    for key, true_value, prediction in zip(keys, actual, predicted, strict=True):
        yield (*key, labels[str(true_value)], labels[str(prediction)], None, None, None)


def _regression_rows(keys, actual, predicted):
    for key, true_value, prediction in zip(keys, actual, predicted, strict=True):
        yield (*key, None, None, true_value, prediction, true_value - prediction)


def _probability_rows(model, frame, keys, class_labels):
    batch_size = 2048
    for offset in range(0, len(frame), batch_size):
        batch_keys = keys[offset:offset + batch_size]
        probabilities = model.predict_proba(frame.iloc[offset:offset + batch_size])
        for key, scores in zip(batch_keys, probabilities, strict=True):
            for label, score in zip(class_labels, scores, strict=True):
                yield (*key, label, score)


def write_evaluation_zip(destination, record, guide_path):
    """Export stored scores and score only the original holdout with the saved model."""
    folds = record.cv_scores
    if not record.evaluation_id or not isinstance(folds, list) or not folds:
        raise EvaluationExportUnavailable
    artifact, evaluation = _load_run_artifacts(record)
    frame, actual = evaluation["X_test"], evaluation["y_test"]
    source_rows = evaluation["test_rows"]
    if not source_rows or not frame.index.is_unique or list(frame.index) != source_rows or not frame.index.equals(actual.index):
        raise EvaluationExportUnavailable

    model = artifact["model"]
    predicted = model.predict(frame)
    keys = [(record.run_id, row, f"{record.run_id}:{row}") for row in source_rows]
    is_classification = record.task_type == "classification"
    if is_classification:
        labels = artifact.get("class_label_map") or record.class_label_map
        class_keys = [str(value) for value in model.classes_]
        if set(class_keys) - labels.keys():
            raise EvaluationExportUnavailable
        prediction_rows = _classification_rows(keys, actual, predicted, labels)
    else:
        prediction_rows = _regression_rows(keys, actual, predicted)

    summary = _run_summary(record, artifact, evaluation)
    metric_name = "accuracy" if is_classification else "r2"
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        _write_csv(archive, "runs.csv", summary.keys(), [summary.values()])
        _write_csv(
            archive, "cv_folds.csv", ("run_id", "fold", "metric_name", "score"),
            ((record.run_id, fold, metric_name, score) for fold, score in enumerate(folds, start=1)),
        )
        _write_csv(
            archive, "predictions.csv",
            (*PREDICTION_KEYS, "actual_label", "predicted_label", "actual_value", "predicted_value", "residual"),
            prediction_rows,
        )
        if is_classification and hasattr(model, "predict_proba"):
            _write_csv(
                archive, "class_probabilities.csv", (*PREDICTION_KEYS, "class_label", "probability"),
                _probability_rows(model, frame, keys, [labels[key] for key in class_keys]),
            )
        archive.write(guide_path, "POWER_BI_GUIDE.txt")
