"""Single and batch scoring and run evaluation."""
from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from backend.models.schemas import PredictRequest, CompareRequest

from config import get_settings
from ml_engine.models.artifact import model_for_run, native_importance, read_artifact
from ml_engine.models.registry import registry

router = APIRouter(tags=["predict"])
eval_router = APIRouter(prefix="/api/eval", tags=["evaluation"])


def completed_run(run_id, session_id=None):
    rec = registry.get(run_id)
    if rec is None or (session_id is not None and rec.session_id != session_id):
        raise HTTPException(404, "Run not found")
    if rec.status != "complete":
        raise HTTPException(409, "Model is not ready")
    return rec


def feature_frame(rec, frame):
    missing = [col for col in rec.feature_cols if col not in frame]
    if missing:
        raise HTTPException(400, f"Missing required inputs: {', '.join(missing)}")
    if frame.empty:
        raise HTTPException(400, "Provide at least one input row.")
    X = frame.loc[:, rec.feature_cols].copy()
    kinds = rec.feature_types or dict.fromkeys(rec.feature_cols, "number")
    for col, kind in kinds.items():
        if kind == "number":
            X[col] = pd.to_numeric(X[col], errors="raise").astype(float)
            if np.isinf(X[col]).any():
                raise ValueError(f"Input '{col}' must be finite.")
        else:
            X[col] = X[col].astype("string")
    return X


def _score(rec, frame):
    try:
        model = model_for_run(rec)
        X = feature_frame(rec, frame)
        predictions = model.predict(X)
        probabilities = model.predict_proba(X) if rec.task_type == "classification" and hasattr(model, "predict_proba") else None
        return model, predictions, probabilities
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f"Invalid model inputs: {exc}") from exc


def _confidence(model, predicted, probabilities):
    class_indices = {value: index for index, value in enumerate(model.classes_)}
    return [round(float(row[class_indices[value]]), 4) for value, row in zip(predicted, probabilities)]


def _scalar(value: Any):
    return value.item() if isinstance(value, np.generic) else value


def _label(rec, value):
    return rec.class_label_map.get(str(value), str(value))


@router.post("/api/predict/single")
def predict_single(req: PredictRequest):
    rec = completed_run(req.run_id, req.session_id)
    model, predictions, probabilities = _score(rec, pd.DataFrame([req.inputs]))
    raw = _scalar(predictions[0])
    return {
        "run_id": req.run_id, "model_name": rec.model_name, "inputs": req.inputs,
        "prediction": raw, "raw_prediction": raw,
        "prediction_label": _label(rec, predictions[0]) if rec.task_type == "classification" else None,
        "probabilities": {
            _label(rec, label): round(float(value), 4)
            for label, value in zip(model.classes_, probabilities[0])
        } if probabilities is not None else None,
        "confidence": _confidence(model, predictions, probabilities)[0] if probabilities is not None else None,
    }


def _prediction_csv(rec, frame, prefix):
    model, predictions, probabilities = _score(rec, frame)
    scored = frame.copy()
    scored["prediction"] = [_scalar(value) for value in predictions]
    if rec.task_type == "classification":
        scored["prediction_label"] = [_label(rec, value) for value in predictions]
    if probabilities is not None:
        scored["confidence"] = _confidence(model, predictions, probabilities)
    return StreamingResponse(
        iter([scored.to_csv(index=False)]), media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={prefix}_{rec.run_id[:8]}.csv"},
    )


@router.post("/api/predict/batch")
def predict_batch(run_id: str = Form(...), session_id: str = Form(...), file: UploadFile = File(...)):
    rec = completed_run(run_id, session_id)
    settings = get_settings()
    limit = settings.upload_max_bytes
    if file.size is not None and file.size > limit:
        raise HTTPException(413, "Batch CSV exceeds the upload limit.")
    content = file.file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(413, "Batch CSV exceeds the upload limit.")
    try:
        df = pd.read_csv(
            io.BytesIO(content), keep_default_na=False, na_values=[""], nrows=settings.upload_max_rows + 1,
            dtype={col: "string" for col, kind in rec.feature_types.items() if kind == "text"},
        )
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(400, f"Could not parse CSV: {exc}") from exc
    if len(df) > settings.upload_max_rows or len(df.columns) > settings.upload_max_columns:
        raise HTTPException(413, "Batch data dimensions exceed the configured limit.")
    return _prediction_csv(rec, df, "predictions")


@router.get("/api/predict/examples/{run_id}")
def predict_examples(run_id: str, session_id: str):
    rec = completed_run(run_id, session_id)
    if not rec.evaluation_path:
        raise HTTPException(409, "Retrain this model to score sample rows.")
    rows = read_artifact(rec.evaluation_path)["background"]
    return _prediction_csv(rec, rows.sample(min(10, len(rows)), random_state=42), "examples")


@eval_router.get("/metrics/{run_id}")
def get_metrics(run_id: str):
    rec = completed_run(run_id)
    return {
        "run_id": run_id, "model_name": rec.model_name, "task_type": rec.task_type, "metrics": rec.metrics,
        "cv_scores": rec.cv_scores if isinstance(rec.cv_scores, list) else list(next(iter(rec.cv_scores.values()), [])),
        "feature_importance": native_importance(rec),
        "confusion_matrix": rec.metrics.get("confusion_matrix"), "roc_data": rec.metrics.get("roc_data"),
        "pr_data": rec.metrics.get("pr_data"), "classes": rec.metrics.get("classes"),
        "training_time_s": rec.training_time_s, "feature_cols": rec.feature_cols,
        "feature_types": rec.feature_types, "target_col": rec.target_col, "params": rec.params,
        "evaluation_id": rec.evaluation_id,
    }


def comparison_records(run_ids, session_id=None):
    records = [completed_run(run_id, session_id) for run_id in dict.fromkeys(run_ids)]
    if not records:
        raise HTTPException(400, "Choose at least one completed run.")
    reference = records[0]
    cohort = reference.evaluation_id
    if len(records) > 1 and (not cohort or any(rec.evaluation_id != cohort for rec in records)):
        raise HTTPException(400, "Compare runs trained against the same target and holdout.")
    return records


@eval_router.post("/compare")
def compare_models(req: CompareRequest):
    records = comparison_records(req.run_ids, req.session_id)
    rows = [
        {"run_id": rec.run_id, "model_name": rec.model_name, "task_type": rec.task_type,
         "metrics": rec.metrics, "training_time_s": rec.training_time_s, "params": rec.params}
        for rec in records
    ]
    key = "accuracy" if records[0].task_type == "classification" else "r2"
    scored = [row for row in rows if row["metrics"].get(key) is not None]
    if not scored:
        raise HTTPException(400, "The selected runs have no comparable scores.")
    best = max(scored, key=lambda row: row["metrics"][key])
    return {"rows": rows, "best_run_id": best["run_id"], "primary_metric": key, "total_compared": len(rows)}


@eval_router.get("/feature-importance/{run_id}")
def get_feature_importance(run_id: str):
    rec = completed_run(run_id)
    return {"run_id": run_id, "feature_importance": native_importance(rec)}
