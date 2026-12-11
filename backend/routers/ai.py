"""
backend/routers/ai.py
Endpoints for all Gemini AI features.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parents[2]))

from fastapi import APIRouter, HTTPException
from backend.models.schemas import PreprocessNarrateRequest, ChartNarrateRequest, ChatRequest, ExplainPredRequest, CompareRunsRequest

from backend.session_store import session_store
from ml_engine.models.registry import registry
from ml_engine.models.artifact import native_importance, read_artifact
from ml_engine.evaluation.report import (
    build_metrics_interpretation, build_report, primary_metric, suggested_checks, validation_summary,
)
from backend.routers.predict import comparison_records, completed_run, feature_frame
from backend.routers.xai import evaluation_data, explain_run
import ai_services.gemini.service as ai

router = APIRouter(prefix="/api/ai", tags=["ai"])


def _require_session(session_id: str):
    sess = session_store.get(session_id)
    if not sess or sess.current_df is None:
        raise HTTPException(404, "Session not found or no dataset loaded")
    return sess


def _column_info(sess) -> List[Dict]:
    """Build column info list from session's current dataframe."""
    import pandas as pd
    df = sess.current_df
    from ml_engine.preprocessing.cleaner import detect_column_types, get_null_summary
    col_types = detect_column_types(df)
    info = []
    for col in df.columns:
        null_pct = float(df[col].isnull().mean() * 100)
        info.append({
            "name": col,
            "dtype": str(df[col].dtype),
            "col_type": col_types.get(col, "unknown"),
            "null_pct": round(null_pct, 2),
            "unique_count": int(df[col].nunique()),
        })
    return info


# ── Schema understanding ──────────────────────────────────────────────────────

@router.get("/schema/{session_id}")
def ai_schema(session_id: str):
    sess = _require_session(session_id)
    col_info = _column_info(sess)
    result = ai.narrate_schema(col_info, sess.filename or "dataset")
    return {"narrative": result["text"], "ok": result["ok"], "error": result["error"], "n_cols": len(col_info)}


# ── Preprocessing narrator ─────────────────────────────────────────────────────

@router.post("/preprocess-narrate")
def narrate_step(req: PreprocessNarrateRequest):
    result = ai.narrate_preprocessing_step(
        req.step_type, req.params, req.rows_before,
        req.rows_after, req.affected_columns
    )
    return {"narrative": result["text"], "ok": result["ok"], "error": result["error"]}


# ── Feature suggestions ───────────────────────────────────────────────────────

@router.get("/suggest-features/{session_id}")
def ai_suggest_features(session_id: str, target_col: str, task_type: str):
    sess = _require_session(session_id)
    col_info = _column_info(sess)
    result = ai.suggest_features(col_info, task_type, target_col)
    return {"suggestions": result["text"], "ok": result["ok"], "error": result["error"]}


# ── Model recommendation ──────────────────────────────────────────────────────

@router.get("/recommend-model/{session_id}")
def ai_recommend_model(session_id: str, task_type: str, target_col: str):
    sess = _require_session(session_id)
    df = sess.current_df
    col_info = _column_info(sess)
    feat_cols = sess.feature_cols or []
    n_features = len(feat_cols) if feat_cols else len(df.columns) - 1
    result = ai.recommend_model(task_type, len(df), n_features, col_info, target_col)
    return {"recommendation": result["text"], "ok": result["ok"], "error": result["error"]}


def _prioritize_run_checks(record, choices):
    _, cv_mean = validation_summary(record)
    metric, _, _ = primary_metric(record)
    selected, error = ai.prioritize_report_checks(record.task_type, choices, cv_mean, record.metrics.get(metric))
    return [choices[key] for key in selected], error


# ── Metrics interpreter ───────────────────────────────────────────────────────

@router.get("/interpret-metrics/{run_id}")
def ai_interpret_metrics(run_id: str):
    rec = registry.get(run_id)
    if not rec or rec.status != "complete":
        raise HTTPException(404, "Run not found or not complete")
    available = suggested_checks(rec, {})
    prioritized, ai_error = _prioritize_run_checks(rec, available)
    next_check = prioritized[0] if prioritized else next(iter(available.values()))
    return {
        "interpretation": build_metrics_interpretation(rec, next_check), "ok": True, "error": None,
        "run_id": run_id, "model_name": rec.model_name, "ai_prioritized": bool(prioritized), "ai_error": ai_error,
    }


# ── Chart narrator ────────────────────────────────────────────────────────────

@router.post("/narrate-chart")
def narrate_chart(req: ChartNarrateRequest):
    result = ai.narrate_chart(req.chart_type, req.chart_insights)
    return {"narrative": result["text"], "ok": result["ok"], "error": result["error"]}


# ── Auto-report ────────────────────────────────────────────────────────────────

@router.get("/report/{run_id}")
def generate_report(run_id: str, session_id: str):
    rec = completed_run(run_id, session_id)
    artifact = read_artifact(rec.artifact_path)
    importance = native_importance(rec)
    available = suggested_checks(rec, importance)
    prioritized, ai_error = _prioritize_run_checks(rec, available)
    checks = prioritized or list(available.values())[:3]
    return {
        "report": build_report(rec, artifact, importance, checks), "ok": True, "error": None,
        "run_id": run_id, "model_name": rec.model_name, "format": "markdown",
        "ai_prioritized": bool(prioritized), "ai_error": ai_error,
    }


# ── Global chat assistant ─────────────────────────────────────────────────────

@router.post("/chat")
def ai_chat(req: ChatRequest):
    context: Dict[str, Any] = {}

    if req.session_id:
        sess = session_store.get(req.session_id)
        if sess and sess.current_df is not None:
            df = sess.current_df
            context["filename"] = sess.filename
            context["n_rows"] = len(df)
            context["n_cols"] = len(df.columns)
            context["feature_cols"] = sess.feature_cols
            context["target_col"] = sess.target_col
            context["task_type"] = sess.task_type

    if req.run_id:
        rec = registry.get(req.run_id)
        if rec and rec.status == "complete":
            scalar_metrics = {k: round(v, 4) for k, v in rec.metrics.items()
                              if isinstance(v, (int, float))}
            context["model_name"] = rec.model_name
            context["metrics"] = scalar_metrics

    result = ai.chat(req.message, req.history, context)
    return {"response": result["text"], "ok": result["ok"], "error": result["error"]}


# ── Prediction explainer ──────────────────────────────────────────────────────

@router.post("/explain-prediction")
def explain_prediction(req: ExplainPredRequest):
    import pandas as pd

    rec, model, data = evaluation_data(req.run_id, req.session_id)
    frame = feature_frame(rec, pd.DataFrame([req.inputs]))
    prediction = model.predict(frame)[0]
    class_index = list(model.classes_).index(prediction) if rec.task_type == "classification" else None
    confidence = (float(model.predict_proba(frame)[0][class_index])
                  if class_index is not None and hasattr(model, "predict_proba") else None)
    attribution = explain_run(rec, model, frame, data["background"], class_index, 1)
    result = ai.explain_prediction(
        req.inputs if req.include_inputs else {}, rec.class_label_map.get(str(prediction), str(prediction)),
        confidence, rec.model_name, attribution["local_shap_sample0"],
    )
    return {"explanation": result["text"], "ok": result["ok"], "error": result["error"]}


@router.post("/compare-runs")
def ai_compare_runs(req: CompareRunsRequest):
    records = comparison_records(req.run_ids)
    rows = [{"run_id": rec.run_id, "model_name": rec.model_name,
             "task_type": rec.task_type, "metrics": rec.metrics,
             "training_time_s": rec.training_time_s} for rec in records]

    if len(rows) < 2:
        raise HTTPException(400, "Need at least two completed runs to compare")

    task_type = rows[0]["task_type"]
    primary_metric = "accuracy" if task_type == "classification" else "r2"
    rows = sorted(rows, key=lambda r: (r["metrics"].get(primary_metric) if r["metrics"].get(primary_metric) is not None else float("-inf")), reverse=True)
    result = ai.compare_runs(rows, primary_metric, task_type)
    return {
        "comparison": result["text"],
        "ok": result["ok"],
        "error": result["error"],
        "primary_metric": primary_metric,
        "best_run_id": rows[0]["run_id"],
        "runner_up_run_id": rows[1]["run_id"],
    }
