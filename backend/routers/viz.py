"""
backend/routers/viz.py
Endpoints for Plotly chart generation.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import List, Optional
sys.path.insert(0, str(Path(__file__).parents[2]))

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.session_store import session_store
from ml_engine.models.registry import registry
from ml_engine.models.artifact import native_importance
from backend.routers.predict import comparison_records
from backend.routers.xai import evaluation_data
import ml_engine.visualizations.charts as charts

router = APIRouter(prefix="/api/viz", tags=["visualization"])


def _get_df(session_id: str):
    sess = session_store.get(session_id)
    if not sess or sess.current_df is None:
        raise HTTPException(404, "Session not found or no dataset")
    return sess.current_df


# ─── EDA charts ───────────────────────────────────────────────────────────────

@router.get("/histogram")
async def histogram(session_id: str, column: str, bins: int = 30):
    df = _get_df(session_id)
    if column not in df.columns:
        raise HTTPException(400, f"Column '{column}' not found")
    return {"chart": charts.histogram(df, column, bins)}


@router.get("/boxplot")
async def boxplot(session_id: str, column: str, group_by: Optional[str] = None):
    df = _get_df(session_id)
    if column not in df.columns:
        raise HTTPException(400, f"Column '{column}' not found")
    return {"chart": charts.boxplot(df, column, group_by)}


@router.get("/scatter")
async def scatter(session_id: str, x: str, y: str,
                  color: Optional[str] = None, size: Optional[str] = None):
    df = _get_df(session_id)
    for c in [x, y]:
        if c not in df.columns:
            raise HTTPException(400, f"Column '{c}' not found")
    return {"chart": charts.scatter(df, x, y, color, size)}


@router.get("/correlation-heatmap")
async def correlation_heatmap(session_id: str):
    df = _get_df(session_id)
    return {"chart": charts.correlation_heatmap(df)}


@router.get("/missing-values")
async def missing_values(session_id: str):
    df = _get_df(session_id)
    return {"chart": charts.missing_value_heatmap(df)}


@router.get("/pairplot")
async def pairplot(session_id: str, color_col: Optional[str] = None, max_cols: int = 5):
    df = _get_df(session_id)
    return {"chart": charts.pairplot(df, color_col, max_cols)}


# ─── Model evaluation charts ──────────────────────────────────────────────────

@router.get("/confusion-matrix/{run_id}")
async def confusion_matrix(run_id: str):
    rec = registry.get(run_id)
    if not rec or rec.status != "complete":
        raise HTTPException(404, "Run not found or not complete")
    cm = rec.metrics.get("confusion_matrix")
    if not cm:
        raise HTTPException(400, "No confusion matrix available")
    classes = rec.metrics.get("classes")
    return {"chart": charts.confusion_matrix_chart(cm, classes)}


@router.get("/roc-curve/{run_id}")
def roc_curve(run_id: str, session_id: Optional[str] = None):
    import plotly.graph_objects as go
    from sklearn.metrics import auc, roc_curve as curve

    rec, model, data = evaluation_data(run_id, session_id)
    if rec.task_type != "classification" or not hasattr(model, "predict_proba"):
        raise HTTPException(400, "ROC requires classification probabilities.")
    stored = rec.metrics.get("roc_data")
    if stored:
        return {"chart": charts.roc_curve_chart({**stored, "auc": rec.metrics.get("auc_roc")})}

    probabilities = model.predict_proba(data["X_test"])
    fig = go.Figure()
    for index, value in enumerate(model.classes_):
        positive = data["y_test"] == value
        if positive.any() and not positive.all():
            fpr, tpr, _ = curve(positive, probabilities[:, index])
            label = rec.class_label_map.get(str(value), str(value))
            fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{label} (AUC={auc(fpr, tpr):.3f})")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line={"dash": "dash", "color": "gray"})
    fig.update_layout(title="Held-out ROC (one vs rest)", template="plotly_white",
                      xaxis_title="False positive rate", yaxis_title="True positive rate")
    return {"chart": charts._fig_to_dict(fig)}


@router.get("/pr-curve/{run_id}")
async def pr_curve(run_id: str):
    rec = registry.get(run_id)
    if not rec or rec.status != "complete":
        raise HTTPException(404, "Run not found or not complete")
    pr = rec.metrics.get("pr_data")
    if not pr:
        raise HTTPException(400, "No PR data available")
    return {"chart": charts.pr_curve_chart(pr)}


@router.get("/feature-importance/{run_id}")
async def feature_importance_chart(run_id: str):
    rec = registry.get(run_id)
    if not rec or rec.status != "complete":
        raise HTTPException(404, "Run not found or not complete")

    fi = native_importance(rec)
    if not fi:
        raise HTTPException(400, "Feature importance not available for this model")
    return {"chart": charts.feature_importance_chart(fi)}


def _regression_chart_values(run_id: str, session_id: str):
    """Use the holdout predictions saved by the fitted pipeline during evaluation."""
    rec = registry.get(run_id)
    if not rec or rec.status != "complete" or rec.session_id != session_id:
        raise HTTPException(404, "Run not found or not complete")
    if rec.task_type != "regression":
        raise HTTPException(400, "This chart is only available for regression runs.")

    actual = rec.metrics.get("y_test")
    predicted = rec.metrics.get("y_pred")
    if not actual or not predicted or len(actual) != len(predicted):
        raise HTTPException(409, "This run has no saved holdout predictions. Retrain to generate regression charts.")
    return actual, predicted


@router.get("/residuals/{run_id}")
def residuals_chart(run_id: str, session_id: str):
    actual, predicted = _regression_chart_values(run_id, session_id)
    return {"chart": charts.residuals_chart(actual, predicted)}


@router.get("/actual-vs-predicted/{run_id}")
def actual_vs_predicted(run_id: str, session_id: str):
    actual, predicted = _regression_chart_values(run_id, session_id)
    return {"chart": charts.actual_vs_predicted_chart(actual, predicted)}


@router.post("/model-comparison")
async def model_comparison_chart(run_ids: List[str], task_type: str = "classification"):
    runs = comparison_records(run_ids)
    rows = [{"model_name": rec.model_name, "metrics": rec.metrics} for rec in runs]
    primary = "accuracy" if runs[0].task_type == "classification" else "r2"
    return {"chart": charts.model_comparison_chart(rows, primary)}


@router.get("/radar/{run_id}")
async def radar_chart(run_id: str):
    rec = registry.get(run_id)
    if not rec or rec.status != "complete":
        raise HTTPException(404, "Run not found or not complete")
    scalar_metrics = {k: v for k, v in rec.metrics.items()
                      if isinstance(v, float) and 0 <= v <= 1}
    if not scalar_metrics:
        raise HTTPException(400, "No scalar metrics in [0,1] for radar chart")
    return {"chart": charts.radar_chart(scalar_metrics, rec.model_name)}


@router.get("/hyperopt-history/{job_id}")
async def hyperopt_history(job_id: str):
    from backend.routers.hyperopt import get_job
    job = get_job(job_id)
    result = job.get("result")
    if not result:
        raise HTTPException(400, "Job not complete yet")
    return {"chart": charts.optuna_history_chart(result["history"])}
