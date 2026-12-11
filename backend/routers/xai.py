"""Explain model outputs using the run's saved evaluation data."""
from fastapi import APIRouter, HTTPException, Query

from backend.routers.predict import completed_run
from ml_engine.evaluation.explainability import compute_permutation_importance, compute_shap
from ml_engine.models.artifact import model_for_run, read_artifact
from ml_engine.visualizations.charts import shap_beeswarm_chart, shap_waterfall_chart

router = APIRouter(prefix="/api/xai", tags=["explainability"])


def evaluation_data(run_id, session_id=None):
    rec = completed_run(run_id, session_id)
    if not rec.evaluation_path:
        raise HTTPException(409, "Retrain this model to save a reproducible holdout.")
    return rec, model_for_run(rec), read_artifact(rec.evaluation_path)


def explain_run(rec, model, frame, background, class_index=None, max_samples=150):
    if class_index is not None and (
        rec.task_type != "classification" or class_index < 0 or class_index >= len(model.classes_)
    ):
        raise HTTPException(400, "The selected class is unavailable.")
    if rec.task_type == "classification" and class_index is None:
        class_index = list(model.classes_).index(model.predict(frame.iloc[[0]])[0])
    if hasattr(model, "named_steps"):
        recipe = model.named_steps["preprocess"]
        frame, background = recipe.transform(frame), recipe.transform(background)
        model = model.named_steps["model"]
    try:
        result = compute_shap(
            model, frame, rec.model_name, rec.task_type, max_samples=max_samples,
            background=background, class_index=class_index,
        )
    except ValueError as exc:
        raise HTTPException(422, f"Cannot explain this model: {exc}") from exc
    result["class_index"] = class_index
    result["class_label"] = rec.class_label_map.get(str(class_index))
    return result


@router.get("/shap/{run_id}")
def get_shap(run_id: str, session_id: str, max_samples: int = Query(150, ge=1, le=200),
             class_index: int | None = None):
    rec, model, data = evaluation_data(run_id, session_id)
    return {"run_id": run_id, **explain_run(rec, model, data["X_test"], data["background"], class_index, max_samples)}


@router.get("/permutation/{run_id}")
def get_permutation_importance(run_id: str, session_id: str, n_repeats: int = Query(10, ge=1, le=30)):
    rec, model, data = evaluation_data(run_id, session_id)
    importance = compute_permutation_importance(model, data["X_test"], data["y_test"], rec.task_type, n_repeats)
    return {"run_id": run_id, **importance}


@router.get("/charts/{run_id}/shap-beeswarm")
def beeswarm_chart(run_id: str, session_id: str, class_index: int | None = None):
    result = get_shap(run_id, session_id, 150, class_index)
    return {"run_id": run_id, "class_label": result["class_label"], "chart": shap_beeswarm_chart(result["beeswarm"])}


@router.get("/charts/{run_id}/shap-waterfall")
def waterfall_chart(run_id: str, session_id: str, row_index: int = Query(0, ge=0),
                    class_index: int | None = None):
    rec, model, data = evaluation_data(run_id, session_id)
    test = data["X_test"]
    if row_index >= len(test):
        raise HTTPException(400, f"Choose a holdout row index from 0 to {len(test) - 1}.")
    frame = test.iloc[[row_index]]
    result = explain_run(rec, model, frame, data["background"], class_index, 1)
    chart = shap_waterfall_chart(result["local_shap_sample0"], result["expected_value"], result["model_output"])
    return {
        "run_id": run_id, "row_index": row_index, "source_row": int(frame.index[0]),
        "holdout_size": len(test), "class_label": result["class_label"], "chart": chart,
        "expected_value": result["expected_value"], "model_output": result["model_output"],
        "contributions": result["local_shap_sample0"],
    }
