"""
backend/routers/export.py
Download trained models and evaluation data.
"""
from __future__ import annotations
import io
import json
from pathlib import Path
from tempfile import SpooledTemporaryFile

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
import pandas as pd
from starlette.background import BackgroundTask

from backend.routers.predict import completed_run
from ml_engine.evaluation import powerbi
from ml_engine.models.registry import registry

router = APIRouter(prefix="/api/export", tags=["export"])


@router.get("/model/{run_id}")
async def export_model(run_id: str):
    rec = registry.get(run_id)
    if not rec or rec.status != "complete":
        raise HTTPException(404, "Run not found or not complete")
    if not rec.artifact_path or not Path(rec.artifact_path).exists():
        raise HTTPException(404, "Artifact not found on disk")

    filename = f"{rec.model_name}_{run_id[:8]}.pkl"
    return FileResponse(
        path=rec.artifact_path,
        media_type="application/octet-stream",
        filename=filename,
    )


@router.get("/powerbi/{run_id}")
async def export_powerbi(run_id: str):
    """Export model metadata and scalar metrics as a one-row CSV."""
    rec = registry.get(run_id)
    if not rec or rec.status != "complete":
        raise HTTPException(404, "Run not found or not complete")

    meta = {
        "run_id": run_id,
        "model_name": rec.model_name,
        "task_type": rec.task_type,
        "target_col": rec.target_col,
        "feature_cols": json.dumps(rec.feature_cols),
        **{k: v for k, v in rec.metrics.items() if isinstance(v, (int, float))},
    }
    df_meta = pd.DataFrame([meta])
    out = io.BytesIO()
    df_meta.to_csv(out, index=False)
    out.seek(0)

    return StreamingResponse(
        out,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=powerbi_meta_{run_id[:8]}.csv"},
    )


@router.get("/powerbi/{run_id}/evaluation")
def export_powerbi_evaluation(run_id: str):
    rec = completed_run(run_id)
    guide_path = Path(powerbi.__file__).with_name("powerbi_import_guide.txt")
    archive = SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b")
    try:
        powerbi.write_evaluation_zip(archive, rec, guide_path)
        content_length = archive.tell()
        archive.seek(0)
    except powerbi.EvaluationExportUnavailable as exc:
        archive.close()
        raise HTTPException(
            409, "This run has no usable saved evaluation. Retrain it for a Power BI evaluation ZIP."
        ) from exc
    except Exception:
        archive.close()
        raise

    filename = f"powerbi_evaluation_{rec.run_id[:8]}.zip"
    return StreamingResponse(
        iter(lambda: archive.read(1024 * 1024), b""),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"', "Content-Length": str(content_length)},
        background=BackgroundTask(archive.close),
    )
