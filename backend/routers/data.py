"""
backend/routers/data.py
Endpoints: /upload, /preview, /quality-report, /sessions
"""
from __future__ import annotations
import io
import json
import uuid
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, Depends
from starlette.concurrency import run_in_threadpool

import sys
sys.path.insert(0, str(Path(__file__).parents[2]))

from config import get_settings
from backend.session_store import session_store
from ml_engine.preprocessing.cleaner import detect_column_types, get_null_summary

router = APIRouter(prefix="/api/data", tags=["data"])
settings = get_settings()


def _read_file(content: bytes, filename: str) -> pd.DataFrame:
    fname = filename.lower()
    if fname.endswith(".csv"):
        return pd.read_csv(io.BytesIO(content), nrows=settings.upload_max_rows + 1)
    elif fname.endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(content), nrows=settings.upload_max_rows + 1)
    elif fname.endswith(".json"):
        return pd.read_json(io.BytesIO(content))
    elif fname.endswith(".parquet"):
        import pyarrow.parquet as parquet

        dataset = parquet.ParquetFile(io.BytesIO(content))
        if dataset.metadata.num_rows > settings.upload_max_rows or dataset.metadata.num_columns > settings.upload_max_columns:
            raise ValueError('Dataset dimensions exceed the configured limit.')
        return dataset.read().to_pandas()
    else:
        raise ValueError(f"Unsupported file type: {filename}")


def preview_rows(df):
    head = df.head(10).astype(object)
    return head.where(head.notna(), "").astype(str).to_dict(orient="records")


def _build_preview(df: pd.DataFrame, dataset_id: str, filename: str,
                   size_bytes: int, annotations: dict | None = None) -> dict:
    annotations = annotations or {}
    col_types = detect_column_types(df)
    null_summary = get_null_summary(df)

    columns = []
    for col in df.columns:
        null_count = int(df[col].isnull().sum())
        is_numeric = pd.api.types.is_numeric_dtype(df[col])
        sample = df[col].dropna().head(5).tolist()
        columns.append({
            "name": col,
            "dtype": str(df[col].dtype),
            "col_type": col_types.get(col, "unknown"),
            "non_null_count": int(df[col].notnull().sum()),
            "null_count": null_count,
            "null_pct": round(null_count / max(len(df), 1) * 100, 2),
            "unique_count": int(df[col].nunique()),
            "sample_values": [str(v) for v in sample],
            "is_numeric": is_numeric,
            "annotation": annotations.get(col, ""),
        })

    dtype_summary = {"numeric": 0, "categorical": 0, "datetime": 0, "text": 0}
    for t in col_types.values():
        if "numeric" in t:
            dtype_summary["numeric"] += 1
        elif t == "categorical":
            dtype_summary["categorical"] += 1
        elif t == "datetime":
            dtype_summary["datetime"] += 1
        else:
            dtype_summary["text"] += 1

    head = preview_rows(df)

    return {
        "dataset_id": dataset_id,
        "filename": filename,
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "raw_column_names": list(df.columns),
        "column_names": list(df.columns),          # flat list for easy frontend use
        "size_bytes": size_bytes,
        "columns": columns,
        "head": head,
        "rows": head,                               # alias so both .head and .rows work
        "dtypes_summary": dtype_summary,
        "null_summary": null_summary,
    }


@router.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
):
    """Upload a dataset file. Returns session_id + dataset preview."""
    if file.size and file.size > settings.upload_max_bytes:
        raise HTTPException(413, f"File too large. Max {settings.upload_max_mb}MB")

    # Basic filename extension validation
    allowed_extensions = {".csv", ".xlsx", ".json", ".parquet"}
    fname = (file.filename or "").lower()
    if not any(fname.endswith(ext) for ext in allowed_extensions):
        raise HTTPException(
            400,
            f"Unsupported file type. Allowed: {', '.join(sorted(allowed_extensions))}"
        )

    content = await file.read(settings.upload_max_bytes + 1)
    size_bytes = len(content)
    if size_bytes > settings.upload_max_bytes:
        raise HTTPException(413, f"File too large. Max {settings.upload_max_mb}MB")

    if size_bytes == 0:
        raise HTTPException(400, "Uploaded file is empty")

    try:
        df = await run_in_threadpool(_read_file, content, file.filename or "data.csv")
    except Exception as e:
        raise HTTPException(400, f"Could not parse file: {e}")

    if df.empty:
        raise HTTPException(400, "Uploaded file contains no data rows")
    if len(df) > settings.upload_max_rows or len(df.columns) > settings.upload_max_columns:
        raise HTTPException(413, "Dataset dimensions exceed the configured limit.")
    df.columns = df.columns.map(str)
    if not df.columns.is_unique:
        raise HTTPException(400, "Column names must be unique.")

    # Session
    sid = session_id or str(uuid.uuid4())
    sess = session_store.get(sid) if session_id else session_store.create(sid)
    if sess is None:
        raise HTTPException(404, "Session not found")
    sess.feature_cols, sess.target_col, sess.task_type, sess.annotations = [], None, None, {}
    dataset_id = str(uuid.uuid4())
    sess.dataset_id = dataset_id
    sess.original_df = df.copy()
    sess.current_df = df.copy()
    sess.filename = file.filename
    # Reset undo manager on new upload
    from ml_engine.preprocessing.undo_manager import UndoManager
    sess.undo_manager = UndoManager()

    session_store.save(sess)
    preview = _build_preview(df, dataset_id, file.filename or "", size_bytes)

    return {
        "session_id": sid,
        "dataset_id": dataset_id,
        **preview,
    }


@router.get("/preview")
async def get_preview(session_id: str, dataset_id: Optional[str] = None):
    """Get current (post-preprocessing) dataset preview."""
    sess = session_store.get(session_id)
    if not sess or sess.current_df is None:
        raise HTTPException(404, "Session or dataset not found")

    df = sess.current_df
    preview = _build_preview(df, sess.dataset_id or "", sess.filename or "", 0, sess.annotations)
    preview["preprocessing_steps"] = sess.undo_manager.steps_as_dicts()
    preview["raw_column_names"] = list(sess.original_df.columns)
    return preview


@router.get("/sessions/{session_id}")
async def get_session_info(session_id: str):
    sess = session_store.get(session_id)
    if not sess:
        raise HTTPException(404, "Session not found")
    return {
        "session_id": session_id,
        "dataset_id": sess.dataset_id,
        "filename": sess.filename,
        "has_data": sess.current_df is not None,
        "n_rows": len(sess.current_df) if sess.current_df is not None else 0,
        "n_cols": len(sess.current_df.columns) if sess.current_df is not None else 0,
        "preprocessing_steps": sess.undo_manager.step_count,
        "raw_column_names": list(sess.original_df.columns) if sess.original_df is not None else [],
        "feature_cols": sess.feature_cols,
        "target_col": sess.target_col,
        "task_type": sess.task_type,
    }


@router.get("/samples")
async def list_sample_datasets():
    """List available built-in sample datasets."""
    samples_dir = settings.samples_path
    if not samples_dir.exists():
        return {"samples": []}
    samples = []
    for f in samples_dir.glob("*.csv"):
        samples.append({"name": f.stem, "filename": f.name, "path": str(f)})
    return {"samples": samples}


@router.post("/load-sample")
async def load_sample_dataset(name: str, session_id: Optional[str] = None):
    """Load a built-in sample dataset."""
    samples_dir = settings.samples_path
    samples = {item.stem: item for item in samples_dir.glob("*.csv")}
    if name not in samples:
        raise HTTPException(404, f"Sample dataset '{name}' not found")
    df = pd.read_csv(samples[name])

    sid = session_id or str(uuid.uuid4())
    sess = session_store.get(sid) if session_id else session_store.create(sid)
    if sess is None:
        raise HTTPException(404, "Session not found")
    sess.feature_cols, sess.target_col, sess.task_type, sess.annotations = [], None, None, {}
    dataset_id = str(uuid.uuid4())
    sess.dataset_id = dataset_id
    sess.original_df = df.copy()
    sess.current_df = df.copy()
    sess.filename = f"{name}.csv"
    from ml_engine.preprocessing.undo_manager import UndoManager
    sess.undo_manager = UndoManager()

    session_store.save(sess)
    preview = _build_preview(df, dataset_id, f"{name}.csv", 0)
    return {"session_id": sid, "dataset_id": dataset_id, **preview}


@router.get("/quality/{session_id}")
async def get_data_quality(session_id: str):
    """Return a comprehensive data quality report for the session dataset."""
    sess = session_store.get(session_id)
    if not sess or sess.current_df is None:
        raise HTTPException(404, "Session not found or no dataset")
    from ml_engine.evaluation.data_quality import generate_quality_report
    report = generate_quality_report(sess.current_df, sess.filename or "dataset")
    return report


@router.get("/sessions")
async def list_sessions():
    """List all active sessions."""
    sessions = [
        {key: row[key] for key in ("session_id", "filename", "n_rows", "column_names", "target_col", "task_type", "feature_cols")}
        | {"n_cols": len(row["column_names"])}
        for row in session_store.list_all() if row["dataset_id"]
    ]
    return {"sessions": sessions, "total": len(sessions)}
