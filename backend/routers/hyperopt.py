"""Search hyperparameters on the training side of a saved experiment split."""
from __future__ import annotations

import time
import uuid
from threading import RLock

from fastapi import APIRouter, HTTPException
from pydantic import Field

from backend.auth import owner_context
from backend.db.state import list_state, read_state, write_state
from backend.jobs import job_queue
from backend.models.schemas import TrainRequest
from backend.session_store import session_store
from ml_engine.models.experiment import prepare_split, validate_selection
from ml_engine.models.hyperopt import run_hyperopt

router = APIRouter(prefix="/api/hyperopt", tags=["hyperopt"])
_jobs = {}
_lock = RLock()


class HyperoptRequest(TrainRequest):
    n_trials: int = Field(30, ge=1, le=100)
    timeout_seconds: float = Field(120, gt=0, le=600)


def get_job(job_id):
    with _lock:
        job = _jobs.get(job_id) or read_state("tuning", job_id, owner_context.get())
        owner = owner_context.get()
        if job is None or (owner is not None and job["owner"] != owner):
            raise HTTPException(404, "Tuning job not found")
        return job.copy()


def _save(job):
    write_state("tuning", job["job_id"], job["owner"], job)


def recover_tuning_jobs():
    with _lock:
        _jobs.clear()
        for job in list_state("tuning"):
            if job["status"] in {"queued", "running"}:
                job.update(status="failed", error="The server restarted before tuning completed.")
                _save(job)


def _run_job(job_id, req, df, features, target, task, recipe):
    def cancelled():
        with _lock:
            return _jobs[job_id]["status"] == "cancelled"

    def progress(done, total, best):
        with _lock:
            _jobs[job_id].update(trials_done=done, current_best=best)
            _save(_jobs[job_id])

    with _lock:
        if cancelled():
            return
        _jobs[job_id]["status"] = "running"
        _save(_jobs[job_id])
    try:
        X, _, y, _, _, folds = prepare_split(
            df, features, target, task, req.test_size, req.random_state, req.cv_folds,
            req.split_strategy, req.split_column,
        )
        result = run_hyperopt(
            X, y, req.model_name, task, n_trials=req.n_trials, cv_folds=folds,
            random_state=req.random_state, timeout=req.timeout_seconds,
            progress_callback=progress, recipe=recipe, cancelled=cancelled,
        )
        with _lock:
            if not cancelled():
                _jobs[job_id].update(status="complete", result=result, finished_at=time.monotonic())
                _save(_jobs[job_id])
    except Exception as exc:
        with _lock:
            if not cancelled():
                _jobs[job_id].update(status="failed", error=str(exc), finished_at=time.monotonic())
                _save(_jobs[job_id])


@router.post("/start")
def start_hyperopt(req: HyperoptRequest):
    sess = session_store.get(req.session_id)
    if not sess or sess.original_df is None:
        raise HTTPException(404, "Session not found or no dataset")
    features = req.feature_cols or sess.feature_cols
    target, task = req.target_col or sess.target_col, req.task_type or sess.task_type
    try:
        validate_selection(sess.original_df, features, target, task, req.model_name)
        if req.model_name == "naive_bayes":
            raise ValueError("This estimator has no configured search space.")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    recipe = sess.undo_manager.steps_as_dicts()
    job_id = str(uuid.uuid4())
    with _lock:
        cutoff = time.monotonic() - 7200
        for key in [key for key, job in _jobs.items() if job.get("finished_at", float("inf")) < cutoff]:
            del _jobs[key]
        _jobs[job_id] = {
            "job_id": job_id, "session_id": req.session_id, "dataset_id": sess.dataset_id, "recipe": recipe,
            "owner": sess.owner, "created_at": time.time(),
            "model_name": req.model_name, "task_type": task, "status": "queued",
            "n_trials": req.n_trials, "trials_done": 0, "current_best": None,
            "train_config": {
                "session_id": req.session_id, "model_name": req.model_name, "feature_cols": features,
                "target_col": target, "task_type": task, "cv_folds": req.cv_folds,
                "test_size": req.test_size, "random_state": req.random_state,
                "split_strategy": req.split_strategy, "split_column": req.split_column,
            },
        }
        _save(_jobs[job_id])
    try:
        job_queue.submit(_run_job, job_id, req, sess.original_df, features, target, task, recipe)
    except HTTPException as exc:
        with _lock:
            _jobs[job_id].update(status="failed", error=exc.detail, finished_at=time.monotonic())
            _save(_jobs[job_id])
        raise
    return {"job_id": job_id, "status": "queued"}


def _status(job):
    return {
        **{key: job.get(key) for key in ("job_id", "model_name", "status", "trials_done", "n_trials", "current_best", "error")},
        "progress_pct": round(job["trials_done"] / job["n_trials"] * 100, 1),
    }


@router.get("/status/{job_id}")
def get_status(job_id: str):
    return _status(get_job(job_id))


@router.post("/cancel/{job_id}")
def cancel(job_id: str):
    get_job(job_id)
    with _lock:
        job = _jobs.get(job_id) or get_job(job_id)
        if job["status"] not in {"queued", "running"}:
            raise HTTPException(409, "This tuning job has already finished.")
        job.update(status="cancelled", finished_at=time.monotonic())
        _save(job)
        return _status(job)


@router.get("/results/{job_id}")
def get_results(job_id: str):
    job = get_job(job_id)
    if job["status"] != "complete":
        raise HTTPException(409, f"Job not complete: {job['status']}")
    return {
        "job_id": job_id, "model_name": job["model_name"], "task_type": job["task_type"],
        **job["result"],
    }


@router.get("/jobs")
def list_jobs(session_id: str | None = None):
    with _lock:
        jobs = [
            _status(job) for job in sorted(list_state("tuning", owner_context.get()),
                                           key=lambda value: value.get("created_at", 0), reverse=True)
            if session_id is None or session_id == job["session_id"]
        ]
    return {"jobs": jobs, "total": len(jobs)}
