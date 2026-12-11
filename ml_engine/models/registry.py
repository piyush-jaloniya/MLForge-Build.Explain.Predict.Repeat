"""Persistent run metadata and a bounded cache of fitted estimators."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, fields
from datetime import datetime
from threading import RLock
from typing import Any

from backend.auth import owner_context
from backend.db.state import list_state, read_state, write_state


@dataclass
class ModelRecord:
    run_id: str
    session_id: str
    model_name: str
    model_type: str
    task_type: str
    feature_cols: list
    target_col: str
    status: str = "queued"
    progress: float = 0.0
    eta_seconds: float | None = None
    metrics: dict = field(default_factory=dict)
    cv_scores: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    artifact_path: str | None = None
    mlflow_run_id: str | None = None
    error_message: str | None = None
    model_object: Any = None
    started_at: datetime = field(default_factory=datetime.utcnow)
    completed_at: datetime | None = None
    training_time_s: float | None = None
    class_label_map: dict = field(default_factory=dict)
    feature_types: dict = field(default_factory=dict)
    dataset_id: str | None = None
    evaluation_id: str | None = None
    evaluation_path: str | None = None
    tracking_error: str | None = None
    owner: str = "local"


def _serialize(rec):
    result = {}
    for item in fields(rec):
        if item.name != "model_object":
            value = getattr(rec, item.name)
            result[item.name] = value.isoformat() if isinstance(value, datetime) else value
    return result


def _restore(payload):
    values = payload.copy()
    for key in ("started_at", "completed_at"):
        if values[key]:
            values[key] = datetime.fromisoformat(values[key])
    return ModelRecord(**values)


class ModelRegistry:
    MAX_LIVE_MODELS = 20

    def __init__(self):
        self._models = OrderedDict()
        self._lock = RLock()

    def register(self, record):
        record.owner = owner_context.get() or record.owner
        self._write(record)

    def _write(self, record):
        write_state("run", record.run_id, record.owner, _serialize(record))

    def get(self, run_id):
        with self._lock:
            payload = read_state("run", run_id, owner_context.get())
            if payload is None:
                return None
            record = _restore(payload)
            if run_id in self._models:
                self._models.move_to_end(run_id)
                record.model_object = self._models[run_id]
            return record

    def update(self, run_id, **changes):
        with self._lock:
            rec = self.get(run_id)
            if rec is None or rec.status == "cancelled":
                return False
            if changes.get("status") == "cancelled" and rec.status in {"complete", "failed"}:
                return False
            for key, value in changes.items():
                setattr(rec, key, value)
            self._write(rec)
            if "model_object" in changes:
                if rec.model_object is None:
                    self._models.pop(run_id, None)
                else:
                    self._models[run_id] = rec.model_object
                    self._models.move_to_end(run_id)
                    if len(self._models) > self.MAX_LIVE_MODELS:
                        self._models.popitem(last=False)
            return True

    def list_by_session(self, session_id):
        return [
            _restore(payload) for payload in list_state("run", owner_context.get())
            if payload["session_id"] == session_id
        ]

    def recover_interrupted(self):
        with self._lock:
            self._models.clear()
            for payload in list_state("run"):
                if payload["status"] in {"queued", "running"}:
                    rec = _restore(payload)
                    rec.status = "failed"
                    rec.completed_at = datetime.utcnow()
                    rec.error_message = "The server restarted before training completed. Start a new run."
                    self._write(rec)


registry = ModelRegistry()
