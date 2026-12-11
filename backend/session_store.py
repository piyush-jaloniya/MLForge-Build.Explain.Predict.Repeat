"""Durable private datasets with a bounded in-process DataFrame cache."""
from __future__ import annotations

import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import RLock

import pandas as pd

from backend.auth import owner_context
from backend.db.state import list_state, read_state, write_state
from config import get_settings
from ml_engine.preprocessing.undo_manager import UndoManager


@dataclass
class SessionData:
    session_id: str
    owner: str
    dataset_id: str | None = None
    original_df: pd.DataFrame | None = None
    current_df: pd.DataFrame | None = None
    filename: str | None = None
    undo_manager: UndoManager = field(default_factory=UndoManager)
    feature_cols: list = field(default_factory=list)
    target_col: str | None = None
    task_type: str | None = None
    annotations: dict = field(default_factory=dict)


def dataset_path(session_id, dataset_id):
    return get_settings().experiments_path / session_id / "datasets" / f"{dataset_id}.parquet"


class SessionStore:
    MAX_CACHED = 8

    def __init__(self):
        self._cache = OrderedDict()
        self._lock = RLock()

    def _remember(self, sess):
        now = time.monotonic()
        self._cache[sess.session_id] = (now, sess)
        self._cache.move_to_end(sess.session_id)
        ttl = get_settings().session_timeout_hours * 3600
        while self._cache:
            age = now - next(iter(self._cache.values()))[0]
            if age < ttl and len(self._cache) <= self.MAX_CACHED:
                break
            self._cache.popitem(last=False)

    def save(self, sess):
        with self._lock:
            if sess.original_df is not None:
                path = dataset_path(sess.session_id, sess.dataset_id)
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pending = path.with_suffix(".pending")
                    sess.original_df.to_parquet(pending, index=False)
                    pending.replace(path)
            payload = {
                key: getattr(sess, key) for key in (
                    "session_id", "owner", "dataset_id", "filename", "feature_cols",
                    "target_col", "task_type", "annotations",
                )
            }
            payload["steps"] = sess.undo_manager.steps_as_dicts()
            payload["n_rows"] = len(sess.current_df) if sess.current_df is not None else 0
            payload["column_names"] = list(sess.current_df.columns) if sess.current_df is not None else []
            write_state("session", sess.session_id, sess.owner, payload)
            self._remember(sess)

    def create(self, session_id=None):
        return SessionData(session_id or str(uuid.uuid4()), owner_context.get() or "local")

    def get(self, session_id):
        owner = owner_context.get()
        with self._lock:
            # Check durable metadata first so another process's updates are visible.
            payload = read_state("session", session_id, owner)
            if payload is None:
                return None
            cached = self._cache.get(session_id)
            if cached:
                _, sess = cached
                if all(payload[key] == getattr(sess, key) for key in (
                    "dataset_id", "feature_cols", "target_col", "task_type", "annotations",
                )) and payload["steps"] == sess.undo_manager.steps_as_dicts():
                    self._remember(sess)
                    return sess

            from backend.routers.preprocess import rebuild_preview

            sess = SessionData(**{k: v for k, v in payload.items() if k not in {"steps", "n_rows", "column_names"}})
            sess.undo_manager = UndoManager(payload["steps"])
            if sess.dataset_id:
                sess.original_df = pd.read_parquet(dataset_path(sess.session_id, sess.dataset_id))
                sess.current_df = rebuild_preview(sess.original_df, payload["steps"])
            self._remember(sess)
            return sess

    def list_all(self):
        return list_state("session", owner_context.get())

    def evict_cached(self):
        with self._lock:
            self._cache.clear()


session_store = SessionStore()
