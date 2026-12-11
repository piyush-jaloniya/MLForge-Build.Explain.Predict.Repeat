"""Shared SQLite/SQLAlchemy metadata for datasets, runs, and tuning results."""
from __future__ import annotations

from sqlalchemy import JSON, String, select
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.database import Base, SessionLocal


class WorkspaceState(Base):
    __tablename__ = "workspace_state"

    kind: Mapped[str] = mapped_column(String, primary_key=True)
    key: Mapped[str] = mapped_column(String, primary_key=True)
    owner: Mapped[str] = mapped_column(String, index=True)
    payload: Mapped[dict] = mapped_column(JSON)


def write_state(kind, key, owner, payload):
    with SessionLocal.begin() as db:
        db.merge(WorkspaceState(kind=kind, key=key, owner=owner, payload=payload))


def read_state(kind, key, owner=None):
    with SessionLocal() as db:
        row = db.get(WorkspaceState, (kind, key))
        if row is None or (owner is not None and row.owner != owner):
            return None
        return row.payload


def list_state(kind, owner=None):
    with SessionLocal() as db:
        query = select(WorkspaceState.payload).where(WorkspaceState.kind == kind)
        if owner is not None:
            query = query.where(WorkspaceState.owner == owner)
        return list(db.scalars(query))
