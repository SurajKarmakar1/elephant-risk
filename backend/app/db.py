"""SQLAlchemy engine + session (Agent.md §5 / Phase 4).

Read-only usage: the API NEVER writes — the ml pipeline owns all writes to
``data/elephant.db``. ``check_same_thread=False`` because FastAPI serves
requests from a threadpool while the engine is shared.
"""
from __future__ import annotations

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app import config

engine = create_engine(
    f"sqlite:///{config.DB_PATH}",
    connect_args={"check_same_thread": False},
)


@event.listens_for(engine, "connect")
def _sqlite_read_only(dbapi_connection, _record) -> None:
    """Enforce read-only at the SQLite level — the API never writes (§5);
    only the ml pipeline owns writes to data/elephant.db."""
    dbapi_connection.execute("PRAGMA query_only = ON")


# Read-only usage: queries only — no flush/commit of changes anywhere in
# backend/app (writes belong to the ml pipeline).
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """Declarative base for the §4 schema tables."""
