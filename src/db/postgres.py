"""PostgreSQL 17 connection pool and LangGraph 3.x checkpointer lifecycle management."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from src.config import Settings, get_settings
from src.db.models import AppRepository

logger = logging.getLogger(__name__)


class PostgresManager:
    """Manages psycopg 3 connection pool (autocommit + dict_row) and LangGraph PostgresSaver."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._pool: Any | None = None
        self._checkpointer: BaseCheckpointSaver | None = None
        self._lock = threading.Lock()
        self.repository = AppRepository(self.settings.sqlalchemy_database_url)

    def connect(self, *, retries: int = 10, delay_seconds: float = 1.5) -> None:
        """Initialize application schema and LangGraph checkpointer tables with startup retries."""
        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                self.repository.init_schema()
                if self.settings.is_postgres:
                    self._init_postgres_checkpointer()
                else:
                    with self._lock:
                        if self._checkpointer is None:
                            self._checkpointer = InMemorySaver()
                logger.info(
                    "Database layer ready (mode=%s).",
                    "postgres" if self.settings.is_postgres else "sqlite+memory-saver",
                )
                return
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Database initialization attempt %d/%d failed: %s",
                    attempt,
                    retries,
                    exc,
                )
                if attempt < retries:
                    time.sleep(delay_seconds)

        raise RuntimeError(
            f"Failed to initialize database after {retries} attempts: {last_error}"
        ) from last_error

    def _init_postgres_checkpointer(self) -> None:
        """Configure PostgresSaver with autocommit=True and dict_row per LangGraph 3.x contract."""
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        with self._lock:
            if self._pool is None:
                self._pool = ConnectionPool(
                    conninfo=self.settings.psycopg_conninfo,
                    min_size=self.settings.postgres_pool_min_size,
                    max_size=self.settings.postgres_pool_max_size,
                    kwargs={
                        "autocommit": True,
                        "row_factory": dict_row,
                    },
                    open=True,
                )
            saver = PostgresSaver(self._pool)
            saver.setup()
            self._checkpointer = saver

    @property
    def checkpointer(self) -> BaseCheckpointSaver:
        if self._checkpointer is None:
            self.connect(retries=1, delay_seconds=0.0)
        assert self._checkpointer is not None
        return self._checkpointer

    def healthcheck(self) -> tuple[bool, str]:
        """Verify active connectivity to PostgreSQL (or SQLite in test mode)."""
        try:
            if self.settings.is_postgres and self._pool is not None:
                with self._pool.connection(timeout=3) as conn:
                    conn.execute("SELECT 1").fetchone()
            else:
                self.repository.get_metrics()
            return True, "ok"
        except Exception as exc:
            return False, str(exc)

    def close(self) -> None:
        with self._lock:
            if self._pool is not None:
                self._pool.close()
                self._pool = None
            self._checkpointer = None
        self.repository.close()


@asynccontextmanager
async def get_async_postgres_checkpointer(
    settings: Settings | None = None,
) -> AsyncIterator[Any]:
    """Async context manager yielding a configured LangGraph AsyncPostgresSaver."""
    cfg = settings or get_settings()
    if not cfg.is_postgres:
        yield InMemorySaver()
        return

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    pool = AsyncConnectionPool(
        conninfo=cfg.psycopg_conninfo,
        min_size=1,
        max_size=cfg.postgres_pool_max_size,
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
        },
        open=False,
    )
    await pool.open()
    try:
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
        yield saver
    finally:
        await pool.close()


_manager: PostgresManager | None = None
_manager_lock = threading.Lock()


def get_postgres_manager(settings: Settings | None = None) -> PostgresManager:
    """Return process-wide PostgresManager singleton (used by FastAPI and Celery workers)."""
    global _manager
    if _manager is None:
        with _manager_lock:
            if _manager is None:
                _manager = PostgresManager(settings)
                _manager.connect()
    return _manager


def reset_postgres_manager() -> None:
    """Close and reset the singleton manager (primarily for clean test isolation)."""
    global _manager
    with _manager_lock:
        if _manager is not None:
            _manager.close()
            _manager = None
