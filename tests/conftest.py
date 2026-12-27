"""Shared isolated fixtures for graph, memory, and FastAPI test suites."""

from __future__ import annotations

import uuid
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import Settings
from src.db.chroma import MemoryStore
from src.db.postgres import PostgresManager


@pytest.fixture()
def test_settings() -> Settings:
    """Return deterministic offline settings with unique Chroma collection per test."""
    return Settings(
        app_env="test",
        mock_llm=True,
        execution_mode="inline",
        database_url="sqlite:///:memory:",
        chroma_mode="ephemeral",
        chroma_collection=f"test_memories_{uuid.uuid4().hex[:10]}",
        chroma_embedding_provider="local",
        confidence_threshold=0.70,
        max_iterations=5,
        graph_recursion_limit=25,
        seed_default_memories=False,
    )


@pytest.fixture()
def pg_manager(test_settings: Settings) -> Generator[PostgresManager, None, None]:
    """Provide isolated SQLite + InMemorySaver backend."""
    manager = PostgresManager(test_settings)
    manager.connect(retries=1, delay_seconds=0.0)
    try:
        yield manager
    finally:
        manager.close()


@pytest.fixture()
def memory_store(test_settings: Settings) -> MemoryStore:
    """Provide isolated ephemeral ChromaDB MemoryStore."""
    store = MemoryStore(test_settings)
    store.connect(retries=1, delay_seconds=0.0)
    store.seed_defaults()
    return store


@pytest.fixture()
def api_client(
    test_settings: Settings,
    pg_manager: PostgresManager,
    memory_store: MemoryStore,
) -> Generator[TestClient, None, None]:
    """Provide FastAPI TestClient wired to isolated DB and ChromaDB backends."""
    app = create_app(
        settings=test_settings,
        pg_manager=pg_manager,
        memory_store=memory_store,
    )
    with TestClient(app) as client:
        yield client
