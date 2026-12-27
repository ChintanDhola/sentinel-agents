"""Application settings loaded via Pydantic BaseSettings."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized, validated configuration for API, worker, UI, and agents."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "sentinel-agents"
    app_env: str = "development"
    log_level: str = "INFO"
    execution_mode: Literal["celery", "inline"] = "celery"
    api_base_url: str = "http://localhost:8080"
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    # LLM configuration
    mock_llm: bool = True
    allow_mock_fallback: bool = False
    default_llm_provider: Literal["openai", "anthropic", "mock"] = "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-sonnet-20241022"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_timeout_seconds: int = Field(default=45, ge=5, le=300)

    # Orchestration guardrails
    confidence_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    max_iterations: int = Field(default=8, ge=2, le=50)
    graph_recursion_limit: int = Field(default=25, ge=5, le=200)
    memory_top_k: int = Field(default=4, ge=1, le=20)
    seed_default_memories: bool = True

    # PostgreSQL 17 (LangGraph checkpoints + application tables)
    database_url: str = "postgresql://sentinel:sentinel@localhost:5432/sentinel_agents"
    postgres_pool_min_size: int = Field(default=2, ge=1, le=50)
    postgres_pool_max_size: int = Field(default=10, ge=2, le=100)

    # Redis 7 & Celery 5
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # ChromaDB (semantic long-term memory)
    chroma_mode: Literal["http", "persistent", "ephemeral"] = "http"
    chroma_host: str = "localhost"
    chroma_port: int = Field(default=8000, ge=1, le=65535)
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection: str = "sentinel_memories"
    chroma_embedding_provider: Literal["local", "openai"] = "local"

    @field_validator("database_url")
    @classmethod
    def normalize_database_url(cls, value: str) -> str:
        """Accept postgres:// scheme and normalize to postgresql:// for psycopg 3."""
        if value.startswith("postgres://"):
            return "postgresql://" + value[len("postgres://") :]
        return value

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")

    @property
    def sqlalchemy_database_url(self) -> str:
        """Return SQLAlchemy 2.x URL using the psycopg 3 driver for PostgreSQL."""
        if self.database_url.startswith("postgresql+"):
            return self.database_url
        if self.database_url.startswith("postgresql://"):
            return "postgresql+psycopg://" + self.database_url[len("postgresql://") :]
        return self.database_url

    @property
    def psycopg_conninfo(self) -> str:
        """Return plain libpq/psycopg conninfo URL without SQLAlchemy driver suffix."""
        return self.database_url.replace("postgresql+psycopg://", "postgresql://", 1)

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance (call cache_clear() in tests after env changes)."""
    return Settings()
