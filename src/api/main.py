"""FastAPI application with lifespan checks, REST endpoints, and live SSE progress streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from src import __version__
from src.api.schemas import (
    AuditLogResponse,
    EscalationItemResponse,
    HealthResponse,
    HumanDecisionAcceptedResponse,
    HumanDecisionRequest,
    MemoryCreateRequest,
    MemoryItemResponse,
    MetricsResponse,
    WorkflowAcceptedResponse,
    WorkflowCreateRequest,
    WorkflowRunResponse,
)
from src.config import Settings, get_settings
from src.db.chroma import MemoryStore, get_memory_store
from src.db.postgres import PostgresManager, get_postgres_manager
from src.tasks.celery_app import (
    resume_workflow_sync,
    resume_workflow_task,
    run_workflow_sync,
    run_workflow_task,
)

logger = logging.getLogger(__name__)

TERMINAL_OR_PAUSED_STATUSES = frozenset({"awaiting_human", "completed", "rejected", "failed"})


def _check_redis(redis_url: str) -> tuple[bool, str]:
    try:
        import redis

        client = redis.Redis.from_url(redis_url, socket_connect_timeout=2, socket_timeout=2)
        client.ping()
        return True, "ok"
    except Exception as exc:
        return False, str(exc)


def create_app(
    *,
    settings: Settings | None = None,
    pg_manager: PostgresManager | None = None,
    memory_store: MemoryStore | None = None,
) -> FastAPI:
    """Create a configured FastAPI application with injectable backends for testing."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        cfg = settings or get_settings()
        logging.basicConfig(
            level=getattr(logging, cfg.log_level.upper(), logging.INFO),
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
        pg = pg_manager or get_postgres_manager(cfg)
        mem = memory_store or get_memory_store(cfg)

        if pg_manager is None:
            pg.connect()
        if memory_store is None:
            mem.connect()
        if cfg.seed_default_memories:
            seeded = mem.seed_defaults()
            if seeded:
                logger.info("Seeded %d default reference memories into ChromaDB.", seeded)

        app_instance.state.settings = cfg
        app_instance.state.pg = pg
        app_instance.state.memory_store = mem
        app_instance.state.owns_pg = pg_manager is None
        yield
        if app_instance.state.owns_pg and pg_manager is None:
            pg.close()

    app = FastAPI(
        title="Sentinel Agents API",
        description=(
            "Supervised Multi-Agent Operations & Research Workflow System powered by "
            "LangGraph 1.x, PostgreSQL 17, ChromaDB, Redis 7, and Celery 5."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    cfg_for_cors = settings or get_settings()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg_for_cors.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _deps(request: Request) -> tuple[Settings, PostgresManager, MemoryStore]:
        return (
            request.app.state.settings,
            request.app.state.pg,
            request.app.state.memory_store,
        )

    # ------------------------------------------------------------------
    # Health & Metrics
    # ------------------------------------------------------------------
    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> Any:
        cfg, pg, mem = _deps(request)
        pg_ok, pg_msg = pg.healthcheck()
        chroma_ok, chroma_msg = mem.healthcheck()
        if cfg.execution_mode == "celery":
            redis_ok, redis_msg = _check_redis(cfg.redis_url)
        else:
            redis_ok, redis_msg = True, "skipped (inline mode)"

        overall_ok = pg_ok and chroma_ok and redis_ok
        payload = HealthResponse(
            status="ok" if overall_ok else "degraded",
            environment=cfg.app_env,
            mock_llm=cfg.mock_llm,
            execution_mode=cfg.execution_mode,
            components={
                "database": pg_msg if pg_ok else f"error: {pg_msg}",
                "chromadb": chroma_msg if chroma_ok else f"error: {chroma_msg}",
                "redis": redis_msg if redis_ok else f"error: {redis_msg}",
            },
        )
        if not overall_ok:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload.model_dump()
            )
        return payload

    @app.get("/api/v1/metrics", response_model=MetricsResponse, tags=["system"])
    def get_metrics(request: Request) -> MetricsResponse:
        _, pg, mem = _deps(request)
        db_metrics = pg.repository.get_metrics()
        return MetricsResponse(**db_metrics, total_memories=mem.count())

    # ------------------------------------------------------------------
    # Workflows (REST + SSE)
    # ------------------------------------------------------------------
    @app.post(
        "/api/v1/workflows",
        response_model=WorkflowAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["workflows"],
    )
    def create_workflow(body: WorkflowCreateRequest, request: Request) -> WorkflowAcceptedResponse:
        cfg, pg, mem = _deps(request)
        thread_id = body.thread_id or f"wf-{uuid.uuid4().hex[:12]}"
        if pg.repository.get_workflow_run(thread_id) is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Workflow thread_id '{thread_id}' already exists.",
            )

        provider = "mock" if cfg.mock_llm else (body.provider or cfg.default_llm_provider)
        pg.repository.create_workflow_run(
            thread_id=thread_id,
            original_task=body.task,
            provider=provider,
            model=body.model,
            metadata=body.metadata,
        )

        if cfg.execution_mode == "celery":
            try:
                async_result = run_workflow_task.delay(thread_id, body.task, provider, body.model)
            except Exception as exc:
                pg.repository.update_workflow_run(
                    thread_id, status="failed", error_message=f"Failed to enqueue task: {exc}"
                )
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Task broker unavailable: {exc}",
                ) from exc
            task_id = str(async_result.id)
            pg.repository.update_workflow_run(thread_id, task_id=task_id)
            run_status = "queued"
        else:
            task_id = f"inline-{uuid.uuid4().hex[:8]}"
            pg.repository.update_workflow_run(thread_id, task_id=task_id)
            completed = run_workflow_sync(
                thread_id=thread_id,
                original_task=body.task,
                provider=provider,
                model=body.model,
                settings=cfg,
                pg_manager=pg,
                memory_store=mem,
            )
            run_status = str(completed.get("status", "completed"))

        return WorkflowAcceptedResponse(
            thread_id=thread_id,
            task_id=task_id,
            status=run_status,
            provider=provider,
            model=body.model,
            stream_url=f"/api/v1/workflows/{thread_id}/stream",
            detail_url=f"/api/v1/workflows/{thread_id}",
        )

    @app.get("/api/v1/workflows", response_model=list[WorkflowRunResponse], tags=["workflows"])
    def list_workflows(
        request: Request,
        run_status: str | None = Query(default=None, alias="status"),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> list[dict[str, Any]]:
        _, pg, _ = _deps(request)
        return pg.repository.list_workflow_runs(status=run_status, limit=limit, offset=offset)

    @app.get(
        "/api/v1/workflows/{thread_id}", response_model=WorkflowRunResponse, tags=["workflows"]
    )
    def get_workflow(thread_id: str, request: Request) -> dict[str, Any]:
        _, pg, _ = _deps(request)
        record = pg.repository.get_workflow_run(thread_id)
        if record is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workflow not found.")
        record["events"] = pg.repository.list_events(thread_id)
        return record

    @app.get("/api/v1/workflows/{thread_id}/stream", tags=["workflows"])
    async def stream_workflow(
        thread_id: str,
        request: Request,
        after_id: int = Query(default=0, ge=0),
    ) -> EventSourceResponse:
        """Stream live agent trace events and terminal status over Server-Sent Events (SSE)."""
        _, pg, _ = _deps(request)
        if pg.repository.get_workflow_run(thread_id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workflow not found.")

        last_header = request.headers.get("last-event-id")
        cursor = int(last_header) if last_header and last_header.isdigit() else after_id

        async def event_generator() -> AsyncIterator[dict[str, str]]:
            nonlocal cursor
            elapsed = 0.0
            poll_interval = 0.35
            max_wait_seconds = 120.0

            while elapsed < max_wait_seconds:
                if await request.is_disconnected():
                    break

                events = pg.repository.list_events(thread_id, after_id=cursor)
                for ev in events:
                    cursor = int(ev["id"])
                    yield {
                        "id": str(cursor),
                        "event": "trace",
                        "data": json.dumps(ev),
                    }

                run = pg.repository.get_workflow_run(thread_id)
                if run and run["status"] in TERMINAL_OR_PAUSED_STATUSES:
                    # Flush any events written right before the terminal status update.
                    trailing = pg.repository.list_events(thread_id, after_id=cursor)
                    for ev in trailing:
                        cursor = int(ev["id"])
                        yield {
                            "id": str(cursor),
                            "event": "trace",
                            "data": json.dumps(ev),
                        }
                    yield {
                        "id": str(cursor),
                        "event": "complete",
                        "data": json.dumps(run),
                    }
                    break

                await asyncio.sleep(poll_interval)
                elapsed += poll_interval

        return EventSourceResponse(event_generator())

    # ------------------------------------------------------------------
    # Human-in-the-Loop Escalation Queue
    # ------------------------------------------------------------------
    @app.get("/api/v1/escalations", response_model=list[EscalationItemResponse], tags=["hitl"])
    def list_escalations(
        request: Request,
        queue_status: str = Query(default="pending", alias="status"),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> list[dict[str, Any]]:
        _, pg, _ = _deps(request)
        return pg.repository.list_escalations(status=queue_status, limit=limit)

    @app.get(
        "/api/v1/escalations/{thread_id}", response_model=EscalationItemResponse, tags=["hitl"]
    )
    def get_escalation(thread_id: str, request: Request) -> dict[str, Any]:
        _, pg, _ = _deps(request)
        item = pg.repository.get_escalation(thread_id)
        if item is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Escalation not found."
            )
        return item

    @app.post(
        "/api/v1/escalations/{thread_id}/decision",
        response_model=HumanDecisionAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["hitl"],
    )
    def submit_human_decision(
        thread_id: str,
        body: HumanDecisionRequest,
        request: Request,
    ) -> HumanDecisionAcceptedResponse:
        cfg, pg, mem = _deps(request)
        escalation = pg.repository.get_escalation(thread_id)
        if escalation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Escalation not found."
            )
        if escalation["status"] != "pending":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Escalation for '{thread_id}' is already resolved.",
            )

        decision_payload = body.model_dump()
        if cfg.execution_mode == "celery":
            async_result = resume_workflow_task.delay(thread_id, decision_payload)
            task_id = str(async_result.id)
            pg.repository.update_workflow_run(thread_id, status="resuming", task_id=task_id)
            out_status = "resuming"
        else:
            task_id = f"inline-resume-{uuid.uuid4().hex[:8]}"
            resumed = resume_workflow_sync(
                thread_id=thread_id,
                human_decision=decision_payload,
                settings=cfg,
                pg_manager=pg,
                memory_store=mem,
            )
            out_status = str(resumed.get("status", "completed"))

        return HumanDecisionAcceptedResponse(
            thread_id=thread_id,
            task_id=task_id,
            status=out_status,
            decision=body.decision,
            reviewer=body.reviewer,
        )

    # ------------------------------------------------------------------
    # ChromaDB Semantic Memory Explorer
    # ------------------------------------------------------------------
    @app.get("/api/v1/memories", response_model=list[MemoryItemResponse], tags=["memory"])
    def browse_memories(
        request: Request,
        q: str | None = Query(default=None, description="Optional semantic search query."),
        memory_type: str | None = Query(default=None),
        risk_level: str | None = Query(default=None),
        thread_id: str | None = Query(default=None),
        limit: int = Query(default=25, ge=1, le=200),
    ) -> list[dict[str, Any]]:
        _, _, mem = _deps(request)
        filters = {
            "memory_type": memory_type,
            "risk_level": risk_level,
            "thread_id": thread_id,
        }
        if q and q.strip():
            return mem.search_memories(q.strip(), top_k=limit, filters=filters)
        return mem.list_memories(filters=filters, limit=limit)

    @app.post(
        "/api/v1/memories",
        response_model=MemoryItemResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["memory"],
    )
    def create_memory(body: MemoryCreateRequest, request: Request) -> dict[str, Any]:
        _, _, mem = _deps(request)
        return mem.add_memory(
            content=body.content,
            memory_type=body.memory_type,
            metadata=body.metadata,
            memory_id=body.memory_id,
        )

    @app.delete(
        "/api/v1/memories/{memory_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["memory"]
    )
    def delete_memory(memory_id: str, request: Request) -> None:
        _, _, mem = _deps(request)
        deleted = mem.delete_memory(memory_id)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found.")

    # ------------------------------------------------------------------
    # PostgreSQL Audit Logs
    # ------------------------------------------------------------------
    @app.get("/api/v1/audit-logs", response_model=list[AuditLogResponse], tags=["audit"])
    def list_audit_logs(
        request: Request,
        thread_id: str | None = Query(default=None),
        decision: str | None = Query(default=None),
        risk_level: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> list[dict[str, Any]]:
        _, pg, _ = _deps(request)
        return pg.repository.list_audit_logs(
            thread_id=thread_id,
            decision=decision,
            risk_level=risk_level,
            limit=limit,
            offset=offset,
        )

    return app


app = create_app()
