"""Celery 5 worker configuration and durable workflow run/resume background tasks."""

from __future__ import annotations

import logging
from typing import Any

from celery import Celery

from src.agents.graph import build_graph, execute_workflow, resume_workflow
from src.config import Settings, get_settings
from src.db.chroma import MemoryStore, get_memory_store
from src.db.postgres import PostgresManager, get_postgres_manager

logger = logging.getLogger(__name__)

_settings = get_settings()

celery_app = Celery(
    "sentinel_agents",
    broker=_settings.celery_broker_url,
    backend=_settings.celery_result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_track_started=True,
    broker_connection_retry_on_startup=True,
    result_expires=86400,
)


def _persist_run_snapshot(
    pg: PostgresManager,
    *,
    thread_id: str,
    result: dict[str, Any],
    interrupt_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    """Synchronize LangGraph state snapshot into workflow_runs and escalation_queue."""
    repo = pg.repository
    human_decision = result.get("human_decision")
    if interrupt_payload is not None:
        status = "awaiting_human"
    elif isinstance(human_decision, dict) and human_decision.get("decision") == "rejected":
        status = "rejected"
    else:
        status = "completed"

    updated = repo.update_workflow_run(
        thread_id,
        status=status,
        provider=str(result.get("provider", "mock")),
        model=result.get("model"),
        confidence_score=float(result.get("confidence_score", 0.0)),
        requires_human=bool(interrupt_payload is not None),
        escalation_reason=(
            str(interrupt_payload.get("escalation_reason"))
            if interrupt_payload and interrupt_payload.get("escalation_reason")
            else result.get("escalation_reason")
        ),
        plan_json=list(result.get("plan") or []),
        agent_outputs_json=dict(result.get("agent_outputs") or {}),
        retrieved_memories_json=list(result.get("retrieved_memories") or []),
        proposed_action_json=result.get("proposed_action"),
        human_decision_json=human_decision,
        final_response=str(result.get("final_response") or ""),
        iteration_count=int(result.get("iteration_count", 0)),
        error_message=None,
    )

    if interrupt_payload is not None:
        proposed = interrupt_payload.get("proposed_action") or result.get("proposed_action")
        risk_level = str(
            interrupt_payload.get("risk_level")
            or (proposed.get("risk_level") if isinstance(proposed, dict) else "medium")
        )
        reason = str(interrupt_payload.get("escalation_reason") or "Operator approval required.")
        repo.upsert_escalation(
            thread_id=thread_id,
            original_task=str(
                interrupt_payload.get("original_task") or result.get("original_task", "")
            ),
            confidence_score=float(
                interrupt_payload.get("confidence_score", result.get("confidence_score", 0.0))
            ),
            risk_level=risk_level,
            escalation_reason=reason,
            proposed_action=proposed if isinstance(proposed, dict) else None,
            reasoning_summary=str(interrupt_payload.get("reasoning_summary", "")),
        )
        repo.append_event(
            thread_id=thread_id,
            node="human_gate",
            event_type="escalation_required",
            summary=f"Workflow paused at human_gate ({risk_level} risk): {reason}",
            payload=interrupt_payload,
        )

    return updated or {}


def run_workflow_sync(
    *,
    thread_id: str,
    original_task: str,
    provider: str = "mock",
    model: str | None = None,
    settings: Settings | None = None,
    pg_manager: PostgresManager | None = None,
    memory_store: MemoryStore | None = None,
) -> dict[str, Any]:
    """Execute a workflow graph synchronously (called by Celery worker or inline API mode)."""
    cfg = settings or get_settings()
    pg = pg_manager or get_postgres_manager(cfg)
    mem = memory_store or get_memory_store(cfg)
    repo = pg.repository

    repo.update_workflow_run(thread_id, status="running", error_message=None)
    repo.append_event(
        thread_id=thread_id,
        node="system",
        event_type="workflow_started",
        summary=f"Execution started (provider={provider}, model={model or 'default'}).",
        payload={"provider": provider, "model": model},
    )

    def _sink(tid: str, node: str, event_type: str, summary: str, payload: dict[str, Any]) -> None:
        repo.append_event(
            thread_id=tid,
            node=node,
            event_type=event_type,
            summary=summary,
            payload=payload,
        )

    graph = build_graph(
        checkpointer=pg.checkpointer,
        settings=cfg,
        memory_store=mem,
        repository=repo,
        event_sink=_sink,
    )

    try:
        result, interrupt_payload = execute_workflow(
            graph=graph,
            thread_id=thread_id,
            original_task=original_task,
            provider=provider,
            model=model,
            settings=cfg,
        )
        return _persist_run_snapshot(
            pg,
            thread_id=thread_id,
            result=result,
            interrupt_payload=interrupt_payload,
        )
    except Exception as exc:
        logger.exception("Workflow %s failed during execution: %s", thread_id, exc)
        repo.update_workflow_run(thread_id, status="failed", error_message=str(exc))
        repo.append_event(
            thread_id=thread_id,
            node="system",
            event_type="workflow_failed",
            summary=f"Workflow failed: {exc}",
            payload={"error": str(exc)},
        )
        repo.append_audit_log(
            thread_id=thread_id,
            actor="sentinel-worker",
            action="run_workflow",
            risk_level="high",
            decision="failed",
            confidence_score=0.0,
            details={"error": str(exc)},
        )
        raise


def resume_workflow_sync(
    *,
    thread_id: str,
    human_decision: dict[str, Any],
    settings: Settings | None = None,
    pg_manager: PostgresManager | None = None,
    memory_store: MemoryStore | None = None,
) -> dict[str, Any]:
    """Resume a paused HITL workflow using Command(resume=...) via PostgreSQL checkpoint."""
    cfg = settings or get_settings()
    pg = pg_manager or get_postgres_manager(cfg)
    mem = memory_store or get_memory_store(cfg)
    repo = pg.repository

    reviewer = str(human_decision.get("reviewer", "operator"))
    decision_label = str(human_decision.get("decision", "rejected"))
    repo.update_workflow_run(thread_id, status="resuming", error_message=None)
    repo.append_event(
        thread_id=thread_id,
        node="human_gate",
        event_type="human_decision_submitted",
        summary=f"Resuming workflow after human decision '{decision_label}' by {reviewer}.",
        payload=human_decision,
    )

    def _sink(tid: str, node: str, event_type: str, summary: str, payload: dict[str, Any]) -> None:
        repo.append_event(
            thread_id=tid,
            node=node,
            event_type=event_type,
            summary=summary,
            payload=payload,
        )

    graph = build_graph(
        checkpointer=pg.checkpointer,
        settings=cfg,
        memory_store=mem,
        repository=repo,
        event_sink=_sink,
    )

    try:
        result, interrupt_payload = resume_workflow(
            graph=graph,
            thread_id=thread_id,
            human_decision=human_decision,
            settings=cfg,
        )
        if interrupt_payload is None:
            repo.resolve_escalation(
                thread_id=thread_id,
                decision=human_decision,
                reviewer=reviewer,
            )
        return _persist_run_snapshot(
            pg,
            thread_id=thread_id,
            result=result,
            interrupt_payload=interrupt_payload,
        )
    except Exception as exc:
        logger.exception("Workflow %s failed during HITL resume: %s", thread_id, exc)
        repo.update_workflow_run(thread_id, status="failed", error_message=str(exc))
        repo.append_event(
            thread_id=thread_id,
            node="system",
            event_type="workflow_failed",
            summary=f"Resume failed: {exc}",
            payload={"error": str(exc)},
        )
        raise


@celery_app.task(
    bind=True,
    name="sentinel.run_workflow",
    autoretry_for=(ConnectionError, TimeoutError),
    retry_backoff=True,
    retry_backoff_max=30,
    max_retries=2,
)
def run_workflow_task(
    self: Any,
    thread_id: str,
    original_task: str,
    provider: str = "mock",
    model: str | None = None,
) -> dict[str, Any]:
    """Celery task executing a new Sentinel multi-agent workflow."""
    logger.info("Celery task %s running workflow thread_id=%s", self.request.id, thread_id)
    result = run_workflow_sync(
        thread_id=thread_id,
        original_task=original_task,
        provider=provider,
        model=model,
    )
    return {
        "thread_id": thread_id,
        "status": result.get("status"),
        "confidence_score": result.get("confidence_score"),
    }


@celery_app.task(
    bind=True,
    name="sentinel.resume_workflow",
    autoretry_for=(ConnectionError, TimeoutError),
    retry_backoff=True,
    retry_backoff_max=30,
    max_retries=2,
)
def resume_workflow_task(
    self: Any,
    thread_id: str,
    human_decision: dict[str, Any],
) -> dict[str, Any]:
    """Celery task resuming a paused HITL workflow across worker processes/restarts."""
    logger.info("Celery task %s resuming workflow thread_id=%s", self.request.id, thread_id)
    result = resume_workflow_sync(
        thread_id=thread_id,
        human_decision=human_decision,
    )
    return {
        "thread_id": thread_id,
        "status": result.get("status"),
        "confidence_score": result.get("confidence_score"),
    }
