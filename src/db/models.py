"""SQLAlchemy 2.x schemas and repository operations for workflow runs, escalations, events, and audits."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    desc,
    func,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for Sentinel Agents application tables."""


class WorkflowRunRecord(Base):
    """Tracks lifecycle, execution metadata, and snapshot of each multi-agent workflow run."""

    __tablename__ = "workflow_runs"

    thread_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    task_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    original_task: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    provider: Mapped[str] = mapped_column(String(32), nullable=False, default="mock")
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    requires_human: Mapped[bool] = mapped_column(default=False)
    escalation_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    plan_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    agent_outputs_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    retrieved_memories_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    proposed_action_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    human_decision_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    final_response: Mapped[str] = mapped_column(Text, nullable=False, default="")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    iteration_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class EscalationQueueRecord(Base):
    """Stores paused Human-in-the-Loop (HITL) escalations awaiting operator decision."""

    __tablename__ = "escalation_queue"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    thread_id: Mapped[str] = mapped_column(String(128), nullable=False, unique=True, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    original_task: Mapped[str] = mapped_column(Text, nullable=False)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    risk_level: Mapped[str] = mapped_column(String(32), nullable=False, default="medium")
    escalation_reason: Mapped[str] = mapped_column(Text, nullable=False)
    proposed_action_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    reasoning_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    decision_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    reviewer: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AuditLogRecord(Base):
    """Immutable compliance log capturing workflow actions, escalations, and final decisions."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    thread_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    actor: Mapped[str] = mapped_column(String(128), nullable=False)
    action: Mapped[str] = mapped_column(String(128), nullable=False)
    risk_level: Mapped[str] = mapped_column(String(32), nullable=False, default="low")
    decision: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    details_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, index=True
    )


class WorkflowEventRecord(Base):
    """Ordered trace events powering live SSE streaming and polling from API/UI."""

    __tablename__ = "workflow_events"
    __table_args__ = (Index("ix_workflow_events_thread_id_id", "thread_id", "id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    thread_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    node: Mapped[str] = mapped_column(String(64), nullable=False)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


def create_app_engine(sqlalchemy_url: str) -> Engine:
    """Create SQLAlchemy 2.x engine configured safely for PostgreSQL or SQLite test runs."""
    if sqlalchemy_url.startswith("sqlite"):
        kwargs: dict[str, Any] = {
            "connect_args": {"check_same_thread": False},
            "future": True,
        }
        if ":memory:" in sqlalchemy_url:
            kwargs["poolclass"] = StaticPool
        return create_engine(sqlalchemy_url, **kwargs)

    return create_engine(
        sqlalchemy_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        future=True,
    )


class AppRepository:
    """Clean data-access layer wrapping SQLAlchemy 2.x sessions for all application tables."""

    def __init__(self, sqlalchemy_url: str) -> None:
        self.engine = create_app_engine(sqlalchemy_url)
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    def init_schema(self) -> None:
        """Create application tables idempotently."""
        Base.metadata.create_all(self.engine)

    def close(self) -> None:
        self.engine.dispose()

    def create_workflow_run(
        self,
        *,
        thread_id: str,
        original_task: str,
        provider: str,
        model: str | None = None,
        task_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._session_factory() as session:
            record = WorkflowRunRecord(
                thread_id=thread_id,
                task_id=task_id,
                original_task=original_task,
                status="pending",
                provider=provider,
                model=model,
                metadata_json=metadata or {},
            )
            session.add(record)
            session.commit()
            return _serialize_run(record)

    def update_workflow_run(self, thread_id: str, **fields: Any) -> dict[str, Any] | None:
        with self._session_factory() as session:
            record = session.get(WorkflowRunRecord, thread_id)
            if record is None:
                return None
            for key, value in fields.items():
                if hasattr(record, key):
                    setattr(record, key, value)
            record.updated_at = utcnow()
            session.commit()
            session.refresh(record)
            return _serialize_run(record)

    def get_workflow_run(self, thread_id: str) -> dict[str, Any] | None:
        with self._session_factory() as session:
            record = session.get(WorkflowRunRecord, thread_id)
            return _serialize_run(record) if record else None

    def list_workflow_runs(
        self,
        *,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        with self._session_factory() as session:
            stmt = select(WorkflowRunRecord).order_by(desc(WorkflowRunRecord.created_at))
            if status:
                stmt = stmt.where(WorkflowRunRecord.status == status)
            stmt = stmt.limit(limit).offset(offset)
            rows = session.scalars(stmt).all()
            return [_serialize_run(row) for row in rows]

    def upsert_escalation(
        self,
        *,
        thread_id: str,
        original_task: str,
        confidence_score: float,
        risk_level: str,
        escalation_reason: str,
        proposed_action: dict[str, Any] | None,
        reasoning_summary: str,
    ) -> dict[str, Any]:
        with self._session_factory() as session:
            stmt = select(EscalationQueueRecord).where(EscalationQueueRecord.thread_id == thread_id)
            record = session.scalar(stmt)
            if record is None:
                record = EscalationQueueRecord(
                    thread_id=thread_id,
                    status="pending",
                    original_task=original_task,
                    confidence_score=confidence_score,
                    risk_level=risk_level,
                    escalation_reason=escalation_reason,
                    proposed_action_json=proposed_action,
                    reasoning_summary=reasoning_summary,
                )
                session.add(record)
            else:
                record.status = "pending"
                record.confidence_score = confidence_score
                record.risk_level = risk_level
                record.escalation_reason = escalation_reason
                record.proposed_action_json = proposed_action
                record.reasoning_summary = reasoning_summary
                record.resolved_at = None
            session.commit()
            session.refresh(record)
            return _serialize_escalation(record)

    def get_escalation(self, thread_id: str) -> dict[str, Any] | None:
        with self._session_factory() as session:
            stmt = select(EscalationQueueRecord).where(EscalationQueueRecord.thread_id == thread_id)
            record = session.scalar(stmt)
            return _serialize_escalation(record) if record else None

    def list_escalations(
        self,
        *,
        status: str | None = "pending",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        with self._session_factory() as session:
            stmt = select(EscalationQueueRecord).order_by(desc(EscalationQueueRecord.created_at))
            if status and status != "all":
                stmt = stmt.where(EscalationQueueRecord.status == status)
            stmt = stmt.limit(limit)
            rows = session.scalars(stmt).all()
            return [_serialize_escalation(row) for row in rows]

    def resolve_escalation(
        self,
        *,
        thread_id: str,
        decision: dict[str, Any],
        reviewer: str,
    ) -> dict[str, Any] | None:
        with self._session_factory() as session:
            stmt = select(EscalationQueueRecord).where(EscalationQueueRecord.thread_id == thread_id)
            record = session.scalar(stmt)
            if record is None:
                return None
            record.status = "resolved"
            record.decision_json = decision
            record.reviewer = reviewer
            record.resolved_at = utcnow()
            session.commit()
            session.refresh(record)
            return _serialize_escalation(record)

    def append_audit_log(
        self,
        *,
        thread_id: str,
        actor: str,
        action: str,
        risk_level: str,
        decision: str,
        confidence_score: float,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._session_factory() as session:
            record = AuditLogRecord(
                thread_id=thread_id,
                actor=actor,
                action=action,
                risk_level=risk_level,
                decision=decision,
                confidence_score=confidence_score,
                details_json=details or {},
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            return _serialize_audit(record)

    def list_audit_logs(
        self,
        *,
        thread_id: str | None = None,
        decision: str | None = None,
        risk_level: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        with self._session_factory() as session:
            stmt = select(AuditLogRecord).order_by(desc(AuditLogRecord.created_at))
            if thread_id:
                stmt = stmt.where(AuditLogRecord.thread_id == thread_id)
            if decision:
                stmt = stmt.where(AuditLogRecord.decision == decision)
            if risk_level:
                stmt = stmt.where(AuditLogRecord.risk_level == risk_level)
            stmt = stmt.limit(limit).offset(offset)
            rows = session.scalars(stmt).all()
            return [_serialize_audit(row) for row in rows]

    def append_event(
        self,
        *,
        thread_id: str,
        node: str,
        event_type: str,
        summary: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._session_factory() as session:
            record = WorkflowEventRecord(
                thread_id=thread_id,
                node=node,
                event_type=event_type,
                summary=summary,
                payload_json=payload or {},
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            return _serialize_event(record)

    def list_events(
        self,
        thread_id: str,
        *,
        after_id: int = 0,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        with self._session_factory() as session:
            stmt = (
                select(WorkflowEventRecord)
                .where(
                    WorkflowEventRecord.thread_id == thread_id,
                    WorkflowEventRecord.id > after_id,
                )
                .order_by(WorkflowEventRecord.id.asc())
                .limit(limit)
            )
            rows = session.scalars(stmt).all()
            return [_serialize_event(row) for row in rows]

    def get_metrics(self) -> dict[str, int]:
        with self._session_factory() as session:
            total_runs = _count(session, WorkflowRunRecord)
            awaiting_human = _count(
                session,
                WorkflowRunRecord,
                WorkflowRunRecord.status == "awaiting_human",
            )
            completed = _count(
                session,
                WorkflowRunRecord,
                WorkflowRunRecord.status == "completed",
            )
            rejected = _count(
                session,
                WorkflowRunRecord,
                WorkflowRunRecord.status == "rejected",
            )
            failed = _count(
                session,
                WorkflowRunRecord,
                WorkflowRunRecord.status == "failed",
            )
            pending_escalations = _count(
                session,
                EscalationQueueRecord,
                EscalationQueueRecord.status == "pending",
            )
            audit_logs = _count(session, AuditLogRecord)
            return {
                "total_runs": total_runs,
                "awaiting_human": awaiting_human,
                "completed_runs": completed,
                "rejected_runs": rejected,
                "failed_runs": failed,
                "pending_escalations": pending_escalations,
                "audit_logs": audit_logs,
            }


def _count(session: Session, model: Any, predicate: Any | None = None) -> int:
    stmt = select(func.count()).select_from(model)
    if predicate is not None:
        stmt = stmt.where(predicate)
    return int(session.scalar(stmt) or 0)


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


def _serialize_run(row: WorkflowRunRecord) -> dict[str, Any]:
    return {
        "thread_id": row.thread_id,
        "task_id": row.task_id,
        "original_task": row.original_task,
        "status": row.status,
        "provider": row.provider,
        "model": row.model,
        "confidence_score": row.confidence_score,
        "requires_human": row.requires_human,
        "escalation_reason": row.escalation_reason,
        "plan": row.plan_json or [],
        "agent_outputs": row.agent_outputs_json or {},
        "retrieved_memories": row.retrieved_memories_json or [],
        "proposed_action": row.proposed_action_json,
        "human_decision": row.human_decision_json,
        "final_response": row.final_response or "",
        "error_message": row.error_message,
        "iteration_count": row.iteration_count,
        "metadata": row.metadata_json or {},
        "created_at": _iso(row.created_at),
        "updated_at": _iso(row.updated_at),
    }


def _serialize_escalation(row: EscalationQueueRecord) -> dict[str, Any]:
    return {
        "id": row.id,
        "thread_id": row.thread_id,
        "status": row.status,
        "original_task": row.original_task,
        "confidence_score": row.confidence_score,
        "risk_level": row.risk_level,
        "escalation_reason": row.escalation_reason,
        "proposed_action": row.proposed_action_json,
        "reasoning_summary": row.reasoning_summary,
        "decision": row.decision_json,
        "reviewer": row.reviewer,
        "created_at": _iso(row.created_at),
        "resolved_at": _iso(row.resolved_at),
    }


def _serialize_audit(row: AuditLogRecord) -> dict[str, Any]:
    return {
        "id": row.id,
        "thread_id": row.thread_id,
        "actor": row.actor,
        "action": row.action,
        "risk_level": row.risk_level,
        "decision": row.decision,
        "confidence_score": row.confidence_score,
        "details": row.details_json or {},
        "created_at": _iso(row.created_at),
    }


def _serialize_event(row: WorkflowEventRecord) -> dict[str, Any]:
    return {
        "id": row.id,
        "thread_id": row.thread_id,
        "node": row.node,
        "event_type": row.event_type,
        "summary": row.summary,
        "payload": row.payload_json or {},
        "created_at": _iso(row.created_at),
    }
