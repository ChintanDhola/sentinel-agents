"""Pydantic v2 request and response schemas for the Sentinel Agents FastAPI layer."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    environment: str
    mock_llm: bool
    execution_mode: str
    components: dict[str, str]


class WorkflowCreateRequest(BaseModel):
    task: str = Field(min_length=3, max_length=4000, description="User request to execute.")
    provider: Literal["openai", "anthropic", "mock"] | None = Field(
        default=None,
        description="LLM provider override (defaults to server configuration).",
    )
    model: str | None = Field(
        default=None,
        max_length=128,
        description="Optional model override (e.g. gpt-4o-mini, gpt-4o, claude-3-5-sonnet).",
    )
    thread_id: str | None = Field(
        default=None,
        min_length=3,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$",
        description="Optional custom thread_id for idempotent tracing.",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class WorkflowAcceptedResponse(BaseModel):
    thread_id: str
    task_id: str | None = None
    status: str
    provider: str
    model: str | None = None
    stream_url: str
    detail_url: str


class WorkflowEventSchema(BaseModel):
    id: int
    thread_id: str
    node: str
    event_type: str
    summary: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None


class WorkflowRunResponse(BaseModel):
    thread_id: str
    task_id: str | None = None
    original_task: str
    status: str
    provider: str
    model: str | None = None
    confidence_score: float = 0.0
    requires_human: bool = False
    escalation_reason: str | None = None
    plan: list[dict[str, Any]] = Field(default_factory=list)
    agent_outputs: dict[str, Any] = Field(default_factory=dict)
    retrieved_memories: list[dict[str, Any]] = Field(default_factory=list)
    proposed_action: dict[str, Any] | None = None
    human_decision: dict[str, Any] | None = None
    final_response: str = ""
    error_message: str | None = None
    iteration_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None
    updated_at: str | None = None
    events: list[WorkflowEventSchema] = Field(default_factory=list)


class EscalationItemResponse(BaseModel):
    id: int
    thread_id: str
    status: str
    original_task: str
    confidence_score: float
    risk_level: str
    escalation_reason: str
    proposed_action: dict[str, Any] | None = None
    reasoning_summary: str = ""
    decision: dict[str, Any] | None = None
    reviewer: str | None = None
    created_at: str | None = None
    resolved_at: str | None = None


class HumanDecisionRequest(BaseModel):
    decision: Literal["approved", "edited", "rejected"]
    feedback: str = Field(default="", max_length=2000)
    edited_args: dict[str, Any] | None = None
    reviewer: str = Field(default="operator", min_length=1, max_length=128)


class HumanDecisionAcceptedResponse(BaseModel):
    thread_id: str
    task_id: str | None = None
    status: str
    decision: str
    reviewer: str


class MemoryCreateRequest(BaseModel):
    content: str = Field(min_length=5, max_length=4000)
    memory_type: Literal["reference", "resolution", "preference", "note"] = "reference"
    metadata: dict[str, Any] = Field(default_factory=dict)
    memory_id: str | None = Field(default=None, max_length=128)


class MemoryItemResponse(BaseModel):
    id: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None
    distance: float | None = None


class AuditLogResponse(BaseModel):
    id: int
    thread_id: str
    actor: str
    action: str
    risk_level: str
    decision: str
    confidence_score: float
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None


class MetricsResponse(BaseModel):
    total_runs: int
    awaiting_human: int
    completed_runs: int
    rejected_runs: int
    failed_runs: int
    pending_escalations: int
    audit_logs: int
    total_memories: int
