"""LangGraph 1.x WorkflowState and Pydantic structured output schemas."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

RouteTarget = Literal["researcher", "executor", "reviewer", "human_gate", "FINISH"]
RiskLevel = Literal["low", "medium", "high", "critical"]
DecisionType = Literal["approved", "edited", "rejected"]


class PlanStep(BaseModel):
    """Single step in the Supervisor's execution plan."""

    index: int = Field(ge=0)
    owner: Literal["researcher", "executor", "reviewer", "human_gate", "finalize"]
    objective: str = Field(min_length=3, max_length=300)
    status: Literal["pending", "in_progress", "done", "skipped"] = "pending"


class SupervisorDecision(BaseModel):
    """Structured routing & planning decision returned by the Supervisor node."""

    plan: list[PlanStep] = Field(min_length=1, max_length=8)
    current_step: int = Field(default=0, ge=0)
    next_node: RouteTarget
    confidence_score: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=3, max_length=500)


class ProposedAction(BaseModel):
    """Concrete tool/action proposal produced by the Executor node."""

    tool_name: str = Field(min_length=2, max_length=100)
    target: str = Field(default="internal", max_length=200)
    args: dict[str, Any] = Field(default_factory=dict)
    risk_level: RiskLevel = "low"
    high_risk: bool = False
    summary: str = Field(min_length=3, max_length=500)
    reasoning: str = Field(default="", max_length=800)


class ReviewAssessment(BaseModel):
    """Structured quality & safety assessment produced by the Reviewer node."""

    passed: bool = True
    confidence_score: float = Field(ge=0.0, le=1.0)
    requires_human: bool = False
    escalation_reason: str | None = None
    notes: str = Field(min_length=3, max_length=600)


class HumanDecision(BaseModel):
    """Validated human-in-the-loop resolution returned via Command(resume=...)."""

    decision: DecisionType
    feedback: str = ""
    edited_args: dict[str, Any] | None = None
    reviewer: str = "operator"


class WorkflowState(TypedDict):
    """Durable, serializable state passed across all LangGraph nodes."""

    messages: Annotated[list[BaseMessage], add_messages]
    thread_id: str
    original_task: str
    plan: list[dict[str, Any]]
    current_step: int
    agent_outputs: dict[str, Any]
    retrieved_memories: list[dict[str, Any]]
    confidence_score: float
    requires_human: bool
    escalation_reason: str | None
    proposed_action: dict[str, Any] | None
    human_decision: dict[str, Any] | None
    final_response: str
    # Orchestration & telemetry metadata
    next_node: str
    iteration_count: int
    max_iterations: int
    provider: str
    model: str | None
    trace: list[dict[str, Any]]


def create_initial_state(
    *,
    thread_id: str,
    original_task: str,
    provider: str = "mock",
    model: str | None = None,
    max_iterations: int = 8,
) -> WorkflowState:
    """Create a well-typed initial WorkflowState for a new graph execution."""
    return {
        "messages": [],
        "thread_id": thread_id,
        "original_task": original_task,
        "plan": [],
        "current_step": 0,
        "agent_outputs": {},
        "retrieved_memories": [],
        "confidence_score": 0.5,
        "requires_human": False,
        "escalation_reason": None,
        "proposed_action": None,
        "human_decision": None,
        "final_response": "",
        "next_node": "supervisor",
        "iteration_count": 0,
        "max_iterations": max_iterations,
        "provider": provider,
        "model": model,
        "trace": [],
    }
