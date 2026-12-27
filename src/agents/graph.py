"""Compiled LangGraph 1.x StateGraph builder and high-level run/resume helpers."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.agents.nodes import EventSink, WorkflowNodes
from src.agents.state import WorkflowState, create_initial_state
from src.config import Settings, get_settings
from src.db.chroma import MemoryStore
from src.db.models import AppRepository
from src.llm import LLMRouter


def _route_from_supervisor(state: WorkflowState) -> str:
    """Conditional edge routing out of the Supervisor node."""
    target = state.get("next_node", "FINISH")
    if target == "researcher":
        return "researcher"
    if target == "executor":
        return "executor"
    if target == "reviewer":
        return "reviewer"
    if target == "human_gate":
        return "human_gate"
    return "finalize_and_store"


def _route_from_executor(state: WorkflowState) -> str:
    """Enforce direct HITL pause after executor if action is high-risk or low-confidence."""
    if state.get("requires_human"):
        return "human_gate"
    return "supervisor"


def _route_from_reviewer(state: WorkflowState) -> str:
    """Enforce HITL pause if reviewer flags low confidence or policy risk."""
    if state.get("requires_human"):
        return "human_gate"
    return "supervisor"


def build_graph(
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    settings: Settings | None = None,
    llm_router: LLMRouter | None = None,
    memory_store: MemoryStore | None = None,
    repository: AppRepository | None = None,
    event_sink: EventSink | None = None,
) -> Any:
    """Construct and compile the Sentinel Agents multi-agent StateGraph."""
    nodes = WorkflowNodes(
        settings=settings,
        llm_router=llm_router,
        memory_store=memory_store,
        repository=repository,
        event_sink=event_sink,
    )

    builder = StateGraph(WorkflowState)
    builder.add_node("memory_retriever", nodes.memory_retriever)
    builder.add_node("supervisor", nodes.supervisor)
    builder.add_node("researcher", nodes.researcher)
    builder.add_node("executor", nodes.executor)
    builder.add_node("reviewer", nodes.reviewer)
    builder.add_node("human_gate", nodes.human_gate)
    builder.add_node("finalize_and_store", nodes.finalize_and_store)

    builder.add_edge(START, "memory_retriever")
    builder.add_edge("memory_retriever", "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        _route_from_supervisor,
        {
            "researcher": "researcher",
            "executor": "executor",
            "reviewer": "reviewer",
            "human_gate": "human_gate",
            "finalize_and_store": "finalize_and_store",
        },
    )
    builder.add_edge("researcher", "supervisor")
    builder.add_conditional_edges(
        "executor",
        _route_from_executor,
        {
            "human_gate": "human_gate",
            "supervisor": "supervisor",
        },
    )
    builder.add_conditional_edges(
        "reviewer",
        _route_from_reviewer,
        {
            "human_gate": "human_gate",
            "supervisor": "supervisor",
        },
    )
    builder.add_edge("human_gate", "finalize_and_store")
    builder.add_edge("finalize_and_store", END)

    return builder.compile(checkpointer=checkpointer)


def _extract_interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    """Extract interrupt value emitted by LangGraph 1.x interrupt(payload)."""
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    value = getattr(first, "value", first)
    return value if isinstance(value, dict) else {"value": value}


def execute_workflow(
    *,
    graph: Any,
    thread_id: str,
    original_task: str,
    provider: str = "mock",
    model: str | None = None,
    settings: Settings | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run a new workflow thread with bounded recursion_limit.

    Returns (final_or_paused_state, interrupt_payload_or_none).
    """
    cfg = settings or get_settings()
    initial = create_initial_state(
        thread_id=thread_id,
        original_task=original_task,
        provider=provider,
        model=model,
        max_iterations=cfg.max_iterations,
    )
    run_config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": cfg.graph_recursion_limit,
    }
    result = graph.invoke(initial, config=run_config)
    interrupt_payload = _extract_interrupt_payload(result)
    return result, interrupt_payload


def resume_workflow(
    *,
    graph: Any,
    thread_id: str,
    human_decision: dict[str, Any],
    settings: Settings | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Resume a paused HITL workflow using LangGraph Command(resume=...)."""
    cfg = settings or get_settings()
    run_config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": cfg.graph_recursion_limit,
    }
    result = graph.invoke(Command(resume=human_decision), config=run_config)
    interrupt_payload = _extract_interrupt_payload(result)
    return result, interrupt_payload
