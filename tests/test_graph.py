"""Tests for LangGraph routing, bounded loops, safe tools, and HITL interrupt/resume."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.graph import build_graph, execute_workflow, resume_workflow
from src.agents.tools import safe_calculate
from src.config import Settings
from src.db.chroma import MemoryStore
from src.db.postgres import PostgresManager


def test_autonomous_low_risk_workflow_completes(
    test_settings: Settings,
    pg_manager: PostgresManager,
    memory_store: MemoryStore,
) -> None:
    initial_memories = memory_store.count()
    graph = build_graph(
        checkpointer=pg_manager.checkpointer,
        settings=test_settings,
        memory_store=memory_store,
        repository=pg_manager.repository,
    )

    state, interrupt_payload = execute_workflow(
        graph=graph,
        thread_id="wf-auto-001",
        original_task="Summarize our dual-layer memory architecture and SLA documentation.",
        settings=test_settings,
    )

    assert interrupt_payload is None
    assert state["requires_human"] is False
    assert state["confidence_score"] >= test_settings.confidence_threshold
    assert "researcher" in state["agent_outputs"]
    assert "executor" in state["agent_outputs"]
    assert "reviewer" in state["agent_outputs"]
    assert "finalizer" in state["agent_outputs"]
    assert "autonomously" in state["final_response"].lower()
    assert memory_store.count() == initial_memories + 1

    audits = pg_manager.repository.list_audit_logs(thread_id="wf-auto-001")
    assert len(audits) == 1
    assert audits[0]["decision"] == "auto_completed"


def test_safe_calculate_tool_and_injection_guards() -> None:
    assert safe_calculate("250 * 1.18 + 45")["result"] == 340
    assert safe_calculate("round(10 / 3, 2)")["result"] == 3.33
    assert safe_calculate("max(12, 40) - abs(-5)")["result"] == 35

    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo pwned')")
    with pytest.raises(ValueError):
        safe_calculate("10 / 0")
    with pytest.raises(ValueError):
        safe_calculate("2 ** 1000")


def test_supervisor_loop_cap_prevents_infinite_cycles(
    test_settings: Settings,
    pg_manager: PostgresManager,
    memory_store: MemoryStore,
) -> None:
    events: list[tuple[str, str]] = []

    def _sink(tid: str, node: str, event_type: str, summary: str, payload: dict) -> None:
        events.append((node, event_type))

    graph = build_graph(
        checkpointer=pg_manager.checkpointer,
        settings=test_settings,
        memory_store=memory_store,
        repository=pg_manager.repository,
        event_sink=_sink,
    )

    state, interrupt_payload = execute_workflow(
        graph=graph,
        thread_id="wf-loop-001",
        original_task="__FORCE_LOOP__ keep checking documentation repeatedly",
        settings=test_settings,
    )

    assert interrupt_payload is None
    assert state["iteration_count"] == test_settings.max_iterations
    assert ("supervisor", "loop_cap_triggered") in events
    assert state["final_response"] != ""


def test_high_risk_workflow_interrupt_and_approve_across_restart(
    test_settings: Settings,
    pg_manager: PostgresManager,
    memory_store: MemoryStore,
) -> None:
    shared_checkpointer = InMemorySaver()
    initial_memories = memory_store.count()

    # Worker instance #1 executes until human_gate pauses via interrupt().
    graph_worker_1 = build_graph(
        checkpointer=shared_checkpointer,
        settings=test_settings,
        memory_store=memory_store,
        repository=pg_manager.repository,
    )
    paused_state, interrupt_payload = execute_workflow(
        graph=graph_worker_1,
        thread_id="wf-hitl-approve",
        original_task="Issue a refund for a duplicate enterprise billing charge.",
        settings=test_settings,
    )

    assert interrupt_payload is not None
    assert interrupt_payload["proposed_action"]["high_risk"] is True
    assert interrupt_payload["proposed_action"]["tool_name"] == "issue_refund"
    # Verify NO side effects executed prior to human approval (idempotency invariant).
    assert pg_manager.repository.list_audit_logs(thread_id="wf-hitl-approve") == []
    assert memory_store.count() == initial_memories
    assert paused_state["final_response"] == ""

    # Simulate worker restart: construct brand-new compiled graph sharing only checkpointer.
    graph_worker_2 = build_graph(
        checkpointer=shared_checkpointer,
        settings=test_settings,
        memory_store=memory_store,
        repository=pg_manager.repository,
    )
    resumed_state, second_interrupt = resume_workflow(
        graph=graph_worker_2,
        thread_id="wf-hitl-approve",
        human_decision={
            "decision": "approved",
            "feedback": "Verified duplicate invoice #9012.",
            "reviewer": "alice-ops",
        },
        settings=test_settings,
    )

    assert second_interrupt is None
    assert "APPROVED by alice-ops" in resumed_state["final_response"]
    assert "Receipt ID: ACT-" in resumed_state["final_response"]
    assert memory_store.count() == initial_memories + 1

    audits = pg_manager.repository.list_audit_logs(thread_id="wf-hitl-approve")
    assert len(audits) == 1
    assert audits[0]["decision"] == "approved"
    assert audits[0]["actor"] == "alice-ops"


def test_hitl_edit_and_approve_merges_edited_args(
    test_settings: Settings,
    pg_manager: PostgresManager,
    memory_store: MemoryStore,
) -> None:
    graph = build_graph(
        checkpointer=pg_manager.checkpointer,
        settings=test_settings,
        memory_store=memory_store,
        repository=pg_manager.repository,
    )
    _, interrupt_payload = execute_workflow(
        graph=graph,
        thread_id="wf-hitl-edit",
        original_task="Issue a refund for a duplicate charge on account acct-ent-884.",
        settings=test_settings,
    )
    assert interrupt_payload is not None

    resumed_state, _ = resume_workflow(
        graph=graph,
        thread_id="wf-hitl-edit",
        human_decision={
            "decision": "edited",
            "edited_args": {"amount_usd": 100.0},
            "feedback": "Capped refund to policy credit amount.",
            "reviewer": "bob-finance",
        },
        settings=test_settings,
    )

    assert "EDITED & APPROVED by bob-finance" in resumed_state["final_response"]
    assert resumed_state["proposed_action"]["args"]["amount_usd"] == 100.0
    receipt = resumed_state["agent_outputs"]["finalizer"]["execution_receipt"]
    assert receipt["executed_args"]["amount_usd"] == 100.0

    audits = pg_manager.repository.list_audit_logs(thread_id="wf-hitl-edit")
    assert len(audits) == 1
    assert audits[0]["decision"] == "edited_and_approved"


def test_hitl_reject_skips_execution_and_records_feedback(
    test_settings: Settings,
    pg_manager: PostgresManager,
    memory_store: MemoryStore,
) -> None:
    graph = build_graph(
        checkpointer=pg_manager.checkpointer,
        settings=test_settings,
        memory_store=memory_store,
        repository=pg_manager.repository,
    )
    _, interrupt_payload = execute_workflow(
        graph=graph,
        thread_id="wf-hitl-reject",
        original_task="Rollback production checkout-gateway immediately.",
        settings=test_settings,
    )
    assert interrupt_payload is not None
    assert interrupt_payload["proposed_action"]["tool_name"] == "execute_rollback"

    resumed_state, _ = resume_workflow(
        graph=graph,
        thread_id="wf-hitl-reject",
        human_decision={
            "decision": "rejected",
            "feedback": "Traffic recovered automatically; hold rollback.",
            "reviewer": "carol-sre",
        },
        settings=test_settings,
    )

    assert "REJECTED by carol-sre" in resumed_state["final_response"]
    assert "Traffic recovered automatically" in resumed_state["final_response"]
    assert resumed_state["agent_outputs"]["finalizer"]["execution_receipt"] is None

    audits = pg_manager.repository.list_audit_logs(thread_id="wf-hitl-reject")
    assert len(audits) == 1
    assert audits[0]["decision"] == "rejected"


def test_low_confidence_task_escalates_even_without_high_risk_action(
    test_settings: Settings,
    pg_manager: PostgresManager,
    memory_store: MemoryStore,
) -> None:
    graph = build_graph(
        checkpointer=pg_manager.checkpointer,
        settings=test_settings,
        memory_store=memory_store,
        repository=pg_manager.repository,
    )
    _, interrupt_payload = execute_workflow(
        graph=graph,
        thread_id="wf-low-conf",
        original_task="Provide an ambiguous estimate with contradictory signals for Q4 capacity.",
        settings=test_settings,
    )

    assert interrupt_payload is not None
    assert interrupt_payload["confidence_score"] < test_settings.confidence_threshold
    assert "below policy threshold" in interrupt_payload["escalation_reason"].lower()
