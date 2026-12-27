"""LangGraph 1.x node implementations for the Sentinel Agents workflow."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt

from src.agents.state import (
    HumanDecision,
    PlanStep,
    ReviewAssessment,
    SupervisorDecision,
    WorkflowState,
)
from src.agents.tools import (
    draft_action_payload,
    execute_sandboxed_action,
    lookup_external_api,
    safe_calculate,
    search_knowledge_base,
)
from src.config import Settings, get_settings
from src.db.chroma import MemoryStore
from src.db.models import AppRepository
from src.llm import (
    LLMRouter,
    extract_math_expression,
    is_high_risk_task,
    is_low_confidence_task,
)

logger = logging.getLogger(__name__)

EventSink = Callable[[str, str, str, str, dict[str, Any]], None]


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _trace_entry(
    node: str, event_type: str, summary: str, details: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "node": node,
        "event_type": event_type,
        "summary": summary,
        "details": details or {},
        "timestamp": _now_iso(),
    }


def _select_mock_action(task: str, research: dict[str, Any]) -> dict[str, Any]:
    """Deterministically build a realistic ProposedAction matching the user's request."""
    lowered = task.lower()
    api_data = research.get("api_lookup") or {}

    if any(k in lowered for k in ("refund", "billing", "charge", "payout", "wire", "transfer")):
        amount = float(api_data.get("amount_usd", 249.0))
        return draft_action_payload(
            tool_name="issue_refund",
            target="billing-api",
            summary=f"Issue refund of ${amount:.2f} after duplicate charge verification.",
            args={
                "account_id": "acct-ent-884",
                "amount_usd": amount,
                "currency": "USD",
                "reason": "duplicate_charge",
            },
            reasoning="Refund exceeds $100 autonomous policy limit (KB-101); requires human approval.",
        ).model_dump()

    if any(
        k in lowered for k in ("rollback", "deploy", "production", "prod", "incident", "outage")
    ):
        return draft_action_payload(
            tool_name="execute_rollback",
            target=str(api_data.get("service_name", "checkout-gateway")),
            summary="Rollback production service from v2.4.1 to previous stable v2.3.9.",
            args={
                "service": api_data.get("service_name", "checkout-gateway"),
                "from_version": api_data.get("last_deploy", "v2.4.1"),
                "to_version": api_data.get("previous_stable", "v2.3.9"),
                "severity": api_data.get("severity", "SEV-1"),
            },
            reasoning="Production rollback impacts live traffic and violates autonomous execution policy (KB-102).",
        ).model_dump()

    if any(k in lowered for k in ("delete", "purge", "drop", "terminate", "revoke")):
        return draft_action_payload(
            tool_name="delete_records",
            target="customer-data-store",
            summary="Execute requested destructive record/access cleanup action.",
            args={"scope": "requested_target", "dry_run": False, "backup_verified": True},
            reasoning="Destructive actions are classified critical risk under KB-103 and require HITL approval.",
        ).model_dump()

    if any(k in lowered for k in ("email", "notify", "ticket", "jira")):
        return draft_action_payload(
            tool_name="send_external_email",
            target="customer-ops-list",
            summary="Send drafted incident/operations notification to stakeholders.",
            args={
                "recipient": "stakeholders@example.com",
                "subject": "Operations Update",
                "body": task[:240],
            },
            reasoning="Outbound stakeholder communication requires operator review per KB-104.",
        ).model_dump()

    calc = research.get("calculation")
    if calc:
        return draft_action_payload(
            tool_name="record_calculation",
            target="internal-analytics",
            summary=f"Record verified calculation: {calc['expression']} = {calc['result']}.",
            args=calc,
            reasoning="Pure deterministic AST calculation carries low operational risk.",
        ).model_dump()

    return draft_action_payload(
        tool_name="publish_summary",
        target="internal-knowledge-hub",
        summary="Publish verified operational research summary.",
        args={"topic": task[:120], "kb_refs": [item["id"] for item in research.get("kb_hits", [])]},
        reasoning="Read-only research synthesis is low-risk and safe for autonomous completion.",
    ).model_dump()


class WorkflowNodes:
    """Dependency-injected LangGraph node handlers."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm_router: LLMRouter | None = None,
        memory_store: MemoryStore | None = None,
        repository: AppRepository | None = None,
        event_sink: EventSink | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm_router or LLMRouter(self.settings)
        self.memory_store = memory_store
        self.repository = repository
        self.event_sink = event_sink

    def _emit(
        self,
        thread_id: str,
        node: str,
        event_type: str,
        summary: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = _trace_entry(node, event_type, summary, details)
        if self.event_sink is not None:
            try:
                self.event_sink(thread_id, node, event_type, summary, details or {})
            except Exception as exc:
                logger.warning("Event sink failed for %s/%s: %s", thread_id, node, exc)
        return entry

    # ------------------------------------------------------------------
    # Node 1: memory_retriever
    # ------------------------------------------------------------------
    def memory_retriever(self, state: WorkflowState) -> dict[str, Any]:
        """Query ChromaDB semantic memory for relevant context before planning."""
        thread_id = state["thread_id"]
        task = state["original_task"]
        memories: list[dict[str, Any]] = []

        if self.memory_store is not None:
            memories = self.memory_store.search_memories(
                query=task,
                top_k=self.settings.memory_top_k,
            )

        summary = f"Retrieved {len(memories)} semantic memories from ChromaDB."
        entry = self._emit(
            thread_id,
            "memory_retriever",
            "memory_retrieved",
            summary,
            {"count": len(memories), "memory_ids": [m["id"] for m in memories]},
        )

        return {
            "retrieved_memories": memories,
            "trace": [*state.get("trace", []), entry],
            "messages": [
                HumanMessage(content=task),
                AIMessage(content=f"[memory_retriever] {summary}"),
            ],
        }

    # ------------------------------------------------------------------
    # Node 2: supervisor (Planner & Bounded Router)
    # ------------------------------------------------------------------
    def supervisor(self, state: WorkflowState) -> dict[str, Any]:
        """Generate/update structured plan and route to the next worker with bounded loops."""
        thread_id = state["thread_id"]
        task = state["original_task"]
        iteration = int(state.get("iteration_count", 0)) + 1
        max_iter = int(state.get("max_iterations", self.settings.max_iterations))
        outputs = state.get("agent_outputs", {})
        trace = list(state.get("trace", []))

        # Hard loop guard before invoking the LLM so runaway cycles cannot occur.
        if iteration > max_iter:
            next_target = "human_gate" if state.get("requires_human") else "FINISH"
            summary = (
                f"Supervisor loop cap reached ({iteration - 1}/{max_iter}); "
                f"forcing transition to {next_target}."
            )
            entry = self._emit(
                thread_id,
                "supervisor",
                "loop_cap_triggered",
                summary,
                {
                    "iteration_count": iteration - 1,
                    "max_iterations": max_iter,
                    "next_node": next_target,
                },
            )
            return {
                "iteration_count": iteration - 1,
                "next_node": next_target,
                "escalation_reason": state.get("escalation_reason")
                or (summary if next_target == "human_gate" else None),
                "trace": [*trace, entry],
                "messages": [AIMessage(content=f"[supervisor] {summary}")],
            }

        def _mock_decision() -> SupervisorDecision:
            force_loop = "__FORCE_LOOP__" in task
            has_research = "researcher" in outputs
            has_executor = "executor" in outputs
            has_reviewer = "reviewer" in outputs

            if force_loop:
                next_node = "researcher"
                step_idx = 0
                confidence = 0.78
                rationale = "Force-loop test directive keeps routing to researcher until bounded cap triggers."
            elif not has_research:
                next_node = "researcher"
                step_idx = 0
                confidence = 0.85
                rationale = (
                    "Gather knowledge-base policies, calculations, and sandbox API facts first."
                )
            elif not has_executor:
                next_node = "executor"
                step_idx = 1
                confidence = float(state.get("confidence_score", 0.82))
                rationale = "Research complete; prepare structured action payload and assess risk."
            elif state.get("requires_human"):
                next_node = "human_gate"
                step_idx = 3
                confidence = float(state.get("confidence_score", 0.55))
                rationale = "Escalation condition active; pause at human_gate for operator review."
            elif not has_reviewer:
                next_node = "reviewer"
                step_idx = 2
                confidence = float(state.get("confidence_score", 0.86))
                rationale = "Review drafted output against policy and confidence thresholds."
            else:
                next_node = "FINISH"
                step_idx = 3
                confidence = float(state.get("confidence_score", 0.90))
                rationale = (
                    "All specialized steps completed and passed checks; proceed to finalize."
                )

            plan = [
                PlanStep(
                    index=0,
                    owner="researcher",
                    objective="Search policies, memories, and sandbox data sources.",
                    status="done"
                    if has_research and not force_loop
                    else ("in_progress" if next_node == "researcher" else "pending"),
                ),
                PlanStep(
                    index=1,
                    owner="executor",
                    objective="Draft concrete action payload and evaluate risk level.",
                    status="done"
                    if has_executor
                    else ("in_progress" if next_node == "executor" else "pending"),
                ),
                PlanStep(
                    index=2,
                    owner="reviewer",
                    objective="Validate quality, policy compliance, and confidence score.",
                    status="done"
                    if has_reviewer
                    else ("in_progress" if next_node == "reviewer" else "pending"),
                ),
                PlanStep(
                    index=3,
                    owner="human_gate" if state.get("requires_human") else "finalize",
                    objective="Obtain human approval if escalated, then persist outcome & memory.",
                    status="in_progress" if next_node in ("human_gate", "FINISH") else "pending",
                ),
            ]
            return SupervisorDecision(
                plan=plan,
                current_step=step_idx,
                next_node=next_node,  # type: ignore[arg-type]
                confidence_score=confidence,
                rationale=rationale,
            )

        mem_context = json.dumps(
            [
                {"id": m.get("id"), "content": m.get("content", "")[:220]}
                for m in state.get("retrieved_memories", [])
            ],
            indent=2,
        )
        prompt_messages = [
            SystemMessage(
                content=(
                    "You are the Supervisor orchestrating a multi-agent workflow. "
                    "Choose the single next node from: researcher, executor, reviewer, human_gate, FINISH. "
                    "Always run researcher before executor, then reviewer before FINISH. "
                    "Route immediately to human_gate if requires_human is true or confidence < "
                    f"{self.settings.confidence_threshold:.2f}."
                )
            ),
            HumanMessage(
                content=(
                    f"Task: {task}\n"
                    f"Iteration: {iteration}/{max_iter}\n"
                    f"Completed agent keys: {sorted(outputs.keys())}\n"
                    f"requires_human: {state.get('requires_human')}\n"
                    f"current confidence: {state.get('confidence_score')}\n"
                    f"Retrieved memories:\n{mem_context}"
                )
            ),
        ]

        decision, provider_used, model_used = self.llm.invoke_structured(
            prompt_messages,
            SupervisorDecision,
            provider=state.get("provider"),
            model=state.get("model"),
            fallback_factory=_mock_decision,
        )

        # Enforce safety invariant even if a live LLM ignores requires_human.
        effective_next = decision.next_node
        if state.get("requires_human") and effective_next == "FINISH":
            effective_next = "human_gate"

        summary = (
            f"Iteration {iteration}/{max_iter}: routed to '{effective_next}' "
            f"(confidence={decision.confidence_score:.2f}). {decision.rationale}"
        )
        entry = self._emit(
            thread_id,
            "supervisor",
            "routing_decision",
            summary,
            {
                "iteration_count": iteration,
                "next_node": effective_next,
                "confidence_score": decision.confidence_score,
                "provider": provider_used,
                "model": model_used,
            },
        )

        return {
            "plan": [step.model_dump() for step in decision.plan],
            "current_step": decision.current_step,
            "next_node": effective_next,
            "iteration_count": iteration,
            "confidence_score": decision.confidence_score,
            "provider": provider_used,
            "model": model_used,
            "trace": [*trace, entry],
            "messages": [AIMessage(content=f"[supervisor] {summary}")],
        }

    # ------------------------------------------------------------------
    # Node 3: researcher
    # ------------------------------------------------------------------
    def researcher(self, state: WorkflowState) -> dict[str, Any]:
        """Execute safe research tools and capture grounded findings in state."""
        thread_id = state["thread_id"]
        task = state["original_task"]
        lowered = task.lower()

        kb_hits = search_knowledge_base(task, limit=3)
        api_lookup: dict[str, Any] | None = None
        if any(k in lowered for k in ("refund", "billing", "charge", "invoice")):
            api_lookup = lookup_external_api("billing", thread_id)
        elif any(
            k in lowered for k in ("incident", "outage", "rollback", "latency", "deploy", "prod")
        ):
            api_lookup = lookup_external_api("incident", thread_id)
        else:
            api_lookup = lookup_external_api("directory", thread_id)

        calculation: dict[str, Any] | None = None
        expr = extract_math_expression(task)
        if expr:
            try:
                calculation = safe_calculate(expr)
            except ValueError as exc:
                calculation = {"expression": expr, "error": str(exc)}

        confidence = 0.52 if is_low_confidence_task(task) else 0.88
        findings_lines = [f"- {hit['id']} ({hit['title']}): {hit['summary']}" for hit in kb_hits]
        if api_lookup:
            findings_lines.append(
                f"- API Lookup [{api_lookup['service']}]: {json.dumps(api_lookup)}"
            )
        if calculation:
            findings_lines.append(f"- Calculator: {json.dumps(calculation)}")

        def _mock_summary() -> str:
            return "\n".join(findings_lines)

        summary_text, provider_used, model_used = self.llm.invoke_text(
            [
                SystemMessage(content="Summarize the research findings concisely with citations."),
                HumanMessage(
                    content=f"Task: {task}\n\nTool outputs:\n" + "\n".join(findings_lines)
                ),
            ],
            provider=state.get("provider"),
            model=state.get("model"),
            fallback_factory=_mock_summary,
        )

        research_output = {
            "summary": summary_text,
            "kb_hits": kb_hits,
            "api_lookup": api_lookup,
            "calculation": calculation,
            "tool_calls": [
                {"tool": "search_knowledge_base", "hits": len(kb_hits)},
                {"tool": "lookup_external_api", "service": api_lookup["service"]},
                *(
                    []
                    if calculation is None
                    else [{"tool": "safe_calculate", "result": calculation}]
                ),
            ],
        }

        updated_outputs = {**state.get("agent_outputs", {}), "researcher": research_output}
        trace_summary = (
            f"Research completed with {len(kb_hits)} KB hits"
            + (
                f", calc={calculation.get('result')}"
                if calculation and "result" in calculation
                else ""
            )
            + f" (confidence={confidence:.2f})."
        )
        entry = self._emit(
            thread_id,
            "researcher",
            "tool_execution",
            trace_summary,
            {
                "tool_calls": research_output["tool_calls"],
                "confidence_score": confidence,
                "provider": provider_used,
                "model": model_used,
            },
        )

        return {
            "agent_outputs": updated_outputs,
            "confidence_score": confidence,
            "trace": [*state.get("trace", []), entry],
            "messages": [AIMessage(content=f"[researcher] {trace_summary}")],
        }

    # ------------------------------------------------------------------
    # Node 4: executor
    # ------------------------------------------------------------------
    def executor(self, state: WorkflowState) -> dict[str, Any]:
        """Prepare concrete action payload and escalate if high-risk or low confidence."""
        thread_id = state["thread_id"]
        task = state["original_task"]
        research = state.get("agent_outputs", {}).get("researcher", {})
        current_conf = float(state.get("confidence_score", 0.85))
        if is_low_confidence_task(task):
            current_conf = min(current_conf, 0.52)

        def _mock_action() -> dict[str, Any]:
            return _select_mock_action(task, research)

        action_dict = _mock_action()
        if not self.settings.mock_llm and state.get("provider") != "mock":
            from src.agents.state import ProposedAction

            try:
                proposed_obj, _, _ = self.llm.invoke_structured(
                    [
                        SystemMessage(
                            content=(
                                "Propose the single concrete action needed to fulfill the user's request. "
                                "Tag high_risk=true for refunds, deletions, production changes, rollbacks, "
                                "or external emails/notifications."
                            )
                        ),
                        HumanMessage(
                            content=(
                                f"Task: {task}\n"
                                f"Research: {json.dumps(research, default=str)[:1200]}"
                            )
                        ),
                    ],
                    ProposedAction,
                    provider=state.get("provider"),
                    model=state.get("model"),
                    fallback_factory=lambda: ProposedAction.model_validate(_mock_action()),
                )
                action_dict = draft_action_payload(
                    tool_name=proposed_obj.tool_name,
                    target=proposed_obj.target,
                    summary=proposed_obj.summary,
                    args=proposed_obj.args,
                    reasoning=proposed_obj.reasoning,
                ).model_dump()
            except Exception as exc:
                logger.warning("Executor fell back to deterministic policy action: %s", exc)

        # Force high-risk classification if task text itself specifies destructive/prod action.
        if is_high_risk_task(task) and not action_dict.get("high_risk"):
            action_dict["high_risk"] = True
            action_dict["risk_level"] = "high"

        threshold = self.settings.confidence_threshold
        reasons: list[str] = []
        if action_dict.get("high_risk"):
            reasons.append(
                f"High-risk action '{action_dict.get('tool_name')}' "
                f"(risk_level={action_dict.get('risk_level')}) requires human approval."
            )
        if current_conf < threshold:
            reasons.append(
                f"Confidence score {current_conf:.2f} is below policy threshold {threshold:.2f}."
            )

        requires_human = bool(reasons)
        escalation_reason = " ".join(reasons) if reasons else None

        executor_output = {
            "proposed_action": action_dict,
            "requires_human": requires_human,
            "escalation_reason": escalation_reason,
            "confidence_score": current_conf,
        }
        updated_outputs = {**state.get("agent_outputs", {}), "executor": executor_output}
        trace_summary = (
            f"Prepared action '{action_dict.get('tool_name')}' "
            f"(risk={action_dict.get('risk_level')}, high_risk={action_dict.get('high_risk')}, "
            f"confidence={current_conf:.2f})."
            + (" Escalating to human_gate." if requires_human else " Ready for reviewer.")
        )
        entry = self._emit(
            thread_id,
            "executor",
            "action_proposed",
            trace_summary,
            {
                "proposed_action": action_dict,
                "requires_human": requires_human,
                "escalation_reason": escalation_reason,
                "confidence_score": current_conf,
            },
        )

        return {
            "proposed_action": action_dict,
            "requires_human": requires_human,
            "escalation_reason": escalation_reason,
            "confidence_score": current_conf,
            "agent_outputs": updated_outputs,
            "trace": [*state.get("trace", []), entry],
            "messages": [AIMessage(content=f"[executor] {trace_summary}")],
        }

    # ------------------------------------------------------------------
    # Node 5: reviewer
    # ------------------------------------------------------------------
    def reviewer(self, state: WorkflowState) -> dict[str, Any]:
        """Audit proposed action and research grounding before finalizing."""
        thread_id = state["thread_id"]
        threshold = self.settings.confidence_threshold
        current_conf = float(state.get("confidence_score", 0.85))
        proposed = state.get("proposed_action") or {}

        def _mock_review() -> ReviewAssessment:
            needs_human = bool(proposed.get("high_risk")) or current_conf < threshold
            notes = (
                "Escalated for human verification due to risk/confidence policy."
                if needs_human
                else "Output verified against local knowledge base policies and confidence threshold."
            )
            return ReviewAssessment(
                passed=not needs_human,
                confidence_score=min(0.95, current_conf + (0.03 if not needs_human else 0.0)),
                requires_human=needs_human,
                escalation_reason=(
                    f"Reviewer flagged run (confidence={current_conf:.2f} < {threshold:.2f})."
                    if needs_human
                    else None
                ),
                notes=notes,
            )

        assessment, provider_used, model_used = self.llm.invoke_structured(
            [
                SystemMessage(
                    content=(
                        "Review the proposed workflow output for safety, factual grounding, "
                        f"and policy compliance. Threshold={threshold:.2f}."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Task: {state['original_task']}\n"
                        f"Proposed action: {json.dumps(proposed)}\n"
                        f"Confidence: {current_conf:.2f}"
                    )
                ),
            ],
            ReviewAssessment,
            provider=state.get("provider"),
            model=state.get("model"),
            fallback_factory=_mock_review,
        )

        requires_human = state.get("requires_human", False) or assessment.requires_human
        escalation_reason = state.get("escalation_reason") or assessment.escalation_reason
        updated_outputs = {
            **state.get("agent_outputs", {}),
            "reviewer": assessment.model_dump(),
        }
        trace_summary = (
            f"Reviewer passed={assessment.passed} "
            f"(confidence={assessment.confidence_score:.2f}): {assessment.notes}"
        )
        entry = self._emit(
            thread_id,
            "reviewer",
            "review_completed",
            trace_summary,
            {
                "passed": assessment.passed,
                "confidence_score": assessment.confidence_score,
                "requires_human": requires_human,
                "provider": provider_used,
                "model": model_used,
            },
        )

        return {
            "confidence_score": assessment.confidence_score,
            "requires_human": requires_human,
            "escalation_reason": escalation_reason,
            "agent_outputs": updated_outputs,
            "trace": [*state.get("trace", []), entry],
            "messages": [AIMessage(content=f"[reviewer] {trace_summary}")],
        }

    # ------------------------------------------------------------------
    # Node 6: human_gate (STRICTLY IDEMPOTENT before interrupt())
    # ------------------------------------------------------------------
    def human_gate(self, state: WorkflowState) -> dict[str, Any]:
        """Pause workflow via LangGraph interrupt() and persist state in PostgreSQL.

        IMPORTANT: Everything above interrupt() is strictly pure & idempotent because
        LangGraph re-runs this node from the top when Command(resume=...) is invoked.
        No DB writes, Chroma writes, event emissions, or external calls happen here.
        """
        proposed = state.get("proposed_action") or {}
        researcher_summary = ""
        researcher_out = state.get("agent_outputs", {}).get("researcher")
        if isinstance(researcher_out, dict):
            researcher_summary = str(researcher_out.get("summary", ""))[:600]

        payload: dict[str, Any] = {
            "thread_id": state["thread_id"],
            "original_task": state["original_task"],
            "confidence_score": float(state.get("confidence_score", 0.0)),
            "risk_level": str(proposed.get("risk_level", "medium")),
            "escalation_reason": state.get("escalation_reason")
            or "Operator review required by policy.",
            "proposed_action": proposed,
            "reasoning_summary": proposed.get("reasoning") or researcher_summary,
            "plan": state.get("plan", []),
        }

        # Execution suspends here and resumes with the payload passed to Command(resume=...).
        raw_decision = interrupt(payload)
        validated = HumanDecision.model_validate(raw_decision).model_dump()

        decision_label = validated["decision"]
        feedback = validated.get("feedback", "")
        msg = f"[human_gate] Human decision received: {decision_label}"
        if feedback:
            msg += f" — {feedback}"

        return {
            "human_decision": validated,
            "requires_human": False,
            "trace": [
                *state.get("trace", []),
                _trace_entry(
                    "human_gate",
                    "human_decision",
                    msg,
                    {"decision": decision_label, "reviewer": validated.get("reviewer", "operator")},
                ),
            ],
            "messages": [AIMessage(content=msg)],
        }

    # ------------------------------------------------------------------
    # Node 7: finalize_and_store (All post-approval side effects live here)
    # ------------------------------------------------------------------
    def finalize_and_store(self, state: WorkflowState) -> dict[str, Any]:
        """Execute approved action (or honor rejection), store Chroma memory & PG audit log."""
        thread_id = state["thread_id"]
        task = state["original_task"]
        proposed = dict(state.get("proposed_action") or {})
        human_decision = state.get("human_decision")
        confidence = float(state.get("confidence_score", 0.0))
        risk_level = str(proposed.get("risk_level", "low"))
        execution_receipt: dict[str, Any] | None = None

        if human_decision:
            decision_type = str(human_decision.get("decision", "rejected"))
            feedback = str(human_decision.get("feedback", "")).strip()
            reviewer = str(human_decision.get("reviewer", "operator"))

            if decision_type == "approved":
                execution_receipt = execute_sandboxed_action(proposed)
                audit_decision = "approved"
                final_response = (
                    f"Action APPROVED by {reviewer} and executed.\n"
                    f"- Action: {proposed.get('tool_name')} ({proposed.get('target')})\n"
                    f"- Receipt ID: {execution_receipt['receipt_id']}\n"
                    f"- Summary: {proposed.get('summary')}\n"
                    f"- Confidence: {confidence:.2f}"
                )
                if feedback:
                    final_response += f"\n- Reviewer Feedback: {feedback}"

            elif decision_type == "edited":
                merged_args = {
                    **(proposed.get("args") or {}),
                    **(human_decision.get("edited_args") or {}),
                }
                edited_action = {**proposed, "args": merged_args}
                execution_receipt = execute_sandboxed_action(edited_action)
                proposed = edited_action
                audit_decision = "edited_and_approved"
                final_response = (
                    f"Action EDITED & APPROVED by {reviewer} and executed.\n"
                    f"- Action: {edited_action.get('tool_name')} ({edited_action.get('target')})\n"
                    f"- Executed Args: {json.dumps(merged_args)}\n"
                    f"- Receipt ID: {execution_receipt['receipt_id']}\n"
                    f"- Confidence: {confidence:.2f}"
                )
                if feedback:
                    final_response += f"\n- Reviewer Feedback: {feedback}"

            else:
                audit_decision = "rejected"
                final_response = (
                    f"Action REJECTED by {reviewer}. No side effects were executed.\n"
                    f"- Blocked Action: {proposed.get('tool_name', 'none')}\n"
                    f"- Feedback: {feedback or 'No additional feedback provided.'}\n"
                    f"- Confidence: {confidence:.2f}"
                )
            actor = reviewer
        else:
            if proposed and not proposed.get("high_risk"):
                execution_receipt = execute_sandboxed_action(proposed)
            audit_decision = "auto_completed"
            actor = "sentinel-supervisor"
            researcher_summary = ""
            r_out = state.get("agent_outputs", {}).get("researcher")
            if isinstance(r_out, dict):
                researcher_summary = str(r_out.get("summary", ""))
            final_response = (
                f"Workflow completed autonomously (confidence={confidence:.2f}).\n"
                f"- Action: {proposed.get('summary', 'Research summary generated.')}\n"
                + (
                    f"- Receipt ID: {execution_receipt['receipt_id']}\n"
                    if execution_receipt
                    else ""
                )
                + (f"\nFindings:\n{researcher_summary}" if researcher_summary else "")
            )

        # Side effect 1: Persist concise resolution back to ChromaDB long-term memory.
        memory_id: str | None = None
        if self.memory_store is not None:
            memory_content = (
                f"Task: {task[:220]} | Outcome: {audit_decision} | "
                f"Action: {proposed.get('tool_name', 'none')} | "
                f"Risk: {risk_level} | Confidence: {confidence:.2f} | "
                f"Summary: {final_response[:260]}"
            )
            saved = self.memory_store.add_memory(
                content=memory_content,
                memory_type="resolution",
                metadata={
                    "thread_id": thread_id,
                    "outcome": audit_decision,
                    "risk_level": risk_level,
                    "provider": state.get("provider", "mock"),
                    "confidence_score": round(confidence, 3),
                },
            )
            memory_id = saved["id"]

        # Side effect 2: Append immutable compliance record to PostgreSQL audit_logs.
        if self.repository is not None:
            self.repository.append_audit_log(
                thread_id=thread_id,
                actor=actor,
                action=str(proposed.get("tool_name", "finalize_workflow")),
                risk_level=risk_level,
                decision=audit_decision,
                confidence_score=confidence,
                details={
                    "execution_receipt": execution_receipt,
                    "human_decision": human_decision,
                    "memory_id": memory_id,
                    "original_task": task[:300],
                },
            )

        completed_plan = [{**step, "status": "done"} for step in state.get("plan", [])]
        updated_outputs = {
            **state.get("agent_outputs", {}),
            "finalizer": {
                "outcome": audit_decision,
                "execution_receipt": execution_receipt,
                "memory_id": memory_id,
            },
        }
        entry = self._emit(
            thread_id,
            "finalize_and_store",
            "workflow_finalized",
            f"Finalized with outcome '{audit_decision}' (memory_id={memory_id}).",
            {"outcome": audit_decision, "memory_id": memory_id, "receipt": execution_receipt},
        )

        return {
            "plan": completed_plan,
            "current_step": len(completed_plan),
            "proposed_action": proposed or None,
            "agent_outputs": updated_outputs,
            "final_response": final_response,
            "trace": [*state.get("trace", []), entry],
            "messages": [AIMessage(content=f"[finalize_and_store] {final_response}")],
        }
