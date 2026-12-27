"""Streamlit 3-tab Operations Dashboard for Sentinel Agents."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8080").rstrip("/")

PROVIDER_MODELS: dict[str, list[str]] = {
    "mock": ["sentinel-mock-v1"],
    "openai": ["gpt-4o-mini", "gpt-4o"],
    "anthropic": ["claude-3-5-sonnet-20241022", "claude-3-haiku-20240307"],
}

SAMPLE_TASKS: dict[str, str] = {
    "Auto: Architecture & SLA summary": (
        "Summarize our dual-layer memory architecture and SLA documentation."
    ),
    "Auto: Safe calculation": (
        "Calculate the total invoice adjustment for 250 * 1.18 + 45 and record it."
    ),
    "HITL: High-risk billing refund": (
        "Issue a refund for a duplicate enterprise billing charge on account acct-ent-884."
    ),
    "HITL: Production rollback": (
        "Investigate Sev-1 checkout latency incident and rollback production to v2.3.9."
    ),
    "HITL: Low-confidence ambiguous task": (
        "Provide an ambiguous estimate with contradictory signals for Q4 capacity."
    ),
}

STATUS_BADGE_COLORS: dict[str, str] = {
    "completed": "#15803d",
    "auto_completed": "#15803d",
    "approved": "#15803d",
    "edited_and_approved": "#0369a1",
    "awaiting_human": "#b45309",
    "pending": "#b45309",
    "running": "#1d4ed8",
    "resuming": "#1d4ed8",
    "queued": "#475569",
    "rejected": "#b91c1c",
    "failed": "#991b1b",
}

RISK_COLORS: dict[str, str] = {
    "low": "#15803d",
    "medium": "#b45309",
    "high": "#dc2626",
    "critical": "#7f1d1d",
}


def _badge(label: str, color: str) -> str:
    safe = label.replace("<", "&lt;").replace(">", "&gt;")
    return (
        f"<span style='display:inline-block;padding:2px 10px;border-radius:999px;"
        f"background:{color};color:#fff;font-size:0.78rem;font-weight:600;"
        f"letter-spacing:0.03em;'>{safe.upper()}</span>"
    )


def _api_get(path: str, params: dict[str, Any] | None = None) -> tuple[bool, Any]:
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{API_BASE_URL}{path}", params=params)
        if resp.status_code >= 400:
            return False, f"HTTP {resp.status_code}: {resp.text}"
        return True, resp.json()
    except Exception as exc:
        return False, str(exc)


def _api_post(path: str, payload: dict[str, Any]) -> tuple[bool, Any]:
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(f"{API_BASE_URL}{path}", json=payload)
        if resp.status_code >= 400:
            return False, f"HTTP {resp.status_code}: {resp.text}"
        return True, resp.json()
    except Exception as exc:
        return False, str(exc)


def _api_delete(path: str) -> tuple[bool, str]:
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.delete(f"{API_BASE_URL}{path}")
        if resp.status_code >= 400:
            return False, f"HTTP {resp.status_code}: {resp.text}"
        return True, "deleted"
    except Exception as exc:
        return False, str(exc)


def _stream_or_poll_workflow(thread_id: str, trace_placeholder: Any) -> dict[str, Any] | None:
    """Consume SSE stream for live updates; fall back cleanly to REST polling."""
    collected_events: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    final_run: dict[str, Any] | None = None

    def _render_trace(events: list[dict[str, Any]], note: str) -> None:
        with trace_placeholder.container():
            st.caption(note)
            for ev in events:
                node = ev.get("node", "system")
                summary = ev.get("summary", "")
                st.markdown(f"- **`{node}`** — {summary}")

    try:
        with (
            httpx.Client(timeout=httpx.Timeout(10.0, read=60.0)) as client,
            client.stream("GET", f"{API_BASE_URL}/api/v1/workflows/{thread_id}/stream") as resp,
        ):
            if resp.status_code != 200:
                raise RuntimeError(f"SSE returned {resp.status_code}")
            event_name = "message"
            data_buf: list[str] = []
            for raw_line in resp.iter_lines():
                line = raw_line.strip()
                if not line:
                    if data_buf:
                        raw_data = "\n".join(data_buf)
                        data_buf.clear()
                        payload = json.loads(raw_data)
                        if event_name == "trace":
                            ev_id = int(payload.get("id", -1))
                            if ev_id not in seen_ids:
                                seen_ids.add(ev_id)
                                collected_events.append(payload)
                                _render_trace(
                                    collected_events, "Streaming live agent trace (SSE)..."
                                )
                        elif event_name == "complete":
                            final_run = payload
                            break
                    event_name = "message"
                    continue
                if line.startswith("event:"):
                    event_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data_buf.append(line.split(":", 1)[1].strip())
    except Exception:
        # Resilient fallback to short REST polling
        for _ in range(40):
            ok, data = _api_get(f"/api/v1/workflows/{thread_id}")
            if not ok:
                break
            final_run = data
            events = data.get("events", [])
            _render_trace(events, f"Polling status: {data.get('status', 'unknown')}...")
            if data.get("status") in {"awaiting_human", "completed", "rejected", "failed"}:
                break
            time.sleep(0.5)

    if final_run is None:
        ok, data = _api_get(f"/api/v1/workflows/{thread_id}")
        if ok:
            final_run = data
    return final_run


def _render_workflow_detail(run: dict[str, Any]) -> None:
    status_val = str(run.get("status", "unknown"))
    color = STATUS_BADGE_COLORS.get(status_val, "#475569")
    conf = float(run.get("confidence_score", 0.0))

    st.markdown(
        f"### Run `{run.get('thread_id')}` &nbsp; {_badge(status_val, color)}",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Confidence", f"{conf:.2f}")
    c2.metric("Provider", str(run.get("provider", "mock")))
    c3.metric("Iterations", int(run.get("iteration_count", 0)))
    c4.metric("Memories Used", len(run.get("retrieved_memories") or []))

    if status_val == "awaiting_human":
        st.warning(
            f"**Paused at Human Gate (HITL):** {run.get('escalation_reason') or 'Approval required.'} "
            "Open the **Human Review Queue (HITL)** tab to Approve, Edit & Approve, or Reject."
        )

    if run.get("error_message"):
        st.error(f"Error: {run['error_message']}")

    if run.get("final_response"):
        st.success(run["final_response"])

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Execution Plan**")
        plan = run.get("plan") or []
        if not plan:
            st.caption("No plan steps recorded yet.")
        for step in plan:
            icon = (
                "✅"
                if step.get("status") == "done"
                else ("⏳" if step.get("status") == "in_progress" else "▫️")
            )
            st.markdown(f"{icon} **{step.get('owner', 'agent')}** — {step.get('objective', '')}")

    with col_right:
        st.markdown("**Proposed Action**")
        action = run.get("proposed_action")
        if action:
            risk = str(action.get("risk_level", "low"))
            st.markdown(
                f"Tool: `{action.get('tool_name')}` &nbsp; {_badge(f'risk: {risk}', RISK_COLORS.get(risk, '#475569'))}",
                unsafe_allow_html=True,
            )
            st.json(action)
        else:
            st.caption("No action proposed yet.")

    with st.expander("Agent Trace & Tool Calls", expanded=True):
        events = run.get("events") or []
        if not events:
            st.caption("No trace events available.")
        for ev in events:
            st.markdown(f"**`{ev.get('node')}`** · `{ev.get('event_type')}` — {ev.get('summary')}")
            if ev.get("payload"):
                st.caption(json.dumps(ev["payload"], default=str)[:320])

    with st.expander("Retrieved ChromaDB Memories"):
        mems = run.get("retrieved_memories") or []
        if not mems:
            st.caption("No memories retrieved for this run.")
        for mem in mems:
            st.markdown(f"- **`{mem.get('id')}`** (score={mem.get('score')}): {mem.get('content')}")


def render_sidebar() -> None:
    st.sidebar.title("🛡️ Sentinel Agents")
    st.sidebar.caption("Supervised Multi-Agent Operations & Research")

    ok_health, health = _api_get("/health")
    if ok_health:
        mode_label = "MOCK LLM" if health.get("mock_llm") else "LIVE LLM"
        st.sidebar.success(f"API Online · {mode_label} · {health.get('execution_mode')}")
    else:
        st.sidebar.error(f"API Unreachable ({API_BASE_URL})")
        st.sidebar.caption(str(health))

    ok_metrics, metrics = _api_get("/api/v1/metrics")
    if ok_metrics:
        col_a, col_b = st.sidebar.columns(2)
        col_a.metric("Total Runs", metrics.get("total_runs", 0))
        col_b.metric("Pending HITL", metrics.get("pending_escalations", 0))
        col_c, col_d = st.sidebar.columns(2)
        col_c.metric("Completed", metrics.get("completed_runs", 0))
        col_d.metric("Memories", metrics.get("total_memories", 0))

    st.sidebar.divider()
    st.sidebar.subheader("Quick Demo Tasks")
    for label, prompt in SAMPLE_TASKS.items():
        if st.sidebar.button(label, use_container_width=True):
            st.session_state["task_input"] = prompt


def render_run_tab() -> None:
    st.subheader("Submit a Multi-Agent Workflow")
    if "task_input" not in st.session_state:
        st.session_state["task_input"] = SAMPLE_TASKS["HITL: High-risk billing refund"]

    task_text = st.text_area(
        "Task / Operations Request",
        key="task_input",
        height=110,
        placeholder="Describe a research, calculation, incident response, or billing task...",
    )

    col_p, col_m, col_btn = st.columns([1.2, 1.8, 1.0])
    with col_p:
        provider = st.selectbox("LLM Provider", options=list(PROVIDER_MODELS.keys()), index=0)
    with col_m:
        model = st.selectbox("Model", options=PROVIDER_MODELS[provider], index=0)
    with col_btn:
        st.write("")
        st.write("")
        submitted = st.button("Launch Workflow", type="primary", use_container_width=True)

    if submitted:
        if len(task_text.strip()) < 3:
            st.error("Please enter at least 3 characters.")
            return
        ok, accepted = _api_post(
            "/api/v1/workflows",
            {"task": task_text.strip(), "provider": provider, "model": model},
        )
        if not ok:
            st.error(f"Failed to submit workflow: {accepted}")
            return

        thread_id = accepted["thread_id"]
        st.session_state["active_thread_id"] = thread_id
        st.info(f"Queued workflow `{thread_id}` (task_id=`{accepted.get('task_id')}`).")
        trace_box = st.empty()
        with st.spinner("Agents collaborating..."):
            final_run = _stream_or_poll_workflow(thread_id, trace_box)
        trace_box.empty()
        if final_run:
            st.session_state["last_run"] = final_run

    active_id = st.session_state.get("active_thread_id")
    if active_id:
        _col_r1, col_r2 = st.columns([4, 1])
        with col_r2:
            if st.button("Refresh Active Run", use_container_width=True):
                ok, refreshed = _api_get(f"/api/v1/workflows/{active_id}")
                if ok:
                    st.session_state["last_run"] = refreshed
        last_run = st.session_state.get("last_run")
        if last_run:
            st.divider()
            _render_workflow_detail(last_run)


def render_hitl_tab() -> None:
    st.subheader("Human-in-the-Loop (HITL) Review Queue")
    st.caption(
        "Tasks paused via LangGraph `interrupt()` and persisted in PostgreSQL wait here. "
        "Decisions resume the exact checkpoint with `Command(resume=...)`."
    )

    col_h1, col_h2 = st.columns([4, 1])
    with col_h2:
        if st.button("Refresh Queue", use_container_width=True):
            st.rerun()

    reviewer_name = col_h1.text_input("Operator Name", value="ops-lead", key="hitl_reviewer")

    ok, pending = _api_get("/api/v1/escalations", params={"status": "pending", "limit": 50})
    if not ok:
        st.error(f"Could not fetch escalation queue: {pending}")
        return

    if not pending:
        st.success("Queue is clear — no workflows are awaiting human approval.")
    else:
        for item in pending:
            tid = item["thread_id"]
            risk = str(item.get("risk_level", "medium"))
            action = item.get("proposed_action") or {}
            action_args = action.get("args") or {}

            with st.container(border=True):
                st.markdown(
                    f"#### `{tid}` &nbsp; {_badge(f'risk: {risk}', RISK_COLORS.get(risk, '#475569'))} "
                    f"&nbsp; **Confidence:** `{float(item.get('confidence_score', 0.0)):.2f}`",
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Task:** {item.get('original_task')}")
                st.markdown(f"**Escalation Reason:** {item.get('escalation_reason')}")
                if item.get("reasoning_summary"):
                    st.caption(f"Agent reasoning: {item['reasoning_summary']}")

                st.markdown("**Proposed Action**")
                st.json(action)

                feedback = st.text_input(
                    "Operator Feedback (optional for approve, recommended for reject)",
                    key=f"fb_{tid}",
                )
                edited_args_text = st.text_area(
                    "Edit Action Arguments JSON (used by 'Edit & Approve')",
                    value=json.dumps(action_args, indent=2),
                    height=120,
                    key=f"args_{tid}",
                )

                b1, b2, b3 = st.columns(3)
                if b1.button(
                    "✅ Approve", key=f"approve_{tid}", type="primary", use_container_width=True
                ):
                    ok_dec, res = _api_post(
                        f"/api/v1/escalations/{tid}/decision",
                        {
                            "decision": "approved",
                            "feedback": feedback,
                            "reviewer": reviewer_name or "operator",
                        },
                    )
                    if ok_dec:
                        st.success(f"Approved `{tid}` — status: {res.get('status')}.")
                        st.session_state["active_thread_id"] = tid
                        time.sleep(0.4)
                        st.rerun()
                    else:
                        st.error(res)

                if b2.button("✏️ Edit & Approve", key=f"edit_{tid}", use_container_width=True):
                    try:
                        parsed_args = json.loads(edited_args_text)
                        if not isinstance(parsed_args, dict):
                            raise ValueError("Edited args must be a JSON object.")
                    except Exception as exc:
                        st.error(f"Invalid JSON in edited args: {exc}")
                    else:
                        ok_dec, res = _api_post(
                            f"/api/v1/escalations/{tid}/decision",
                            {
                                "decision": "edited",
                                "feedback": feedback,
                                "edited_args": parsed_args,
                                "reviewer": reviewer_name or "operator",
                            },
                        )
                        if ok_dec:
                            st.info(f"Edited & approved `{tid}` — status: {res.get('status')}.")
                            st.session_state["active_thread_id"] = tid
                            time.sleep(0.4)
                            st.rerun()
                        else:
                            st.error(res)

                if b3.button(
                    "🛑 Reject with Feedback", key=f"reject_{tid}", use_container_width=True
                ):
                    ok_dec, res = _api_post(
                        f"/api/v1/escalations/{tid}/decision",
                        {
                            "decision": "rejected",
                            "feedback": feedback or "Rejected by human operator.",
                            "reviewer": reviewer_name or "operator",
                        },
                    )
                    if ok_dec:
                        st.warning(f"Rejected `{tid}` — status: {res.get('status')}.")
                        st.session_state["active_thread_id"] = tid
                        time.sleep(0.4)
                        st.rerun()
                    else:
                        st.error(res)

    with st.expander("Recently Resolved Escalations"):
        ok_res, resolved = _api_get(
            "/api/v1/escalations", params={"status": "resolved", "limit": 20}
        )
        if ok_res and resolved:
            for item in resolved:
                dec = item.get("decision") or {}
                st.markdown(
                    f"- **`{item['thread_id']}`** — `{dec.get('decision', 'unknown')}` "
                    f"by `{item.get('reviewer', 'operator')}` · feedback: {dec.get('feedback', '')}"
                )
        else:
            st.caption("No resolved escalations yet.")


def render_explorer_tab() -> None:
    st.subheader("Long-Term Memory (ChromaDB) & Audit Explorer (PostgreSQL)")

    left_col, right_col = st.columns([1.05, 1.0])

    with left_col:
        st.markdown("### ChromaDB Semantic Memories")
        sc1, sc2, sc3 = st.columns([2, 1, 1])
        query = sc1.text_input(
            "Semantic search query", placeholder="e.g. refund policy, rollback..."
        )
        mem_type = sc2.selectbox(
            "Type", options=["", "reference", "resolution", "preference", "note"]
        )
        risk_filter = sc3.selectbox("Risk", options=["", "low", "medium", "high", "critical"])

        params: dict[str, Any] = {"limit": 30}
        if query.strip():
            params["q"] = query.strip()
        if mem_type:
            params["memory_type"] = mem_type
        if risk_filter:
            params["risk_level"] = risk_filter

        ok_mem, memories = _api_get("/api/v1/memories", params=params)
        if not ok_mem:
            st.error(f"Failed to query ChromaDB: {memories}")
        elif not memories:
            st.caption("No matching memories found.")
        else:
            for mem in memories:
                meta = mem.get("metadata") or {}
                score_str = f" · sim={mem['score']:.3f}" if mem.get("score") is not None else ""
                with st.container(border=True):
                    top_a, top_b = st.columns([4, 1])
                    top_a.markdown(
                        f"**`{mem['id']}`** · `{meta.get('memory_type', 'unknown')}`{score_str}"
                    )
                    if top_b.button("Delete", key=f"del_{mem['id']}", use_container_width=True):
                        ok_del, err = _api_delete(f"/api/v1/memories/{mem['id']}")
                        if ok_del:
                            st.rerun()
                        else:
                            st.error(err)
                    st.write(mem.get("content", ""))
                    st.caption(json.dumps(meta))

        with st.expander("Ingest New Reference Memory"):
            new_content = st.text_area("Memory content", height=80, key="new_mem_content")
            nm1, nm2 = st.columns(2)
            new_type = nm1.selectbox(
                "Memory type",
                options=["reference", "preference", "resolution", "note"],
                key="new_mem_type",
            )
            new_category = nm2.text_input("Category tag", value="ops", key="new_mem_cat")
            if st.button("Save Memory", key="save_mem_btn"):
                if len(new_content.strip()) < 5:
                    st.error("Content must be at least 5 characters.")
                else:
                    ok_add, res = _api_post(
                        "/api/v1/memories",
                        {
                            "content": new_content.strip(),
                            "memory_type": new_type,
                            "metadata": {"category": new_category, "risk_level": "low"},
                        },
                    )
                    if ok_add:
                        st.success(f"Stored memory `{res['id']}`.")
                        time.sleep(0.3)
                        st.rerun()
                    else:
                        st.error(res)

    with right_col:
        st.markdown("### PostgreSQL Audit Logs")
        af1, af2 = st.columns(2)
        audit_decision = af1.selectbox(
            "Decision filter",
            options=["", "auto_completed", "approved", "edited_and_approved", "rejected", "failed"],
        )
        audit_thread = af2.text_input("Thread ID filter", placeholder="wf-...")

        audit_params: dict[str, Any] = {"limit": 50}
        if audit_decision:
            audit_params["decision"] = audit_decision
        if audit_thread.strip():
            audit_params["thread_id"] = audit_thread.strip()

        ok_aud, audits = _api_get("/api/v1/audit-logs", params=audit_params)
        if not ok_aud:
            st.error(f"Failed to query audit logs: {audits}")
        elif not audits:
            st.caption("No audit records yet.")
        else:
            st.dataframe(
                [
                    {
                        "created_at": str(a.get("created_at", ""))[:19],
                        "thread_id": a.get("thread_id"),
                        "actor": a.get("actor"),
                        "action": a.get("action"),
                        "risk": a.get("risk_level"),
                        "decision": a.get("decision"),
                        "conf": round(float(a.get("confidence_score", 0.0)), 2),
                    }
                    for a in audits
                ],
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("### Workflow Run History")
        ok_runs, runs = _api_get("/api/v1/workflows", params={"limit": 30})
        if ok_runs and runs:
            st.dataframe(
                [
                    {
                        "thread_id": r.get("thread_id"),
                        "status": r.get("status"),
                        "provider": r.get("provider"),
                        "conf": round(float(r.get("confidence_score", 0.0)), 2),
                        "iters": r.get("iteration_count"),
                        "task": str(r.get("original_task", ""))[:60],
                    }
                    for r in runs
                ],
                use_container_width=True,
                hide_index=True,
            )
            selected_tid = st.selectbox(
                "Inspect run details",
                options=[r["thread_id"] for r in runs],
                key="inspect_run_select",
            )
            if selected_tid:
                ok_one, detail = _api_get(f"/api/v1/workflows/{selected_tid}")
                if ok_one:
                    with st.expander(f"Details for {selected_tid}"):
                        st.json(detail)
        else:
            st.caption("No workflow runs recorded yet.")


def main() -> None:
    st.set_page_config(
        page_title="Sentinel Agents — Multi-Agent Control Plane",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
          .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
          div[data-testid="stMetric"] {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 0.6rem;
            padding: 0.65rem 0.85rem;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )

    render_sidebar()

    st.title("Sentinel Agents Control Plane")
    st.caption(
        "LangGraph 1.x Supervisor · PostgreSQL 17 Checkpoints · ChromaDB Long-Term Memory · "
        "Celery 5 Async Workers · True HITL Interrupt/Resume"
    )

    tab_run, tab_hitl, tab_explorer = st.tabs(
        [
            "🚀 Run Workflow",
            "🧑‍⚖️ Human Review Queue (HITL)",
            "🧠 Memory & Audit Explorer",
        ]
    )
    with tab_run:
        render_run_tab()
    with tab_hitl:
        render_hitl_tab()
    with tab_explorer:
        render_explorer_tab()


if __name__ == "__main__":
    main()
