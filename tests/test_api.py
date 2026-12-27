"""FastAPI TestClient integration tests covering REST, HITL queue, SSE, memories, and audits."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_and_initial_metrics(api_client: TestClient) -> None:
    health = api_client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["mock_llm"] is True
    assert body["components"]["database"] == "ok"
    assert body["components"]["chromadb"] == "ok"

    metrics = api_client.get("/api/v1/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["total_runs"] == 0
    assert metrics.json()["total_memories"] >= 4


def test_autonomous_workflow_and_sse_stream(api_client: TestClient) -> None:
    create_resp = api_client.post(
        "/api/v1/workflows",
        json={
            "thread_id": "wf-api-auto",
            "task": "Calculate 100 * 1.25 and summarize SLA policy.",
            "provider": "mock",
        },
    )
    assert create_resp.status_code == 202
    assert create_resp.json()["status"] == "completed"

    # Duplicate thread_id must return 409 Conflict.
    dup_resp = api_client.post(
        "/api/v1/workflows",
        json={"thread_id": "wf-api-auto", "task": "Duplicate attempt"},
    )
    assert dup_resp.status_code == 409

    detail = api_client.get("/api/v1/workflows/wf-api-auto")
    assert detail.status_code == 200
    data = detail.json()
    assert data["status"] == "completed"
    assert len(data["events"]) >= 4
    assert data["agent_outputs"]["researcher"]["calculation"]["result"] == 125

    with api_client.stream("GET", "/api/v1/workflows/wf-api-auto/stream") as stream:
        assert stream.status_code == 200
        raw_text = "".join(stream.iter_text())
    assert "event: trace" in raw_text
    assert "event: complete" in raw_text

    audits = api_client.get("/api/v1/audit-logs", params={"thread_id": "wf-api-auto"})
    assert audits.status_code == 200
    assert len(audits.json()) == 1
    assert audits.json()[0]["decision"] == "auto_completed"


def test_hitl_escalation_queue_edit_and_reject_flows(api_client: TestClient) -> None:
    # 1. Create high-risk workflow -> pauses in awaiting_human & enters escalation_queue.
    create_resp = api_client.post(
        "/api/v1/workflows",
        json={
            "thread_id": "wf-api-hitl",
            "task": "Issue a refund for a duplicate enterprise billing charge.",
        },
    )
    assert create_resp.status_code == 202
    assert create_resp.json()["status"] == "awaiting_human"

    queue = api_client.get("/api/v1/escalations", params={"status": "pending"})
    assert queue.status_code == 200
    items = queue.json()
    assert len(items) == 1
    assert items[0]["thread_id"] == "wf-api-hitl"
    assert items[0]["risk_level"] == "high"

    # 2. Operator chooses Edit & Approve.
    decide = api_client.post(
        "/api/v1/escalations/wf-api-hitl/decision",
        json={
            "decision": "edited",
            "edited_args": {"amount_usd": 150.0},
            "feedback": "Adjusted to pro-rated amount.",
            "reviewer": "ops-lead",
        },
    )
    assert decide.status_code == 202
    assert decide.json()["status"] == "completed"

    # 3. Duplicate decision returns 409 Conflict.
    dup_decide = api_client.post(
        "/api/v1/escalations/wf-api-hitl/decision",
        json={"decision": "approved", "reviewer": "ops-lead"},
    )
    assert dup_decide.status_code == 409

    # 4. Pending queue is now empty and run reflects edited_and_approved.
    assert api_client.get("/api/v1/escalations", params={"status": "pending"}).json() == []
    run_detail = api_client.get("/api/v1/workflows/wf-api-hitl").json()
    assert run_detail["status"] == "completed"
    assert run_detail["proposed_action"]["args"]["amount_usd"] == 150.0

    # 5. Rejection flow sets workflow status to rejected.
    api_client.post(
        "/api/v1/workflows",
        json={
            "thread_id": "wf-api-reject",
            "task": "Delete legacy customer records immediately.",
        },
    )
    rej = api_client.post(
        "/api/v1/escalations/wf-api-reject/decision",
        json={
            "decision": "rejected",
            "feedback": "Retention hold is active.",
            "reviewer": "sec-lead",
        },
    )
    assert rej.status_code == 202
    assert rej.json()["status"] == "rejected"


def test_memory_explorer_rest_endpoints(api_client: TestClient) -> None:
    created = api_client.post(
        "/api/v1/memories",
        json={
            "content": "Custom SLA: EU banking tenants require 10-minute Sev-1 acknowledgement.",
            "memory_type": "reference",
            "metadata": {"category": "compliance", "risk_level": "high"},
        },
    )
    assert created.status_code == 201
    mem_id = created.json()["id"]

    search = api_client.get(
        "/api/v1/memories",
        params={"q": "EU banking SLA acknowledgement", "memory_type": "reference"},
    )
    assert search.status_code == 200
    assert search.json()[0]["id"] == mem_id

    delete_resp = api_client.delete(f"/api/v1/memories/{mem_id}")
    assert delete_resp.status_code == 204
    assert api_client.delete(f"/api/v1/memories/{mem_id}").status_code == 404
