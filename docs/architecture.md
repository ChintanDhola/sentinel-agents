# Architecture Deep Dive — Sentinel Agents

`sentinel-agents` is a supervised multi-agent workflow engine engineered for **reliability, durability, auditability, and human safety**. Unlike stateless single-agent prototypes, every transition is persisted, every loop is bounded, and every high-risk or low-confidence action pauses deterministically for human sign-off.

---

## 1. End-to-End State Machine (LangGraph 1.x)

```mermaid
stateDiagram-v2
    [*] --> memory_retriever
    memory_retriever --> supervisor
    supervisor --> researcher: next_node == "researcher"
    supervisor --> executor: next_node == "executor"
    supervisor --> reviewer: next_node == "reviewer"
    supervisor --> human_gate: next_node == "human_gate"
    supervisor --> finalize_and_store: next_node == "FINISH" / loop cap

    researcher --> supervisor
    executor --> human_gate: high_risk or confidence < threshold
    executor --> supervisor: low-risk & confident
    reviewer --> human_gate: requires_human or confidence < threshold
    reviewer --> supervisor: passed

    human_gate --> finalize_and_store: Command(resume=HumanDecision)
    finalize_and_store --> [*]
```

### Guardrails
1. **Supervisor Bounded Loops:** `supervisor` tracks `iteration_count` against `MAX_ITERATIONS` (default `8`). Once exceeded, routing forces a transition to `human_gate` (if flagged) or `finalize_and_store`.
2. **LangGraph `recursion_limit`:** Every invocation passes `recursion_limit = GRAPH_RECURSION_LIMIT` (default `25`) as an independent engine-level safety net.
3. **Policy-Enforced Escalation:** Even if a live LLM supervisor attempts to skip escalation, conditional edges directly out of `executor` and `reviewer` inspect `requires_human`, `high_risk`, and `CONFIDENCE_THRESHOLD` (`0.70`) and route straight to `human_gate`.

---

## 2. Dual-Layer Memory Architecture

| Layer | Technology | Responsibility | Persistence Model |
| :--- | :--- | :--- | :--- |
| **Short-Term / Thread State** | **PostgreSQL 17** (`langgraph-checkpoint-postgres` 3.x) | Durable LangGraph checkpoints, pending interrupt frames, exact replay cursor per `thread_id`. | Connection pool configured with `autocommit=True` and `row_factory=dict_row`, `.setup()` executed on boot. |
| **Relational Application Store** | **PostgreSQL 17** (SQLAlchemy 2.x) | Operational tables: `workflow_runs`, `escalation_queue`, `workflow_events`, `audit_logs`. | ACID transactions, indexed by `thread_id`, `status`, and timestamp. |
| **Semantic Long-Term Memory** | **ChromaDB** (`http` / `persistent` / `ephemeral`) | Stores reference policies, operator preferences, and concise past workflow resolutions with scalar metadata filtering (`memory_type`, `risk_level`, `thread_id`, `outcome`). | Cosine similarity space with client-computed embeddings (`local` deterministic 384-d vectors by default, or `openai` `text-embedding-3-small`). |

### Why Client-Computed Embeddings?
In ChromaDB 1.x server mode (`chromadb/chroma:latest`), attaching a custom Python `EmbeddingFunction` object to a collection can serialize a class name into the Rust server metadata, causing registry mismatches across separate API/worker containers. By setting `embedding_function=None` and passing client-computed vectors explicitly on `.upsert()` and `.query()`:
- API, Celery workers, and unit tests behave identically across `HttpClient`, `PersistentClient`, and `EphemeralClient`.
- Offline CI and fresh Docker demos run instantaneously without downloading external ONNX weights.

---

## 3. True Human-in-the-Loop (HITL) Interrupt & Resume

```mermaid
sequenceDiagram
    participant UI as Streamlit UI
    participant API as FastAPI
    participant Q as Redis / Celery Worker
    participant LG as LangGraph StateGraph
    participant PG as PostgreSQL 17
    participant DB as ChromaDB

    UI->>API: POST /api/v1/workflows
    API->>PG: INSERT workflow_runs (status=pending)
    API->>Q: Enqueue run_workflow_task
    API-->>UI: 202 Accepted (thread_id, stream_url)

    Q->>LG: invoke(initial_state, thread_id, recursion_limit)
    LG->>DB: memory_retriever queries relevant context
    LG->>LG: supervisor -> researcher -> executor (high_risk=True)
    LG->>LG: human_gate calls interrupt(payload)
    LG->>PG: Persist paused checkpoint (PostgresSaver)
    Q->>PG: UPSERT escalation_queue + status=awaiting_human
    API-->>UI: SSE event=complete (status=awaiting_human)

    Note over Q,PG: Worker may restart freely — full state survives in PostgreSQL.

    UI->>API: POST /api/v1/escalations/{thread_id}/decision
    API->>Q: Enqueue resume_workflow_task
    Q->>LG: invoke(Command(resume=decision), thread_id)
    LG->>PG: Load paused checkpoint
    LG->>LG: Replay human_gate (pure/idempotent above interrupt!)
    LG->>LG: finalize_and_store executes approved/edited action (or honors rejection)
    LG->>DB: Upsert resolution memory
    LG->>PG: INSERT audit_logs
    Q->>PG: Resolve escalation_queue + status=completed/rejected
```

### Critical Idempotency Guarantee
LangGraph re-runs the interrupted node (`human_gate`) **from line 1** when resumed via `Command(resume=...)`. Therefore:
- Everything before `interrupt(payload)` inside `human_gate` is strictly pure dict construction (zero database inserts, zero ChromaDB writes, zero emails/webhooks, zero event emissions).
- The orchestration wrapper writes the `escalation_queue` entry upon receiving `__interrupt__`.
- All post-approval side effects (action execution, ChromaDB memory persistence, PostgreSQL `audit_logs` write) live exclusively in the downstream `finalize_and_store` node.

---

## 4. Asynchronous Execution & Live SSE Streaming

- **Broker & Backend:** Redis 7 with AOF persistence + Celery 5 (`task_acks_late=True`, `worker_prefetch_multiplier=1`).
- **Transient Retries:** Background tasks automatically retry on `ConnectionError` and `TimeoutError` with exponential backoff (`max_retries=2`).
- **Live Progress (`GET /api/v1/workflows/{thread_id}/stream`):** FastAPI exposes a Server-Sent Events stream reading monotonically ordered `workflow_events` rows from PostgreSQL with `Last-Event-ID` cursor resumption. Because events are persisted instead of ephemeral pub/sub messages, late-joining browsers and reconnecting tabs never miss earlier agent traces.

---

## 5. LLM Provider Abstraction

`src/llm.py` provides `LLMRouter` supporting:
- **OpenAI:** `gpt-4o-mini` (default), `gpt-4o`
- **Anthropic:** `claude-3-5-sonnet` (`claude-3-5-sonnet-20241022`), `claude-3-haiku` (`claude-3-haiku-20240307`)
- **Automatic Fallback:** Attempts requested provider first, falls back to the secondary configured live provider on API/network failure, and optionally to `mock` only if `ALLOW_MOCK_FALLBACK=true`.
- **Deterministic `MOCK_LLM=true`:** Drives CI, unit tests, and zero-key interactive demos with realistic multi-agent routing, AST math calls, risk classification, low-confidence escalations, and loop-cap verification.
