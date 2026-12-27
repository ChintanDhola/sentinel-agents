# 🛡️ Sentinel Agents

**Production-ready Supervised Multi-Agent Operations & Research Workflow System** built with **LangGraph 1.x**, **PostgreSQL 17**, **ChromaDB**, **Redis 7**, **Celery 5**, **FastAPI**, and **Streamlit**.

[![CI](https://github.com/ChintanDhola/sentinel-agents/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ChintanDhola/sentinel-agents/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph 1.x](https://img.shields.io/badge/LangGraph-1.x-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![PostgreSQL 17](https://img.shields.io/badge/PostgreSQL-17-4169E1?logo=postgresql&logoColor=white)

Most AI agent repositories are fragile, synchronous single-agent demos. **Sentinel Agents** demonstrates real platform engineering:

- **Supervised Multi-Agent Orchestration** — Structured Pydantic routing with bounded supervisor iterations (`MAX_ITERATIONS`) and LangGraph `recursion_limit`.
- **Real Dual-Layer Memory** — PostgreSQL 17 (`langgraph-checkpoint-postgres` 3.x with `autocommit=True` & `dict_row`) for durable checkpoints + ChromaDB for semantic long-term memory with metadata filtering.
- **Asynchronous Execution** — Redis 7 + Celery 5 workers (`task_acks_late=True`, backoff retries) keep long-running graphs off the FastAPI request path, with live **SSE** progress streaming.
- **True Human-in-the-Loop (HITL)** — Uses LangGraph 1.x `interrupt()` and `Command(resume=...)` with strictly idempotent pre-interrupt node logic so operators can **Approve**, **Edit & Approve**, or **Reject with Feedback** — surviving worker restarts seamlessly.
- **Provider Abstraction & Zero-Key Demo Mode** — OpenAI (`gpt-4o-mini` / `gpt-4o`) and Anthropic (`claude-3-5-sonnet` / `claude-3-haiku`) with automatic fallback, plus deterministic `MOCK_LLM=true` mode out of the box for instant evaluation and CI.

---

## Architecture Overview
### UI Preview

#### 1. Multi-Agent Execution & Live Trace
![Run Workflow](docs/images/run-workflow.png)

#### 2. Human-in-the-Loop (HITL) Escalation Queue
![Human Review Queue](docs/images/hitl-queue.png)

#### 3. Long-Term Memory (ChromaDB) & Audit Logs (PostgreSQL)
![Memory & Audit Explorer](docs/images/memory-audit.png)

```mermaid
flowchart LR
    UI["Streamlit Dashboard\n(:8501)"] -->|REST + SSE| API["FastAPI Control Plane\n(:8080)"]
    API -->|enqueue tasks| Redis["Redis 7\nBroker & Backend (:6379)"]
    Redis --> Worker["Celery 5 Worker\n(LangGraph 1.x)"]
    Worker -->|Checkpoints & Audits| PG["PostgreSQL 17\n(:5432)"]
    Worker -->|Semantic Memory| Chroma["ChromaDB\n(:8000)"]
    API -->|Read State / Logs / SSE| PG
    API -->|Browse / Ingest Memory| Chroma
    Worker -->|Structured Calls| LLM["OpenAI / Anthropic / Mock"]
```

### Multi-Agent Graph

```mermaid
flowchart TD
    START([START]) --> MR[memory_retriever]
    MR --> SUP{supervisor\nbounded router}
    SUP -->|researcher| RES[researcher\nKB + AST calc + mock API]
    SUP -->|executor| EXE[executor\ndraft action + risk policy]
    SUP -->|reviewer| REV[reviewer\nquality & confidence check]
    SUP -->|human_gate| HITL[human_gate\ninterrupt payload]
    SUP -->|FINISH / loop cap| FIN[finalize_and_store\nexecute + Chroma + audit]

    RES --> SUP
    EXE -->|high_risk or conf < 0.70| HITL
    EXE -->|safe & confident| SUP
    REV -->|flagged or conf < 0.70| HITL
    REV -->|passed| SUP
    HITL -->|Command resume| FIN
    FIN --> END([END])
```

For a detailed breakdown of idempotency rules, schema design, and HITL replay mechanics, see [`docs/architecture.md`](docs/architecture.md).

---

## Quick Start (Single Command)

No API keys are required to run the full stack immediately — `MOCK_LLM=true` is enabled by default so you can test multi-agent routing, memory retrieval, Celery async processing, SSE streaming, and HITL approve/edit/reject workflows right away.

```bash
git clone https://github.com/your-org/sentinel-agents.git
cd sentinel-agents

# Optional: copy .env.example to .env to customize keys/models
cp .env.example .env

# Boot all 6 services: postgres, redis, chromadb, api, worker, ui
docker compose up --build
```

| Service | URL | Notes |
| :--- | :--- | :--- |
| **Streamlit Dashboard** | http://localhost:8501 | 3 tabs: Run Workflow, HITL Queue, Memory & Audit Explorer |
| **FastAPI Docs (Swagger)** | http://localhost:8080/docs | Interactive REST & schema docs |
| **Health Check** | http://localhost:8080/health | Verifies PostgreSQL, ChromaDB, and Redis |
| **ChromaDB Server** | http://localhost:8000 | Vector store persistent volume |

### Switching to Live OpenAI / Anthropic Models

Edit `.env` (or pass environment variables) and restart:

```env
MOCK_LLM=false
DEFAULT_LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-3-5-sonnet-20241022
```

If the primary provider fails or times out, `LLMRouter` automatically falls back to the secondary configured live provider.

---

## Dashboard Tour

1. **Run Workflow** — Submit tasks, pick provider/model, watch live SSE agent trace & tool calls, inspect the structured execution plan, retrieved ChromaDB memories, confidence score, and proposed action.
2. **Human Review Queue (HITL)** — Inspect paused workflows with proposed action JSON, risk badge, confidence score, and reasoning. Click **Approve**, **Edit & Approve** (modifying `args` JSON inline), or **Reject with Feedback**.
3. **Memory & Audit Explorer** — Run semantic queries against ChromaDB with metadata filters, ingest/delete reference memories, and browse PostgreSQL run history and compliance audit logs.

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Dependency health check (PostgreSQL, ChromaDB, Redis) |
| `GET` | `/api/v1/metrics` | System KPI counts |
| `POST` | `/api/v1/workflows` | Submit a new workflow (`202 Accepted`) |
| `GET` | `/api/v1/workflows` | List workflow runs |
| `GET` | `/api/v1/workflows/{thread_id}` | Full workflow snapshot + trace events |
| `GET` | `/api/v1/workflows/{thread_id}/stream` | Live **SSE** progress stream |
| `GET` | `/api/v1/escalations` | List HITL queue (`pending`, `resolved`, `all`) |
| `POST` | `/api/v1/escalations/{thread_id}/decision` | Submit `approved`, `edited`, or `rejected` decision |
| `GET` | `/api/v1/memories` | Semantic search / browse ChromaDB memories |
| `POST` | `/api/v1/memories` | Ingest a new reference document or preference |
| `DELETE` | `/api/v1/memories/{memory_id}` | Remove a memory entry |
| `GET` | `/api/v1/audit-logs` | Filterable PostgreSQL audit log explorer |

---

## Local Development & Testing

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Lint & format check (Ruff)
make lint

# Run unit & API integration tests (zero external services needed)
make test
```

Without `make`:

```bash
ruff check src tests
ruff format --check src tests
MOCK_LLM=true CHROMA_MODE=ephemeral EXECUTION_MODE=inline DATABASE_URL=sqlite:///:memory: pytest
```

### Repository Structure

```text
sentinel-agents/
├── .github/workflows/ci.yml      # Ruff lint + pytest + compose validation
├── .dockerignore                 # Docker build context exclusions
├── .env.example                  # Documented environment variables
├── .gitignore                    # Python, env, IDE, OS & volume exclusions
├── CONTRIBUTING.md               # Contributor setup, testing & PR guide
├── LICENSE                       # MIT License
├── Makefile                      # make up, down, test, lint, format
├── README.md                     # Project overview & quick start
├── SECURITY.md                   # Security policy & runtime safeguards
├── docker-compose.yml            # postgres, redis, chromadb, api, worker, ui
├── Dockerfile                    # Multi-stage Python 3.12-slim image
├── pyproject.toml                # Dependencies & ruff/pytest config
├── docs/
│   ├── architecture.md           # State machine, memory, & HITL deep dive
│   └── images/                   # UI screenshots & architecture diagrams
├── src/
│   ├── __init__.py
│   ├── config.py                 # Pydantic BaseSettings
│   ├── llm.py                    # OpenAI / Anthropic / Mock router + fallback
│   ├── db/
│   │   ├── __init__.py
│   │   ├── postgres.py           # psycopg pool + PostgresSaver / AsyncPostgresSaver
│   │   ├── models.py             # SQLAlchemy 2.x schemas & repository CRUD
│   │   └── chroma.py             # ChromaDB client + local embedder + metadata CRUD
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── state.py              # WorkflowState & Pydantic schemas
│   │   ├── tools.py              # KB search, AST calculator, sandboxed connectors
│   │   ├── nodes.py              # All 7 LangGraph node handlers
│   │   └── graph.py              # Compiled StateGraph builder + run/resume
│   ├── tasks/
│   │   ├── __init__.py
│   │   └── celery_app.py         # Celery 5 config + run/resume background tasks
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py               # FastAPI app + lifespan + REST & SSE routes
│   │   └── schemas.py            # Pydantic v2 API models
│   └── ui/
│       ├── __init__.py
│       └── app.py                # Streamlit 3-tab operations dashboard
└── tests/
    ├── __init__.py
    ├── conftest.py               # Shared fixtures (MOCK_LLM, DB, Chroma, TestClient)
    ├── test_graph.py             # Routing, loop cap, HITL interrupt/resume
    ├── test_memory.py            # ChromaDB CRUD, search, metadata filters
    └── test_api.py               # FastAPI TestClient end-to-end tests
```

---

## License

MIT
