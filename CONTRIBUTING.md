# Contributing to Sentinel Agents

Thank you for contributing! Keep changes focused, typed, formatted, and covered by tests.

## Local Setup

### Option A — Full Stack (Docker Compose)
```bash
cp .env.example .env   # Optional; MOCK_LLM=true works out of the box
make up                # Or: docker compose up --build
```

Services start on:
- Streamlit UI: http://localhost:8501
- FastAPI Docs: http://localhost:8080/docs
- ChromaDB: http://localhost:8000

### Option B — Python Dev Environment (`venv` or `uv`)
Using `venv`:
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Using `uv`:
```bash
uv venv
uv pip install -e ".[dev]"
```

## Linting, Formatting & Tests

Run these checks locally before opening a pull request:

```bash
make lint     # ruff check src tests && ruff format --check src tests
make format   # auto-fix lint issues and format with ruff
make test     # runs pytest with MOCK_LLM=true, ephemeral ChromaDB, and SQLite
```

Or invoke directly without `make`:
```bash
ruff check .
ruff format --check src tests
MOCK_LLM=true CHROMA_MODE=ephemeral EXECUTION_MODE=inline DATABASE_URL=sqlite:///:memory: pytest -v
```

## Pull Request Expectations

- **Small, focused PRs:** Keep unrelated refactors and feature changes separate.
- **CI must pass:** `ruff check`, `ruff format --check`, `pytest`, and `docker compose config --quiet` must all succeed.
- **Deterministic tests:** All tests must run offline with `MOCK_LLM=true` and require no paid API keys or external daemons.
- **HITL & safety invariants:** Keep everything above `interrupt()` in `human_gate` strictly pure and idempotent; place side effects only in downstream nodes.
- **Docs & config:** Update `README.md`, `docs/architecture.md`, or `.env.example` whenever adding endpoints, nodes, or environment variables.
- **No secrets:** Never commit `.env` files, credentials, or local volume data.
