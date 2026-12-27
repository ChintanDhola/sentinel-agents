# Security Policy

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report suspected vulnerabilities privately via **GitHub Security Advisories** (**Security → Report a vulnerability**) on this repository, or contact the maintainer directly through the email listed on their GitHub profile. Include:

- A clear description of the issue and affected files or endpoints.
- Minimal reproduction steps or a proof of concept.
- Potential impact and any suggested remediation.

We aim to acknowledge reports within 48 hours and provide a fix or mitigation plan promptly.

## Secrets & Environment Hygiene

- **Never commit `.env` files, API keys, database passwords, or tokens** (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, credentials, etc.).
- Copy `.env.example` to `.env` for local configuration; `.gitignore` and `.dockerignore` exclude `.env` and `.env.local` by default.
- Rotate any credential immediately if it is accidentally exposed in a commit, log, or screenshot.
- Default Compose credentials (`sentinel`/`sentinel`) are intended for local development only — override them before any shared or deployed environment.

## Built-In Runtime Safeguards

- **Tool Sandboxing:** Research and execution tools in `src/agents/tools.py` are strictly typed and sandboxed. `safe_calculate` uses an allowlisted Python AST evaluator (zero `eval()`/`exec()`), with bounded exponents and input lengths. External billing/incident connectors are read-only or sandboxed mocks by default.
- **Human-in-the-Loop (HITL) Gates:** Actions tagged `high_risk=True` (refunds, rollbacks, record deletions, outbound emails, production changes) or workflows with `confidence_score < CONFIDENCE_THRESHOLD` (`0.70`) pause via LangGraph `interrupt()` and require explicit operator approval (`approved`, `edited`, or `rejected`) before any downstream side effects run.
- **Idempotent Interrupt Replay:** Everything before `interrupt()` in `human_gate` is side-effect-free; action execution, ChromaDB writes, and PostgreSQL `audit_logs` entries occur exclusively inside `finalize_and_store`.
- **Bounded Orchestration:** Supervisor routing enforces `MAX_ITERATIONS` alongside LangGraph's `recursion_limit` to prevent runaway execution loops.
- **Least-Privilege Container:** The production `Dockerfile` runs as non-root user `sentinel` (UID `1000`).
