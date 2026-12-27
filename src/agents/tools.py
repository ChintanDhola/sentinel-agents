"""Safe, typed, sandboxed tools used by Researcher, Executor, and Finalizer nodes."""

from __future__ import annotations

import ast
import hashlib
import operator
import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from src.agents.state import ProposedAction, RiskLevel

# ---------------------------------------------------------------------------
# Local curated operational knowledge base (read-only)
# ---------------------------------------------------------------------------
KNOWLEDGE_BASE: list[dict[str, Any]] = [
    {
        "id": "KB-101",
        "title": "Refund & Billing Reversal Policy",
        "tags": ["refund", "billing", "stripe", "payout", "charge", "invoice", "duplicate"],
        "summary": (
            "Refunds <= $100 with verified duplicate charge may be prepared automatically, "
            "but any refund > $100 or billing reversal requires HITL Operations sign-off."
        ),
    },
    {
        "id": "KB-102",
        "title": "Production Incident & Rollback SLA",
        "tags": [
            "incident",
            "outage",
            "production",
            "prod",
            "rollback",
            "deploy",
            "latency",
            "sla",
        ],
        "summary": (
            "Sev-1 SLA: 15 min acknowledgement, 30 min status page update, 60 min mitigation plan. "
            "All production rollbacks and deployments require human approval."
        ),
    },
    {
        "id": "KB-103",
        "title": "Identity & Data Deletion Controls",
        "tags": ["delete", "purge", "drop", "revoke", "terminate", "access", "security", "gdpr"],
        "summary": (
            "Destructive data or IAM actions (delete/purge/revoke) are always classified critical "
            "or high risk and must pause at human_gate with an audit trail entry."
        ),
    },
    {
        "id": "KB-104",
        "title": "Customer Communication Guidelines",
        "tags": ["email", "ticket", "notify", "customer", "escalation", "support", "jira"],
        "summary": (
            "Outbound customer emails and priority tickets must state timeline, root cause "
            "summary, remediation owner, and reference incident/ticket ID."
        ),
    },
    {
        "id": "KB-105",
        "title": "Architecture & Dual-Layer Memory Standard",
        "tags": [
            "architecture",
            "memory",
            "postgres",
            "chromadb",
            "langgraph",
            "checkpoint",
            "celery",
        ],
        "summary": (
            "Durable workflow checkpoints and HITL interrupts reside in PostgreSQL 17 via "
            "PostgresSaver; semantic long-term resolutions reside in ChromaDB with metadata tags."
        ),
    },
]

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")

HIGH_RISK_TOOLS: dict[str, RiskLevel] = {
    "issue_refund": "high",
    "execute_rollback": "critical",
    "delete_records": "critical",
    "revoke_access": "high",
    "send_external_email": "high",
    "create_priority_ticket": "medium",
    "update_production_config": "critical",
}


def search_knowledge_base(query: str, *, limit: int = 3) -> list[dict[str, Any]]:
    """Search the curated local ops knowledge base using keyword overlap scoring."""
    query_tokens = set(_TOKEN_RE.findall(query.lower()))
    if not query_tokens:
        return KNOWLEDGE_BASE[:limit]

    scored: list[tuple[int, dict[str, Any]]] = []
    for entry in KNOWLEDGE_BASE:
        haystack = " ".join([entry["title"], entry["summary"], " ".join(entry["tags"])]).lower()
        doc_tokens = set(_TOKEN_RE.findall(haystack))
        tag_hits = sum(2 for tag in entry["tags"] if tag in query_tokens)
        overlap = len(query_tokens & doc_tokens) + tag_hits
        if overlap > 0:
            scored.append((overlap, entry))

    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return KNOWLEDGE_BASE[:1]
    return [entry for _, entry in scored[:limit]]


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent exceeds safe limit (|exp| <= 100).")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("Division by zero is not permitted.")
        return float(_BINARY_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand)))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _SAFE_FUNCS
    ):
        if node.keywords:
            raise ValueError("Keyword arguments are not permitted in safe_calculate.")
        args = [_eval_ast_node(arg) for arg in node.args]
        if node.func.id == "round":
            if len(args) not in (1, 2):
                raise ValueError("round() accepts 1 or 2 arguments.")
            if len(args) == 2:
                ndigits = args[1]
                if not ndigits.is_integer() or abs(ndigits) > 12:
                    raise ValueError("round() ndigits must be an integer between -12 and 12.")
                return float(round(args[0], int(ndigits)))
            return float(round(args[0]))
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")


def safe_calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate arithmetic expressions via strict AST allowlisting (no eval())."""
    cleaned = expression.strip()
    if len(cleaned) > 120:
        raise ValueError("Expression exceeds maximum length (120 chars).")
    tree = ast.parse(cleaned, mode="eval")
    result = _eval_ast_node(tree)
    normalized: int | float = int(result) if result.is_integer() else round(result, 6)
    return {"expression": cleaned, "result": normalized}


def lookup_external_api(service: str, identifier: str) -> dict[str, Any]:
    """Deterministic sandboxed lookup connector (mock external API for billing/incidents/users)."""
    svc = service.strip().lower()
    ident = identifier.strip() or "default"
    digest = int(hashlib.sha256(f"{svc}:{ident}".encode()).hexdigest()[:6], 16)

    if "billing" in svc or "stripe" in svc:
        return {
            "service": "billing-api (sandbox)",
            "identifier": ident,
            "status": "duplicate_charge_detected",
            "amount_usd": round(120 + (digest % 400), 2),
            "currency": "USD",
            "account_tier": "enterprise",
        }
    if "incident" in svc or "pager" in svc or "ops" in svc:
        return {
            "service": "incident-tracker (sandbox)",
            "identifier": ident,
            "severity": "SEV-1" if digest % 2 == 0 else "SEV-2",
            "service_name": "checkout-gateway",
            "error_rate_pct": round(3.2 + (digest % 15) * 0.4, 2),
            "last_deploy": "v2.4.1",
            "previous_stable": "v2.3.9",
        }
    return {
        "service": f"{svc or 'directory-api'} (sandbox)",
        "identifier": ident,
        "status": "ok",
        "owner_team": "platform-ops",
        "sla_tier": "99.95%",
        "checked_at": datetime.now(UTC).isoformat(),
    }


def classify_action_risk(
    tool_name: str, args: dict[str, Any] | None = None
) -> tuple[RiskLevel, bool]:
    """Determine policy-driven risk level and HITL high_risk boolean for a proposed tool call."""
    params = args or {}
    base_risk: RiskLevel = HIGH_RISK_TOOLS.get(tool_name, "low")

    if tool_name == "issue_refund":
        amount = float(params.get("amount_usd", 0.0) or 0.0)
        if amount > 100.0:
            return "high", True
        return "medium", True

    if base_risk in ("high", "critical"):
        return base_risk, True
    if tool_name == "create_priority_ticket":
        severity = str(params.get("severity", "SEV-2")).upper()
        if severity == "SEV-1":
            return "high", True
        return "medium", False
    return base_risk, False


def draft_action_payload(
    *,
    tool_name: str,
    target: str,
    summary: str,
    args: dict[str, Any],
    reasoning: str = "",
) -> ProposedAction:
    """Build a policy-tagged ProposedAction ready for review or execution."""
    risk_level, high_risk = classify_action_risk(tool_name, args)
    return ProposedAction(
        tool_name=tool_name,
        target=target,
        args=args,
        risk_level=risk_level,
        high_risk=high_risk,
        summary=summary,
        reasoning=reasoning,
    )


def execute_sandboxed_action(action: dict[str, Any]) -> dict[str, Any]:
    """Execute an approved (or low-risk) action inside the sandboxed connector layer."""
    tool_name = str(action.get("tool_name", "record_summary"))
    args = action.get("args") or {}
    target = str(action.get("target", "internal"))
    receipt_id = (
        "ACT-"
        + hashlib.sha256(f"{tool_name}:{target}:{datetime.now(UTC).isoformat()}".encode())
        .hexdigest()[:10]
        .upper()
    )

    return {
        "receipt_id": receipt_id,
        "tool_name": tool_name,
        "target": target,
        "executed_args": args,
        "status": "executed_sandboxed",
        "executed_at": datetime.now(UTC).isoformat(),
    }
