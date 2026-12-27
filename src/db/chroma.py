"""ChromaDB semantic long-term memory client, CRUD operations, and metadata filtering."""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
import time
import uuid
from datetime import UTC, datetime
from typing import Any

import chromadb
from chromadb.api import ClientAPI

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9]+")
LOCAL_EMBED_DIM = 384

DEFAULT_REFERENCE_MEMORIES: list[dict[str, Any]] = [
    {
        "id": "seed-policy-refund",
        "content": (
            "Refund Policy: Any customer refund above $100 or duplicate billing reversal is "
            "classified as high-risk and requires Human-in-the-Loop approval from Operations "
            "before executing the Stripe or billing API call."
        ),
        "metadata": {
            "memory_type": "reference",
            "category": "billing",
            "risk_level": "high",
            "source": "ops-handbook-v3",
        },
    },
    {
        "id": "seed-runbook-incident",
        "content": (
            "Incident Response SLA: Severity-1 production outages require acknowledgement within "
            "15 minutes, status page update within 30 minutes, and rollback actions must be "
            "reviewed by an on-call engineer via human escalation."
        ),
        "metadata": {
            "memory_type": "reference",
            "category": "sre",
            "risk_level": "high",
            "source": "sre-runbook-2026",
        },
    },
    {
        "id": "seed-preference-summary",
        "content": (
            "Operator Preference: Executive summaries should stay concise with bullet points, "
            "explicit confidence scores, referenced policy IDs, and clear next actions."
        ),
        "metadata": {
            "memory_type": "preference",
            "category": "formatting",
            "risk_level": "low",
            "source": "platform-team",
        },
    },
    {
        "id": "seed-resolution-latency",
        "content": (
            "Past Resolution: Checkout latency spike on EU-West was mitigated by rolling back "
            "cache-adapter v2.4.1 to v2.3.9 after database pool saturation exceeded 92%."
        ),
        "metadata": {
            "memory_type": "resolution",
            "category": "sre",
            "risk_level": "high",
            "source": "incident-4182",
        },
    },
]


def _local_hash_embed(texts: list[str], dim: int = LOCAL_EMBED_DIM) -> list[list[float]]:
    """Deterministic, zero-network 384-dim normalized token + trigram hashing embeddings.

    Used automatically when CHROMA_EMBEDDING_PROVIDER=local so CI, tests, and offline
    Docker demos never stall downloading external ONNX models.
    """
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        lowered = text.lower()
        tokens = TOKEN_RE.findall(lowered)

        features: list[tuple[str, float]] = [(f"w:{tok}", 2.0) for tok in tokens]
        for i in range(len(tokens) - 1):
            features.append((f"bi:{tokens[i]}_{tokens[i + 1]}", 1.5))
        for tok in tokens:
            if len(tok) >= 4:
                for j in range(len(tok) - 2):
                    features.append((f"tri:{tok[j : j + 3]}", 0.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [round(v / norm, 6) for v in vec]
        else:
            vec[0] = 1.0
        vectors.append(vec)
    return vectors


def _sanitize_metadata(metadata: dict[str, Any] | None) -> dict[str, str | int | float | bool]:
    """Ensure metadata conforms strictly to ChromaDB scalar value constraints."""
    cleaned: dict[str, str | int | float | bool] = {}
    if not metadata:
        return cleaned
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[str(key)] = value
        else:
            cleaned[str(key)] = str(value)
    return cleaned


def _build_where_filter(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert flat filter dict into ChromaDB 1.x compliant where clause ($and for 2+ keys)."""
    if not filters:
        return None
    items = [(k, v) for k, v in filters.items() if v is not None and v != ""]
    if not items:
        return None
    if len(items) == 1:
        k, v = items[0]
        return {k: v}
    return {"$and": [{k: v} for k, v in items]}


class MemoryStore:
    """Long-term semantic memory backed by ChromaDB (HTTP, Persistent, or Ephemeral)."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: ClientAPI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self._collection: Any | None = None
        self._lock = threading.Lock()

    def connect(self, *, retries: int = 10, delay_seconds: float = 1.5) -> None:
        """Create/connect to ChromaDB client and initialize target collection."""
        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                with self._lock:
                    if self._client is None:
                        self._client = self._create_client()
                    self._client.heartbeat()
                    # embedding_function=None avoids server-side registry mismatches over HTTP;
                    # vectors are computed client-side and passed explicitly on upsert/query.
                    self._collection = self._client.get_or_create_collection(
                        name=self.settings.chroma_collection,
                        metadata={"hnsw:space": "cosine"},
                        embedding_function=None,
                    )
                logger.info(
                    "ChromaDB memory store ready (mode=%s, collection=%s).",
                    self.settings.chroma_mode,
                    self.settings.chroma_collection,
                )
                return
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "ChromaDB initialization attempt %d/%d failed: %s",
                    attempt,
                    retries,
                    exc,
                )
                if attempt < retries:
                    time.sleep(delay_seconds)

        raise RuntimeError(
            f"Failed to connect to ChromaDB after {retries} attempts: {last_error}"
        ) from last_error

    def _create_client(self) -> ClientAPI:
        mode = self.settings.chroma_mode
        if mode == "http":
            return chromadb.HttpClient(
                host=self.settings.chroma_host,
                port=self.settings.chroma_port,
            )
        if mode == "persistent":
            return chromadb.PersistentClient(path=self.settings.chroma_persist_dir)
        return chromadb.EphemeralClient()

    @property
    def collection(self) -> Any:
        if self._collection is None:
            self.connect(retries=1, delay_seconds=0.0)
        assert self._collection is not None
        return self._collection

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if (
            self.settings.chroma_embedding_provider == "openai"
            and self.settings.openai_api_key
            and not self.settings.mock_llm
        ):
            try:
                from openai import OpenAI

                client = OpenAI(api_key=self.settings.openai_api_key)
                response = client.embeddings.create(
                    model="text-embedding-3-small",
                    input=texts,
                )
                return [item.embedding for item in response.data]
            except Exception as exc:
                logger.warning("OpenAI embedding failed, falling back to local hash embed: %s", exc)
        return _local_hash_embed(texts)

    def seed_defaults(self) -> int:
        """Seed curated ops reference memories idempotently if collection is empty."""
        if self.count() > 0:
            return 0
        for item in DEFAULT_REFERENCE_MEMORIES:
            self.add_memory(
                content=item["content"],
                memory_type=item["metadata"]["memory_type"],
                metadata=item["metadata"],
                memory_id=item["id"],
            )
        return len(DEFAULT_REFERENCE_MEMORIES)

    def add_memory(
        self,
        *,
        content: str,
        memory_type: str = "resolution",
        metadata: dict[str, Any] | None = None,
        memory_id: str | None = None,
    ) -> dict[str, Any]:
        """Upsert a memory document with sanitized metadata and client-computed embeddings."""
        doc_id = memory_id or f"mem-{uuid.uuid4().hex[:12]}"
        meta = _sanitize_metadata(
            {
                **(metadata or {}),
                "memory_type": memory_type,
                "created_at": datetime.now(UTC).isoformat(),
            }
        )
        embeddings = self._embed([content])
        self.collection.upsert(
            ids=[doc_id],
            documents=[content],
            embeddings=embeddings,
            metadatas=[meta],
        )
        return {"id": doc_id, "content": content, "metadata": meta}

    def search_memories(
        self,
        query: str,
        *,
        top_k: int = 4,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Run semantic similarity search with optional ChromaDB metadata filtering."""
        total = self.count()
        if total == 0:
            return []

        n_results = min(max(top_k, 1), total)
        where_clause = _build_where_filter(filters)
        query_embeddings = self._embed([query])

        kwargs: dict[str, Any] = {
            "query_embeddings": query_embeddings,
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_clause is not None:
            kwargs["where"] = where_clause

        try:
            raw = self.collection.query(**kwargs)
        except Exception as exc:
            logger.warning("ChromaDB query returned empty/error (%s); returning [].", exc)
            return []

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for idx, doc_id in enumerate(ids):
            distance = float(dists[idx]) if idx < len(dists) and dists[idx] is not None else 1.0
            similarity = max(0.0, min(1.0, round(1.0 - distance, 4)))
            results.append(
                {
                    "id": doc_id,
                    "content": docs[idx] if idx < len(docs) else "",
                    "metadata": metas[idx] if idx < len(metas) and metas[idx] else {},
                    "distance": round(distance, 4),
                    "score": similarity,
                }
            )
        return results

    def list_memories(
        self,
        *,
        filters: dict[str, Any] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Browse stored memories with optional metadata filter."""
        where_clause = _build_where_filter(filters)
        kwargs: dict[str, Any] = {
            "limit": limit,
            "include": ["documents", "metadatas"],
        }
        if where_clause is not None:
            kwargs["where"] = where_clause

        raw = self.collection.get(**kwargs)
        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []

        items = [
            {
                "id": doc_id,
                "content": docs[idx] if idx < len(docs) else "",
                "metadata": metas[idx] if idx < len(metas) and metas[idx] else {},
                "score": None,
            }
            for idx, doc_id in enumerate(ids)
        ]
        items.sort(key=lambda item: str(item["metadata"].get("created_at", "")), reverse=True)
        return items

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        raw = self.collection.get(ids=[memory_id], include=["documents", "metadatas"])
        ids = raw.get("ids") or []
        if not ids:
            return None
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []
        return {
            "id": ids[0],
            "content": docs[0] if docs else "",
            "metadata": metas[0] if metas and metas[0] else {},
        }

    def delete_memory(self, memory_id: str) -> bool:
        existing = self.get_memory(memory_id)
        if existing is None:
            return False
        self.collection.delete(ids=[memory_id])
        return True

    def count(self) -> int:
        return int(self.collection.count())

    def healthcheck(self) -> tuple[bool, str]:
        try:
            if self._client is None:
                self.connect(retries=1, delay_seconds=0.0)
            assert self._client is not None
            self._client.heartbeat()
            return True, "ok"
        except Exception as exc:
            return False, str(exc)


_store: MemoryStore | None = None
_store_lock = threading.Lock()


def get_memory_store(settings: Settings | None = None) -> MemoryStore:
    """Return process-wide MemoryStore singleton."""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = MemoryStore(settings)
                _store.connect()
    return _store


def reset_memory_store() -> None:
    """Reset the singleton MemoryStore (used in isolated tests)."""
    global _store
    with _store_lock:
        _store = None
