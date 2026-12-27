"""Tests for ChromaDB semantic long-term memory CRUD and metadata filtering."""

from __future__ import annotations

from src.db.chroma import MemoryStore


def test_memory_crud_lifecycle(memory_store: MemoryStore) -> None:
    initial_count = memory_store.count()

    created = memory_store.add_memory(
        content="Runbook note: Always drain read replicas before upgrading PostgreSQL 17.",
        memory_type="note",
        metadata={"category": "database", "risk_level": "medium", "ignored_none": None},
    )
    mem_id = created["id"]

    assert memory_store.count() == initial_count + 1
    assert "ignored_none" not in created["metadata"]

    fetched = memory_store.get_memory(mem_id)
    assert fetched is not None
    assert "PostgreSQL 17" in fetched["content"]

    assert memory_store.delete_memory(mem_id) is True
    assert memory_store.delete_memory(mem_id) is False
    assert memory_store.get_memory(mem_id) is None
    assert memory_store.count() == initial_count


def test_semantic_search_ranks_relevant_memories_first(memory_store: MemoryStore) -> None:
    refund_hits = memory_store.search_memories("duplicate billing refund stripe", top_k=2)
    assert len(refund_hits) == 2
    assert refund_hits[0]["id"] == "seed-policy-refund"
    assert refund_hits[0]["score"] is not None

    incident_hits = memory_store.search_memories("checkout latency rollback v2.3.9", top_k=2)
    assert len(incident_hits) == 2
    assert incident_hits[0]["id"] in {"seed-resolution-latency", "seed-runbook-incident"}


def test_metadata_filtering_single_and_multi_key(memory_store: MemoryStore) -> None:
    memory_store.add_memory(
        content="Approved billing refund for account 123.",
        memory_type="resolution",
        metadata={"category": "billing", "risk_level": "high", "thread_id": "wf-meta-1"},
    )

    only_refs = memory_store.list_memories(filters={"memory_type": "reference"})
    assert len(only_refs) >= 2
    assert all(m["metadata"]["memory_type"] == "reference" for m in only_refs)

    combined = memory_store.search_memories(
        "refund account billing",
        top_k=5,
        filters={"memory_type": "resolution", "risk_level": "high", "thread_id": "wf-meta-1"},
    )
    assert len(combined) == 1
    assert combined[0]["metadata"]["thread_id"] == "wf-meta-1"


def test_seed_defaults_is_idempotent(memory_store: MemoryStore) -> None:
    count_before = memory_store.count()
    seeded_again = memory_store.seed_defaults()
    assert seeded_again == 0
    assert memory_store.count() == count_before
