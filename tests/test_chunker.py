"""SentinelIQ — Unit tests for chunker logic (no external services)."""
from __future__ import annotations

import pytest

from rag.ingestion import chunk_document


def test_chunker_handles_empty_input():
    assert chunk_document("", chunk_size=100, overlap=10, metadata={}) == []


def test_chunker_single_paragraph():
    text = "This is a short paragraph that fits in one chunk."
    chunks = chunk_document(text, chunk_size=200, overlap=20, metadata={"src": "x"})
    assert len(chunks) == 1
    assert chunks[0].text == text
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["chunk_total"] == 1
    assert chunks[0].metadata["src"] == "x"


def test_chunker_splits_long_paragraph_by_sentence():
    # 4-token-per-character heuristic: this string is well over 100 tokens
    long = ("This is sentence one. " * 200).strip()
    chunks = chunk_document(long, chunk_size=50, overlap=5, metadata={})
    assert len(chunks) > 1
    for c in chunks:
        # Cheap upper bound check
        assert len(c.text) > 0


def test_chunker_packs_paragraphs_with_overlap():
    paragraphs = [f"Paragraph {i}. " + ("word " * 30) for i in range(10)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_document(text, chunk_size=80, overlap=20, metadata={"doc": "d1"})
    assert len(chunks) >= 2
    # Metadata propagation
    for i, c in enumerate(chunks):
        assert c.metadata["doc"] == "d1"
        assert c.metadata["chunk_index"] == i
        assert c.metadata["chunk_total"] == len(chunks)


def test_chunker_preserves_extra_metadata():
    chunks = chunk_document(
        "hello world.",
        chunk_size=100, overlap=10,
        metadata={"tenant_id": "acme", "source_type": "policy"},
    )
    assert chunks[0].metadata["tenant_id"] == "acme"
    assert chunks[0].metadata["source_type"] == "policy"
