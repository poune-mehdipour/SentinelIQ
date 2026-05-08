"""
SentinelIQ — Document ingestion pipeline.

Chunks documents intelligently (semantic boundaries when possible, sliding
window otherwise), embeds them, and writes to the vector store with full
provenance metadata.
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

# Heavy imports (Qdrant, transformers, etc.) are deferred into IngestionPipeline
# so the pure chunker functions can be imported without pulling them in.


@dataclass
class Chunk:
    text: str
    metadata: dict[str, Any]


def _split_paragraphs(text: str) -> list[str]:
    """Split on blank lines, keep order."""
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _approx_tokens(s: str) -> int:
    """Cheap token estimate — good enough for chunk sizing."""
    return max(1, len(s) // 4)


def chunk_document(
    text: str,
    chunk_size: int,
    overlap: int,
    metadata: dict[str, Any],
) -> list[Chunk]:
    """Paragraph-aware sliding-window chunker.

    Tries to keep paragraphs together; falls back to sentence splitting for
    overlong paragraphs. Adds chunk_index to metadata for ordered retrieval.
    """
    paragraphs = _split_paragraphs(text)
    if not paragraphs:
        return []

    chunks: list[str] = []
    buffer: list[str] = []
    buffer_tokens = 0

    for para in paragraphs:
        para_tokens = _approx_tokens(para)
        # Oversized paragraph — split by sentence
        if para_tokens > chunk_size:
            if buffer:
                chunks.append("\n\n".join(buffer))
                buffer, buffer_tokens = [], 0
            sentences = re.split(r"(?<=[.!?])\s+", para)
            sub: list[str] = []
            sub_tokens = 0
            for sent in sentences:
                t = _approx_tokens(sent)
                if sub_tokens + t > chunk_size and sub:
                    chunks.append(" ".join(sub))
                    sub, sub_tokens = [], 0
                sub.append(sent)
                sub_tokens += t
            if sub:
                chunks.append(" ".join(sub))
            continue

        if buffer_tokens + para_tokens > chunk_size:
            chunks.append("\n\n".join(buffer))
            # Build overlap from the tail
            overlap_buf: list[str] = []
            overlap_tokens = 0
            for prev in reversed(buffer):
                t = _approx_tokens(prev)
                if overlap_tokens + t > overlap:
                    break
                overlap_buf.insert(0, prev)
                overlap_tokens += t
            buffer = overlap_buf
            buffer_tokens = overlap_tokens

        buffer.append(para)
        buffer_tokens += para_tokens

    if buffer:
        chunks.append("\n\n".join(buffer))

    return [
        Chunk(
            text=c,
            metadata={**metadata, "chunk_index": i, "chunk_total": len(chunks)},
        )
        for i, c in enumerate(chunks)
    ]


class IngestionPipeline:
    """Ingests documents into a vector store collection."""

    def __init__(self, vector_store: "VectorStore") -> None:  # type: ignore[name-defined]
        # Imports deferred so the pure chunker is usable without these
        from config.settings import get_settings
        from embeddings.service import get_embedding_service

        self.settings = get_settings()
        self.store = vector_store
        self.embedder = get_embedding_service()

    async def ingest(
        self,
        document_id: str,
        text: str,
        tenant_id: str,
        source_type: str,
        extra_metadata: dict[str, Any] | None = None,
    ) -> int:
        """Ingest a single document. Returns number of chunks stored."""
        await self.store.ensure_collection()

        # Idempotency: clear previous chunks for this document
        await self.store.delete_by_document(document_id)

        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        base_meta = {
            "document_id": document_id,
            "tenant_id": tenant_id,
            "source_type": source_type,
            "content_hash": content_hash,
            "created_at": datetime.now(timezone.utc).isoformat(),
            **(extra_metadata or {}),
        }

        chunks = chunk_document(
            text=text,
            chunk_size=self.settings.rag_chunk_size,
            overlap=self.settings.rag_chunk_overlap,
            metadata=base_meta,
        )
        if not chunks:
            logger.warning("Document %s produced no chunks", document_id)
            return 0

        texts = [c.text for c in chunks]
        metadatas = [c.metadata for c in chunks]
        vectors = await self.embedder.embed_passages(texts)
        await self.store.upsert(texts, vectors, metadatas)
        logger.info("Ingested document %s as %d chunks", document_id, len(chunks))
        return len(chunks)
