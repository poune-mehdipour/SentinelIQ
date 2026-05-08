"""
SentinelIQ — Vector store wrapper around Qdrant.

Async client with cosine similarity, hybrid filtering by metadata,
and per-tenant isolation via payload filters.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm

from config.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VectorRecord:
    """A document chunk as stored in the vector DB."""
    id: str
    text: str
    metadata: dict[str, Any]
    score: float | None = None


class VectorStore:
    """Async Qdrant-backed vector store with multi-tenant support."""

    def __init__(self, collection: str) -> None:
        self.settings = get_settings()
        self.collection = collection
        self._client: AsyncQdrantClient | None = None

    async def _get_client(self) -> AsyncQdrantClient:
        if self._client is None:
            api_key = (
                self.settings.qdrant_api_key.get_secret_value()
                if self.settings.qdrant_api_key
                else None
            )
            self._client = AsyncQdrantClient(
                host=self.settings.qdrant_host,
                port=self.settings.qdrant_port,
                api_key=api_key,
            )
        return self._client

    async def ensure_collection(self) -> None:
        """Create collection if missing — idempotent."""
        client = await self._get_client()
        existing = await client.get_collections()
        names = {c.name for c in existing.collections}
        if self.collection in names:
            return
        logger.info("Creating Qdrant collection %s", self.collection)
        await client.create_collection(
            collection_name=self.collection,
            vectors_config=qm.VectorParams(
                size=self.settings.embedding_dimension,
                distance=qm.Distance.COSINE,
            ),
        )
        # Indexed payload fields for fast filtering
        for field, schema in [
            ("tenant_id", qm.PayloadSchemaType.KEYWORD),
            ("document_id", qm.PayloadSchemaType.KEYWORD),
            ("source_type", qm.PayloadSchemaType.KEYWORD),
            ("created_at", qm.PayloadSchemaType.DATETIME),
        ]:
            try:
                await client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field,
                    field_schema=schema,
                )
            except Exception as e:  # pragma: no cover — already-exists is fine
                logger.debug("Index %s already exists: %s", field, e)

    async def upsert(
        self,
        texts: list[str],
        vectors: np.ndarray,
        metadatas: list[dict[str, Any]],
    ) -> list[str]:
        """Insert/update a batch of vectors. Returns generated point IDs."""
        if len(texts) != len(metadatas) or len(texts) != vectors.shape[0]:
            raise ValueError("texts, vectors, metadatas must have matching length")

        client = await self._get_client()
        ids = [str(uuid.uuid4()) for _ in texts]
        points = [
            qm.PointStruct(
                id=pid,
                vector=vec.tolist(),
                payload={"text": text, **meta},
            )
            for pid, vec, text, meta in zip(ids, vectors, texts, metadatas)
        ]
        await client.upsert(collection_name=self.collection, points=points, wait=True)
        logger.info("Upserted %d vectors into %s", len(points), self.collection)
        return ids

    async def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 8,
        tenant_id: str | None = None,
        filters: dict[str, Any] | None = None,
        min_score: float = 0.0,
    ) -> list[VectorRecord]:
        """Cosine-similarity search with optional metadata filters."""
        client = await self._get_client()

        must_clauses: list[qm.FieldCondition] = []
        if tenant_id:
            must_clauses.append(
                qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=tenant_id))
            )
        for k, v in (filters or {}).items():
            must_clauses.append(qm.FieldCondition(key=k, match=qm.MatchValue(value=v)))
        qdrant_filter = qm.Filter(must=must_clauses) if must_clauses else None

        result = await client.search(
            collection_name=self.collection,
            query_vector=query_vector.tolist(),
            limit=top_k,
            query_filter=qdrant_filter,
            score_threshold=min_score if min_score > 0 else None,
        )
        return [
            VectorRecord(
                id=str(point.id),
                text=point.payload.get("text", ""),
                metadata={k: v for k, v in point.payload.items() if k != "text"},
                score=point.score,
            )
            for point in result
        ]

    async def delete_by_document(self, document_id: str) -> None:
        client = await self._get_client()
        await client.delete(
            collection_name=self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[qm.FieldCondition(
                        key="document_id", match=qm.MatchValue(value=document_id)
                    )]
                )
            ),
        )

    async def close(self) -> None:
        if self._client:
            await self._client.close()
            self._client = None
