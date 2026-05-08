"""
SentinelIQ — Retrieval-Augmented Generation retriever.

Two-stage retrieval:
  1. Dense vector search over Qdrant (top_k candidates)
  2. Cross-encoder reranking with a HuggingFace MS-MARCO model
     (top_k → rerank_top_k final passages)

Cross-encoders are slower but vastly more precise than bi-encoder cosine
similarity, which is the right trade-off for the rerank stage.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config.settings import get_settings
from db.vector_store import VectorRecord, VectorStore
from embeddings.service import get_embedding_service

logger = logging.getLogger(__name__)

# Lightweight, high-quality cross-encoder for relevance scoring
RERANKER_MODEL = "BAAI/bge-reranker-base"


class CrossEncoderReranker:
    """Reranks (query, passage) pairs using a HuggingFace cross-encoder."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._model = None
        self._tokenizer = None
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        async with self._lock:
            if self._model is not None:
                return
            logger.info("Loading reranker %s", RERANKER_MODEL)
            self._tokenizer = await asyncio.to_thread(
                AutoTokenizer.from_pretrained,
                RERANKER_MODEL,
                cache_dir=str(self.settings.embedding_cache_dir),
            )
            model = await asyncio.to_thread(
                AutoModelForSequenceClassification.from_pretrained,
                RERANKER_MODEL,
                cache_dir=str(self.settings.embedding_cache_dir),
            )
            model.eval()
            self._model = model

    @torch.inference_mode()
    def _score_batch(self, query: str, passages: list[str]) -> np.ndarray:
        pairs = [[query, p] for p in passages]
        enc = self._tokenizer(
            pairs, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        logits = self._model(**enc).logits.squeeze(-1)
        return logits.cpu().numpy()

    async def rerank(
        self, query: str, candidates: list[VectorRecord]
    ) -> list[VectorRecord]:
        if not candidates:
            return []
        await self.initialize()
        passages = [c.text for c in candidates]
        scores = await asyncio.to_thread(self._score_batch, query, passages)
        # Replace bi-encoder score with cross-encoder score
        rescored = [
            VectorRecord(id=c.id, text=c.text, metadata=c.metadata, score=float(s))
            for c, s in zip(candidates, scores)
        ]
        rescored.sort(key=lambda r: r.score or 0.0, reverse=True)
        return rescored


@dataclass
class RetrievalResult:
    passages: list[VectorRecord]
    query: str

    def context_block(self) -> str:
        """Format retrieved passages for LLM consumption with citations."""
        lines = []
        for i, p in enumerate(self.passages, 1):
            doc = p.metadata.get("document_id", "unknown")
            src = p.metadata.get("source_type", "doc")
            lines.append(f"[{i}] (source={src}, doc={doc})\n{p.text}")
        return "\n\n".join(lines)


class Retriever:
    """RAG retriever with dense search + cross-encoder reranking."""

    def __init__(self, vector_store: VectorStore) -> None:
        self.settings = get_settings()
        self.store = vector_store
        self.embedder = get_embedding_service()
        self.reranker = CrossEncoderReranker()

    async def retrieve(
        self,
        query: str,
        tenant_id: str | None = None,
        filters: dict | None = None,
        top_k: int | None = None,
        rerank_top_k: int | None = None,
    ) -> RetrievalResult:
        top_k = top_k or self.settings.rag_top_k
        rerank_top_k = rerank_top_k or self.settings.rag_rerank_top_k

        query_vec = await self.embedder.embed_query(query)
        candidates = await self.store.search(
            query_vector=query_vec,
            top_k=top_k,
            tenant_id=tenant_id,
            filters=filters,
            min_score=self.settings.rag_min_score,
        )
        logger.debug("Retrieved %d candidates for query=%r", len(candidates), query[:60])
        if not candidates:
            return RetrievalResult(passages=[], query=query)

        reranked = await self.reranker.rerank(query, candidates)
        return RetrievalResult(passages=reranked[:rerank_top_k], query=query)
