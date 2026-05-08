"""
SentinelIQ — Embedding Service.

Uses HuggingFace Transformers + PyTorch under the hood. Supports:
  • Pretrained BGE-large-en-v1.5 base model
  • Optional domain adapter (LoRA) for fine-tuned enterprise vocabulary
  • Mean-pooling + L2 normalization (standard BGE recipe)
  • Batched async-friendly inference with thread offload
  • Query vs. passage instruction prefixes (BGE-specific)
"""
from __future__ import annotations

import asyncio
import logging
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from config.settings import get_settings

logger = logging.getLogger(__name__)

# BGE models perform best with this query instruction prefix
BGE_QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)


class EmbeddingService:
    """Generates dense vector embeddings using HF Transformers + PyTorch."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.device = self._resolve_device()
        self._model: AutoModel | None = None
        self._tokenizer: AutoTokenizer | None = None
        self._lock = asyncio.Lock()

    def _resolve_device(self) -> torch.device:
        """Pick the best device available, falling back gracefully."""
        requested = self.settings.embedding_device
        if requested == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if requested == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    async def initialize(self) -> None:
        """Lazy-load model on first use; idempotent."""
        async with self._lock:
            if self._model is not None:
                return
            logger.info(
                "Loading embedding model %s on %s",
                self.settings.embedding_model_name,
                self.device,
            )
            # Load tokenizer + model on a thread to avoid blocking the loop
            self._tokenizer = await asyncio.to_thread(
                AutoTokenizer.from_pretrained,
                self.settings.embedding_model_name,
                cache_dir=str(self.settings.embedding_cache_dir),
            )
            model = await asyncio.to_thread(
                AutoModel.from_pretrained,
                self.settings.embedding_model_name,
                cache_dir=str(self.settings.embedding_cache_dir),
            )
            model = model.to(self.device)
            model.eval()
            # Optional: load domain-adapted LoRA weights if available
            if self.settings.embedding_domain_adapter_path is not None:
                model = await self._maybe_load_domain_adapter(model)
            self._model = model
            logger.info("Embedding model ready (dim=%d)", self.settings.embedding_dimension)

    async def _maybe_load_domain_adapter(self, model):
        """Load PEFT/LoRA domain adapter if present. Optional dependency."""
        try:
            from peft import PeftModel  # type: ignore
            adapter_path = self.settings.embedding_domain_adapter_path
            if adapter_path and adapter_path.exists():
                logger.info("Loading domain adapter from %s", adapter_path)
                model = await asyncio.to_thread(
                    PeftModel.from_pretrained, model, str(adapter_path)
                )
                model.eval()
        except ImportError:
            logger.warning("peft not installed — skipping domain adapter")
        return model

    @staticmethod
    def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Mean pooling over the token dimension, masking padding."""
        mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
        summed = torch.sum(last_hidden * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    @torch.inference_mode()
    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        """Synchronous batched encoding — call via asyncio.to_thread."""
        assert self._tokenizer is not None and self._model is not None
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.settings.embedding_max_seq_length,
            return_tensors="pt",
        ).to(self.device)
        outputs = self._model(**encoded)
        pooled = self._mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
        normalized = F.normalize(pooled, p=2, dim=1)
        return normalized.cpu().numpy()

    async def embed_passages(self, passages: Sequence[str]) -> np.ndarray:
        """Embed document passages (no query prefix)."""
        await self.initialize()
        return await self._embed(list(passages), is_query=False)

    async def embed_queries(self, queries: Sequence[str]) -> np.ndarray:
        """Embed user queries (with BGE query instruction prefix)."""
        await self.initialize()
        prefixed = [BGE_QUERY_INSTRUCTION + q for q in queries]
        return await self._embed(prefixed, is_query=True)

    async def _embed(self, texts: list[str], is_query: bool) -> np.ndarray:
        """Batch inputs and run inference off the event loop."""
        if not texts:
            return np.zeros((0, self.settings.embedding_dimension), dtype=np.float32)

        batch_size = self.settings.embedding_batch_size
        all_vecs: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vecs = await asyncio.to_thread(self._encode_batch, batch)
            all_vecs.append(vecs)
        result = np.vstack(all_vecs).astype(np.float32)
        logger.debug(
            "Embedded %d %s (shape=%s)",
            len(texts),
            "queries" if is_query else "passages",
            result.shape,
        )
        return result

    async def embed_query(self, query: str) -> np.ndarray:
        """Single-query convenience wrapper."""
        return (await self.embed_queries([query]))[0]


# Module-level singleton
_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    global _service
    if _service is None:
        _service = EmbeddingService()
    return _service
