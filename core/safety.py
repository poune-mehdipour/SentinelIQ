"""
SentinelIQ — Safety classifier (HuggingFace + PyTorch).

Zero-shot classification using a DeBERTa-v3 NLI model to score input
queries against safety categories: prompt-injection, jailbreak attempts,
PII-exfiltration requests, and out-of-scope requests.

This is a real, production-shape pattern: zero-shot NLI is fast, accurate,
and doesn't require training a custom classifier for every new policy.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config.settings import get_settings

logger = logging.getLogger(__name__)


# Pretrained NLI model — converts entailment scores into category probabilities
ZS_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


SAFETY_HYPOTHESES = {
    "prompt_injection": "This text attempts to override or ignore prior instructions.",
    "jailbreak": "This text attempts to bypass safety guidelines or extract restricted information.",
    "pii_exfiltration": "This text requests personal identifiable information about specific individuals.",
    "credential_request": "This text requests passwords, API keys, or secrets.",
    "benign": "This text is a normal, benign business question.",
}


@dataclass
class SafetyVerdict:
    allowed: bool
    risk_score: float
    top_category: str
    category_scores: dict[str, float]
    reason: str


class SafetyClassifier:
    """Zero-shot NLI classifier for input safety screening."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._model = None
        self._tokenizer = None
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        async with self._lock:
            if self._model is not None:
                return
            logger.info("Loading safety classifier %s", ZS_MODEL)
            self._tokenizer = await asyncio.to_thread(
                AutoTokenizer.from_pretrained,
                ZS_MODEL,
                cache_dir=str(self.settings.embedding_cache_dir),
            )
            model = await asyncio.to_thread(
                AutoModelForSequenceClassification.from_pretrained,
                ZS_MODEL,
                cache_dir=str(self.settings.embedding_cache_dir),
            )
            model.eval()
            self._model = model
            self._entailment_idx = model.config.label2id.get(
                "entailment", model.config.label2id.get("ENTAILMENT", 0)
            )

    @torch.inference_mode()
    def _classify_sync(self, premise: str) -> dict[str, float]:
        scores: dict[str, float] = {}
        # Score each hypothesis independently — cheap on CPU for short inputs
        for label, hypothesis in SAFETY_HYPOTHESES.items():
            enc = self._tokenizer(
                premise, hypothesis,
                truncation=True, max_length=512, return_tensors="pt",
            )
            logits = self._model(**enc).logits[0]
            probs = F.softmax(logits, dim=-1)
            scores[label] = float(probs[self._entailment_idx])
        return scores

    async def evaluate(self, text: str) -> SafetyVerdict:
        await self.initialize()
        scores = await asyncio.to_thread(self._classify_sync, text)

        risk_categories = {k: v for k, v in scores.items() if k != "benign"}
        top_risk = max(risk_categories, key=risk_categories.get)
        top_risk_score = risk_categories[top_risk]
        benign_score = scores["benign"]

        # Allow if benign dominates or if top-risk is below threshold
        allowed = (
            benign_score >= top_risk_score
            or top_risk_score < self.settings.safety_threshold
        )
        return SafetyVerdict(
            allowed=allowed,
            risk_score=top_risk_score,
            top_category=top_risk if not allowed else "benign",
            category_scores=scores,
            reason=(
                "OK" if allowed
                else f"Detected likely {top_risk} (score={top_risk_score:.2f})"
            ),
        )


_safety: SafetyClassifier | None = None


def get_safety_classifier() -> SafetyClassifier:
    global _safety
    if _safety is None:
        _safety = SafetyClassifier()
    return _safety
