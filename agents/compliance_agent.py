"""
SentinelIQ — Compliance Agent.

Audits content against regulatory frameworks (GDPR, SOC2, HIPAA, PCI-DSS).
Combines RAG over the compliance corpus with a PyTorch-based PII classifier
fine-tuned for sensitive data detection.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from agents.base import BaseAgent, Tool
from config.settings import get_settings
from core.llm import ToolDefinition
from db.vector_store import VectorStore
from rag.retriever import Retriever


COMPLIANCE_SYSTEM_PROMPT = """\
You are SentinelIQ's Compliance Agent. You audit content against regulatory
frameworks: {frameworks}.

Your workflow:
1. Use `detect_sensitive_data` to scan the input for PII, PHI, or financial
   identifiers.
2. Use `retrieve_compliance_rules` to fetch relevant clauses from the
   regulation corpus.
3. Cross-reference findings against the rules and produce a structured
   audit report with:
     - Severity (CRITICAL | HIGH | MEDIUM | LOW | INFO)
     - Specific clauses violated
     - Remediation steps

Be conservative: when in doubt, flag it. Compliance failures are far more
costly than false positives.
"""


# Pretrained PII NER model from HuggingFace — runs on PyTorch
PII_MODEL = "Davlan/bert-base-multilingual-cased-ner-hrl"


class PIIDetector:
    """Token-classification PII detector using HuggingFace + PyTorch.

    For production deployments, replace PII_MODEL with a domain-fine-tuned
    model trained via embeddings/train_adapter.py-style pipeline.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._model = None
        self._tokenizer = None
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        async with self._lock:
            if self._model is not None:
                return
            self._tokenizer = await asyncio.to_thread(
                AutoTokenizer.from_pretrained,
                PII_MODEL,
                cache_dir=str(self.settings.embedding_cache_dir),
            )
            model = await asyncio.to_thread(
                AutoModelForTokenClassification.from_pretrained,
                PII_MODEL,
                cache_dir=str(self.settings.embedding_cache_dir),
            )
            model.eval()
            self._model = model

    @torch.inference_mode()
    def _detect_sync(self, text: str) -> list[dict[str, Any]]:
        # Truncate to model max length to be safe
        encoded = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            return_offsets_mapping=True,
        )
        offsets = encoded.pop("offset_mapping")[0].tolist()
        outputs = self._model(**encoded)
        preds = outputs.logits.argmax(dim=-1)[0].tolist()
        labels = [self._model.config.id2label[p] for p in preds]

        # Group contiguous non-O spans
        entities: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        for label, (start, end) in zip(labels, offsets):
            if label == "O" or end == 0:
                if current:
                    entities.append(current)
                    current = None
                continue
            tag = label.split("-")[-1]
            if current and current["type"] == tag and start <= current["end"] + 1:
                current["end"] = end
                current["text"] = text[current["start"]:end]
            else:
                if current:
                    entities.append(current)
                current = {"type": tag, "start": start, "end": end, "text": text[start:end]}
        if current:
            entities.append(current)
        return entities

    async def detect(self, text: str) -> list[dict[str, Any]]:
        await self.initialize()
        ner_entities = await asyncio.to_thread(self._detect_sync, text)

        # Augment with regex patterns for high-risk structured data —
        # NER alone misses these consistently
        regex_findings = []
        patterns = {
            "EMAIL": r"\b[\w._%+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
            "PHONE": r"\b(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b",
            "SSN_US": r"\b\d{3}-\d{2}-\d{4}\b",
            "CREDIT_CARD": r"\b(?:\d[ -]*?){13,19}\b",
            "IBAN": r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b",
            "IPV4": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
        }
        for tag, pat in patterns.items():
            for m in re.finditer(pat, text):
                regex_findings.append({
                    "type": tag, "start": m.start(),
                    "end": m.end(), "text": m.group(0),
                })
        return ner_entities + regex_findings


class ComplianceAgent(BaseAgent):
    name = "compliance"
    description = (
        "Audits content for regulatory compliance (GDPR, SOC2, HIPAA, "
        "PCI-DSS). Detects PII/PHI and flags violations with remediation."
    )

    def __init__(
        self,
        compliance_store: VectorStore,
        frameworks: list[str] | None = None,
        llm=None,
    ) -> None:
        self.frameworks = frameworks or ["GDPR", "SOC2", "HIPAA", "PCI-DSS"]
        self.retriever = Retriever(compliance_store)
        self.pii = PIIDetector()
        super().__init__(llm=llm)

    def system_prompt(self, context: dict[str, Any]) -> str:
        return COMPLIANCE_SYSTEM_PROMPT.format(
            frameworks=", ".join(self.frameworks)
        )

    def _register_tools(self) -> None:
        async def detect_sensitive_data(args: dict[str, Any]) -> str:
            text = args["text"]
            findings = await self.pii.detect(text)
            return json.dumps({
                "count": len(findings),
                "findings": findings[:50],  # cap to avoid prompt bloat
            })

        async def retrieve_compliance_rules(args: dict[str, Any]) -> str:
            framework = args.get("framework")
            filters = {"source_type": framework.lower()} if framework else None
            result = await self.retriever.retrieve(
                query=args["query"], filters=filters,
            )
            return json.dumps({
                "passages": [
                    {"index": i + 1, "score": p.score,
                     "framework": p.metadata.get("source_type"),
                     "text": p.text}
                    for i, p in enumerate(result.passages)
                ],
            })

        self.add_tool(Tool(
            definition=ToolDefinition(
                name="detect_sensitive_data",
                description=(
                    "Run PII/PHI detection on text. Returns entities with "
                    "type, position, and value. Combines a HuggingFace NER "
                    "model with regex for structured identifiers."
                ),
                parameters={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
            ),
            handler=detect_sensitive_data,
        ))

        self.add_tool(Tool(
            definition=ToolDefinition(
                name="retrieve_compliance_rules",
                description=(
                    "Retrieve relevant clauses from the compliance corpus."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "framework": {
                            "type": "string",
                            "enum": ["GDPR", "SOC2", "HIPAA", "PCI-DSS"],
                        },
                    },
                    "required": ["query"],
                },
            ),
            handler=retrieve_compliance_rules,
        ))
