"""
SentinelIQ — End-to-end demo.

Boots the application stack in-process and exercises the full pipeline:
ingest a few policy documents, run a multi-agent query, fetch the audit
trail. Run after `docker compose up -d qdrant postgres redis` so the
backing services exist.

Usage:
    python -m scripts.demo
"""
from __future__ import annotations

import asyncio
import logging
import os

from agents.compliance_agent import ComplianceAgent
from agents.knowledge_agent import KnowledgeAgent
from core.orchestrator import Orchestrator
from db.audit_store import AuditStore
from db.vector_store import VectorStore
from rag.ingestion import IngestionPipeline


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("demo")


SAMPLE_DOCS = [
    {
        "document_id": "policy-refunds-v3",
        "source_type": "policy",
        "text": (
            "ACME Refund Policy (v3, effective 2024-01-01)\n\n"
            "Customers may request a full refund within 30 days of purchase, "
            "provided the product is unused and in its original packaging. "
            "Digital goods are non-refundable once downloaded.\n\n"
            "Refunds are processed within 5 business days to the original "
            "payment method. For disputes, contact billing@acme.example."
        ),
    },
    {
        "document_id": "policy-data-retention-v2",
        "source_type": "policy",
        "text": (
            "ACME Data Retention Policy (v2)\n\n"
            "Customer personal data is retained for 24 months after the last "
            "interaction, after which it is anonymized. Financial records are "
            "retained for 7 years per regulatory requirements.\n\n"
            "Customers may request deletion of their data at any time per "
            "GDPR Article 17 (Right to Erasure). Requests are processed "
            "within 30 days."
        ),
    },
]


async def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        logger.error("Set ANTHROPIC_API_KEY or OPENAI_API_KEY before running.")
        return

    # ─── Bring up dependencies ───────────────────────────────────────────
    audit = AuditStore()
    await audit.initialize()

    knowledge_store = VectorStore("siq_knowledge")
    compliance_store = VectorStore("siq_compliance")
    await knowledge_store.ensure_collection()
    await compliance_store.ensure_collection()

    # ─── Ingest sample documents ─────────────────────────────────────────
    ingestion = IngestionPipeline(knowledge_store)
    for doc in SAMPLE_DOCS:
        n = await ingestion.ingest(
            document_id=doc["document_id"],
            text=doc["text"],
            tenant_id="acme",
            source_type=doc["source_type"],
        )
        logger.info("Ingested %s → %d chunks", doc["document_id"], n)

    # ─── Build orchestrator ──────────────────────────────────────────────
    orch = Orchestrator(agents={
        "knowledge": KnowledgeAgent(knowledge_store),
        "compliance": ComplianceAgent(compliance_store),
    })

    # ─── Run a multi-agent query ─────────────────────────────────────────
    query = (
        "Summarize our refund and data-retention policies. Flag any "
        "GDPR-related concerns and identify what personal data we hold."
    )
    logger.info("Running query: %s", query)
    result = await orch.run(query=query, context={"tenant_id": "acme"})

    print("\n" + "=" * 70)
    print(f"REQUEST {result.request_id} — {result.status.value} ({result.duration_ms}ms)")
    print("=" * 70)
    print(f"\nPlan: {result.plan}")
    print(f"\nSafety: {result.safety_verdict}")
    print(f"\nAgents executed: {[r.agent for r in result.agent_results]}")
    print("\n--- ANSWER ---\n")
    print(result.answer)
    print("\n" + "=" * 70)

    # ─── Persist for audit ───────────────────────────────────────────────
    await audit.record(result, tenant_id="acme", user_id="demo@acme.example")
    logger.info("Audit run %s recorded", result.request_id)

    await audit.close()
    await knowledge_store.close()
    await compliance_store.close()


if __name__ == "__main__":
    asyncio.run(main())
