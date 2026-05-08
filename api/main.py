"""
SentinelIQ — FastAPI gateway.

Exposes:
  POST /api/v1/query       — main multi-agent endpoint
  POST /api/v1/ingest      — document ingestion
  GET  /api/v1/audit/{id}  — fetch a past run's audit trail
  GET  /api/v1/health      — liveness + readiness
  GET  /api/v1/agents      — agent catalog
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agents.compliance_agent import ComplianceAgent
from agents.knowledge_agent import KnowledgeAgent
from agents.research_agent import ResearchAgent, TavilySearchProvider
from agents.analytics_agent import AnalyticsAgent
from config.settings import get_settings
from core.orchestrator import Orchestrator
from db.audit_store import AuditStore
from db.vector_store import VectorStore
from rag.ingestion import IngestionPipeline


logger = logging.getLogger(__name__)


# ─── Application state container ─────────────────────────────────────────


class AppState:
    audit_store: AuditStore
    knowledge_store: VectorStore
    compliance_store: VectorStore
    orchestrator: Orchestrator
    ingestion: IngestionPipeline


state = AppState()


# ─── Lifespan: build dependency graph at startup ─────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)

    # Persistence
    state.audit_store = AuditStore()
    await state.audit_store.initialize()

    # Vector stores
    state.knowledge_store = VectorStore(settings.qdrant_collection_knowledge)
    state.compliance_store = VectorStore(settings.qdrant_collection_compliance)
    await state.knowledge_store.ensure_collection()
    await state.compliance_store.ensure_collection()

    # Ingestion
    state.ingestion = IngestionPipeline(state.knowledge_store)

    # Build agents
    knowledge_agent = KnowledgeAgent(state.knowledge_store)
    compliance_agent = ComplianceAgent(state.compliance_store)

    # Analytics needs a SQL executor; in production this is a read replica
    # connection. For demo purposes we wire a stub that errors clearly.
    async def _no_warehouse_configured(sql: str):
        raise RuntimeError(
            "Analytics warehouse not configured. Set ANALYTICS_DSN and wire "
            "a real async SQL executor in api/main.py."
        )
    analytics_agent = AnalyticsAgent(
        sql_executor=_no_warehouse_configured,
        schema_description=(
            "orders(id, customer_id, total, currency, created_at), "
            "customers(id, name, country, created_at)"
        ),
    )

    # Research: only enabled if Tavily key provided via env
    agents: dict[str, Any] = {
        "knowledge": knowledge_agent,
        "compliance": compliance_agent,
        "analytics": analytics_agent,
    }
    import os
    tavily_key = os.environ.get("TAVILY_API_KEY")
    if tavily_key:
        agents["research"] = ResearchAgent(TavilySearchProvider(tavily_key))
        logger.info("Research agent enabled (Tavily)")
    else:
        logger.info("TAVILY_API_KEY not set — research agent disabled")

    state.orchestrator = Orchestrator(agents=agents)

    yield

    await state.audit_store.close()
    await state.knowledge_store.close()
    await state.compliance_store.close()


# ─── Application ─────────────────────────────────────────────────────────


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ─── Schemas ─────────────────────────────────────────────────────────

    class QueryRequest(BaseModel):
        query: str = Field(..., min_length=1, max_length=8000)
        tenant_id: str = "default"
        user_id: str | None = None
        context: dict[str, Any] = Field(default_factory=dict)

    class TraceEntry(BaseModel):
        timestamp: float
        agent: str
        kind: str
        payload: dict[str, Any]

    class AgentResultModel(BaseModel):
        agent: str
        success: bool
        output: str
        iterations: int
        duration_ms: int
        error: str | None = None

    class QueryResponse(BaseModel):
        request_id: str
        status: str
        answer: str
        plan: list[dict[str, str]]
        agents: list[AgentResultModel]
        safety: dict[str, Any] | None
        duration_ms: int
        error: str | None = None

    class IngestRequest(BaseModel):
        document_id: str
        tenant_id: str = "default"
        text: str
        source_type: str = "wiki"
        metadata: dict[str, Any] = Field(default_factory=dict)

    class IngestResponse(BaseModel):
        document_id: str
        chunks_stored: int

    # ─── Auth (simple bearer-token gate) ─────────────────────────────────

    async def require_token(authorization: str = Header(default="")) -> str:
        # In production: validate JWT, check scopes, etc.
        # We only enforce that *some* bearer token is presented.
        if not authorization.lower().startswith("bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Bearer token required",
            )
        return authorization[7:]

    # ─── Routes ──────────────────────────────────────────────────────────

    prefix = settings.api_prefix

    @app.get(f"{prefix}/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": settings.app_version}

    @app.get(f"{prefix}/agents")
    async def list_agents() -> dict[str, Any]:
        return {
            "agents": [
                {"name": name, "description": agent.description}
                for name, agent in state.orchestrator.agents.items()
            ]
        }

    @app.post(f"{prefix}/query", response_model=QueryResponse)
    async def query(req: QueryRequest, _: str = Depends(require_token)) -> QueryResponse:
        ctx = {**req.context, "tenant_id": req.tenant_id, "user_id": req.user_id}
        result = await state.orchestrator.run(query=req.query, context=ctx)
        # Persist asynchronously — don't block the response on the write
        try:
            await state.audit_store.record(
                result=result, tenant_id=req.tenant_id, user_id=req.user_id,
            )
        except Exception:
            logger.exception("Failed to persist audit run %s", result.request_id)

        return QueryResponse(
            request_id=result.request_id,
            status=result.status.value,
            answer=result.answer,
            plan=result.plan,
            agents=[
                AgentResultModel(
                    agent=r.agent, success=r.success, output=r.output,
                    iterations=r.iterations, duration_ms=r.duration_ms, error=r.error,
                )
                for r in result.agent_results
            ],
            safety=result.safety_verdict,
            duration_ms=result.duration_ms,
            error=result.error,
        )

    @app.post(f"{prefix}/ingest", response_model=IngestResponse)
    async def ingest(req: IngestRequest, _: str = Depends(require_token)) -> IngestResponse:
        n = await state.ingestion.ingest(
            document_id=req.document_id,
            tenant_id=req.tenant_id,
            text=req.text,
            source_type=req.source_type,
            extra_metadata=req.metadata,
        )
        return IngestResponse(document_id=req.document_id, chunks_stored=n)

    @app.get(f"{prefix}/audit/{{request_id}}")
    async def get_audit(request_id: str, _: str = Depends(require_token)) -> dict[str, Any]:
        from sqlalchemy import select
        from db.audit_store import AuditEvent, AuditRun
        async with state.audit_store.session() as s:
            run = await s.get(AuditRun, request_id)
            if not run:
                raise HTTPException(status_code=404, detail="Not found")
            events_q = await s.execute(
                select(AuditEvent)
                .where(AuditEvent.request_id == request_id)
                .order_by(AuditEvent.sequence)
            )
            events = events_q.scalars().all()
        return {
            "request_id": run.request_id,
            "tenant_id": run.tenant_id,
            "status": run.status,
            "answer": run.answer,
            "plan": run.plan,
            "safety_verdict": run.safety_verdict,
            "duration_ms": run.duration_ms,
            "created_at": run.created_at.isoformat(),
            "events": [
                {
                    "sequence": e.sequence, "agent": e.agent, "kind": e.kind,
                    "payload": e.payload, "timestamp": e.timestamp.isoformat(),
                }
                for e in events
            ],
        }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    s = get_settings()
    uvicorn.run(
        "api.main:app", host=s.api_host, port=s.api_port,
        log_level=s.log_level.lower(), reload=s.environment == "development",
    )
