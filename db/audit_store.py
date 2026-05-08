"""
SentinelIQ — Audit trail persistence.

Every orchestration run is written to Postgres for compliance / forensics.
Uses SQLAlchemy 2.0 async with declarative models.
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from agents.base import TraceEvent
from config.settings import get_settings
from core.orchestrator import OrchestrationResult

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


class AuditRun(Base):
    __tablename__ = "audit_runs"

    request_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    user_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    query: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32), index=True)
    plan: Mapped[dict[str, Any]] = mapped_column(JSON)
    safety_verdict: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    duration_ms: Mapped[int] = mapped_column(Integer)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )

    events: Mapped[list["AuditEvent"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class AuditEvent(Base):
    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("audit_runs.request_id"), index=True,
    )
    sequence: Mapped[int] = mapped_column(Integer)
    agent: Mapped[str] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(32), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    run: Mapped[AuditRun] = relationship(back_populates="events")


class AuditStore:
    """Async wrapper for persisting orchestration runs."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._engine = create_async_engine(
            self.settings.postgres_dsn,
            pool_size=10, max_overflow=20, pool_pre_ping=True,
        )
        self._session_factory = async_sessionmaker(
            self._engine, class_=AsyncSession, expire_on_commit=False,
        )

    async def initialize(self) -> None:
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Audit store initialized")

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self._session_factory() as s:
            yield s

    async def record(
        self,
        result: OrchestrationResult,
        tenant_id: str,
        user_id: str | None = None,
    ) -> None:
        """Persist a full orchestration result + every trace event."""
        async with self.session() as s:
            run = AuditRun(
                request_id=result.request_id,
                tenant_id=tenant_id,
                user_id=user_id,
                query="<see events>",  # filled below from context if present
                answer=result.answer[:10000],
                status=result.status.value,
                plan=result.plan,
                safety_verdict=result.safety_verdict,
                duration_ms=result.duration_ms,
                error=result.error,
            )
            s.add(run)
            for i, ev in enumerate(result.trace):
                # Convert payload to JSON-safe dict
                payload = json.loads(json.dumps(ev.payload, default=str))
                s.add(AuditEvent(
                    request_id=result.request_id,
                    sequence=i,
                    agent=ev.agent,
                    kind=ev.kind,
                    payload=payload,
                    timestamp=datetime.fromtimestamp(ev.timestamp, tz=timezone.utc),
                ))
            await s.commit()
        logger.info("Recorded audit run %s (%s)", result.request_id, result.status.value)

    async def close(self) -> None:
        await self._engine.dispose()
