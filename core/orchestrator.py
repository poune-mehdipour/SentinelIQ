"""
SentinelIQ — Orchestrator.

A LangGraph-style state machine that:
  1. Screens the input via the safety classifier
  2. Plans (decides which specialist agents to invoke, possibly in parallel)
  3. Dispatches to specialist agents
  4. Synthesizes a final answer from agent outputs
  5. Emits a complete execution trace for audit

We implement the state machine directly (not via langgraph) to keep
dependencies tight, but the shape is identical: typed state + explicit nodes
+ conditional edges.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from agents.base import AgentResult, BaseAgent, TraceEvent
from core.llm import LLMProvider, Message, get_llm_provider
from core.safety import get_safety_classifier

logger = logging.getLogger(__name__)


PLANNER_SYSTEM_PROMPT = """\
You are the SentinelIQ Orchestrator's planner. Given a user request and the
catalog of available specialist agents, decide which agents (one or more)
should handle this request.

Available agents:
{agent_catalog}

Respond with ONLY a JSON object of the form:
{{
  "plan": [
    {{"agent": "<agent_name>", "subtask": "<focused query for that agent>"}},
    ...
  ],
  "rationale": "<one-sentence justification>"
}}

Guidelines:
- Pick the minimum set of agents needed.
- For pure compliance/PII checks, route to compliance only.
- For company-internal questions, route to knowledge first; add compliance if
  PII screening of the answer is required.
- Use research only for external/public-web questions.
- Use analytics only for questions about business metrics or numerical trends.
- Multiple agents are fine if the request truly spans domains.
"""


SYNTHESIZER_SYSTEM_PROMPT = """\
You are the SentinelIQ Orchestrator's synthesizer. You receive outputs from
one or more specialist agents and produce a single coherent answer for the
user.

Rules:
1. Faithfully aggregate findings — never add facts not present in agent outputs.
2. If agents disagree, surface the disagreement explicitly.
3. Preserve all citations from the agent outputs.
4. If any agent reported failure, note this transparently.
5. Be concise. Lead with the answer; details follow.
"""


class Status(str, Enum):
    PENDING = "pending"
    SAFETY_BLOCKED = "safety_blocked"
    PLANNING = "planning"
    DISPATCHING = "dispatching"
    SYNTHESIZING = "synthesizing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class OrchestrationResult:
    request_id: str
    status: Status
    answer: str
    plan: list[dict[str, str]]
    agent_results: list[AgentResult]
    trace: list[TraceEvent]
    duration_ms: int
    error: str | None = None
    safety_verdict: dict[str, Any] | None = None


@dataclass
class _State:
    """Mutable state passed between graph nodes."""
    request_id: str
    query: str
    context: dict[str, Any]
    plan: list[dict[str, str]] = field(default_factory=list)
    agent_results: list[AgentResult] = field(default_factory=list)
    trace: list[TraceEvent] = field(default_factory=list)
    status: Status = Status.PENDING
    answer: str = ""
    error: str | None = None
    safety_verdict: dict[str, Any] | None = None


class Orchestrator:
    """Multi-agent orchestrator with safety, planning, dispatch, synthesis."""

    def __init__(
        self,
        agents: dict[str, BaseAgent],
        llm: LLMProvider | None = None,
    ) -> None:
        if not agents:
            raise ValueError("Orchestrator requires at least one agent")
        self.agents = agents
        self.llm = llm or get_llm_provider()
        self.safety = get_safety_classifier()

    async def run(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> OrchestrationResult:
        state = _State(
            request_id=str(uuid.uuid4()),
            query=query,
            context=context or {},
        )
        start = time.monotonic()

        # ─── Node 1: Safety screen ────────────────────────────────────────
        await self._safety_node(state)
        if state.status == Status.SAFETY_BLOCKED:
            return self._finalize(state, start)

        # ─── Node 2: Planning ─────────────────────────────────────────────
        await self._planning_node(state)
        if state.status == Status.FAILED:
            return self._finalize(state, start)

        # ─── Node 3: Dispatch (parallel) ──────────────────────────────────
        await self._dispatch_node(state)

        # ─── Node 4: Synthesis ────────────────────────────────────────────
        await self._synthesis_node(state)

        return self._finalize(state, start)

    # ─── Nodes ────────────────────────────────────────────────────────────

    async def _safety_node(self, state: _State) -> None:
        verdict = await self.safety.evaluate(state.query)
        state.safety_verdict = {
            "allowed": verdict.allowed,
            "risk_score": verdict.risk_score,
            "top_category": verdict.top_category,
            "reason": verdict.reason,
        }
        state.trace.append(TraceEvent(
            timestamp=time.time(), agent="orchestrator",
            kind="safety_check", payload=state.safety_verdict,
        ))
        if not verdict.allowed:
            state.status = Status.SAFETY_BLOCKED
            state.answer = (
                "This request was blocked by SentinelIQ's safety policy. "
                f"Reason: {verdict.reason}. If you believe this is in error, "
                "please contact your administrator."
            )

    async def _planning_node(self, state: _State) -> None:
        state.status = Status.PLANNING
        catalog = "\n".join(
            f"- {name}: {agent.description}"
            for name, agent in self.agents.items()
        )
        messages = [
            Message(role="system", content=PLANNER_SYSTEM_PROMPT.format(agent_catalog=catalog)),
            Message(role="user", content=state.query),
        ]
        try:
            resp = await self.llm.complete(messages=messages, temperature=0.0)
            plan_obj = self._parse_plan(resp.content)
            state.plan = [
                step for step in plan_obj.get("plan", [])
                if step.get("agent") in self.agents
            ]
            if not state.plan:
                # Fallback: route to all agents the planner failed on
                logger.warning("Planner produced no valid steps; using fallback")
                state.plan = [{
                    "agent": next(iter(self.agents.keys())),
                    "subtask": state.query,
                }]
            state.trace.append(TraceEvent(
                timestamp=time.time(), agent="orchestrator",
                kind="plan",
                payload={"steps": state.plan, "rationale": plan_obj.get("rationale", "")},
            ))
        except Exception as exc:
            logger.exception("Planning failed")
            state.status = Status.FAILED
            state.error = f"planning_failed: {exc}"

    @staticmethod
    def _parse_plan(text: str) -> dict[str, Any]:
        """Extract the JSON plan from the LLM response, tolerating fences."""
        text = text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
        # Find the outermost JSON object
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < 0:
            return {"plan": []}
        return json.loads(text[start : end + 1])

    async def _dispatch_node(self, state: _State) -> None:
        state.status = Status.DISPATCHING
        # Run agents in parallel — they don't depend on each other
        tasks = []
        for step in state.plan:
            agent = self.agents[step["agent"]]
            tasks.append(agent.run(step["subtask"], context=state.context))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for step, res in zip(state.plan, results):
            if isinstance(res, Exception):
                logger.exception("Agent %s raised", step["agent"])
                state.agent_results.append(AgentResult(
                    agent=step["agent"], output="", trace=[],
                    iterations=0, duration_ms=0,
                    success=False, error=str(res),
                ))
            else:
                state.agent_results.append(res)
                state.trace.extend(res.trace)

    async def _synthesis_node(self, state: _State) -> None:
        state.status = Status.SYNTHESIZING
        sections = []
        for r in state.agent_results:
            if r.success:
                sections.append(f"=== {r.agent} ===\n{r.output}")
            else:
                sections.append(f"=== {r.agent} (FAILED: {r.error}) ===")
        agent_block = "\n\n".join(sections)

        # Skip LLM synthesis if there's only one successful agent — pass through
        successful = [r for r in state.agent_results if r.success]
        if len(successful) == 1:
            state.answer = successful[0].output
            state.status = Status.COMPLETED
            return

        if not successful:
            state.answer = (
                "All specialist agents failed to produce an answer. "
                "Please consult the trace for details."
            )
            state.status = Status.FAILED
            state.error = "all_agents_failed"
            return

        messages = [
            Message(role="system", content=SYNTHESIZER_SYSTEM_PROMPT),
            Message(role="user", content=(
                f"Original question:\n{state.query}\n\n"
                f"Agent outputs:\n{agent_block}"
            )),
        ]
        try:
            resp = await self.llm.complete(messages=messages, temperature=0.0)
            state.answer = resp.content
            state.status = Status.COMPLETED
        except Exception as exc:
            logger.exception("Synthesis failed")
            state.status = Status.FAILED
            state.error = f"synthesis_failed: {exc}"
            # Fall back to concatenating agent outputs verbatim
            state.answer = agent_block

    def _finalize(self, state: _State, start: float) -> OrchestrationResult:
        return OrchestrationResult(
            request_id=state.request_id,
            status=state.status,
            answer=state.answer,
            plan=state.plan,
            agent_results=state.agent_results,
            trace=state.trace,
            duration_ms=int((time.monotonic() - start) * 1000),
            error=state.error,
            safety_verdict=state.safety_verdict,
        )
