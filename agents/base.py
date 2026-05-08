"""
SentinelIQ — Base agent abstraction.

Each specialist agent extends BaseAgent. The base implements the ReAct-style
tool-calling loop, circuit-breaker for failing tools, and structured tracing
for compliance audit trails.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable

from config.settings import get_settings
from core.llm import LLMProvider, Message, ToolDefinition, get_llm_provider

logger = logging.getLogger(__name__)


ToolHandler = Callable[[dict[str, Any]], Awaitable[str]]


@dataclass
class Tool:
    """A tool that an agent can invoke."""
    definition: ToolDefinition
    handler: ToolHandler


@dataclass
class TraceEvent:
    """Single event in an agent execution trace — for audit logging."""
    timestamp: float
    agent: str
    kind: str  # "llm_call" | "tool_call" | "tool_result" | "error" | "final"
    payload: dict[str, Any]


@dataclass
class AgentResult:
    agent: str
    output: str
    trace: list[TraceEvent]
    iterations: int
    duration_ms: int
    success: bool
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class CircuitBreaker:
    """Trips after N consecutive failures of the same tool."""

    def __init__(self, threshold: int) -> None:
        self.threshold = threshold
        self._failures: dict[str, int] = {}

    def record_success(self, tool: str) -> None:
        self._failures.pop(tool, None)

    def record_failure(self, tool: str) -> None:
        self._failures[tool] = self._failures.get(tool, 0) + 1

    def is_open(self, tool: str) -> bool:
        return self._failures.get(tool, 0) >= self.threshold


class BaseAgent(ABC):
    """Specialist agent with tool-calling loop + circuit breaker + tracing."""

    name: str = "base"
    description: str = "Base agent — override in subclasses"

    def __init__(self, llm: LLMProvider | None = None) -> None:
        self.settings = get_settings()
        self.llm = llm or get_llm_provider()
        self.tools: dict[str, Tool] = {}
        self.breaker = CircuitBreaker(self.settings.agent_circuit_breaker_threshold)
        self._register_tools()

    # ─── Subclass contract ────────────────────────────────────────────────

    @abstractmethod
    def system_prompt(self, context: dict[str, Any]) -> str:
        """Return the system prompt for this agent."""

    def _register_tools(self) -> None:
        """Subclasses register their tools via self.add_tool() here."""

    # ─── Public API ───────────────────────────────────────────────────────

    def add_tool(self, tool: Tool) -> None:
        self.tools[tool.definition.name] = tool

    async def run(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> AgentResult:
        """Execute the ReAct loop until the agent emits a final answer."""
        context = context or {}
        trace: list[TraceEvent] = []
        start = time.monotonic()

        messages: list[Message] = [
            Message(role="system", content=self.system_prompt(context)),
            Message(role="user", content=query),
        ]
        tool_defs = [t.definition for t in self.tools.values()] or None

        try:
            for iteration in range(self.settings.agent_max_iterations):
                resp = await asyncio.wait_for(
                    self.llm.complete(messages=messages, tools=tool_defs),
                    timeout=self.settings.agent_timeout_seconds,
                )
                trace.append(TraceEvent(
                    timestamp=time.time(),
                    agent=self.name,
                    kind="llm_call",
                    payload={
                        "iteration": iteration,
                        "stop_reason": resp.stop_reason,
                        "usage": resp.usage,
                        "tool_calls": [tc["name"] for tc in resp.tool_calls],
                    },
                ))

                # Final answer — no more tools requested
                if not resp.tool_calls:
                    duration_ms = int((time.monotonic() - start) * 1000)
                    trace.append(TraceEvent(
                        timestamp=time.time(),
                        agent=self.name,
                        kind="final",
                        payload={"chars": len(resp.content)},
                    ))
                    return AgentResult(
                        agent=self.name,
                        output=resp.content,
                        trace=trace,
                        iterations=iteration + 1,
                        duration_ms=duration_ms,
                        success=True,
                    )

                # Append the assistant turn (with its tool requests)
                messages.append(Message(
                    role="assistant",
                    content=resp.content,
                    tool_calls=resp.tool_calls,
                ))

                # Execute requested tools (in parallel)
                tool_results = await asyncio.gather(*[
                    self._execute_tool(tc, trace) for tc in resp.tool_calls
                ])
                for tc, result in zip(resp.tool_calls, tool_results):
                    messages.append(Message(
                        role="tool",
                        content=result,
                        tool_call_id=tc["id"],
                    ))

            # Loop exhausted without a final answer
            return AgentResult(
                agent=self.name,
                output="(agent exceeded max iterations without converging)",
                trace=trace,
                iterations=self.settings.agent_max_iterations,
                duration_ms=int((time.monotonic() - start) * 1000),
                success=False,
                error="max_iterations_exceeded",
            )

        except asyncio.TimeoutError:
            return AgentResult(
                agent=self.name, output="", trace=trace,
                iterations=len([e for e in trace if e.kind == "llm_call"]),
                duration_ms=int((time.monotonic() - start) * 1000),
                success=False, error="timeout",
            )
        except Exception as exc:
            logger.exception("Agent %s failed", self.name)
            trace.append(TraceEvent(
                timestamp=time.time(), agent=self.name,
                kind="error", payload={"error": str(exc)},
            ))
            return AgentResult(
                agent=self.name, output="", trace=trace,
                iterations=len([e for e in trace if e.kind == "llm_call"]),
                duration_ms=int((time.monotonic() - start) * 1000),
                success=False, error=str(exc),
            )

    async def _execute_tool(self, tool_call: dict, trace: list[TraceEvent]) -> str:
        name = tool_call["name"]
        args = tool_call["arguments"]
        call_id = tool_call.get("id", str(uuid.uuid4()))

        if self.breaker.is_open(name):
            msg = f"Tool {name} circuit breaker is OPEN — refusing call"
            trace.append(TraceEvent(
                timestamp=time.time(), agent=self.name,
                kind="error", payload={"tool": name, "reason": "circuit_open"},
            ))
            return msg

        tool = self.tools.get(name)
        if tool is None:
            return f"Unknown tool: {name}"

        trace.append(TraceEvent(
            timestamp=time.time(), agent=self.name,
            kind="tool_call",
            payload={"tool": name, "id": call_id, "args": args},
        ))
        try:
            result = await tool.handler(args)
            self.breaker.record_success(name)
            trace.append(TraceEvent(
                timestamp=time.time(), agent=self.name,
                kind="tool_result",
                payload={"tool": name, "id": call_id, "chars": len(result)},
            ))
            return result
        except Exception as exc:
            self.breaker.record_failure(name)
            logger.exception("Tool %s failed", name)
            trace.append(TraceEvent(
                timestamp=time.time(), agent=self.name,
                kind="error",
                payload={"tool": name, "id": call_id, "error": str(exc)},
            ))
            return f"Tool {name} error: {exc}"
