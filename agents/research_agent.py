"""
SentinelIQ — Research Agent.

Performs external web research, summarizes findings with citations, and
optionally cross-references against the internal knowledge base.

Production deployments use a real search provider (Tavily, Serper, Bing,
Exa, etc.). This module ships an interface and a minimal HTTP-fetch tool.
"""
from __future__ import annotations

import json
from typing import Any, Protocol

import httpx
from bs4 import BeautifulSoup

from agents.base import BaseAgent, Tool
from core.llm import ToolDefinition


RESEARCH_SYSTEM_PROMPT = """\
You are SentinelIQ's Research Agent. You answer questions by searching the
public web, fetching primary sources, and synthesizing findings.

Rules:
1. Use `web_search` to find candidate sources.
2. Use `fetch_url` to retrieve and summarize specific pages.
3. Always cite sources by URL in the final answer.
4. Cross-check claims across at least two sources for non-trivial facts.
5. If the user asks about internal company data, escalate — do not invent.
"""


class SearchProvider(Protocol):
    async def search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        """Return list of {title, url, snippet} dicts."""
        ...


class ResearchAgent(BaseAgent):
    name = "research"
    description = (
        "Performs external web research, summarizes findings, and cites "
        "sources. For questions about non-confidential public information."
    )

    def __init__(
        self,
        search_provider: SearchProvider,
        llm=None,
        http_timeout: float = 15.0,
    ) -> None:
        self.search_provider = search_provider
        self.http_timeout = http_timeout
        super().__init__(llm=llm)

    def system_prompt(self, context: dict[str, Any]) -> str:
        return RESEARCH_SYSTEM_PROMPT

    def _register_tools(self) -> None:
        async def web_search(args: dict[str, Any]) -> str:
            results = await self.search_provider.search(
                query=args["query"],
                max_results=int(args.get("max_results", 5)),
            )
            return json.dumps({"results": results})

        async def fetch_url(args: dict[str, Any]) -> str:
            url = args["url"]
            try:
                async with httpx.AsyncClient(
                    timeout=self.http_timeout,
                    follow_redirects=True,
                    headers={"User-Agent": "SentinelIQ-Research/1.0"},
                ) as client:
                    resp = await client.get(url)
                    resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "html.parser")
                for tag in soup(["script", "style", "nav", "footer"]):
                    tag.decompose()
                text = soup.get_text(separator="\n", strip=True)
                # Cap to avoid blowing up the LLM context
                return json.dumps({
                    "url": url,
                    "title": (soup.title.string if soup.title else "").strip(),
                    "content": text[:8000],
                    "truncated": len(text) > 8000,
                })
            except Exception as exc:
                return json.dumps({"url": url, "error": str(exc)})

        self.add_tool(Tool(
            definition=ToolDefinition(
                name="web_search",
                description="Search the public web for relevant pages.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "max_results": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            ),
            handler=web_search,
        ))
        self.add_tool(Tool(
            definition=ToolDefinition(
                name="fetch_url",
                description="Fetch a URL and return its main text content.",
                parameters={
                    "type": "object",
                    "properties": {"url": {"type": "string"}},
                    "required": ["url"],
                },
            ),
            handler=fetch_url,
        ))


# ─── Reference search providers ─────────────────────────────────────────


class TavilySearchProvider:
    """Tavily — high-quality search API designed for LLM agents."""

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    async def search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.api_key, "query": query,
                    "max_results": max_results, "search_depth": "advanced",
                },
            )
            resp.raise_for_status()
            data = resp.json()
        return [
            {"title": r["title"], "url": r["url"], "snippet": r.get("content", "")}
            for r in data.get("results", [])
        ]
