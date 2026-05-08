"""
SentinelIQ — Knowledge Agent.

Specialized in retrieving and synthesizing information from the enterprise
knowledge base (internal docs, policies, contracts, technical specs).
"""
from __future__ import annotations

import json
from typing import Any

from agents.base import BaseAgent, Tool
from core.llm import ToolDefinition
from db.vector_store import VectorStore
from rag.retriever import Retriever


KNOWLEDGE_SYSTEM_PROMPT = """\
You are SentinelIQ's Knowledge Agent. You answer questions about the
enterprise knowledge base by retrieving relevant passages and synthesizing
faithful, citation-backed answers.

Rules:
1. ALWAYS call `retrieve_knowledge` before answering substantive questions.
2. Ground every claim in the retrieved passages. If the passages do not
   contain the answer, say so clearly — do not fabricate.
3. Cite passages by their bracketed index, e.g. "according to [2]".
4. Tenant: {tenant_id}. Never expose information from other tenants.

When you have enough context, produce the final answer directly without
calling more tools.
"""


class KnowledgeAgent(BaseAgent):
    name = "knowledge"
    description = (
        "Retrieves and synthesizes information from the enterprise knowledge "
        "base. Best for: policies, contracts, technical docs, internal wikis."
    )

    def __init__(self, vector_store: VectorStore, llm=None) -> None:
        self.retriever = Retriever(vector_store)
        super().__init__(llm=llm)

    def system_prompt(self, context: dict[str, Any]) -> str:
        return KNOWLEDGE_SYSTEM_PROMPT.format(
            tenant_id=context.get("tenant_id", "default")
        )

    def _register_tools(self) -> None:
        async def retrieve_knowledge(args: dict[str, Any]) -> str:
            query = args["query"]
            tenant_id = args.get("tenant_id")
            source_type = args.get("source_type")
            filters = {"source_type": source_type} if source_type else None
            result = await self.retriever.retrieve(
                query=query, tenant_id=tenant_id, filters=filters
            )
            if not result.passages:
                return json.dumps({
                    "found": False,
                    "message": "No relevant passages found.",
                })
            return json.dumps({
                "found": True,
                "passages": [
                    {
                        "index": i + 1,
                        "score": p.score,
                        "document_id": p.metadata.get("document_id"),
                        "source_type": p.metadata.get("source_type"),
                        "text": p.text,
                    }
                    for i, p in enumerate(result.passages)
                ],
            })

        self.add_tool(Tool(
            definition=ToolDefinition(
                name="retrieve_knowledge",
                description=(
                    "Search the enterprise knowledge base for passages "
                    "relevant to a question. Returns ranked passages with "
                    "scores and citations."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural-language search query.",
                        },
                        "tenant_id": {
                            "type": "string",
                            "description": "Tenant scope filter.",
                        },
                        "source_type": {
                            "type": "string",
                            "enum": ["policy", "contract", "technical", "wiki", "email"],
                            "description": "Optional source filter.",
                        },
                    },
                    "required": ["query"],
                },
            ),
            handler=retrieve_knowledge,
        ))
