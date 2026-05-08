# SentinelIQ — Enterprise Multi-Agent Intelligence Platform

**SentinelIQ** is a production-grade, multi-agent AI platform that combines RAG, vector search,
fine-tuned embeddings, and orchestrated LLM reasoning to handle real enterprise workloads:
knowledge management, compliance auditing, analytics, and research synthesis.

## Architecture for SentinelIQ

```
┌─────────────────────────────────────────────────────────────────────┐
│                      FastAPI Gateway (Python)                        │
│                  + TypeScript SDK / React Frontend                   │
└────────────────────────────────┬────────────────────────────────────┘
                                 │
                    ┌────────────▼─────────────┐
                    │   Orchestrator Agent     │  (LangGraph state machine)
                    │   - Task decomposition   │
                    │   - Agent routing        │
                    │   - Result synthesis     │
                    └────────────┬─────────────┘
                                 │
        ┌────────────┬───────────┼───────────┬────────────┐
        │            │           │           │            │
   ┌────▼────┐ ┌─────▼────┐ ┌────▼────┐ ┌────▼────┐ ┌────▼─────┐
   │Knowledge│ │Compliance│ │Analytics│ │Research │ │  Safety  │
   │  Agent  │ │  Agent   │ │  Agent  │ │  Agent  │ │  Guard   │
   │ (RAG)   │ │(Policy)  │ │(SQL+ML) │ │ (Web)   │ │(Classify)│
   └────┬────┘ └─────┬────┘ └────┬────┘ └────┬────┘ └────┬─────┘
        │            │           │           │            │
        └────────────┴───────────┼───────────┴────────────┘
                                 │
            ┌────────────────────┼────────────────────┐
            │                    │                    │
       ┌────▼────┐         ┌─────▼──────┐       ┌─────▼─────┐
       │ Qdrant  │         │  Postgres  │       │   Redis   │
       │ Vectors │         │ Metadata   │       │  Cache +  │
       │         │         │ + Audit    │       │  Sessions │
       └─────────┘         └────────────┘       └───────────┘
            ▲
            │
   ┌────────┴──────────┐
   │ Embedding Service │  (HuggingFace + PyTorch, custom fine-tuned)
   │  - BGE-large      │
   │  - Domain adapter │
   └───────────────────┘
```

## Tech Stack

- **Python 3.11** — main backend, agents, ML
- **TypeScript** — SDK + React frontend
- **PyTorch** — embedding fine-tuning, custom classifiers
- **HuggingFace Transformers** — base models (BGE, DeBERTa for safety)
- **LangGraph** — agent orchestration state machine
- **Qdrant** — vector database
- **PostgreSQL + pgvector** — metadata, audit trail
- **Redis** — caching, session state
- **FastAPI** — async API gateway
- **Anthropic Claude / OpenAI** — reasoning LLMs (pluggable)

## Why Multi-Agent?

Single-LLM solutions fail in enterprise contexts because:
1. **Context bloat** — stuffing policies + data + tools into one prompt degrades accuracy
2. **No specialization** — compliance reasoning differs from analytics reasoning
3. **No audit trail** — regulators require traceable agent actions
4. **No safety boundary** — one misaligned tool call exposes the whole system

SentinelIQ uses *specialist agents* with bounded scopes, mediated by an Orchestrator that
maintains a verifiable execution trace.
