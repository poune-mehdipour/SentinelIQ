"""
SentinelIQ — Configuration management.

Uses pydantic-settings for type-safe env-driven config. All secrets are read
from environment; nothing is ever hardcoded.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ─── Application ──────────────────────────────────────────────────────
    app_name: str = "SentinelIQ"
    app_version: str = "1.0.0"
    environment: Literal["development", "staging", "production"] = "development"
    log_level: str = "INFO"

    # ─── API ──────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])

    # ─── LLM Providers ────────────────────────────────────────────────────
    # Pluggable: Anthropic primary, OpenAI fallback
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    primary_llm_provider: Literal["anthropic", "openai"] = "anthropic"
    primary_llm_model: str = "claude-sonnet-4-5"
    fallback_llm_model: str = "gpt-4o"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 4096

    # ─── Vector Database (Qdrant) ─────────────────────────────────────────
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: SecretStr | None = None
    qdrant_collection_knowledge: str = "siq_knowledge"
    qdrant_collection_compliance: str = "siq_compliance"

    # ─── PostgreSQL ───────────────────────────────────────────────────────
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "sentineliq"
    postgres_password: SecretStr = SecretStr("changeme")
    postgres_db: str = "sentineliq"

    @property
    def postgres_dsn(self) -> str:
        pw = self.postgres_password.get_secret_value()
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{pw}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    # ─── Redis ────────────────────────────────────────────────────────────
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: SecretStr | None = None

    @property
    def redis_url(self) -> str:
        pw = self.redis_password.get_secret_value() if self.redis_password else None
        auth = f":{pw}@" if pw else ""
        return f"redis://{auth}{self.redis_host}:{self.redis_port}/{self.redis_db}"

    # ─── Embeddings (HuggingFace) ─────────────────────────────────────────
    embedding_model_name: str = "BAAI/bge-large-en-v1.5"
    embedding_dimension: int = 1024
    embedding_device: Literal["cpu", "cuda", "mps"] = "cpu"
    embedding_batch_size: int = 32
    embedding_max_seq_length: int = 512
    embedding_cache_dir: Path = Path("./.cache/hf-models")

    # Domain-adapted (fine-tuned) model path — produced by training pipeline
    embedding_domain_adapter_path: Path | None = None

    # ─── Safety classifier (HuggingFace + PyTorch) ───────────────────────
    safety_model_name: str = "microsoft/deberta-v3-base"
    safety_threshold: float = 0.85

    # ─── RAG ──────────────────────────────────────────────────────────────
    rag_chunk_size: int = 512
    rag_chunk_overlap: int = 64
    rag_top_k: int = 8
    rag_rerank_top_k: int = 4
    rag_min_score: float = 0.55

    # ─── Agent execution ──────────────────────────────────────────────────
    agent_max_iterations: int = 12
    agent_timeout_seconds: int = 180
    agent_circuit_breaker_threshold: int = 3


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()  # type: ignore[call-arg]
