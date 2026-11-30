"""Application settings, loaded from the environment / `.env`."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration for the service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM provider ---
    openai_api_key: str | None = None
    model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    request_timeout: float = Field(default=60.0, gt=0)

    # --- Knowledge base / RAG ---
    persist_dir: str = "./chroma_db"
    collection: str = "costume_knowledge"
    data_dir: str = "./data"
    retrieval_k: int = Field(default=4, ge=1, le=20)
    chunk_size: int = Field(default=800, ge=100)
    chunk_overlap: int = Field(default=100, ge=0)
    max_context_chars: int = Field(default=6000, ge=500)

    # --- Conversation ---
    max_history_messages: int = Field(default=20, ge=0, le=200)
    max_history_chars: int = Field(default=12000, ge=0)

    # --- Domain guardrails ---
    enforce_domain: bool = True
    cite_sources: bool = True
    domain_scope: str = (
        "costumes, fashion, styling, historical dress, textiles, fabrics, "
        "accessories, costume history and theatrical or cosplay design"
    )
    blocked_topics: str = (
        "writing code, programming help, cryptocurrency trading, stock picks, "
        "medical diagnosis, legal advice, partisan politics"
    )

    # --- App ---
    app_name: str = "costume-Chat"
    api_key: str | None = None
    rate_limit_per_minute: int = Field(default=60, ge=0)
    cors_origins: str = "*"
    log_level: str = "INFO"

    @property
    def blocked_topic_list(self) -> list[str]:
        return [item.strip().lower() for item in self.blocked_topics.split(",") if item.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        values = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        return values or ["*"]

    @property
    def history_limit(self) -> int:
        return self.max_history_messages


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (import-time friendly)."""

    return Settings()
