from __future__ import annotations

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://matchlens:matchlens@localhost:5432/matchlens"
    secret_key: str = "change-me-in-production"
    cookie_secure: bool = False
    admin_emails: str = ""  # comma-separated; matching emails become admins on registration
    log_level: str = "INFO"

    # Vectors: "pgvector" uses the Postgres extension; "python" stores float[] and
    # computes cosine in Python (for environments without the extension).
    vector_backend: str = "pgvector"
    embedder: str = "fastembed"  # fastembed | hash (hash = offline dev/CI stand-in)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    llm_provider: str = "groq"  # groq | fake
    llm_api_key: str = ""
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_fast_model: str = "llama-3.1-8b-instant"
    llm_judge_model: str = "llama-3.3-70b-versatile"
    llm_timeout_s: float = 8.0

    explain_top_n: int = 10  # LLM explanations for the top N; the rest use the template
    explain_budget_s: float = 5.0  # total wall-clock budget for the explanation stage
    explain_concurrency: int = 5

    usd_inr: float = 85.0
    max_upload_bytes: int = 5_000_000

    @field_validator("database_url")
    @classmethod
    def _driver_prefix(cls, v: str) -> str:
        for old in ("postgres://", "postgresql://"):
            if v.startswith(old):
                return "postgresql+psycopg://" + v[len(old):]
        return v

    @property
    def admin_email_set(self) -> set[str]:
        return {e.strip().lower() for e in self.admin_emails.split(",") if e.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
