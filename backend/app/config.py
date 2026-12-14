"""Settings loaded from environment / .env (pydantic-settings)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    database_url: str = "postgresql://postgres:postgres@localhost:5433/postgres"
    billing_database_url: str = "postgresql://postgres:postgres@localhost:5433/billing"
    app_database_url: str = "postgresql://postgres:postgres@localhost:5433/app"
    # Read-only agent login for billing views. Empty -> derived from billing_database_url.
    agent_ro_database_url: str = ""
    # Signs the per-session customer scope (see billing migration). Set a real secret in prod.
    scope_secret: str = "dev-only-change-me"

    @property
    def agent_ro_url(self) -> str:
        if self.agent_ro_database_url:
            return self.agent_ro_database_url
        from urllib.parse import urlsplit, urlunsplit

        u = urlsplit(self.billing_database_url)
        host = u.netloc.rsplit("@", 1)[-1]
        return urlunsplit(u._replace(netloc=f"agent_ro:agent_ro@{host}"))

    model_planner: str = "gemini/gemini-2.5-flash-lite"
    model_answer: str = "gemini/gemini-2.5-flash"
    model_sql: str = "gemini/gemini-2.5-flash"
    model_judge: str = "gemini/gemini-2.5-pro"
    model_embedding: str = "gemini/gemini-embedding-001"
    embedding_dim: int = 768

    llm_timeout_s: float = 30.0
    llm_max_concurrency: int = 16  # per-instance cap on in-flight model calls

    # API
    auth_secret: str = "dev-only-auth-secret"
    debounce_ms: int = 800
    turn_deadline_s: float = 20.0
    agent_engine: str = "pipeline"  # pipeline | adk

    # Retrieval: below this top cosine similarity the tool returns "no confident result".
    # Calibrated per embedding model with evals/retrieval_eval.py.
    retrieval_min_similarity: float = 0.25


@lru_cache
def get_settings() -> Settings:
    return Settings()
