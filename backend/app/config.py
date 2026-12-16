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

    model_planner: str = "gemini/gemini-3.5-flash-lite"
    # Flash-Lite with minimal thinking answers in under a second; Flash took 30-50 s per
    # call when measured on 2026-12-15, so it is the backup.
    model_answer: str = "gemini/gemini-3.5-flash-lite"
    model_sql: str = "gemini/gemini-3.5-flash-lite"
    model_judge: str = "gemini/gemini-3.5-flash"
    # Backups (component 8): used after one retry on timeout / 429 / 5xx, or when the
    # primary's circuit breaker is open. Empty = no backup for that role.
    model_planner_backup: str = "gemini/gemini-3.5-flash"
    model_answer_backup: str = "gemini/gemini-3.5-flash"
    model_sql_backup: str = "gemini/gemini-3.5-flash"
    model_judge_backup: str = ""
    model_embedding: str = "gemini/gemini-embedding-001"
    embedding_dim: int = 768

    llm_timeout_s: float = 30.0
    # Gemini 3+ "thinks" by default, which costs seconds per call and blows the per-step
    # timeouts. Sent as LiteLLM's reasoning_effort to Gemini models only; empty = model default.
    llm_reasoning_effort: str = "minimal"
    llm_max_concurrency: int = 16  # per-instance cap on in-flight model calls

    # API
    auth_secret: str = "dev-only-auth-secret"
    demo_password: str = "demo"  # shared rep password; set a real one when deployed
    static_dir: str = ""  # built frontend to serve at /; empty = frontend/dist if built
    debounce_ms: int = 800
    turn_deadline_s: float = 20.0
    agent_engine: str = "pipeline"  # pipeline | adk
    demo_mode: bool = True  # enables fault-injection switches

    # Per-step timeouts (seconds)
    timeout_planner_s: float = 0.8
    timeout_embedding_s: float = 0.5
    timeout_retrieval_s: float = 0.3
    timeout_sql_s: float = 3.0
    timeout_generate_s: float = 6.0  # per model attempt (answers are validated, then streamed)

    # Retrieval: below this top cosine similarity the tool returns "no confident result".
    # Calibrated per embedding model with evals/retrieval_eval.py.
    retrieval_min_similarity: float = 0.25
    # Keyword-only mode (embedding down) has no similarity score: require the top passage
    # to contain more than half of the question's terms. Measured on the retrieval golden
    # set: rejects all 6 unanswerable questions, keeps 28 of 36 answerable ones.
    retrieval_fts_min_coverage: float = 0.55


@lru_cache
def get_settings() -> Settings:
    return Settings()
