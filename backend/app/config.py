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

    model_planner: str = "gemini/gemini-2.5-flash-lite"
    model_answer: str = "gemini/gemini-2.5-flash"
    model_sql: str = "gemini/gemini-2.5-flash"
    model_judge: str = "gemini/gemini-2.5-pro"
    model_embedding: str = "gemini/gemini-embedding-001"
    embedding_dim: int = 768

    llm_timeout_s: float = 30.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
