import psycopg
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.llm import client as llm
from app.main import app


def test_healthz():
    assert TestClient(app).get("/healthz").status_code == 200


def test_models_come_from_env(monkeypatch):
    monkeypatch.setenv("MODEL_ANSWER", "anthropic/claude-sonnet-5-5")
    assert Settings().model_answer == "anthropic/claude-sonnet-5-5"


@pytest.mark.db
@pytest.mark.parametrize("db", ["billing_database_url", "app_database_url"])
def test_db_and_vector_extension(db):
    with psycopg.connect(getattr(get_settings(), db)) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        assert conn.execute("SELECT '[1,2,3]'::vector <-> '[1,2,4]'::vector").fetchone()[0] == 1.0


needs_chat = pytest.mark.skipif(
    not llm.has_credentials(llm.model_for("answer")), reason="no LLM credential in env/.env"
)
needs_embed = pytest.mark.skipif(
    llm.model_for("embedding").startswith("local/")
    or not llm.has_credentials(llm.model_for("embedding")),
    reason="no embedding API credential (MODEL_EMBEDDING is local or unset)",
)


@pytest.mark.llm
@needs_chat
async def test_real_model_call():
    resp = await llm.complete("answer", [{"role": "user", "content": "Reply with the word: pong"}])
    assert "pong" in resp.choices[0].message.content.lower()


@pytest.mark.llm
@needs_embed
async def test_real_embedding_call():
    vecs = await llm.embed(["hello world", "late fee policy"])
    assert len(vecs) == 2 and len(vecs[0]) == get_settings().embedding_dim
