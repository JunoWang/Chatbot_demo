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


# --------------------------------------------------------------- config and model switching
REPO = Settings.model_config["env_file"].parent
ROLES = ["planner", "answer", "sql", "judge", "embedding"]


@pytest.fixture
def fresh_settings():
    """Clear the settings cache around a test that changes the environment."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_settings_read_env_file(tmp_path, monkeypatch):
    # the real .env may already be mirrored into os.environ, which takes precedence
    monkeypatch.delenv("MODEL_PLANNER", raising=False)
    monkeypatch.delenv("LLM_TIMEOUT_S", raising=False)
    env = tmp_path / ".env"
    env.write_text("MODEL_PLANNER=openai/gpt-x\nLLM_TIMEOUT_S=7\nUNKNOWN_KEY=ignored\n")
    s = Settings(_env_file=env)
    assert s.model_planner == "openai/gpt-x" and s.llm_timeout_s == 7


def test_environment_overrides_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("MODEL_SQL=gemini/from-file\n")
    monkeypatch.setenv("MODEL_SQL", "gemini/from-env")
    assert Settings(_env_file=env).model_sql == "gemini/from-env"


@pytest.mark.parametrize("role", ROLES)
def test_every_role_has_its_own_model_setting(role, monkeypatch, fresh_settings):
    monkeypatch.setenv(f"MODEL_{role.upper()}", f"test/{role}-model")
    assert llm.model_for(role) == f"test/{role}-model"


async def test_switching_model_in_env_changes_the_model_called(monkeypatch, fresh_settings):
    """The acceptance criterion: a model switch is an env change, never a code change."""
    from .fake_llm import completion

    seen = []

    async def fake(**kw):
        seen.append(kw["model"])
        return completion({"ok": True}, model=kw["model"])

    monkeypatch.setattr(llm, "_acompletion", fake)
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)
    for model in ("gemini/model-a", "anthropic/model-b"):
        monkeypatch.setenv("MODEL_ANSWER", model)
        get_settings.cache_clear()
        await llm.complete("answer", [{"role": "user", "content": "hi"}])
    assert seen == ["gemini/model-a", "anthropic/model-b"]


async def test_embedding_model_and_dimension_come_from_env(monkeypatch, fresh_settings):
    calls = []

    async def fake_aembedding(**kw):
        calls.append(kw)
        return type(
            "R", (), {"data": [{"embedding": [0.0] * kw["dimensions"]} for _ in kw["input"]]}
        )()

    monkeypatch.setattr(llm.litellm, "aembedding", fake_aembedding)
    monkeypatch.setenv("MODEL_EMBEDDING", "gemini/embed-x")
    monkeypatch.setenv("EMBEDDING_DIM", "256")
    vecs = await llm.embed(["a", "b"], task="RETRIEVAL_QUERY")
    assert len(vecs) == 2 and len(vecs[0]) == 256
    assert calls[0]["model"] == "gemini/embed-x" and calls[0]["dimensions"] == 256
    assert calls[0]["task_type"] == "RETRIEVAL_QUERY"


@pytest.mark.parametrize(
    "model,env,expected",
    [
        ("gemini/gemini-2.5-flash", {"GEMINI_API_KEY": "k"}, True),
        ("gemini/gemini-2.5-flash", {}, False),
        ("vertex_ai/gemini-2.5-pro", {"GOOGLE_CLOUD_PROJECT": "p"}, True),
        ("anthropic/claude-x", {"ANTHROPIC_API_KEY": "k"}, True),
        ("openai/gpt-x", {"GEMINI_API_KEY": "k"}, False),  # wrong provider's key
        ("local/hash", {}, True),
        ("unknown-provider/x", {"GEMINI_API_KEY": "k"}, False),
    ],
)
def test_has_credentials(model, env, expected, monkeypatch):
    monkeypatch.setattr(llm, "_load_dotenv_into_environ", lambda: None)
    for keys in llm._CREDENTIAL_ENV.values():
        for k in keys:
            monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert llm.has_credentials(model) is expected


def test_usage_of_tolerates_missing_fields():
    from .fake_llm import completion

    u = llm.usage_of(completion({"a": 1}, model="m"))
    assert u["model"] == "m"
    assert llm.usage_of(object()) == {
        "model": None,
        "prompt_tokens": None,
        "completion_tokens": None,
    }


# --------------------------------------------------------------- offline embedder
def test_local_embedder_is_deterministic_normalized_and_sized():
    import math

    from app.llm.local_embed import embed_one

    a, b = embed_one("late payment fee", 768), embed_one("late payment fee", 768)
    assert a == b and len(a) == 768
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0, rel_tol=1e-6)
    assert len(embed_one("late payment fee", 128)) == 128


def test_local_embedder_ranks_related_text_higher():
    from app.llm.local_embed import embed_one

    def cos(x, y):
        return sum(p * q for p, q in zip(x, y, strict=True))

    q = embed_one("How much is the late fee?", 768)
    near = embed_one("A $5.00 late payment fee is added when a bill is paid late.", 768)
    far = embed_one("Point the satellite dish south to find the signal.", 768)
    assert cos(q, near) > cos(q, far)


async def test_local_embedding_needs_no_network(monkeypatch, fresh_settings):
    async def boom(**kw):
        raise AssertionError("local/hash must not call the network")

    monkeypatch.setattr(llm.litellm, "aembedding", boom)
    monkeypatch.setenv("MODEL_EMBEDDING", "local/hash")
    vecs = await llm.embed(["hello"])
    assert len(vecs[0]) == get_settings().embedding_dim


# --------------------------------------------------------------- repo scaffold
def test_healthz_body():
    r = TestClient(app).get("/healthz")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_env_file_is_ignored_and_example_is_complete():
    ignored = (REPO / ".gitignore").read_text().splitlines()
    assert ".env" in ignored
    example = (REPO / ".env.example").read_text()
    for role in ROLES:
        assert f"MODEL_{role.upper()}=" in example, f"MODEL_{role.upper()} missing"
    assert "GEMINI_API_KEY=" in example
    # the example holds no real secret
    assert all(
        not line.split("=", 1)[1].strip()
        for line in example.splitlines()
        if line.startswith(("GEMINI_API_KEY=", "ANTHROPIC_API_KEY=", "OPENAI_API_KEY="))
    )


def test_makefile_has_the_required_targets():
    import re

    targets = set(re.findall(r"^([\w-]+):", (REPO / "Makefile").read_text(), re.M))
    assert {"up", "test", "lint", "seed", "db", "migrate"} <= targets


def test_compose_runs_postgres16_with_pgvector():
    compose = (REPO / "infra" / "docker-compose.yml").read_text()
    assert "pgvector/pgvector:pg16" in compose
    init = (REPO / "infra" / "initdb" / "01-databases.sql").read_text().lower()
    assert "create database billing" in init and "create database app" in init


def test_ci_runs_lint_and_tests_on_every_push():
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text()
    assert "push" in ci and "ruff check" in ci and "pytest" in ci


def test_api_health_for_the_frontend():
    # The frontend polls /api/health: Cloud Run's front end answers /healthz itself (404).
    assert TestClient(app).get("/api/health").json() == {"status": "ok"}
