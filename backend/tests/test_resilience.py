"""Component 8: retries, backup model, circuit breaker, fault injection, ladder levels."""

import asyncio
import json
import re
import time

import pytest

from app.agent import pipeline
from app.config import get_settings
from app.llm import client as llm
from app.llm import resilience

from .fake_llm import completion


@pytest.fixture(autouse=True)
def _clean():
    resilience.reset()
    yield
    resilience.reset()


class TimeoutErr(Exception):
    status_code = 504


def transport(monkeypatch, behaviour):
    """Mock the litellm transport. behaviour(model, n) returns content or raises."""
    calls = []

    async def fake(**kw):
        calls.append(kw["model"])
        out = behaviour(kw["model"], len(calls), kw)
        if isinstance(out, Exception):
            raise out
        return completion(out, model=kw["model"])

    monkeypatch.setattr(llm, "_acompletion", fake)
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)
    return calls


S = get_settings()
P, B = S.model_answer, S.model_answer_backup


# ------------------------------------------------------------------ client level
async def test_retry_once_then_backup(monkeypatch):
    calls = transport(monkeypatch, lambda m, n, kw: TimeoutErr() if m == P else {"ok": 1})
    await llm.complete("answer", [{"role": "user", "content": "x"}])
    assert calls == [P, P, B]  # primary, one retry, then backup
    assert llm.LAST_CALL.get()["backup"] and llm.LAST_CALL.get()["retries"] == 1


async def test_non_retryable_error_goes_to_backup_without_retry(monkeypatch):
    calls = transport(monkeypatch, lambda m, n, kw: ValueError("bad") if m == P else {"ok": 1})
    await llm.complete("answer", [{"role": "user", "content": "x"}])
    assert calls == [P, B]


async def test_primary_fault_switch(monkeypatch):
    calls = transport(monkeypatch, lambda m, n, kw: {"ok": 1})
    resilience.set_faults(primary_model_down=True)
    await llm.complete("answer", [{"role": "user", "content": "x"}])
    assert calls == [B] and llm.LAST_CALL.get()["backup"]


async def test_all_models_down(monkeypatch):
    calls = transport(monkeypatch, lambda m, n, kw: {"ok": 1})
    resilience.set_faults(all_models_down=True)
    with pytest.raises(llm.LLMUnavailable):
        await llm.complete("answer", [{"role": "user", "content": "x"}])
    assert calls == []


async def test_circuit_breaker_opens_and_skips_primary(monkeypatch):
    calls = transport(monkeypatch, lambda m, n, kw: ValueError("down") if m == P else {"ok": 1})
    for _ in range(4):
        await llm.complete("answer", [{"role": "user", "content": "x"}])
    assert resilience.breaker(f"model:{P}").state == "open"
    calls.clear()
    await llm.complete("answer", [{"role": "user", "content": "x"}])
    assert calls == [B]  # primary skipped while open


def test_breaker_half_open_after_cooldown():
    br = resilience.CircuitBreaker("x", open_s=0.05)
    for _ in range(4):
        br.record(False)
    assert not br.allow()
    time.sleep(0.06)
    assert br.allow() and br.state == "closed"


# ------------------------------------------------------------------ ladder (DB)
db = pytest.mark.db


def _ctx(cid, q):
    ov = pipeline.overview_for(cid)
    return pipeline.TurnContext(cid, ov["brand"], ov, [{"speaker": "customer", "text": q}])


def _answering(model, n, kw):
    msgs = kw["messages"]
    if "route a live customer-service call" in msgs[0]["content"]:
        return {
            "need_suggestion": True,
            "route": "docs",
            "query_rewrite": "late payment fee",
            "intent": "policy_question",
        }
    marks = re.findall(r"^\[(D\d+)\]", msgs[1]["content"], re.M)
    return {"answer": f"See the late fee policy [{marks[0]}].", "citations": [marks[0]]}


@db
async def test_level0_normal(monkeypatch):
    transport(monkeypatch, _answering)
    r = await pipeline.run_turn(
        _ctx("C006", "How much is the late fee?"), "How much is the late fee?"
    )
    assert r.degradation_level == 0 and r.answer


@db
async def test_level1_backup_model(monkeypatch):
    transport(monkeypatch, _answering)
    resilience.set_faults(primary_model_down=True)
    r = await pipeline.run_turn(
        _ctx("C006", "How much is the late fee?"), "How much is the late fee?"
    )
    assert r.degradation_level == 1 and r.answer and r.model_version == B
    gen = next(s for s in r.steps if s["name"] == "generate")
    assert gen["detail"]["backup"] is True  # visible in the trace


@db
async def test_level2_sources_only_when_all_models_down(monkeypatch):
    transport(monkeypatch, _answering)
    resilience.set_faults(all_models_down=True)
    r = await pipeline.run_turn(
        _ctx("C006", "How much is the late fee?"), "How much is the late fee?"
    )
    assert r.degradation_level == 2 and r.answer is None
    assert r.citations and "all models unavailable" in r.degradation_reason
    assert r.plan["source"] == "heuristic"  # planner fell back too


@db
async def test_level3_keyword_search_and_overview(monkeypatch):
    transport(monkeypatch, _answering)
    # (a fresh question: a cached query vector would legitimately bypass the outage)
    resilience.set_faults(all_models_down=True, embedding_down=True)
    r = await pipeline.run_turn(
        _ctx("C006", "What is the late payment charge amount?"),
        "What is the late payment charge amount?",
    )
    assert r.degradation_level == 3 and r.citations
    retrieve = next(s for s in r.steps if s["name"] == "retrieve")
    assert retrieve["detail"]["mode"] == "fts" and retrieve["detail"]["embedding_failed"]


@db
async def test_sql_error_falls_back_to_overview(monkeypatch):
    transport(
        monkeypatch,
        lambda m, n, kw: (
            {
                "need_suggestion": True,
                "route": "sql",
                "sql_tool": "last_invoices",
                "query_rewrite": "x",
                "intent": "payment",
            }
            if "route a live" in kw["messages"][0]["content"]
            else {"answer": "I can't see the billing details right now.", "citations": []}
        ),
    )
    resilience.set_faults(sql_error=True)
    r = await pipeline.run_turn(_ctx("C001", "What was my last bill?"), "What was my last bill?")
    assert r.sql["source"] == "fallback_overview"
    assert "billing lookup failed" in (r.degradation_reason or "")


@db
async def test_embedding_down_uses_full_text_only(monkeypatch):
    from app.tools import retrieval

    resilience.set_faults(embedding_down=True)
    res = await retrieval.search("receiver rental charge", "dish")
    assert res.mode == "fts" and res.embedding_failed and res.passages


@db
async def test_slow_model_cannot_hang_the_turn(monkeypatch):
    async def slow(**kw):
        await asyncio.sleep(30)

    monkeypatch.setattr(llm, "_acompletion", slow)
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)
    monkeypatch.setattr(get_settings(), "timeout_generate_s", 0.3)
    monkeypatch.setattr(get_settings(), "timeout_planner_s", 0.2)
    t0 = time.perf_counter()
    r = await pipeline.run_turn(
        _ctx("C006", "How much is the late fee?"), "How much is the late fee?"
    )
    elapsed = time.perf_counter() - t0
    assert r.degradation_level >= 2 and elapsed < get_settings().turn_deadline_s
    assert elapsed < 6, elapsed


def test_fault_env_var(monkeypatch):
    import importlib

    monkeypatch.setenv("FAULTS", "embedding_down,sql_error")
    mod = importlib.reload(resilience)
    try:
        assert mod.faults()["embedding_down"] and mod.faults()["sql_error"]
    finally:
        monkeypatch.delenv("FAULTS")
        importlib.reload(resilience)


def test_admin_fault_endpoints():
    from fastapi.testclient import TestClient

    from app.api.auth import issue_token
    from app.main import app

    c = TestClient(app)
    h = {"Authorization": f"Bearer {issue_token('rep1')}"}
    assert c.post("/api/admin/faults", json={"primary_model_down": True}, headers=h).json()[
        "primary_model_down"
    ]
    assert c.get("/api/admin/faults", headers=h).json()["primary_model_down"] is True
    assert json.dumps(c.get("/api/admin/breakers", headers=h).json())
