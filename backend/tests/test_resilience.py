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
    assert br.state == "half-open"
    assert br.allow()  # the one trial call
    assert not br.allow()  # nothing else while the trial is in flight
    br.record(True)
    assert br.state == "closed" and br.allow()


def test_breaker_failed_trial_reopens_at_once():
    br = resilience.CircuitBreaker("x", open_s=0.05)
    for _ in range(4):
        br.record(False)
    time.sleep(0.06)
    assert br.allow()
    br.record(False)  # one failure is enough: no need to fill the window again
    assert br.state == "open" and not br.allow()


def test_breaker_needs_min_calls_and_majority_failures():
    br = resilience.CircuitBreaker("x")
    for _ in range(3):
        br.record(False)
    assert br.state == "closed"  # too few calls to judge
    br = resilience.CircuitBreaker("x")
    for ok in (True, True, False, False):
        br.record(ok)
    assert br.state == "closed"  # 50% is not past 50%
    br.record(False)
    assert br.state == "open"


def test_breaker_forgets_failures_outside_the_window():
    br = resilience.CircuitBreaker("x", window_s=0.05)
    for _ in range(3):
        br.record(False)
    time.sleep(0.06)
    br.record(False)
    assert br.state == "closed"


@pytest.mark.parametrize(
    "status,retried",
    [(429, True), (500, True), (503, True), (504, True), (400, False), (401, False)],
)
async def test_retry_only_on_timeout_429_and_5xx(monkeypatch, status, retried):
    class E(Exception):
        status_code = status

    calls = transport(monkeypatch, lambda m, n, kw: E() if m == P else {"ok": 1})
    await llm.complete("answer", [{"role": "user", "content": "x"}])
    assert calls == ([P, P, B] if retried else [P, B])


async def test_retry_waits_with_jitter(monkeypatch):
    sleeps = []
    real_sleep = asyncio.sleep

    async def spy(d, *a, **k):
        sleeps.append(d)
        await real_sleep(0)

    monkeypatch.setattr(llm.asyncio, "sleep", spy)
    transport(monkeypatch, lambda m, n, kw: TimeoutErr() if n == 1 else {"ok": 1})
    for _ in range(5):
        await llm.complete("answer", [{"role": "user", "content": "x"}])
        resilience.reset()
    backoffs = [d for d in sleeps if d > 0]
    assert backoffs and all(0.2 <= d <= 0.5 for d in backoffs)


async def test_primary_hang_is_cut_by_timeout_then_backup(monkeypatch):
    async def fake(**kw):
        if kw["model"] == P:
            await asyncio.sleep(30)
        return completion({"ok": 1}, model=kw["model"])

    monkeypatch.setattr(llm, "_acompletion", fake)
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)
    t0 = time.perf_counter()
    await llm.complete("answer", [{"role": "user", "content": "x"}], timeout=0.3, budget=2.0)
    assert llm.LAST_CALL.get()["model"] == B
    assert time.perf_counter() - t0 < 2.0


async def test_total_budget_bounds_all_attempts(monkeypatch):
    async def slow(**kw):
        await asyncio.sleep(30)

    monkeypatch.setattr(llm, "_acompletion", slow)
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)
    t0 = time.perf_counter()
    with pytest.raises(llm.LLMUnavailable):
        await llm.complete("answer", [{"role": "user", "content": "x"}], timeout=0.4, budget=0.6)
    assert time.perf_counter() - t0 < 0.9


def test_fault_switches_ignore_unknown_names():
    assert "bogus" not in resilience.set_faults(bogus=True)
    assert resilience.check("sql_error") is None
    resilience.set_faults(sql_error=True)
    with pytest.raises(resilience.InjectedFault):
        resilience.check("sql_error")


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


@db
async def test_embedding_slower_than_its_timeout_uses_full_text(monkeypatch):
    from app.tools import retrieval

    async def slow_embed(texts, **kw):
        await asyncio.sleep(5)

    monkeypatch.setattr(llm, "embed", slow_embed)
    t0 = time.perf_counter()
    res = await retrieval.search("receiver rental fee per month", "dish")
    assert res.mode == "fts" and res.embedding_failed and res.passages
    assert time.perf_counter() - t0 < get_settings().timeout_embedding_s + 1.0


@db
async def test_embedding_breaker_opens_and_stops_calling(monkeypatch):
    from app.tools import retrieval

    calls = []

    async def failing(texts, **kw):
        calls.append(texts)
        raise RuntimeError("down")

    monkeypatch.setattr(llm, "embed", failing)
    for i in range(6):
        await retrieval.search(f"modem return policy question {i}", "boost")
    assert resilience.breaker("embedding").state == "open"
    assert len(calls) == 4  # later searches skip the embedding call entirely


@db
async def test_slow_billing_query_falls_back_to_overview(monkeypatch):
    from app.tools import sql_tool

    def slow(customer_id):
        time.sleep(1.0)

    monkeypatch.setitem(sql_tool.TOOLS, "last_invoices", slow)
    monkeypatch.setattr(get_settings(), "timeout_sql_s", 0.3)
    transport(
        monkeypatch,
        lambda m, n, kw: {
            "need_suggestion": True,
            "route": "sql",
            "sql_tool": "last_invoices",
            "query_rewrite": "x",
            "intent": "payment",
        },
    )
    t0 = time.perf_counter()
    r = await pipeline.run_turn(_ctx("C001", "What was my last bill?"), "What was my last bill?")
    assert time.perf_counter() - t0 < 1.0
    assert r.sql["source"] == "fallback_overview" and r.degradation_level == 3
    assert "TimeoutError" in r.degradation_reason


@db
async def test_slow_planner_falls_back_to_keyword_router(monkeypatch):
    def behaviour(m, n, kw):
        return _answering(m, n, kw)

    async def fake(**kw):
        if "route a live customer-service call" in kw["messages"][0]["content"]:
            await asyncio.sleep(30)
        return completion(behaviour(kw["model"], 0, kw), model=kw["model"])

    monkeypatch.setattr(llm, "_acompletion", fake)
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)
    t0 = time.perf_counter()
    r = await pipeline.run_turn(
        _ctx("C006", "How much is the late fee?"), "How much is the late fee?"
    )
    plan_ms = next(s for s in r.steps if s["name"] == "plan")["latency_ms"]
    assert r.plan["source"] == "heuristic" and r.answer and r.degradation_level == 0
    assert plan_ms < get_settings().timeout_planner_s * 2.5 * 1000 + 300
    assert time.perf_counter() - t0 < 5


@db
async def test_generation_stops_before_the_turn_deadline(monkeypatch):
    """Default per-call timeouts (6 s, 12 s with retry and backup) are longer than a
    short turn deadline: the turn must still end with sources inside the deadline."""

    async def fake(**kw):
        if "route a live customer-service call" in kw["messages"][0]["content"]:
            return completion(_answering(kw["model"], 0, kw), model=kw["model"])
        await asyncio.sleep(30)

    monkeypatch.setattr(llm, "_acompletion", fake)
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)
    monkeypatch.setattr(get_settings(), "turn_deadline_s", 2.5)
    t0 = time.perf_counter()
    r = await pipeline.run_turn(
        _ctx("C006", "How much is the late fee?"), "How much is the late fee?"
    )
    assert time.perf_counter() - t0 < 2.5
    assert r.degradation_level == 2 and r.answer is None and r.citations


@db
async def test_no_regenerate_without_time_left(monkeypatch):
    """A first answer that fails validation near the deadline: skip the rewrite and show
    the sources, rather than start a model call that cannot finish."""
    answers = []

    async def fake(**kw):
        if "route a live customer-service call" in kw["messages"][0]["content"]:
            return completion(_answering(kw["model"], 0, kw), model=kw["model"])
        answers.append(kw["model"])
        await asyncio.sleep(1.6)
        return completion(
            {"answer": "The late fee is $999.00 [D1].", "citations": ["D1"]}, model=kw["model"]
        )

    monkeypatch.setattr(llm, "_acompletion", fake)
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)
    monkeypatch.setattr(get_settings(), "turn_deadline_s", 2.5)
    t0 = time.perf_counter()
    r = await pipeline.run_turn(
        _ctx("C006", "How much is the late fee?"), "How much is the late fee?"
    )
    assert time.perf_counter() - t0 < 2.5
    assert len(answers) == 1 and r.answer is None and r.degradation_level == 2
    assert "out of time" in r.degradation_reason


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
