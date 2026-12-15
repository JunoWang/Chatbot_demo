"""Component 8 acceptance criteria, end to end through the API and the SSE stream.

Unlike test_api.py, the real llm.complete() runs here (retries, backup, breakers, fault
switches); only the provider transport is faked.
"""

import asyncio
import re
import time

import httpx
import pytest

from app.agent import planner
from app.api.service import service
from app.config import get_settings
from app.llm import client as llm
from app.llm import resilience

from .fake_llm import completion
from .test_api import SSEReader, _new, _token

pytestmark = pytest.mark.db

S = get_settings()
P, B = S.model_answer, S.model_answer_backup
QUESTION = "What is the late fee policy?"  # a policy question: docs route only


async def fake_transport(**kw):
    msgs = kw["messages"]
    if "route a live customer-service call" in msgs[0]["content"]:
        p = planner.heuristic_plan(msgs[-1]["content"].split("Latest customer turn:")[-1])
        return completion(
            {
                k: getattr(p, k)
                for k in ("need_suggestion", "route", "sql_tool", "query_rewrite", "intent", "risk")
            },
            model=kw["model"],
        )
    marks = re.findall(r"^\[(D\d+)\]", msgs[1]["content"], re.M)
    return completion(
        {"answer": f"Check the late fee policy [{marks[0]}].", "citations": marks[:1]},
        model=kw["model"],
    )


@pytest.fixture(scope="module")
def server():
    mp = pytest.MonkeyPatch()
    mp.setattr(llm, "has_credentials", lambda m: True)
    mp.setattr(llm, "_acompletion", fake_transport)
    import socket
    import threading

    import uvicorn

    from app.main import app

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    th.join(5)
    mp.undo()


@pytest.fixture(scope="module")
def client(server):
    c = httpx.Client(base_url=server, timeout=30)
    tok = c.post("/api/login", json={"rep_id": "rep1", "password": "demo"}).json()["token"]
    c.headers["Authorization"] = f"Bearer {tok}"
    yield c
    c.close()


@pytest.fixture(autouse=True)
def _clean():
    resilience.reset()
    yield
    resilience.reset()


def _ask(server, client, text=QUESTION, cid="C006"):
    conv = _new(client, cid)
    sse = SSEReader(server, conv, _token(client))
    sse.start()
    sse.wait_for("overview")
    client.post(
        f"/api/conversations/{conv}/events", json={"seq": 1, "speaker": "customer", "text": text}
    )
    return conv, sse


def _trace(client, sid, until, timeout=10.0):
    """The trace is written in the background; poll until `until(trace)` holds."""
    end = time.time() + timeout
    t = None
    while time.time() < end:
        r = client.get(f"/api/suggestions/{sid}/trace")
        if r.status_code == 200:
            t = r.json()
            if until(t):
                return t
        time.sleep(0.2)
    raise AssertionError(f"trace incomplete: {t}")


def test_primary_down_switch_backup_answers_and_trace_shows_it(server, client):
    r = client.post("/api/admin/faults", json={"primary_model_down": True})
    assert r.json()["primary_model_down"] is True
    conv, sse = _ask(server, client)
    done = sse.wait_for("suggestion.done", timeout=15)[0]["data"]
    sse.stop = True
    assert done["answer"] and done["degradation_level"] == 1
    assert done["model_version"] == B and B in done["degradation_reason"]
    assert sse.wait_for("suggestion.delta")  # it still streams

    t = _trace(
        client,
        done["suggestion_id"],
        lambda t: any(c["step"] == "generate" for c in t["llm_calls"]) and t["spans"],
    )
    assert t["degradation_level"] == 1 and t["model_version"] == B
    gen = next(s for s in t["steps"] if s["name"] == "generate")
    assert gen["detail"]["backup"] is True
    assert any("primary_model_down" in e for e in gen["detail"]["errors"])
    assert {c["model"] for c in t["llm_calls"] if c["step"] == "generate"} == {B}
    span = next(s for s in t["spans"] if s["name"] == "generate")
    assert span["attributes"]["detail.backup"] is True


def test_all_models_down_shows_passages_and_no_answer(server, client):
    client.post("/api/admin/faults", json={"all_models_down": True})
    conv, sse = _ask(server, client)
    done = sse.wait_for("suggestion.done", timeout=15)[0]["data"]
    sse.stop = True
    assert done["answer"] is None and done["degradation_level"] == 2
    assert "all models unavailable" in done["degradation_reason"]
    assert done["citations"] and all(c["text"] for c in done["citations"])
    assert not [e for e in sse.events if e["type"] == "suggestion.delta"]  # nothing generated
    assert done["plan"]["source"] == "heuristic"  # the planner fell back too


def test_level4_unavailable_then_assist_resumes(server, client, monkeypatch):
    import psycopg

    async def db_down(*a, **k):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(service, "_run", db_down)
    conv, sse = _ask(server, client)
    err = sse.wait_for("error", timeout=10)[0]["data"]
    assert err["code"] == "unavailable" and err["degradation_level"] == 4
    assert "OperationalError" in err["message"] and "resume" in err["message"]

    monkeypatch.undo()
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)
    client.post(
        f"/api/conversations/{conv}/events",
        json={"seq": 2, "speaker": "customer", "text": "And can I set up AutoPay to avoid it?"},
    )
    done = sse.wait_for("suggestion.done", timeout=15)[0]["data"]
    sse.stop = True
    assert done["answer"] and done["degradation_level"] == 0


def test_a_hung_turn_ends_at_the_deadline(server, client, monkeypatch):
    async def hang(*a, **k):
        await asyncio.sleep(60)

    monkeypatch.setattr(service, "_run", hang)
    monkeypatch.setattr(get_settings(), "turn_deadline_s", 1.0)
    conv, sse = _ask(server, client)
    t_sent = time.perf_counter()
    err = sse.wait_for("error", timeout=10)
    sse.stop = True
    assert err[0]["data"]["code"] == "deadline"
    assert err[0]["t"] - t_sent < 1.0 + 1.5  # debounce (~0.6 s) + deadline + slack


def test_slow_models_give_sources_inside_the_deadline(server, client, monkeypatch):
    """Every model hangs, with the default per-call timeouts: the rep gets the passages
    before the turn deadline, not a 'timed out' error."""

    async def hang(**kw):
        await asyncio.sleep(60)

    monkeypatch.setattr(llm, "_acompletion", hang)
    monkeypatch.setattr(get_settings(), "turn_deadline_s", 3.0)
    conv, sse = _ask(server, client)
    done = sse.wait_for("suggestion.done", timeout=10)[0]["data"]
    sse.stop = True
    assert not [e for e in sse.events if e["type"] == "error"]
    assert done["answer"] is None and done["degradation_level"] == 2 and done["citations"]
    assert done["total_ms"] < 3000


def test_degraded_suggestions_count_in_the_degradation_rate(server, client):
    client.post("/api/admin/faults", json={"all_models_down": True})
    conv, sse = _ask(server, client)
    sid = sse.wait_for("suggestion.done", timeout=15)[0]["data"]["suggestion_id"]
    sse.stop = True
    t = _trace(client, sid, lambda t: True)
    assert t["degradation_level"] == 2
    m = client.get("/api/metrics").json()
    assert m["degradation_rate"] and m["degradation_rate"] > 0


def test_breakers_endpoint_shows_an_open_breaker(server, client, monkeypatch):
    async def failing(**kw):
        if kw["model"] == P:
            raise RuntimeError("primary down")
        return await fake_transport(**kw)

    monkeypatch.setattr(llm, "_acompletion", failing)
    for i in range(5):  # min_calls failures in the window open it
        conv, sse = _ask(server, client, text=f"What is the late fee policy, part {i}?")
        done = sse.wait_for("suggestion.done", timeout=15)[0]["data"]
        sse.stop = True
        assert done["answer"] and done["degradation_level"] == 1
        if resilience.breaker(f"model:{P}").state == "open":
            break
    states = client.get("/api/admin/breakers").json()
    assert states.get(f"model:{P}") == "open"
