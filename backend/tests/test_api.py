"""Component 6: API endpoints against a live uvicorn server (LLM mocked, real DB)."""

import json
import re
import socket
import threading
import time

import httpx
import pytest
import uvicorn

from app.agent import planner
from app.llm import client as llm

from .fake_llm import completion

pytestmark = pytest.mark.db


async def fake_complete(role, msgs, **kw):
    sys_prompt = msgs[0]["content"]
    if role == "planner":
        p = planner.heuristic_plan(msgs[-1]["content"].split("Latest customer turn:")[-1].strip())
        return completion(
            {
                k: getattr(p, k)
                for k in ("need_suggestion", "route", "sql_tool", "query_rewrite", "intent", "risk")
            }
        )
    if "Summarize a finished customer-service call" in sys_prompt:
        return completion(
            {
                "summary": "Customer asked why the bill went up; the loyalty promotion had ended.",
                "reason_code": "billing_inquiry",
                "follow_ups": ["Offer retention promotion if eligible"],
            }
        )
    material = msgs[1]["content"]
    marks = re.findall(r"^\[(D\d+|S1)\]", material, re.M)
    return completion(
        {
            "answer": f"Explain what changed on the bill using the details below [{marks[0]}].",
            "citations": marks[:1],
            "confidence": "high",
        }
    )


@pytest.fixture(scope="module")
def server():
    mp = pytest.MonkeyPatch()
    mp.setattr(llm, "has_credentials", lambda m: True)
    mp.setattr(llm, "complete", fake_complete)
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


class SSEReader(threading.Thread):
    """Collects SSE events from the stream endpoint in the background."""

    def __init__(self, base, conv, token, last_event_id=None):
        super().__init__(daemon=True)
        self.url = f"{base}/api/conversations/{conv}/stream?token={token}"
        self.headers = {"Last-Event-ID": str(last_event_id)} if last_event_id else {}
        self.events: list[dict] = []
        self.stop = False

    def run(self):
        with httpx.stream("GET", self.url, headers=self.headers, timeout=None) as r:
            ev: dict = {}
            for line in r.iter_lines():
                if self.stop:
                    return
                if line.startswith("id: "):
                    ev["id"] = int(line[4:])
                elif line.startswith("event: "):
                    ev["type"] = line[7:]
                elif line.startswith("data: "):
                    ev["data"] = json.loads(line[6:])
                    ev["t"] = time.perf_counter()
                    self.events.append(ev)
                    ev = {}

    def wait_for(self, type_, n=1, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end:
            got = [e for e in self.events if e["type"] == type_]
            if len(got) >= n:
                return got
            time.sleep(0.02)
        raise AssertionError(f"no {type_} event; got {[e['type'] for e in self.events]}")


def _token(client):
    return client.headers["Authorization"][7:]


def _new(client, cid="C001"):
    r = client.post("/api/conversations", json={"customer_id": cid})
    assert r.status_code == 201
    return r.json()["conversation_id"]


def test_requires_login(server):
    assert httpx.get(f"{server}/api/customers").status_code == 401
    assert (
        httpx.post(f"{server}/api/login", json={"rep_id": "rep1", "password": "x"}).status_code
        == 401
    )


def test_full_flow(server, client):
    conv = _new(client, "C001")
    sse = SSEReader(server, conv, _token(client))
    sse.start()
    sse.wait_for("overview")
    lines = ["Hi, I'm calling about my bill.", "It went up this month.", "Why did my bill go up?"]
    for i, t in enumerate(lines, 1):
        assert (
            client.post(
                f"/api/conversations/{conv}/events",
                json={"seq": i, "speaker": "customer", "text": t},
            ).status_code
            == 202
        )
    done = sse.wait_for("suggestion.done")[0]["data"]
    deltas = [e for e in sse.events if e["type"] == "suggestion.delta"]
    assert len(deltas) > 1, "suggestion should stream in several deltas"
    assert "".join(e["data"]["text"] for e in deltas) == done["answer"]
    assert done["plan"]["route"] == "both" and done["sql"]["source"].startswith("tool:")
    progress = [e["data"]["stage"] for e in sse.events if e["type"] == "progress"]
    assert "sql" in progress

    r = client.post(
        f"/api/suggestions/{done['suggestion_id']}/feedback", json={"verdict": "accept"}
    )
    assert r.status_code == 201
    summary = client.post(f"/api/conversations/{conv}/end").json()
    assert summary["reason_code"] == "billing_inquiry" and summary["follow_ups"]
    state = client.get(f"/api/conversations/{conv}").json()
    assert state["conversation"]["status"] == "ended" and len(state["suggestions"]) == 1
    sse.stop = True


def test_debounce_one_analysis_for_burst(server, client):
    from app.api.service import service

    conv = _new(client, "C006")
    before = service.analyses_started
    for i, t in enumerate(["How much", "is the late", "fee if I pay late?"], 1):
        client.post(
            f"/api/conversations/{conv}/events", json={"seq": i, "speaker": "customer", "text": t}
        )
        time.sleep(0.1)
    time.sleep(2.0)
    assert service.analyses_started - before == 1


def test_duplicate_event_ignored(server, client):
    conv = _new(client, "C006")
    sse = SSEReader(server, conv, _token(client))
    sse.start()
    body = {"seq": 1, "speaker": "customer", "text": "How do I set up AutoPay?"}
    assert client.post(f"/api/conversations/{conv}/events", json=body).json()["duplicate"] is False
    assert client.post(f"/api/conversations/{conv}/events", json=body).json()["duplicate"] is True
    sse.wait_for("suggestion.done")
    time.sleep(1.2)
    assert len([e for e in sse.events if e["type"] == "suggestion.done"]) == 1
    sse.stop = True


def test_first_suggestion_latency(server, client):
    """Last sentence -> first delta, including the 800 ms debounce (LLM mocked)."""
    lat = []
    for _ in range(5):
        conv = _new(client, "C006")
        sse = SSEReader(server, conv, _token(client))
        sse.start()
        sse.wait_for("overview")
        t0 = time.perf_counter()
        client.post(
            f"/api/conversations/{conv}/events",
            json={"seq": 1, "speaker": "customer", "text": "Can I pause my service?"},
        )
        first = sse.wait_for("suggestion.delta")[0]
        lat.append(first["t"] - t0)
        sse.stop = True
    assert sorted(lat)[-1] <= 2.0, lat


def test_sql_progress_within_1500ms(server, client):
    conv = _new(client, "C002")
    sse = SSEReader(server, conv, _token(client))
    sse.start()
    sse.wait_for("overview")
    t0 = time.perf_counter()
    client.post(
        f"/api/conversations/{conv}/events",
        json={"seq": 1, "speaker": "customer", "text": "I was charged twice last month"},
    )
    end = time.time() + 5
    while time.time() < end:
        sql_prog = [
            e for e in sse.events if e["type"] == "progress" and e["data"]["stage"] == "sql"
        ]
        if sql_prog:
            break
        time.sleep(0.02)
    assert sql_prog and sql_prog[0]["t"] - t0 <= 1.5
    sse.stop = True


def test_reconnect_replays_missed_events(server, client):
    conv = _new(client, "C006")
    client.post(
        f"/api/conversations/{conv}/events",
        json={"seq": 1, "speaker": "customer", "text": "How do I set up AutoPay?"},
    )
    time.sleep(2.0)  # suggestion produced while nobody was listening
    sse = SSEReader(server, conv, _token(client), last_event_id=1)
    sse.start()
    sse.wait_for("suggestion.done")
    ids = [e["id"] for e in sse.events if "id" in e]  # pings carry no id
    assert ids == sorted(ids) and ids[0] == 2  # replay starts after Last-Event-ID
    sse.stop = True


def test_rep_ad_hoc_question(server, client):
    conv = _new(client, "C004")
    sse = SSEReader(server, conv, _token(client))
    sse.start()
    client.post(
        f"/api/conversations/{conv}/ask",
        json={"question": "What is the proration policy for upgrades?"},
    )
    done = sse.wait_for("suggestion.done")[0]["data"]
    assert done["ad_hoc"] is True and done["plan"]["route"] == "docs"
    sse.stop = True


def test_search_by_keyword_and_meaning(server, client):
    conv = _new(client, "C005")
    client.post(
        f"/api/conversations/{conv}/events",
        json={
            "seq": 1,
            "speaker": "customer",
            "text": "There is an international roaming charge from Mexico I never used",
        },
    )
    time.sleep(1.5)
    client.post(f"/api/conversations/{conv}/end")
    hits = client.get("/api/search", params={"q": "roaming Mexico"}).json()
    hit = next(h for h in hits if h["conversation_id"] == conv)
    assert "keyword" in hit["matched"]
    hits = client.get("/api/search", params={"q": "why the bill increased after promotion"}).json()
    assert any("meaning" in h["matched"] for h in hits)
