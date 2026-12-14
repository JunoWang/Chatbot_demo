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


# ------------------------------------------------------------------ auth
def test_auth_rejects_bad_tokens(server):
    from app.api import auth

    good = auth.issue_token("rep1")
    rep, exp, sig = good.rsplit(".", 2)
    bad = [
        "garbage",
        f"rep1.{exp}.{'0' * 32}",  # wrong signature
        f"rep2.{exp}.{sig}",  # signature for someone else
        f"rep1.{int(exp) + 10}.{sig}",  # extended expiry
        f"ghost.{exp}.{auth._sign(f'ghost.{exp}')}",  # signed but unknown rep
        f"rep1.1.{auth._sign('rep1.1')}",  # expired
    ]
    for t in bad:
        r = httpx.get(f"{server}/api/customers", headers={"Authorization": f"Bearer {t}"})
        assert r.status_code == 401, t
    assert httpx.get(f"{server}/api/customers", params={"token": good}).status_code == 200
    assert (
        httpx.post(f"{server}/api/login", json={"rep_id": "nobody", "password": "demo"}).status_code
        == 401
    )


def test_every_api_route_needs_login(server):
    from app.main import app

    open_routes = {"/api/login"}
    for route in app.routes:
        path = getattr(route, "path", "")
        if not path.startswith("/api") or path in open_routes:
            continue
        url = server + re.sub(r"\{[^}]+\}", "x", path)
        for method in route.methods - {"HEAD", "OPTIONS"}:
            r = httpx.request(method, url, json={}, timeout=10)
            assert r.status_code == 401, (method, path, r.status_code)


# ------------------------------------------------------------------ input checks
def test_bad_inputs_are_rejected(server, client):
    assert client.post("/api/conversations", json={"customer_id": "C99999"}).status_code == 404
    conv = _new(client, "C006")
    ev = f"/api/conversations/{conv}/events"
    for body in (
        {"seq": 0, "speaker": "customer", "text": "hi"},
        {"seq": 1, "speaker": "robot", "text": "hi"},
        {"seq": 1, "speaker": "customer", "text": ""},
        {"seq": 1, "speaker": "customer", "text": "   "},
        {"seq": 1, "speaker": "customer", "text": "x" * 2001},
    ):
        assert client.post(ev, json=body).status_code == 422, body
    assert (
        client.post(
            "/api/conversations/cv_nope/events",
            json={"seq": 1, "speaker": "customer", "text": "hi"},
        ).status_code
        == 404
    )
    assert (
        client.post("/api/conversations/cv_nope/ask", json={"question": "hi?"}).status_code == 404
    )
    assert client.post("/api/conversations/cv_nope/end").status_code == 404
    assert client.get("/api/conversations/cv_nope").status_code == 404
    assert client.get("/api/conversations/cv_nope/stream").status_code == 404
    assert (
        client.post("/api/suggestions/sg_nope/feedback", json={"verdict": "accept"}).status_code
        == 404
    )
    assert (
        client.post("/api/suggestions/sg_nope/feedback", json={"verdict": "love it"}).status_code
        == 422
    )


def test_bad_last_event_id_is_treated_as_start(server, client):
    conv = _new(client, "C006")
    for hdr in ("abc", "-5", ""):
        sse = SSEReader(server, conv, _token(client))
        sse.headers = {"Last-Event-ID": hdr}
        sse.start()
        sse.wait_for("overview")  # replayed from the start, no 500
        sse.stop = True


def test_edited_feedback_needs_the_edited_text(server, client):
    conv = _new(client, "C006")
    sse = SSEReader(server, conv, _token(client))
    sse.start()
    client.post(
        f"/api/conversations/{conv}/events",
        json={"seq": 1, "speaker": "customer", "text": "How do I set up AutoPay?"},
    )
    sid = sse.wait_for("suggestion.done")[0]["data"]["suggestion_id"]
    fb = f"/api/suggestions/{sid}/feedback"
    assert client.post(fb, json={"verdict": "accept_edited"}).status_code == 422
    assert (
        client.post(
            fb, json={"verdict": "accept_edited", "edited_text": "Set up AutoPay in the app."}
        ).status_code
        == 201
    )
    assert client.post(fb, json={"verdict": "reject", "reason": "wrong topic"}).status_code == 201
    sse.stop = True


# ------------------------------------------------------------------ conversation rules
def test_rep_speech_does_not_trigger_analysis(server, client):
    from app.api.service import service

    conv = _new(client, "C006")
    before = service.analyses_started
    r = client.post(
        f"/api/conversations/{conv}/events",
        json={"seq": 1, "speaker": "rep", "text": "How can I help you today?"},
    )
    assert r.json()["analysis"] == "not scheduled"
    time.sleep(1.2)
    assert service.analyses_started == before


def test_events_after_end_are_refused(server, client):
    conv = _new(client, "C006")
    client.post(f"/api/conversations/{conv}/end")
    r = client.post(
        f"/api/conversations/{conv}/events",
        json={"seq": 1, "speaker": "customer", "text": "Wait, one more thing?"},
    )
    assert r.status_code == 409
    assert (
        client.post(f"/api/conversations/{conv}/ask", json={"question": "late fee?"}).status_code
        == 409
    )
    assert client.post(f"/api/conversations/{conv}/end").status_code == 409


def test_new_sentence_retracts_streaming_suggestion_and_keeps_the_question(
    server, client, monkeypatch
):
    """Customer keeps talking mid-stream: the partial card is retracted, and the next
    analysis still covers the first sentence (it was never answered)."""
    from app.api import service as svc

    monkeypatch.setattr(svc, "DELTA_PAUSE_S", 0.4)
    conv = _new(client, "C006")
    sse = SSEReader(server, conv, _token(client))
    sse.start()
    client.post(
        f"/api/conversations/{conv}/events",
        json={"seq": 1, "speaker": "customer", "text": "How do I set up AutoPay?"},
    )
    sse.wait_for("suggestion.delta")
    client.post(
        f"/api/conversations/{conv}/events",
        json={"seq": 2, "speaker": "customer", "text": "And is there a discount for it?"},
    )
    retracted = sse.wait_for("suggestion.retracted")[0]["data"]
    done = sse.wait_for("suggestion.done", timeout=20)[0]["data"]
    assert done["suggestion_id"] != retracted["suggestion_id"]
    assert "AutoPay" in done["question"] and "discount" in done["question"]
    sse.stop = True


def test_ad_hoc_question_is_not_cancelled_by_speech(server, client, monkeypatch):
    from app.api import service as svc

    monkeypatch.setattr(svc, "DELTA_PAUSE_S", 0.2)
    conv = _new(client, "C004")
    sse = SSEReader(server, conv, _token(client))
    sse.start()
    client.post(
        f"/api/conversations/{conv}/ask",
        json={"question": "What is the proration policy for upgrades?"},
    )
    sse.wait_for("suggestion.delta")
    client.post(
        f"/api/conversations/{conv}/events",
        json={"seq": 1, "speaker": "customer", "text": "Hello?"},
    )
    done = sse.wait_for("suggestion.done", timeout=15)
    assert any(d["data"]["ad_hoc"] for d in done)
    assert not [e for e in sse.events if e["type"] == "suggestion.retracted"]
    sse.stop = True


def test_writes_are_persisted_and_state_survives_a_restart(server, client):
    from app.api.service import service

    conv = _new(client, "C006")
    sse = SSEReader(server, conv, _token(client))
    sse.start()
    client.post(
        f"/api/conversations/{conv}/events",
        json={"seq": 1, "speaker": "customer", "text": "How do I set up AutoPay?"},
    )
    sse.wait_for("suggestion.done")
    sse.stop = True
    service.convs.pop(conv)  # as if the process restarted: state comes back from Postgres
    r = client.post(
        f"/api/conversations/{conv}/events",
        json={"seq": 1, "speaker": "customer", "text": "How do I set up AutoPay?"},
    )
    assert r.json()["duplicate"] is True
    state = client.get(f"/api/conversations/{conv}").json()
    assert [m["seq"] for m in state["messages"]] == [1]
    assert len(state["suggestions"]) == 1
    assert state["suggestions"][0]["prompt_version"]


def test_concurrent_publishes_get_unique_ids():
    import asyncio

    from app.api.events import EventBus

    async def go():
        b = EventBus()
        evs = await asyncio.gather(
            *[b.publish("cv_conc_test", "progress", {"i": i}) for i in range(30)]
        )
        await b.drain()
        return [e.id for e in evs]

    ids = asyncio.run(go())
    assert sorted(ids) == list(range(ids and min(ids), min(ids) + 30))


# ------------------------------------------------------------------ search, upload
def test_search_odd_queries(server, client):
    for q in ("the", "", "'; DROP TABLE messages; --", "late & | ! fee"):
        r = client.get("/api/search", params={"q": q})
        assert r.status_code == 200 and isinstance(r.json(), list), q


def test_document_upload_is_searchable(server, client, tmp_path, monkeypatch):
    import shutil

    from app.api import routes
    from app.ingestion.run import ingest_dir
    from app.tools.retrieval import search

    from .conftest import REPO

    shutil.copytree(REPO / "data" / "docs", tmp_path / "data" / "docs")
    monkeypatch.setattr(routes, "REPO_ROOT", tmp_path)
    body = {
        "brand": "boost",
        "doc_type": "policy",
        "title": "Pet Insurance Add-on",
        "body": "Boost customers can add pet insurance for $7.00 per month per pet.",
        "effective_from": "2026-01-01",
    }
    try:
        r = client.post("/api/documents", json=body)
        assert r.status_code == 201, r.text
        assert r.json()["doc_id"] == "boost/upload-pet-insurance-add-on"
        res = __import__("asyncio").run(search("pet insurance", "boost", mode="fts"))
        assert res.passages and res.passages[0].doc_id == "boost/upload-pet-insurance-add-on"
        for bad in (
            {**body, "title": "!!!"},
            {**body, "brand": "att"},
            {**body, "effective_from": "soon"},
            {**body, "body": "short"},
        ):
            assert client.post("/api/documents", json=bad).status_code == 422, bad
    finally:
        __import__("asyncio").run(ingest_dir(REPO / "data" / "docs"))  # retire the upload


def test_confirm_edited_summary(server, client):
    conv = _new(client, "C006")
    url = f"/api/conversations/{conv}/summary"
    assert client.post(url, json={"summary": "Too early to confirm this."}).status_code == 409
    assert (
        client.post(
            "/api/conversations/cv_nope/summary", json={"summary": "Nothing to see here."}
        ).status_code
        == 404
    )
    client.post(
        f"/api/conversations/{conv}/events",
        json={"seq": 1, "speaker": "customer", "text": "How do I set up AutoPay?"},
    )
    time.sleep(1.5)
    generated = client.post(f"/api/conversations/{conv}/end").json()["summary"]
    assert client.post(url, json={"summary": "short"}).status_code == 422

    edited = "Customer set up AutoPay with a debit card; walked through the app steps."
    s = client.post(url, json={"summary": edited}).json()
    assert s["summary"] == edited and s["edited"] is True and s["confirmed_by"] == "rep1"
    assert s["generated_summary"] == generated and s["confirmed_at"]
    conv_row = client.get(f"/api/conversations/{conv}").json()["conversation"]
    assert conv_row["summary_text"] == edited and conv_row["summary"]["edited"] is True

    # confirming the generated text unchanged is not an edit
    s = client.post(url, json={"summary": generated}).json()
    assert s["edited"] is False and s["generated_summary"] == generated

    # search uses the confirmed text (confirm the edit again; the last call reset it)
    client.post(url, json={"summary": edited})
    hits = client.get("/api/search", params={"q": "set up AutoPay with a debit card"}).json()
    hit = next(h for h in hits if h["conversation_id"] == conv)
    assert "meaning" in hit["matched"] and hit["summary"] == edited
