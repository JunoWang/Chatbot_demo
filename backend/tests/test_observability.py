"""Component 9: redaction, structured logs, span tree, LLM call records, trace lookup."""

import io
import json
import re

import pytest

from app.observability.redact import redact


def test_redaction_patterns():
    s = (
        "Call me at (555) 123-4567 or 555.987.6543, email jo.doe@example.com, "
        "card 4111 1111 1111 1111 or 4111-1111-1111-1111, ssn 900-12-3456."
    )
    out = redact(s)
    for raw in ["123-4567", "987.6543", "jo.doe@example.com", "4111", "900-12-3456"]:
        assert raw not in out
    assert out.count("[PHONE]") == 2 and out.count("[CARD]") == 2
    assert "[EMAIL]" in out and "[SSN]" in out
    assert redact("Your bill is $51.99 due 2026-12-21, invoice INV-C001-202612") == (
        "Your bill is $51.99 due 2026-12-21, invoice INV-C001-202612"
    )


def test_logs_are_json_and_redacted():
    from app.observability import logging as obs

    buf = io.StringIO()
    obs.configure(stream=buf)
    obs.get_logger("t").info(
        "customer said",
        text="my number is 555-201-3344 and card 4000123412341234",
        conversation_id="cv_1",
        step="plan",
        latency_ms=12.5,
    )
    line = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert line["conversation_id"] == "cv_1" and line["step"] == "plan"
    assert "555-201-3344" not in line["text"] and "4000123412341234" not in line["text"]
    assert "[PHONE]" in line["text"] and "[CARD]" in line["text"]
    obs.configure()


db = pytest.mark.db


@db
async def test_trace_lookup_by_suggestion_id(monkeypatch):
    from app.agent import pipeline
    from app.db import store
    from app.llm import client as llm
    from app.observability import llm_records, metrics, tracing

    from .fake_llm import completion

    async def fake(**kw):
        sys_p = kw["messages"][0]["content"]
        if "route a live customer-service call" in sys_p:
            return completion(
                {
                    "need_suggestion": True,
                    "route": "both",
                    "sql_tool": "compare_last_two_invoices",
                    "query_rewrite": "why did my bill go up promotion ended",
                    "intent": "bill_explanation",
                },
                model=kw["model"],
            )
        m = re.findall(r"^\[(D\d+)\]", kw["messages"][1]["content"], re.M)
        return completion(
            {"answer": f"The loyalty discount ended [S1][{m[0]}].", "citations": ["S1", m[0]]},
            model=kw["model"],
        )

    monkeypatch.setattr(llm, "_acompletion", fake)
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)
    q = "Why did my bill go up? Call me back at 555-201-3344, card 4111111111111111."
    ov = pipeline.overview_for("C001")
    ctx = pipeline.TurnContext(
        "C001",
        "boost",
        ov,
        [{"speaker": "customer", "text": q}],
        conversation_id="cv_obs_test",
        rep_id="rep1",
    )
    store.create_conversation("cv_obs_test", "C001", "boost", "rep1")
    r = await pipeline.run_turn(ctx, q)
    store.save_suggestion("cv_obs_test", 1, r)
    await llm_records.drain()
    tracing.flush()

    t = metrics.trace(r.suggestion_id)
    assert t["trace_id"] == r.trace_id and len(t["trace_id"]) == 32
    names = {s["name"] for s in t["spans"]}
    assert {"suggestion", "plan", "retrieve", "embed", "sql", "generate", "validate"} <= names
    root = next(s for s in t["spans"] if s["name"] == "suggestion")
    assert all(s["parent_span_id"] for s in t["spans"] if s["name"] != "suggestion")
    assert root["attributes"]["suggestion_id"] == r.suggestion_id
    assert {s["name"] for s in t["steps"]} >= {"plan", "retrieve", "sql", "generate"}
    assert all(s["latency_ms"] >= 0 for s in t["steps"])
    assert t["model_version"] and t["prompt_version"] == "planner-v1+answer-v1"
    assert t["retrieved_chunks"] and t["total_ms"] > 0
    steps = {c["step"] for c in t["llm_calls"]}
    assert {"plan", "generate"} <= steps
    gen = next(c for c in t["llm_calls"] if c["step"] == "generate")
    assert gen["retrieved"] and gen["prompt_version"] == "planner-v1+answer-v1"
    for c in t["llm_calls"]:
        assert "555-201-3344" not in c["input_redacted"]
        assert "4111111111111111" not in c["input_redacted"]
    assert any("[PHONE]" in c["input_redacted"] for c in t["llm_calls"])
    # audit: who ran which SQL for which customer
    audit = next(a for a in t["audits"] if a["action"] == "sql.execute")
    assert audit["actor"] == "rep1" and audit["customer_id"] == "C001"
    assert "v_invoices" in audit["detail"]["sql"]

    m = metrics.metrics(60)
    assert m["suggestions"] >= 1 and m["latency_ms"]["p95"] is not None
    assert m["llm"] and "token_cost_usd" in m


@db
def test_llm_call_rows_keep_call_order_even_if_written_out_of_order():
    """Rows are written by background threads; `at` must be the call time, not the
    write time, or a trace can list a retry before the call that failed."""
    import time
    import uuid

    from app.db.conn import app_conn
    from app.observability import llm_records

    tid = uuid.uuid4().hex
    rows = []
    real_write = llm_records._write
    llm_records._write = rows.append  # capture instead of writing
    try:
        tok = llm_records.set_context(trace_id=tid, suggestion_id=f"sg_o{tid[:8]}", step="sql")
        for n in (1, 2):
            llm_records.record(
                role="sql",
                model="m",
                messages=[{"role": "user", "content": f"call {n}"}],
                output=f"out {n}",
                usage=None,
                latency_ms=5,
                retries=0,
                error=None,
            )
            time.sleep(0.01)
        llm_records.CALL_CTX.reset(tok)
    finally:
        llm_records._write = real_write
    for r in reversed(rows):  # second call written first
        real_write(r)
    with app_conn() as c:
        got = c.execute(
            "SELECT output_redacted FROM llm_calls WHERE trace_id = %s ORDER BY at", (tid,)
        ).fetchall()
    assert [g["output_redacted"] for g in got] == ["out 1", "out 2"]


@pytest.mark.parametrize(
    "raw,placeholder",
    [
        ("5552013344", "[PHONE]"),
        ("+1 555 201 3344", "[PHONE]"),
        ("1-555-201-3344", "[PHONE]"),
        ("3782 822463 10005", "[CARD]"),  # 15-digit, 4-6-5 grouping
        ("6011000990139424", "[CARD]"),
        ("4111 1111 1111 1111 111", "[CARD]"),  # 19 digits
        ("JO.DOE+bills@mail.example.co.uk", "[EMAIL]"),
        ("/stream?token=eyJhbGciOi.abc-def_1", "token=[REDACTED]"),
        ("Authorization: Bearer eyJhbGciOi.abc", "Bearer [REDACTED]"),
        ("?api_key=AIzaSyA-123", "api_key=[REDACTED]"),
    ],
)
def test_redaction_formats(raw, placeholder):
    out = redact(f"x {raw} y")
    assert placeholder in out
    for part in re.findall(r"\d{4,}|eyJ\w+|AIza\S+|@\S+", raw):
        assert part not in out


@pytest.mark.parametrize(
    "text",
    [
        "trace_id=e76fe18c86bbeff85042dd1234567890",  # hex id with a 10-digit run
        "span_id=0a8c4d5552013344",
        "latency_ms=226.47891601081938",  # float fraction, 14 digits
        "latency_ms=5.5552013344",
    ],
)
def test_redaction_leaves_ids_and_timings_alone(text):
    assert redact(text) == text


@pytest.mark.parametrize(
    "safe",
    [
        "Your bill is $1,234.56, up 12.5% since 2026-11-01",
        "invoice INV-C001-202612 for customer C001",
        "chunk boost/promotions#3 scored 0.0331",
        "trace 4bf92f3577b34da6a3ce929d0e0e4736 span 00f067aa0ba902b7",
        "the monkey=banana setting",
    ],
)
def test_redaction_leaves_business_data_alone(safe):
    assert redact(safe) == safe


def test_redact_obj_walks_nested_values():
    from app.observability.redact import redact_obj

    out = redact_obj({"a": ["call 555-201-3344", {"b": ("jo@example.com",)}], "n": 5, "z": None})
    assert out == {"a": ["call [PHONE]", {"b": ["[EMAIL]"]}], "n": 5, "z": None}


def test_server_logs_are_json_and_redacted():
    """uvicorn's own loggers (access lines, errors with tracebacks) go through the same
    JSON + redaction pipeline: the stream's login token is in its URL."""
    import logging

    from app.observability import logging as obs

    buf = io.StringIO()
    obs.configure(stream=buf)
    # uvicorn's --log-level sets these; an earlier test's server may have left WARNING.
    levels = {n: logging.getLogger(n).level for n in ("uvicorn.access", "uvicorn.error")}
    for n in levels:
        logging.getLogger(n).setLevel(logging.INFO)
    try:
        logging.getLogger("uvicorn.access").info(
            '%s - "%s %s HTTP/%s" %d',
            "127.0.0.1:5000",
            "GET",
            "/api/conversations/cv_1/stream?token=eyJhbGciOi.secret&last_event_id=4",
            "1.1",
            200,
        )
        try:
            raise ValueError("customer phone 555-201-3344")
        except ValueError:
            logging.getLogger("uvicorn.error").exception("handler failed for card 4111111111111111")
    finally:
        obs.configure()
        for n, lv in levels.items():
            logging.getLogger(n).setLevel(lv)
    lines = [json.loads(x) for x in buf.getvalue().strip().splitlines()]
    access, err = lines[-2], lines[-1]
    assert access["logger"] == "uvicorn.access" and access["level"] == "info"
    # (LiteLLM adds its own filter to this logger that rewrites it as "REDACTED")
    assert "REDACTED" in access["event"] and "secret" not in access["event"]
    assert err["level"] == "error" and "[CARD]" in err["event"]
    assert "ValueError" in err["exception"] and "555-201-3344" not in err["exception"]


@db
async def test_step_logs_carry_trace_conversation_step_and_latency(monkeypatch):
    from app.agent import pipeline
    from app.llm import client as llm
    from app.observability import logging as obs

    monkeypatch.setattr(llm, "has_credentials", lambda m: False)  # offline: no model calls
    buf = io.StringIO()
    obs.configure(stream=buf)
    try:
        ov = pipeline.overview_for("C006")
        q = "How do I set up AutoPay? My number is 555-201-3344."
        ctx = pipeline.TurnContext(
            "C006", ov["brand"], ov, [{"speaker": "customer", "text": q}], conversation_id="cv_log"
        )
        r = await pipeline.run_turn(ctx, q)
    finally:
        obs.configure()
    lines = [json.loads(x) for x in buf.getvalue().strip().splitlines()]
    steps = [x for x in lines if x["event"] == "step"]
    assert {s["step"] for s in steps} >= {"plan", "retrieve"}
    for s in steps:
        assert s["trace_id"] == r.trace_id and s["conversation_id"] == "cv_log"
        assert s["suggestion_id"] == r.suggestion_id and s["latency_ms"] >= 0
    summary = next(x for x in lines if x["event"] == "suggestion")
    assert summary["trace_id"] == r.trace_id and summary["latency_ms"] == r.total_ms
    assert "555-201-3344" not in buf.getvalue()


@db
def test_audit_records_are_redacted():
    import uuid

    from app.db.conn import app_conn
    from app.tools import sql_tool

    tid = uuid.uuid4().hex
    sql_tool._security_log(
        "rep1",
        "C001",
        "sql.blocked",
        {
            "sql": "SELECT * FROM v_invoices WHERE note = '555-201-3344'",
            "q": "card 4111111111111111",
        },
        tid,
    )
    with app_conn() as c:
        row = c.execute("SELECT detail FROM audits WHERE trace_id = %s", (tid,)).fetchone()
    detail = json.dumps(row["detail"])
    assert "555-201-3344" not in detail and "4111111111111111" not in detail
    assert "[PHONE]" in detail and "[CARD]" in detail and "v_invoices" in detail


@db
def test_span_attributes_are_redacted_when_stored():
    from app.db.conn import app_conn
    from app.observability import tracing

    with tracing.tracer().start_as_current_span("redaction-check") as sp:
        sp.set_attribute("detail.question", "call me on 555-201-3344")
        tid = tracing.current_trace_id()
    tracing.flush()
    with app_conn() as c:
        row = c.execute("SELECT attributes FROM spans WHERE trace_id = %s", (tid,)).fetchone()
    assert row["attributes"]["detail.question"] == "call me on [PHONE]"


def test_token_prices_match_the_most_specific_model():
    from app.observability.metrics import _price

    assert _price("gemini/gemini-2.5-flash-lite") == (0.10, 0.40)
    assert _price("gemini/gemini-2.5-flash") == (0.30, 2.50)
    assert _price("vertex_ai/gemini-2.5-pro") == (1.25, 10.00)
    assert _price("gemini/gemini-3.5-flash-lite") == (0.30, 2.50)
    assert _price("gemini/gemini-3.5-flash") == (1.50, 9.00)
    assert _price("local/hash") is None and _price(None) is None


@db
def test_trace_lookup_unknown_suggestion():
    from app.observability import metrics

    assert metrics.trace("sg_doesnotexist") is None
