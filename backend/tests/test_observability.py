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
