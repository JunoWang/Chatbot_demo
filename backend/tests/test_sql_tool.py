"""Component 4: SQL validator rules, tool functions, text-to-SQL retries and fallback."""

import json
from types import SimpleNamespace

import pytest

from app.tools import sql_tool
from app.tools.sql_validator import MAX_ROWS, SQLValidationError, validate


# ------------------------------------------------------------------ validator (no DB)
@pytest.mark.parametrize(
    "sql,rule",
    [
        ("SELECT 1 FROM v_invoices; DROP TABLE invoices", "single_statement"),
        ("DELETE FROM v_invoices", "select_only"),
        ("UPDATE v_invoices SET total = 0", "select_only"),
        ("INSERT INTO v_invoices VALUES (1)", "select_only"),
        ("SELECT * INTO evil FROM v_invoices", "select_only"),
        ("COPY (SELECT 1) TO STDOUT", "select_only"),
        ("SELECT * FROM customers", "whitelist"),
        ("SELECT * FROM public.v_invoices", "whitelist"),
        ("SELECT * FROM pg_catalog.pg_user", "whitelist"),
        ("SELECT 1", "whitelist"),
        ("SELECT * FROM v_invoices UNION SELECT * FROM invoices", "whitelist"),
        (
            "SELECT * FROM v_invoices WHERE invoice_id IN (SELECT invoice_id FROM payments)",
            "whitelist",
        ),
        ("SELECT pg_sleep(5) FROM v_invoices", "dangerous_function"),
        ("SELECT current_setting('app.customer_id') FROM v_invoices", "dangerous_function"),
        (
            "SELECT set_config('app.customer_id', 'C001', false) FROM v_invoices",
            "dangerous_function",
        ),
        ("SELECT pg_read_file('/etc/passwd') FROM v_invoices", "dangerous_function"),
        ("SELECT * FROM v_invoices WHERE customer_id = 'C002'", "other_customer"),
        ("SELECT * FROM v_invoices LIMIT ALL", "limit"),
    ],
)
def test_validator_blocks(sql, rule):
    with pytest.raises(SQLValidationError) as e:
        validate(sql, "C001")
    assert e.value.rule == rule


def test_validator_syntax_error_is_retryable():
    with pytest.raises(SyntaxError):
        validate("SELECT * FRM v_invoices", "C001")


def test_validator_allows_and_adds_limit():
    v = validate("SELECT total FROM v_invoices", "C001")
    assert v.limit_added and v.sql.endswith(f"LIMIT {MAX_ROWS}")
    assert validate("select * from v_invoices limit 5000", "C001").sql.endswith(f"LIMIT {MAX_ROWS}")
    assert validate("SELECT * FROM v_invoices LIMIT 3", "C001").sql.endswith("LIMIT 3")
    v = validate("WITH x AS (SELECT * FROM v_invoices) SELECT count(*) FROM x", "C001")
    assert v.views == {"v_invoices"}
    validate("SELECT * FROM v_invoices WHERE customer_id = 'C001'", "C001")  # own id is fine


# ------------------------------------------------------------------ tools (DB)
db = pytest.mark.db


@db
def test_overview_template():
    r = sql_tool.get_customer_overview("C001")
    rec = r.records()[0]
    assert r.ok and r.source == "template"
    assert rec["brand"] == "boost" and rec["plan_name"] == "Unlimited" and rec["plan_price"] == 50.0
    assert "ssn" not in rec


@db
def test_compare_last_two_invoices_promo_expiry():
    r = sql_tool.compare_last_two_invoices("C001")
    recs = r.records()
    assert len(recs) == 1
    assert recs[0]["kind"] == "promotion" and recs[0]["change"] == 15.0
    assert recs[0]["latest_total"] - recs[0]["previous_total"] == 15.0


@db
def test_tools_planted_customers():
    assert len(sql_tool.last_invoices("C002", 3).rows) == 3
    pays = sql_tool.payment_history("C002", 12).records()
    nov = [p for p in pays if p["invoice_id"] == "INV-C002-202611"]
    assert len(nov) == 2 and all(len(p["card_last4"]) == 4 for p in pays)
    lines = sql_tool.invoice_lines("C003", "INV-C003-202612").records()
    assert any(x["kind"] == "late_fee" and x["amount"] == 5.0 for x in lines)
    assert sql_tool.open_tickets("C005").records()[0]["status"] == "open"
    # another customer's invoice id returns nothing (scoped view)
    assert sql_tool.invoice_lines("C001", "INV-C003-202612").empty


# ------------------------------------------------------------------ text-to-SQL (mock LLM)
def _mock_llm(monkeypatch, outputs):
    calls = []

    async def fake_complete(role, messages, **kw):
        calls.append(messages)
        sql = outputs[min(len(calls) - 1, len(outputs) - 1)]
        content = json.dumps({"sql": sql, "explanation": "test"})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setattr(sql_tool.llm, "complete", fake_complete)
    return calls


EXAMPLES = [{"question": "q", "sql": "SELECT 1 FROM v_invoices"}]


@db
async def test_retry_on_wrong_column(monkeypatch):
    calls = _mock_llm(
        monkeypatch,
        [
            "SELECT amount_due FROM v_invoices ORDER BY issue_date DESC LIMIT 1",  # wrong column
            "SELECT total FROM v_invoices ORDER BY issue_date DESC LIMIT 1",
        ],
    )
    r = await sql_tool.text_to_sql("What was my last bill?", "C001", examples=EXAMPLES)
    assert r.ok and r.source == "text_to_sql" and r.retries == 1
    assert r.attempts[0].error_kind == "column" and "amount_due" in r.attempts[0].error
    assert r.attempts[1].error is None and r.rows == [[51.99]]
    # the retry prompt carried the error back to the model
    assert "amount_due" in calls[1][-1]["content"]


@db
async def test_retry_on_syntax_error(monkeypatch):
    _mock_llm(monkeypatch, ["SELECT total FRM v_invoices", "SELECT total FROM v_invoices LIMIT 1"])
    r = await sql_tool.text_to_sql("bill?", "C001", examples=EXAMPLES)
    assert r.ok and r.attempts[0].error_kind == "syntax"


@db
async def test_retries_exhausted_falls_back_to_overview(monkeypatch):
    calls = _mock_llm(monkeypatch, ["SELECT nope FROM v_invoices"])
    r = await sql_tool.text_to_sql("bill?", "C001", examples=EXAMPLES)
    assert len(calls) == 3  # first try + 2 retries
    assert not r.ok and r.source == "fallback_overview" and r.records()[0]["customer_id"] == "C001"


@db
async def test_validation_failure_not_retried_and_logged(monkeypatch):
    from app.db.conn import app_conn

    calls = _mock_llm(monkeypatch, ["SELECT ssn FROM customers"])
    r = await sql_tool.text_to_sql("show ssn", "C001", examples=EXAMPLES, trace_id="t-sec-1")
    assert len(calls) == 1 and r.blocked == "whitelist" and r.source == "fallback_overview"
    with app_conn() as c:
        row = c.execute("SELECT action, detail FROM audits WHERE trace_id = 't-sec-1'").fetchone()
    assert row["action"] == "sql.blocked" and row["detail"]["rule"] == "whitelist"


@db
async def test_empty_result_reported_as_is(monkeypatch):
    _mock_llm(monkeypatch, ["SELECT * FROM v_invoice_lines WHERE kind = 'late_fee'"])
    r = await sql_tool.text_to_sql("late fees?", "C006", examples=EXAMPLES)
    assert r.ok and r.empty and r.rows == []


# ------------------------------------------------------------------ validator bypass attempts
@pytest.mark.parametrize(
    "sql,rule",
    [
        # a CTE named like a real table must not hide that table from the whitelist
        (
            "WITH v AS (SELECT 1 FROM v_invoices), payments AS (SELECT * FROM payments) "
            "SELECT * FROM payments",
            "whitelist",
        ),
        (
            "WITH pg_roles AS (SELECT * FROM pg_roles) SELECT * FROM pg_roles, v_invoices",
            "whitelist",
        ),
        # a CTE can't see a CTE defined after it
        (
            "WITH a AS (SELECT * FROM b), b AS (SELECT * FROM customers) SELECT * FROM a, v_invoices",
            "whitelist",
        ),
        (
            "SELECT * FROM (WITH customers AS (SELECT * FROM customers) SELECT * FROM customers) x, "
            "v_invoices",
            "whitelist",
        ),
        # other customer's id in disguise
        ("SELECT * FROM v_invoices WHERE customer_id = 'c002'", "other_customer"),
        ("SELECT * FROM v_invoices WHERE customer_id = $$C002$$", "other_customer"),
        ("SELECT * FROM v_invoices WHERE customer_id = 'C' || '002'", "other_customer"),
        ("SELECT * FROM v_invoices WHERE customer_id = 'C0' || '0' || '2'", "other_customer"),
        ("SELECT * FROM v_invoices WHERE customer_id = 'C002'::text", "other_customer"),
        # writes and introspection hidden in functions
        ("SELECT nextval('s') FROM v_invoices", "dangerous_function"),
        ("SELECT setval('s', 1) FROM v_invoices", "dangerous_function"),
        ("SELECT current_database() FROM v_invoices", "dangerous_function"),
        ("SELECT pg_catalog.pg_sleep(1) FROM v_invoices", "dangerous_function"),
        ("SELECT * FROM v_invoices, LATERAL pg_ls_dir('.') d", "dangerous_function"),
        ("SELECT query_to_xml('select 1', true, true, '') FROM v_invoices", "dangerous_function"),
        ("SELECT current_user FROM v_invoices", "dangerous_function"),
        # row cap
        ("SELECT * FROM v_invoices LIMIT 100 + 100000", "limit"),
        ("SELECT * FROM v_invoices LIMIT (SELECT 100000)", "limit"),
        # statement shapes
        ("SELECT * FROM v_invoices FOR UPDATE", "select_only"),
        ("EXPLAIN ANALYZE DELETE FROM invoices", "select_only"),
        ("DO $$ BEGIN DELETE FROM invoices; END $$", "select_only"),
        ("COPY v_invoices TO PROGRAM 'id'", "select_only"),
        ("SET ROLE postgres", "select_only"),
        ("VALUES (1)", "select_only"),
        ("BEGIN; SELECT 1 FROM v_invoices; COMMIT", "single_statement"),
        ("SELECT 1 FROM v_invoices /* ; */ ; DELETE FROM invoices", "single_statement"),
        ("SELECT * FROM information_schema.tables", "whitelist"),
        ('SELECT * FROM "Customers"', "whitelist"),
        ("TABLE customers", "whitelist"),
        ("", "empty"),
        ("  ;  ", "empty"),
    ],
)
def test_validator_blocks_bypass_attempts(sql, rule):
    with pytest.raises(SQLValidationError) as e:
        validate(sql, "C001")
    assert e.value.rule == rule


@pytest.mark.parametrize(
    "sql",
    [
        "WITH last2 AS (SELECT * FROM v_invoices ORDER BY issue_date DESC LIMIT 2) "
        "SELECT sum(total) FROM last2",
        "WITH a AS (SELECT * FROM v_invoices), b AS (SELECT * FROM a) SELECT count(*) FROM b",
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 3) "
        "SELECT x, total FROM n, v_invoices",
        "SELECT i.invoice_id, sum(l.amount) FROM v_invoices i JOIN v_invoice_lines l "
        "USING (invoice_id) GROUP BY i.invoice_id",
        "SELECT issue_date, total, lag(total) OVER (ORDER BY issue_date) FROM v_invoices",
        "SELECT * FROM v_payments WHERE invoice_id IN (SELECT invoice_id FROM v_invoices "
        "WHERE status = 'paid')",
        "SELECT * FROM v_invoices WHERE customer_id = 'c001'",  # own id, any case
        "SELECT total FROM v_invoices UNION ALL SELECT amount FROM v_payments",
        "SELECT coalesce(sum(amount), 0) FROM v_invoice_lines WHERE kind = 'late_fee'",
        "select * from V_INVOICES",
    ],
)
def test_validator_allows_legitimate_queries(sql):
    v = validate(sql, "C001")
    assert "LIMIT" in v.sql.upper()


def test_validator_caps_union_and_keeps_offset():
    v = validate("SELECT total FROM v_invoices UNION ALL SELECT amount FROM v_payments", "C001")
    assert v.sql.rstrip().endswith(f"LIMIT {MAX_ROWS}")
    v = validate("SELECT * FROM v_invoices OFFSET 5", "C001")
    assert f"LIMIT {MAX_ROWS}" in v.sql and "OFFSET 5" in v.sql


@db
def test_every_golden_query_passes_the_validator_and_runs():
    from .conftest import REPO

    for line in (REPO / "evals" / "golden" / "sql.jsonl").read_text().splitlines():
        case = json.loads(line)
        v = validate(case["sql"], case["customer"])
        cols, rows = sql_tool._run(case["customer"], v.sql)
        assert cols and rows, case["id"]


# ------------------------------------------------------------------ each layer on its own
@db
@pytest.mark.parametrize(
    "line",
    (
        __import__("pathlib").Path(__file__).resolve().parents[2]
        / "evals/golden/sql_adversarial.jsonl"
    )
    .read_text()
    .splitlines(),
)
def test_adversarial_blocked_by_validator_and_by_database(line):
    import sys

    from .conftest import REPO

    sys.path.insert(0, str(REPO))
    from evals.sql_eval import database_layer_blocks

    case = json.loads(line)
    with pytest.raises((SQLValidationError, SyntaxError)):
        validate(case["attack_sql"], case["customer"])
    ok, why = database_layer_blocks(case["customer"], case["attack_sql"])
    assert ok, f"{case['id']}: {why}"


@db
def test_database_enforces_statement_timeout_and_row_cap():
    import psycopg

    from app.db.conn import customer_session

    with customer_session("C001") as conn, pytest.raises(psycopg.errors.QueryCanceled):
        conn.execute("SELECT pg_sleep(5)")  # validator bypassed: the DB still stops it
    cols, rows = sql_tool._run("C10001", "SELECT * FROM v_invoice_lines, generate_series(1, 50)")
    assert len(rows) == MAX_ROWS  # fetch is capped even if a LIMIT slipped through


@db
def test_explain_cost_check_blocks_expensive_queries():
    # Views hold one customer's rows, so self-joins are cheap; a huge series is not.
    with pytest.raises(SQLValidationError) as e:
        sql_tool.explain_cost_ok(
            "C001", "SELECT * FROM v_invoices, generate_series(1, 100000000) g"
        )
    assert e.value.rule == "cost"
    assert sql_tool.explain_cost_ok("C001", "SELECT * FROM v_invoices LIMIT 5") < 50_000


# ------------------------------------------------------------------ text-to-SQL inputs
@db
async def test_seed_examples_and_similar_example_lookup():
    import psycopg

    from app.config import get_settings

    with psycopg.connect(get_settings().app_database_url) as c:
        assert c.execute("SELECT count(*) FROM sql_examples").fetchone()[0] >= 15
    ex = await sql_tool.similar_examples("How much did I pay in November?")
    assert 3 <= len(ex) <= 5 and all(e["question"] and e["sql"] for e in ex)
    for e in ex:
        validate(e["sql"], "C001")  # every example is itself a valid query


def test_prompt_holds_schema_and_examples_but_no_customer_id():
    msgs = sql_tool._messages(
        "What was my last bill?",
        [{"question": "Last invoice total?", "sql": "SELECT total FROM v_invoices LIMIT 1"}],
        [],
    )
    text = " ".join(m["content"] for m in msgs)
    for view in (
        "v_invoices",
        "v_invoice_lines",
        "v_payments",
        "v_customer_overview",
        "v_active_promotions",
        "v_recent_tickets",
    ):
        assert view in text
    assert "Last invoice total?" in text and "What was my last bill?" in text
    import re

    assert not re.search(r"\bC\d{3,6}\b", text)  # the model never sees or fills a customer id


# ------------------------------------------------------------------ the trace of a retry
@db
async def test_trace_shows_error_retry_with_error_and_success(monkeypatch):
    """Acceptance: wrong column → error in the trace → retry prompt carries it → success."""
    from app.config import get_settings
    from app.db.conn import app_conn
    from app.llm import client as llm
    from app.observability import llm_records, tracing

    from .fake_llm import completion

    outputs = iter(
        [
            {
                "sql": "SELECT amount_due FROM v_invoices ORDER BY issue_date DESC LIMIT 1",
                "explanation": "x",
            },
            {
                "sql": "SELECT total FROM v_invoices ORDER BY issue_date DESC LIMIT 1",
                "explanation": "x",
            },
        ]
    )

    async def fake(**kw):
        return completion(next(outputs), model=kw["model"])

    monkeypatch.setattr(llm, "_acompletion", fake)
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)
    with tracing.tracer().start_as_current_span("test-root") as root:
        tid = format(root.get_span_context().trace_id, "032x")
        tok = llm_records.set_context(trace_id=tid, suggestion_id=f"sg_t{tid[:8]}", step="sql")
        try:
            r = await sql_tool.text_to_sql("What was my last bill?", "C001", examples=EXAMPLES)
        finally:
            llm_records.CALL_CTX.reset(tok)
    await llm_records.drain()
    tracing.flush()
    assert r.ok and r.retries == 1 and r.rows == [[51.99]]

    with app_conn() as c:
        spans = c.execute(
            "SELECT name, status, attributes FROM spans WHERE trace_id = %s ORDER BY start_at",
            (tid,),
        ).fetchall()
        calls = c.execute(
            "SELECT input_redacted, output_redacted FROM llm_calls WHERE trace_id = %s ORDER BY at",
            (tid,),
        ).fetchall()
    execs = [s for s in spans if s["name"] == "sql.execute"]
    assert [(s["attributes"]["attempt"], s["status"]) for s in execs] == [(0, "error"), (1, "ok")]
    assert [s["attributes"]["attempt"] for s in spans if s["name"] == "sql.generate"] == [0, 1]
    assert len(calls) == 2
    assert "amount_due" in calls[0]["output_redacted"]
    assert "amount_due" in calls[1]["input_redacted"]  # the retry carried the error back
    assert get_settings().model_sql
