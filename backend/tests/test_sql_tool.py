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
