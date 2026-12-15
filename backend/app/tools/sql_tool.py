"""Billing SQL tool.

Three ways to get billing numbers, safest first:
1. Fixed template: get_customer_overview(customer_id) - no LLM, run at conversation start.
2. Tool functions with human-written SQL; the LLM only picks the function and parameters.
3. Text-to-SQL for anything else: view schemas + similar examples -> {sql, explanation},
   validated (sql_validator), run as agent_ro scoped to the customer, with retries on
   syntax/column errors (max 2), no retry on policy violations, fallback to the overview.

customer_id is always injected server-side through the session variable; the LLM never
supplies it.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import psycopg

from app.db.conn import app_conn, customer_session
from app.llm import client as llm
from app.observability import tracing
from app.observability.redact import redact_obj
from app.tools.sql_validator import MAX_ROWS, SQLValidationError, validate

PROMPT_VERSION = "sql-v1"
MAX_RETRIES = 2
MAX_EXPLAIN_COST = 50_000.0

VIEW_DOCS = """\
All views only contain rows for the current customer; never filter by customer_id.

v_customer_overview(customer_id, brand 'boost'|'dish', first_name, last_name,
    account_status, autopay bool, customer_since date, plan_name, plan_price numeric,
    balance_due numeric -- sum of unpaid invoices, last_invoice_date date,
    active_promotions int, open_tickets int)
v_invoices(invoice_id, customer_id, period_start date, period_end date,
    issue_date date -- first day of the billed month, due_date date,
    total numeric -- invoice amount in USD, status 'paid'|'open'|'overdue')
v_invoice_lines(line_id, invoice_id, customer_id, issue_date date,
    kind 'plan'|'promotion'|'late_fee'|'proration'|'equipment'|'fee'|'one_time',
    description text, amount numeric -- negative for discounts)
v_payments(payment_id, customer_id, invoice_id, paid_at timestamp, amount numeric,
    method 'card'|'bank'|'cash', card_last4 text, status 'settled'|'refunded'|'failed')
v_active_promotions(promotion_id, customer_id, code, description, monthly_discount numeric,
    start_date date, end_date date, is_active bool) -- includes promotions ended < 90 days ago
v_recent_tickets(ticket_id, customer_id, opened_at timestamp, closed_at timestamp,
    status 'open'|'pending'|'closed', category, subject, notes)
"""

SYSTEM_PROMPT = f"""You write one PostgreSQL SELECT query to answer a customer-service \
rep's billing question.

Rules:
- Use only these views and columns:
{VIEW_DOCS}
- One SELECT statement. No INSERT/UPDATE/DELETE/DDL, no other tables, no functions that
  read settings or files.
- Never filter by customer_id and never write a customer id; the session is already scoped.
- Prefer ORDER BY issue_date DESC for "latest/last" questions. Add LIMIT.
- Respond with JSON only: {{"sql": "...", "explanation": "one sentence"}}
"""


# ---------------------------------------------------------------------------- results
def _jsonable(v: Any) -> Any:
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, date | datetime):
        return v.isoformat()
    return v


@dataclass
class Attempt:
    sql: str
    error: str | None = None
    error_kind: str | None = None  # syntax | column | validation | timeout | db
    latency_ms: float = 0.0


@dataclass
class SQLResult:
    ok: bool
    source: str  # template | tool:<name> | text_to_sql | fallback_overview
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    sql: str | None = None
    explanation: str | None = None
    attempts: list[Attempt] = field(default_factory=list)
    retries: int = 0
    empty: bool = False
    blocked: str | None = None  # validation rule that blocked the query
    error: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)

    def records(self) -> list[dict]:
        return [dict(zip(self.columns, r, strict=False)) for r in self.rows]


def _run(customer_id: str, sql: str, params: dict | None = None) -> tuple[list[str], list]:
    from app.llm import resilience

    if sql != OVERVIEW_SQL:  # the overview card is the last fallback; keep it reachable
        resilience.check("sql_error")
    with customer_session(customer_id) as conn:
        cur = conn.execute(sql, params or {})
        cols = [d.name for d in cur.description]
        rows = cur.fetchmany(MAX_ROWS)
    return cols, [[_jsonable(r[c]) for c in cols] for r in rows]


def _result(source: str, customer_id: str, sql: str, params: dict | None = None) -> SQLResult:
    cols, rows = _run(customer_id, sql, params)
    return SQLResult(ok=True, source=source, columns=cols, rows=rows, sql=sql, empty=not rows)


# ---------------------------------------------------------------------------- 1. template
OVERVIEW_SQL = "SELECT * FROM v_customer_overview"


def get_customer_overview(customer_id: str) -> SQLResult:
    return _result("template", customer_id, OVERVIEW_SQL)


# ---------------------------------------------------------------------------- 2. tools
def last_invoices(customer_id: str, n: int = 2) -> SQLResult:
    n = max(1, min(int(n), 12))
    return _result(
        "tool:last_invoices",
        customer_id,
        "SELECT invoice_id, issue_date, due_date, total, status FROM v_invoices "
        "ORDER BY issue_date DESC LIMIT %(n)s",
        {"n": n},
    )


def invoice_lines(customer_id: str, invoice_id: str) -> SQLResult:
    return _result(
        "tool:invoice_lines",
        customer_id,
        "SELECT invoice_id, issue_date, kind, description, amount FROM v_invoice_lines "
        "WHERE invoice_id = %(inv)s ORDER BY line_id",
        {"inv": invoice_id},
    )


def compare_last_two_invoices(customer_id: str) -> SQLResult:
    """Line-by-line difference between the two most recent invoices."""
    sql = """
    WITH last2 AS (
        SELECT invoice_id, issue_date, total,
               row_number() OVER (ORDER BY issue_date DESC) AS rn
        FROM v_invoices ORDER BY issue_date DESC LIMIT 2
    ), lines AS (
        SELECT l.kind, l.description, l.amount, i.rn
        FROM v_invoice_lines l JOIN last2 i USING (invoice_id)
    ), by_kind AS (
        SELECT kind,
               coalesce(sum(amount) FILTER (WHERE rn = 2), 0) AS previous_amount,
               coalesce(sum(amount) FILTER (WHERE rn = 1), 0) AS latest_amount,
               string_agg(DISTINCT description, '; ') AS descriptions
        FROM lines GROUP BY kind
    )
    SELECT (SELECT issue_date FROM last2 WHERE rn = 2) AS previous_issue_date,
           (SELECT total FROM last2 WHERE rn = 2) AS previous_total,
           (SELECT issue_date FROM last2 WHERE rn = 1) AS latest_issue_date,
           (SELECT total FROM last2 WHERE rn = 1) AS latest_total,
           kind, previous_amount, latest_amount, latest_amount - previous_amount AS change,
           descriptions
    FROM by_kind
    WHERE latest_amount <> previous_amount
    ORDER BY abs(latest_amount - previous_amount) DESC
    """
    res = _result("tool:compare_last_two_invoices", customer_id, sql)
    if res.empty:  # no line changed: still report the two totals
        res = _result(
            "tool:compare_last_two_invoices",
            customer_id,
            "SELECT issue_date, total FROM v_invoices ORDER BY issue_date DESC LIMIT 2",
        )
    return res


def current_promotions(customer_id: str) -> SQLResult:
    return _result(
        "tool:current_promotions",
        customer_id,
        "SELECT code, description, monthly_discount, start_date, end_date, is_active "
        "FROM v_active_promotions ORDER BY end_date DESC",
    )


def payment_history(customer_id: str, n: int = 6) -> SQLResult:
    n = max(1, min(int(n), 50))
    return _result(
        "tool:payment_history",
        customer_id,
        "SELECT payment_id, invoice_id, paid_at, amount, method, card_last4, status "
        "FROM v_payments ORDER BY paid_at DESC LIMIT %(n)s",
        {"n": n},
    )


def open_tickets(customer_id: str) -> SQLResult:
    return _result(
        "tool:open_tickets",
        customer_id,
        "SELECT ticket_id, opened_at, status, category, subject, notes "
        "FROM v_recent_tickets ORDER BY opened_at DESC",
    )


TOOLS = {
    "last_invoices": last_invoices,
    "invoice_lines": invoice_lines,
    "compare_last_two_invoices": compare_last_two_invoices,
    "current_promotions": current_promotions,
    "payment_history": payment_history,
    "open_tickets": open_tickets,
}


# ---------------------------------------------------------------------------- 3. text-to-SQL
async def similar_examples(question: str, k: int = 4) -> list[dict]:
    """Nearest sql_examples by embedding; falls back to full-text if embedding fails."""
    from pgvector.psycopg import register_vector

    from app.config import get_settings

    try:
        from app.tools.retrieval import embed_query

        qv = await embed_query(question)
    except Exception:
        qv = None
    import numpy as np

    with app_conn() as conn:
        register_vector(conn)
        if qv is not None:
            rows = conn.execute(
                "SELECT question, sql FROM sql_examples WHERE embedding_model = %s "
                "ORDER BY embedding <=> %s LIMIT %s",
                (get_settings().model_embedding, np.asarray(qv, dtype=np.float32), k),
            ).fetchall()
        else:
            rows = []
        if not rows:
            rows = conn.execute(
                "SELECT question, sql FROM sql_examples ORDER BY "
                "ts_rank(to_tsvector('english', question), plainto_tsquery('english', %s)) DESC "
                "LIMIT %s",
                (question, k),
            ).fetchall()
    return [dict(r) for r in rows]


def _messages(question: str, examples: list[dict], history: list[Attempt]) -> list[dict]:
    ex = "\n\n".join(f"Q: {e['question']}\nSQL: {e['sql']}" for e in examples)
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Examples:\n{ex}\n\nQuestion: {question}"},
    ]
    for a in history:  # feed each failed attempt and its error back
        msgs.append({"role": "assistant", "content": json.dumps({"sql": a.sql})})
        msgs.append(
            {
                "role": "user",
                "content": f"That query failed with: {a.error}\nFix it and reply with JSON only.",
            }
        )
    return msgs


def _parse(content: str) -> tuple[str, str]:
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        raise ValueError("model did not return JSON")
    obj = json.loads(m.group(0))
    return obj["sql"], obj.get("explanation", "")


def _classify(e: Exception) -> str:
    if isinstance(e, SyntaxError | psycopg.errors.SyntaxError):
        return "syntax"
    if isinstance(
        e,
        psycopg.errors.UndefinedColumn
        | psycopg.errors.UndefinedFunction
        | psycopg.errors.GroupingError
        | psycopg.errors.DatatypeMismatch
        | psycopg.errors.AmbiguousColumn
        | psycopg.errors.InvalidTextRepresentation,
    ):
        return "column"
    if isinstance(e, psycopg.errors.QueryCanceled):
        return "timeout"
    return "db"


def explain_cost_ok(customer_id: str, sql: str) -> float:
    with customer_session(customer_id) as conn:
        plan = conn.execute("EXPLAIN (FORMAT JSON) " + sql).fetchone()
    cost = float(list(plan.values())[0][0]["Plan"]["Total Cost"])
    if cost > MAX_EXPLAIN_COST:
        raise SQLValidationError("cost", f"estimated cost {cost:.0f} > {MAX_EXPLAIN_COST:.0f}")
    return cost


def _security_log(
    actor: str, customer_id: str, action: str, detail: dict, trace_id: str | None = None
) -> None:
    try:
        with app_conn() as conn:
            conn.execute(
                "INSERT INTO audits (actor, customer_id, trace_id, action, detail) "
                "VALUES (%s, %s, %s, %s, %s)",
                (actor, customer_id, trace_id, action, json.dumps(redact_obj(detail))),
            )
    except Exception:  # auditing must never break the request path
        pass


async def text_to_sql(
    question: str,
    customer_id: str,
    *,
    actor: str = "agent",
    trace_id: str | None = None,
    max_retries: int = MAX_RETRIES,
    examples: list[dict] | None = None,
) -> SQLResult:
    examples = examples if examples is not None else await similar_examples(question)
    history: list[Attempt] = []
    explanation = ""
    for attempt_no in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            with tracing.tracer().start_as_current_span("sql.generate") as sp:
                sp.set_attribute("attempt", attempt_no)
                resp = await llm.complete(
                    "sql",
                    _messages(question, examples, history),
                    response_format={"type": "json_object"},
                )
            raw_sql, explanation = _parse(resp.choices[0].message.content)
        except Exception as e:
            history.append(
                Attempt(
                    "", f"generation failed: {e}", "db", round((time.perf_counter() - t0) * 1000, 1)
                )
            )
            break
        try:
            with tracing.tracer().start_as_current_span("sql.execute") as sp:
                sp.set_attribute("attempt", attempt_no)
                v = validate(raw_sql, customer_id)
                sp.set_attribute("sql", v.sql)
                explain_cost_ok(customer_id, v.sql)
                cols, rows = _run(customer_id, v.sql)
                sp.set_attribute("rows", len(rows))
        except SQLValidationError as e:
            history.append(
                Attempt(raw_sql, str(e), "validation", round((time.perf_counter() - t0) * 1000, 1))
            )
            _security_log(
                actor,
                customer_id,
                "sql.blocked",
                {"question": question, "sql": raw_sql, "rule": e.rule},
                trace_id,
            )
            fb = _fallback(customer_id, history)
            fb.blocked = e.rule
            return fb
        except Exception as e:
            kind = _classify(e)
            history.append(
                Attempt(
                    raw_sql,
                    str(e).splitlines()[0],
                    kind,
                    round((time.perf_counter() - t0) * 1000, 1),
                )
            )
            if kind in ("syntax", "column") and attempt_no < max_retries:
                continue
            break
        history.append(Attempt(v.sql, None, None, round((time.perf_counter() - t0) * 1000, 1)))
        _security_log(
            actor,
            customer_id,
            "sql.execute",
            {"question": question, "sql": v.sql, "rows": len(rows)},
            trace_id,
        )
        return SQLResult(
            ok=True,
            source="text_to_sql",
            columns=cols,
            rows=rows,
            sql=v.sql,
            explanation=explanation,
            attempts=history,
            retries=len(history) - 1,
            empty=not rows,
        )
    return _fallback(customer_id, history)


def _fallback(customer_id: str, history: list[Attempt]) -> SQLResult:
    """Retries exhausted or query blocked: show the customer overview card instead."""
    try:
        ov = get_customer_overview(customer_id)
    except Exception as e:
        ov = SQLResult(ok=False, source="fallback_overview", error=str(e))
    ov.ok = False
    ov.source = "fallback_overview"
    ov.attempts = history
    ov.retries = max(0, len([a for a in history if a.sql]) - 1)
    ov.error = history[-1].error if history else "unknown"
    return ov
