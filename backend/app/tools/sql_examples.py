"""Seed examples for text-to-SQL (few-shot, retrieved by similarity).

python -m app.tools.sql_examples      # upsert + embed into app.sql_examples
"""

import asyncio

EXAMPLES = [
    (
        "What was the total of my last bill?",
        "SELECT invoice_id, issue_date, total FROM v_invoices ORDER BY issue_date DESC LIMIT 1",
    ),
    (
        "Show my last three invoices",
        "SELECT invoice_id, issue_date, due_date, total, status FROM v_invoices ORDER BY issue_date DESC LIMIT 3",
    ),
    ("How much do I owe right now?", "SELECT balance_due FROM v_customer_overview LIMIT 1"),
    (
        "Which invoices are still unpaid?",
        "SELECT invoice_id, issue_date, due_date, total, status FROM v_invoices WHERE status <> 'paid' ORDER BY issue_date LIMIT 50",
    ),
    (
        "What are the charges on my latest bill?",
        "SELECT l.kind, l.description, l.amount FROM v_invoice_lines l WHERE l.issue_date = (SELECT max(issue_date) FROM v_invoices) ORDER BY l.line_id LIMIT 50",
    ),
    (
        "Why is this month's bill different from last month's?",
        "WITH m AS (SELECT issue_date FROM v_invoices ORDER BY issue_date DESC LIMIT 2) SELECT kind, sum(amount) FILTER (WHERE issue_date = (SELECT max(issue_date) FROM m)) - sum(amount) FILTER (WHERE issue_date = (SELECT min(issue_date) FROM m)) AS change FROM v_invoice_lines WHERE issue_date IN (SELECT issue_date FROM m) GROUP BY kind HAVING sum(amount) FILTER (WHERE issue_date = (SELECT max(issue_date) FROM m)) IS DISTINCT FROM sum(amount) FILTER (WHERE issue_date = (SELECT min(issue_date) FROM m)) LIMIT 50",
    ),
    (
        "Have I ever been charged a late fee?",
        "SELECT issue_date, description, amount FROM v_invoice_lines WHERE kind = 'late_fee' ORDER BY issue_date DESC LIMIT 50",
    ),
    (
        "How much did I pay in total this year?",
        "SELECT sum(amount) AS total_paid FROM v_payments WHERE status = 'settled' AND paid_at >= date_trunc('year', current_date) LIMIT 1",
    ),
    (
        "Was I charged twice for any bill?",
        "SELECT invoice_id, count(*) AS payments, sum(amount) AS total_paid FROM v_payments WHERE status = 'settled' GROUP BY invoice_id HAVING count(*) > 1 LIMIT 50",
    ),
    (
        "Which card did I use for my last payment?",
        "SELECT paid_at, amount, method, card_last4 FROM v_payments ORDER BY paid_at DESC LIMIT 1",
    ),
    (
        "When does my promotion end?",
        "SELECT code, description, monthly_discount, end_date, is_active FROM v_active_promotions ORDER BY end_date DESC LIMIT 10",
    ),
    (
        "What plan am I on and how much is it?",
        "SELECT plan_name, plan_price FROM v_customer_overview LIMIT 1",
    ),
    (
        "Do I have any open tickets?",
        "SELECT ticket_id, opened_at, status, subject FROM v_recent_tickets WHERE status <> 'closed' ORDER BY opened_at DESC LIMIT 10",
    ),
    (
        "What one-time charges were on my bills?",
        "SELECT issue_date, description, amount FROM v_invoice_lines WHERE kind = 'one_time' ORDER BY issue_date DESC LIMIT 50",
    ),
    (
        "What was my average monthly bill this year?",
        "SELECT round(avg(total), 2) AS average_bill FROM v_invoices WHERE issue_date >= date_trunc('year', current_date) LIMIT 1",
    ),
]


async def load(conninfo: str | None = None) -> int:
    import numpy as np
    import psycopg
    from pgvector.psycopg import register_vector

    from app.config import get_settings
    from app.llm import client as llm

    vecs = await llm.embed([q for q, _ in EXAMPLES], task="RETRIEVAL_QUERY")
    model = get_settings().model_embedding
    with psycopg.connect(conninfo or get_settings().app_database_url, autocommit=True) as c:
        register_vector(c)
        with c.transaction():
            c.execute("DELETE FROM sql_examples")
            for (q, sql), v in zip(EXAMPLES, vecs, strict=True):
                c.execute(
                    "INSERT INTO sql_examples (question, sql, embedding, embedding_model) "
                    "VALUES (%s, %s, %s, %s)",
                    (q, sql, np.asarray(v, np.float32), model),
                )
    return len(EXAMPLES)


if __name__ == "__main__":
    print(f"sql_examples: {asyncio.run(load())}")
