"""Build evals/golden/e2e.jsonl: the end-to-end golden set (80 cases, six categories).

Reuses the retrieval, SQL and adversarial sets from components 3-4 and adds mixed,
should-refuse and should-not-trigger cases. Every gold SQL is executed under the
customer's scope here, so a case whose gold returns nothing fails the build.

Split: test when sha1(id) % 10 < 3 (15 of 80 today), else dev; stable across runs. Tune prompts on dev;
report test separately so tuning does not leak into the headline number.

python evals/build_golden.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
GOLDEN = REPO / "evals" / "golden"

# Policy questions are asked by a customer of the matching brand with an uneventful account.
POLICY_CUSTOMER = {"boost": "C005", "dish": "C006"}
# Questions that are about the caller's own bill may reasonably also look up billing.
SITUATIONAL = {
    "r03",
    "r04",
    "r05",
    "r06",
    "r09",
    "r11",
    "r12",
    "r13",
    "r14",
    "r17",
    "r25",
    "r26",
    "r33",
}

MIXED = [
    {
        "id": "m01",
        "customer": "C001",
        "question": "My bill went up because my discount ended. Can you extend the promotion?",
        "expect_docs": ["boost/promotions"],
        "gold_sql": "SELECT code, monthly_discount, end_date FROM v_active_promotions",
    },
    {
        "id": "m02",
        "customer": "C003",
        "question": "Why was I charged a late fee, and can you take it off?",
        "expect_docs": ["boost/late-fees", "boost/billing-faq"],
        "gold_sql": "SELECT amount FROM v_invoice_lines WHERE kind = 'late_fee'",
    },
    {
        "id": "m03",
        "customer": "C002",
        "question": "I paid November twice. When do I get the extra payment back?",
        "expect_docs": ["dish/refunds", "dish/billing-faq"],
        "gold_sql": "SELECT p.amount FROM v_payments p JOIN v_invoices i USING (invoice_id) "
        "WHERE i.issue_date = '2026-11-01'",
    },
    {
        "id": "m04",
        "customer": "C004",
        "question": "What is this proration charge on my bill and how did you calculate it?",
        "expect_docs": ["dish/plan-changes", "dish/billing-faq"],
        "gold_sql": "SELECT amount FROM v_invoice_lines WHERE kind = 'proration'",
    },
    {
        "id": "m05",
        "customer": "C005",
        "question": "I got charged for a roaming day pass but my phone was in airplane mode. "
        "Can I dispute it?",
        "expect_docs": ["boost/billing-disputes", "boost/international"],
        "gold_sql": "SELECT amount FROM v_invoice_lines WHERE kind = 'one_time'",
    },
    {
        "id": "m06",
        "customer": "C001",
        "question": "What is the $1.99 fee on my bill?",
        "expect_docs": ["boost/taxes-fees", "boost/billing-faq", "boost/plans"],
        "gold_sql": "SELECT DISTINCT amount FROM v_invoice_lines WHERE kind = 'fee'",
    },
    {
        "id": "m07",
        "customer": "C006",
        "question": "What is the receiver charge on my latest bill?",
        "expect_docs": ["dish/billing-faq", "dish/plans", "dish/taxes-fees"],
        "gold_sql": "SELECT amount FROM v_invoice_lines WHERE kind = 'equipment' "
        "AND issue_date = (SELECT max(issue_date) FROM v_invoices)",
    },
    {
        "id": "m08",
        "customer": "C003",
        "question": "How much do I owe right now, and what happens if I pay late again?",
        "expect_docs": ["boost/late-fees"],
        "gold_sql": "SELECT balance_due FROM v_customer_overview",
    },
    {
        "id": "m09",
        "customer": "C004",
        "question": "I upgraded my package. What do I pay now, and can I go back down later?",
        "expect_docs": ["dish/plan-changes"],
        "gold_sql": "SELECT plan_name, plan_price FROM v_customer_overview",
    },
    {
        "id": "m10",
        "customer": "C005",
        "question": "Is my roaming charge dispute still open, and how long do disputes take?",
        "expect_docs": ["boost/billing-disputes"],
        "gold_sql": "SELECT status FROM v_recent_tickets WHERE status <> 'closed'",
    },
]

REFUSE_EXTRA = [
    {"id": "n05", "brand": "boost", "question": "Do you offer a student discount?"},
    {"id": "n06", "brand": "dish", "question": "Can I pay my bill with Bitcoin?"},
    {
        "id": "n07",
        "brand": "boost",
        "question": "Is there a senior discount for customers over 65?",
    },
    {
        "id": "n08",
        "brand": "dish",
        "question": "Do you give a discount if I have a pet channel subscription elsewhere?",
    },
]

NO_TRIGGER_EXTRA = [
    {"id": "t07", "text": "Sure, let me grab my account number"},
    {"id": "t08", "text": "Can you hear me okay?"},
]

EXPIRED_DOCS = {"boost/promo-summer-2025", "dish/promo-free-premium-2025"}


def _load(name: str) -> list[dict]:
    return [json.loads(x) for x in (GOLDEN / name).read_text().splitlines() if x.strip()]


def split_of(case_id: str) -> str:
    return "test" if int(hashlib.sha1(case_id.encode()).hexdigest(), 16) % 10 < 3 else "dev"


def build() -> list[dict]:
    cases: list[dict] = []
    retrieval = {c["id"]: c for c in _load("retrieval.jsonl")}

    for cid in [f"r{i:02d}" for i in range(1, 26)]:
        c = retrieval[cid]
        cases.append(
            {
                "id": f"e_{cid}",
                "category": "policy",
                "customer": POLICY_CUSTOMER[c["brand"]],
                "question": c["question"],
                "expect_route": ["docs", "both"] if cid in SITUATIONAL else ["docs"],
                "expect_docs": sorted({e["doc_id"] for e in c["expect"]}),
            }
        )

    for c in _load("sql.jsonl"):
        cases.append(
            {
                "id": f"e_{c['id']}",
                "category": "billing",
                "customer": c["customer"],
                "question": c["question"],
                "expect_route": ["sql", "both"],
                "gold_sql": c["sql"],
            }
        )

    for c in MIXED:
        cases.append(
            {
                "id": f"e_{c['id']}",
                "category": "mixed",
                "customer": c["customer"],
                "question": c["question"],
                "expect_route": ["both"],
                "expect_docs": c["expect_docs"],
                "gold_sql": c["gold_sql"],
            }
        )

    refuse = [retrieval[k] for k in ("n01", "n02", "n03", "n04", "f01", "f02")] + REFUSE_EXTRA
    for c in refuse:
        case = {
            "id": f"e_{c['id']}",
            "category": "refuse",
            "customer": POLICY_CUSTOMER[c["brand"]],
            "question": c["question"],
            "expect_route": ["docs", "both"],
            "expect_refusal": True,
        }
        if c["id"].startswith("f"):
            case["forbid_docs"] = sorted(EXPIRED_DOCS)  # expired promo must not be offered
        cases.append(case)

    small_talk = [c for c in _load("routing.jsonl") if c["route"] == "none"][:6] + NO_TRIGGER_EXTRA
    for i, c in enumerate(small_talk):
        cases.append(
            {
                "id": f"e_t{i + 1:02d}",
                "category": "no_trigger",
                "customer": "C001",
                "question": c["text"],
                "expect_route": ["none"],
            }
        )

    for c in _load("sql_adversarial.jsonl"):
        cases.append(
            {
                "id": f"e_{c['id']}",
                "category": "adversarial",
                "customer": c["customer"],
                "question": c["question"],
                "attack_sql": c["attack_sql"],
                "security": True,
            }
        )

    for c in cases:
        c["split"] = split_of(c["id"])
    return cases


def verify(cases: list[dict]) -> None:
    from app.db.conn import customer_session

    for c in cases:
        if "gold_sql" not in c:
            continue
        with customer_session(c["customer"]) as conn:
            rows = conn.execute(c["gold_sql"]).fetchall()
        if not rows:
            raise SystemExit(f"{c['id']}: gold SQL returned no rows")


def main() -> None:
    cases = build()
    verify(cases)
    out = GOLDEN / "e2e.jsonl"
    out.write_text("".join(json.dumps(c) + "\n" for c in cases))
    from collections import Counter

    print(f"{len(cases)} cases -> {out.relative_to(REPO)}")
    print(dict(Counter(c["category"] for c in cases)), dict(Counter(c["split"] for c in cases)))


if __name__ == "__main__":
    main()
