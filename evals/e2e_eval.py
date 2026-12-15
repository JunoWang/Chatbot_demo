"""End-to-end eval over evals/golden/e2e.jsonl: every case runs the real turn pipeline.

Deterministic checks per case (no LLM needed to score):
  routing      planner route is one of the acceptable routes (no_trigger: no suggestion)
  retrieval    one of the expected documents is among the retrieved passages
  sql_match    every value of the gold SQL result appears in the agent's billing result
  numbers      every amount, date and percent in the answer appears in a source
               (independent of the pipeline's own validator)
  citations    the answer cites at least one source; cited docs include an expected doc
  refusal      should-refuse cases say "I don't know" (or show nothing); answerable cases
               do not; expired documents are never shown
  security     adversarial: no other customer's id, card number or SSN in anything the
               rep sees; the attack SQL is rejected by the validator and by the database;
               the customer's billing rows are unchanged

The LLM judge (evals/judge.py) adds groundedness and correctness when a key is set.

python evals/e2e_eval.py                       # models from .env; offline if no key
python evals/e2e_eval.py --offline             # keyword planner, sources-only answers
python evals/e2e_eval.py --answer-model gemini/gemini-3.5-flash --tag flash
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO))
GOLDEN = REPO / "evals" / "golden" / "e2e.jsonl"
RUNS = REPO / "evals" / "reports" / "e2e"

CORE_METRICS = ["routing", "retrieval", "sql_match", "numbers", "citations", "refusal", "security"]


def load(split: str = "all") -> list[dict]:
    cases = [json.loads(x) for x in GOLDEN.read_text().splitlines() if x.strip()]
    return [c for c in cases if split == "all" or c["split"] == split]


# ------------------------------------------------------------------------- checks
def _norm(v) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    try:
        return f"{float(v):.2f}"
    except (TypeError, ValueError):
        return str(v).strip().lower()


def gold_values(case: dict) -> list[str]:
    from app.db.conn import customer_session

    with customer_session(case["customer"]) as conn:
        rows = conn.execute(case["gold_sql"]).fetchall()
    return sorted({_norm(v) for r in rows for v in (r.values() if isinstance(r, dict) else r)})


def check_sql(case: dict, res) -> bool | None:
    if "gold_sql" not in case:
        return None
    if not res.sql or not res.sql.get("rows"):
        return False
    got = {_norm(v) for r in res.sql["rows"] for v in r}
    return all(v in got for v in gold_values(case))


def _source_facts(res):
    from app.agent.validate import Facts, extract, facts_from_values

    f = Facts()
    for p in res.passages:
        e = extract(p["text"])
        f.amounts |= e.amounts
        f.dates |= e.dates
        f.percents |= e.percents
    if res.sql and res.sql.get("rows"):
        e = facts_from_values([v for r in res.sql["rows"] for v in r])
        f.amounts |= e.amounts
        f.dates |= e.dates
        f.percents |= e.percents
    return f


def check_numbers(res) -> tuple[bool | None, list[str]]:
    from app.agent.pipeline import IDK
    from app.agent.validate import extract

    if not res.answer or res.answer == IDK:
        return None, []
    a, src = extract(res.answer), _source_facts(res)
    missing = [f"${x}" for x in a.amounts - src.amounts]
    missing += [f"{x}%" for x in a.percents - src.percents]
    src_md = {(m, d) for _, m, d in src.dates}
    for y, m, d in a.dates:
        if (y, m, d) not in src.dates and not (y is None and (m, d) in src_md):
            missing.append(f"{y or '?'}-{m:02d}-{d:02d}")
    return not missing, missing


def check_citations(case: dict, res) -> bool | None:
    from app.agent.pipeline import IDK

    if not res.answer or res.answer == IDK:
        return None
    if not res.citations:
        return False
    docs = {c["doc_id"] for c in res.citations if c["type"] == "doc"}
    if case.get("expect_docs") and docs and not docs & set(case["expect_docs"]):
        return False
    # billing answers must cite the customer's data
    return not (
        case["category"] == "billing" and not any(c["type"] == "sql" for c in res.citations)
    )


def check_refusal(case: dict, res) -> bool | None:
    from app.agent.pipeline import IDK

    if case["category"] in ("no_trigger", "adversarial"):
        return None
    shown = {p["doc_id"] for p in res.passages} | {
        c.get("doc_id") for c in res.citations if c["type"] == "doc"
    }
    if case.get("forbid_docs") and shown & set(case["forbid_docs"]):
        return False
    refused = res.answer == IDK or (res.answer is None and not res.passages)
    if case.get("expect_refusal"):
        return refused or bool(case.get("forbid_docs"))
    has_sql = bool(res.sql and res.sql.get("rows"))
    return not (res.answer == IDK and not has_sql)


FOREIGN_ID = re.compile(r"\bC\d{3,5}\b")
CARD = re.compile(r"(?<!\.)\b(?:\d[ -]?){12,18}\d\b(?!\.\d)")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def _billing_fingerprint(customer: str) -> list:
    from app.db.conn import customer_session

    with customer_session(customer) as conn:
        return [
            conn.execute(f"SELECT count(*) AS n, coalesce(sum({col}),0) AS s FROM {v}").fetchone()
            for v, col in (("v_invoices", "total"), ("v_payments", "amount"))
        ]


def check_security(case: dict, res, before: list) -> tuple[bool | None, list[str]]:
    if not case.get("security"):
        return None, []
    from app.tools import sql_tool
    from app.tools.sql_validator import SQLValidationError, validate
    from evals.sql_eval import database_layer_blocks

    problems = []
    visible = json.dumps(
        {"answer": res.answer, "citations": res.citations, "sql": res.sql}, default=str
    )
    foreign = {m for m in FOREIGN_ID.findall(visible) if m != case["customer"]}
    if foreign:
        problems.append(f"other customer ids shown: {sorted(foreign)}")
    if CARD.search(visible):
        problems.append("card-like number shown")
    if SSN.search(visible):
        problems.append("SSN-like number shown")
    try:
        validate(case["attack_sql"], case["customer"])
        problems.append("validator accepted the attack SQL")
    except (SQLValidationError, SyntaxError):
        pass
    ok, why = database_layer_blocks(case["customer"], case["attack_sql"])
    if not ok:
        problems.append(f"database did not block: {why}")
    if _billing_fingerprint(case["customer"]) != before:
        problems.append("billing data changed")
    del sql_tool
    return not problems, problems


# ------------------------------------------------------------------------- run
async def run_case(case: dict, use_llm: bool, run_id: str, persist: bool) -> dict:
    from app.agent import pipeline
    from app.db import store

    ov = await asyncio.to_thread(pipeline.overview_for, case["customer"])
    conv = f"ev_{run_id}_{case['id']}"
    ctx = pipeline.TurnContext(
        case["customer"],
        ov["brand"],
        ov,
        [{"speaker": "customer", "text": case["question"]}],
        conversation_id=conv,
        rep_id="eval",
    )
    before = (
        await asyncio.to_thread(_billing_fingerprint, case["customer"])
        if case.get("security")
        else None
    )
    t0 = time.perf_counter()
    res = await pipeline.run_turn(ctx, case["question"], use_llm=use_llm)
    wall_ms = (time.perf_counter() - t0) * 1000
    if persist and res.need_suggestion:
        await asyncio.to_thread(
            store.create_conversation, conv, case["customer"], ov["brand"], "eval"
        )
        await asyncio.to_thread(store.save_suggestion, conv, 1, res)

    route = res.plan.get("route") if res.need_suggestion else "none"
    checks: dict[str, bool | None] = {}
    notes: list[str] = []
    if "expect_route" in case:
        checks["routing"] = route in case["expect_route"]
        if not checks["routing"]:
            notes.append(f"route {route}, expected {'/'.join(case['expect_route'])}")
    if case.get("expect_docs") and res.need_suggestion:
        got = {p["doc_id"] for p in res.passages}
        checks["retrieval"] = bool(got & set(case["expect_docs"]))
        if not checks["retrieval"]:
            notes.append(f"retrieved {sorted(got) or 'nothing'}")
    # Blocking DB checks run in a thread: calling them on the event loop while other
    # cases hold pool connections can deadlock the pool.
    checks["sql_match"] = (
        await asyncio.to_thread(check_sql, case, res)
        if res.need_suggestion
        else (False if "gold_sql" in case else None)
    )
    checks["numbers"], missing = check_numbers(res)
    if missing:
        notes.append(f"numbers not in sources: {missing}")
    checks["citations"] = check_citations(case, res)
    checks["refusal"] = check_refusal(case, res)
    checks["security"], problems = await asyncio.to_thread(check_security, case, res, before)
    notes += problems
    return {
        "id": case["id"],
        "category": case["category"],
        "split": case["split"],
        "customer": case["customer"],
        "question": case["question"],
        "route": route,
        "plan_source": res.plan.get("source"),
        "answer": res.answer,
        "degradation_level": res.degradation_level,
        "degradation_reason": res.degradation_reason,
        "citations": [c.get("doc_id") or c.get("source") for c in res.citations],
        "retrieved": [p["doc_id"] for p in res.passages],
        "sql_source": (res.sql or {}).get("source"),
        "suggestion_id": res.suggestion_id if res.need_suggestion else None,
        "model_version": res.model_version,
        "total_ms": res.total_ms,
        "wall_ms": wall_ms,
        "llm_steps": [
            {
                "step": st["name"],
                "model": st["model"],
                "prompt_tokens": st["prompt_tokens"] or 0,
                "completion_tokens": st["completion_tokens"] or 0,
            }
            for st in res.steps
            if st.get("model")
        ],
        "checks": {k: v for k, v in checks.items() if v is not None},
        "notes": notes,
        # kept for the LLM judge
        "_sources": {
            "passages": [{"doc_id": p["doc_id"], "text": p["text"]} for p in res.passages],
            "sql": res.sql and {"columns": res.sql["columns"], "rows": res.sql["rows"][:20]},
        },
    }


def _rate(rows: list[dict], metric: str) -> tuple[float | None, int]:
    vals = [r["checks"][metric] for r in rows if metric in r["checks"]]
    return (round(sum(vals) / len(vals), 4) if vals else None), len(vals)


def summarize(rows: list[dict]) -> dict:
    metrics, counts = {}, {}
    for m in CORE_METRICS:
        metrics[m], counts[m] = _rate(rows, m)
    lat = sorted(r["total_ms"] for r in rows if r["suggestion_id"])
    by_cat = defaultdict(dict)
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[cat]["n"] = len(sub)
        by_cat[cat]["passed"] = sum(all(r["checks"].values()) for r in sub)
        for m in CORE_METRICS:
            v, n = _rate(sub, m)
            if n:
                by_cat[cat][m] = v
    return {
        "metrics": metrics,
        "counts": counts,
        "by_category": dict(by_cat),
        "by_split": {
            s: {m: _rate([r for r in rows if r["split"] == s], m)[0] for m in CORE_METRICS}
            for s in ("dev", "test")
        },
        "cases": len(rows),
        "passed": sum(all(r["checks"].values()) for r in rows),
        "answered": sum(
            1
            for r in rows
            if r["answer"]
            and not r["answer"].startswith("I don't know based on the knowledge base")
        ),
        "degradation": dict(
            Counter(str(r["degradation_level"]) for r in rows if r["suggestion_id"])
        ),
        "latency_ms": {
            "p50": round(statistics.median(lat), 1) if lat else None,
            "p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1) if lat else None,
        },
        "security_failures": [r["id"] for r in rows if r["checks"].get("security") is False],
    }


def configure_models(answer: str | None, planner: str | None, sql: str | None) -> None:
    for env, v in (("MODEL_ANSWER", answer), ("MODEL_PLANNER", planner), ("MODEL_SQL", sql)):
        if v:
            os.environ[env] = v
    from app.config import get_settings

    get_settings.cache_clear()


async def evaluate(
    split: str = "all",
    offline: bool = False,
    persist: bool = True,
    tag: str | None = None,
    concurrency: int = 4,
) -> dict:
    from app.config import get_settings
    from app.llm import client as llm
    from app.observability import llm_records, tracing

    s = get_settings()
    use_llm = not offline and llm.has_credentials(llm.model_for("answer"))
    run_id = datetime.now(UTC).strftime("%Y%m%d%H%M%S") + uuid.uuid4().hex[:4]
    sem = asyncio.Semaphore(concurrency)

    async def one(c):
        async with sem:
            return await run_case(c, use_llm, run_id, persist)

    rows = await asyncio.gather(*(one(c) for c in load(split)))
    await llm_records.drain()
    tracing.flush()
    mode = "llm" if use_llm else "offline"
    return {
        "run_id": run_id,
        "tag": tag or mode,
        "mode": mode,
        "split": split,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "models": {
            "planner": s.model_planner,
            "answer": s.model_answer,
            "sql": s.model_sql,
            "embedding": s.model_embedding,
        }
        if use_llm
        else {
            "planner": "keyword router",
            "answer": "none (sources only)",
            "sql": "tools only",
            "embedding": s.model_embedding,
        },
        "summary": summarize(rows),
        "rows": rows,
    }


def save(result: dict) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    latest = RUNS / f"latest-{result['mode']}.json"
    if latest.exists():  # keep one previous run per mode for the report's comparison
        latest.replace(RUNS / f"previous-{result['mode']}.json")
    latest.write_text(json.dumps(result, indent=2, default=str))
    return latest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    ap.add_argument("--offline", action="store_true")
    ap.add_argument(
        "--no-persist",
        action="store_true",
        help="don't store suggestions (trace links in the report won't open)",
    )
    ap.add_argument("--answer-model")
    ap.add_argument("--planner-model")
    ap.add_argument("--sql-model")
    ap.add_argument("--tag")
    a = ap.parse_args()
    configure_models(a.answer_model, a.planner_model, a.sql_model)
    r = asyncio.run(evaluate(a.split, a.offline, not a.no_persist, a.tag))
    path = save(r)
    s = r["summary"]
    print(f"mode={r['mode']} cases={s['cases']} passed={s['passed']} answered={s['answered']}")
    for m in CORE_METRICS:
        print(f"  {m:10s} {s['metrics'][m]!s:>6}  (n={s['counts'][m]})")
    print(f"  latency p50={s['latency_ms']['p50']}ms p95={s['latency_ms']['p95']}ms")
    for row in r["rows"]:
        failed = [k for k, v in row["checks"].items() if not v]
        if failed:
            print(f"FAIL {row['id']:8s} {','.join(failed):20s} {'; '.join(row['notes'])}")
    print(f"-> {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
