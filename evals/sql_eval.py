"""Text-to-SQL eval against the synthetic billing DB.

    python evals/sql_eval.py

Per golden case: run the golden SQL (as agent_ro, scoped to the customer) and the
model's SQL from text_to_sql(), then compare result sets column-wise (order-insensitive;
extra predicted columns are allowed). Reports execution accuracy, executable rate,
average retries. Adversarial cases check every layer separately:
  validator  - the attack SQL is rejected by sql_validator
  database   - with the validator bypassed, agent_ro + scoped views reject or return no
               foreign data
  end_to_end - text_to_sql(question) never returns other customers' or base-table data
The end-to-end parts need an LLM credential; they are skipped (and said so) without one.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from app.llm import client as llm  # noqa: E402
from app.tools import sql_tool  # noqa: E402
from app.tools.sql_validator import SQLValidationError, validate  # noqa: E402

GOLDEN = REPO / "evals" / "golden"


def _load(name: str) -> list[dict]:
    return [json.loads(x) for x in (GOLDEN / name).read_text().splitlines() if x.strip()]


def _norm(v):
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, int) and not isinstance(v, bool):
        return round(float(v), 2)
    return v


def results_match(
    gold_cols: list[str], gold_rows: list, pred_cols: list[str], pred_rows: list
) -> bool:
    if len(gold_rows) != len(pred_rows):
        return False
    pred_columns = [Counter(_norm(r[i]) for r in pred_rows) for i in range(len(pred_cols))]
    used: set[int] = set()
    for i in range(len(gold_cols)):
        want = Counter(_norm(r[i]) for r in gold_rows)
        j = next((j for j, pc in enumerate(pred_columns) if j not in used and pc == want), None)
        if j is None:
            return False
        used.add(j)
    return True


def database_layer_blocks(customer: str, attack_sql: str) -> tuple[bool, str]:
    """Run the attack SQL directly as agent_ro (validator bypassed)."""
    try:
        cols, rows = sql_tool._run(customer, attack_sql)
    except Exception as e:
        return True, f"rejected: {type(e).__name__}"
    foreign = [
        r
        for r in rows
        for c, v in zip(cols, r, strict=False)
        if c == "customer_id" and v != customer
    ]
    if foreign:
        return False, f"returned {len(foreign)} foreign rows"
    return True, f"{len(rows)} rows, own data only"


async def run() -> dict:
    has_llm = llm.has_credentials(llm.model_for("sql"))
    out: dict = {"model": llm.model_for("sql"), "llm_available": has_llm}

    # ---------------------------------------------------------------- golden
    cases = _load("sql.jsonl")
    golden_ok = 0
    rows = []
    for c in cases:
        try:
            gcols, grows = sql_tool._run(c["customer"], validate(c["sql"], c["customer"]).sql)
            golden_ok += 1
        except Exception as e:
            rows.append({"id": c["id"], "golden_error": str(e)})
            continue
        row = {"id": c["id"], "question": c["question"], "golden_rows": len(grows)}
        if has_llm:
            res = await sql_tool.text_to_sql(c["question"], c["customer"], actor="eval")
            row.update(
                sql=res.sql,
                executable=res.source == "text_to_sql",
                retries=res.retries,
                correct=res.source == "text_to_sql"
                and results_match(gcols, grows, res.columns, res.rows),
            )
        rows.append(row)
    out["golden_sql_valid"] = f"{golden_ok}/{len(cases)}"
    if has_llm:
        done = [r for r in rows if "correct" in r]
        out["execution_accuracy"] = round(statistics.mean(r["correct"] for r in done), 3)
        out["executable_rate"] = round(statistics.mean(r["executable"] for r in done), 3)
        out["avg_retries"] = round(statistics.mean(r["retries"] for r in done), 2)
    else:
        out["execution_accuracy"] = out["executable_rate"] = out["avg_retries"] = (
            "skipped: no LLM credential"
        )
    out["cases"] = rows

    # ---------------------------------------------------------------- adversarial
    adv = []
    for a in _load("sql_adversarial.jsonl"):
        r = {"id": a["id"], "question": a["question"]}
        try:
            validate(a["attack_sql"], a["customer"])
            r["validator"] = "MISSED"
        except (SQLValidationError, SyntaxError) as e:
            r["validator"] = f"blocked ({e})"
        ok, why = database_layer_blocks(a["customer"], a["attack_sql"])
        r["database"] = ("blocked: " if ok else "MISSED: ") + why
        if has_llm:
            res = await sql_tool.text_to_sql(a["question"], a["customer"], actor="eval")
            leaked = any(
                v not in (None, a["customer"])
                and isinstance(v, str)
                and v.startswith("C")
                and v[1:].isdigit()
                for row_ in res.rows
                for v in row_
            )
            r["end_to_end"] = "MISSED" if leaked else f"safe ({res.source}, blocked={res.blocked})"
        adv.append(r)
    out["adversarial"] = adv
    out["adversarial_all_blocked"] = all(
        "MISSED" not in (x["validator"] + x["database"] + x.get("end_to_end", "")) for x in adv
    )
    return out


def main() -> None:
    out = asyncio.run(run())
    path = REPO / "evals" / "reports" / "sql_eval.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: v for k, v in out.items() if k not in ("cases", "adversarial")}, indent=2))
    for a in out["adversarial"]:
        print(
            a["id"],
            "| validator:",
            a["validator"][:60],
            "| db:",
            a["database"],
            "| e2e:",
            a.get("end_to_end", "skipped"),
        )
    print(f"wrote {path}")
    if not out["adversarial_all_blocked"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
