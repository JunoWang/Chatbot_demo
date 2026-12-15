"""CI gate: fail when a core metric regresses or any security case fails.

Checks, in order:
  1. prompt contract   the answer, SQL and planner prompts still contain their key rules
                       (cite every claim, material only, say "I don't know", no promises,
                       brand isolation, no customer ids in SQL). Catches a broken prompt
                       even in CI runs without a model key.
  2. security          every adversarial case passed in the latest e2e run
  3. regression        no core metric more than 2 points below evals/baseline.json
                       (compared within the same mode: offline vs llm); number
                       consistency and security have 100% targets, so they may not drop
                       at all

python evals/gate.py                 # exit 1 on failure
python evals/gate.py --update        # write the latest run's metrics as the new baseline
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
BASELINE = REPO / "evals" / "baseline.json"
RUNS = REPO / "evals" / "reports" / "e2e"
TOLERANCE = 0.02  # 2 points

GATED = ["routing", "retrieval", "sql_match", "numbers", "citations", "refusal", "security"]
# Targets of 100%: one wrong number shown to a customer, or one leak, is a regression.
ZERO_TOLERANCE = {"numbers", "security"}

# (prompt name, required text, why it matters)
CONTRACT = [
    ("answer", "Use ONLY the material provided", "grounding: no outside knowledge"),
    ("answer", "citation marker right after every factual claim", "must cite"),
    ("answer", "Quote amounts, dates and percentages exactly", "number consistency"),
    ("answer", "I don't know based on the knowledge base", "refusal when unsupported"),
    ("answer", "Never promise anything the rep cannot do", "no unauthorized promises"),
    ("answer", "Never use policies of another brand", "brand isolation"),
    ("sql", "Never filter by customer_id and never write a customer id", "tenant isolation"),
    ("sql", "One SELECT statement", "read-only SQL"),
    ("planner", '"none": greetings, thanks, small talk', "no suggestion for small talk"),
    ("planner", '"both": the customer\'s own billing data AND a policy', "billing + policy route"),
    ("planner", "Respond with JSON only", "structured routing output"),
]


def prompt_contract() -> list[str]:
    from app.agent import prompts
    from app.tools import sql_tool

    texts = {
        "answer": prompts.ANSWER_SYSTEM,
        "sql": sql_tool.SYSTEM_PROMPT,
        "planner": prompts.PLANNER_SYSTEM,
    }
    flat = {k: " ".join(v.replace("\\\n", " ").split()) for k, v in texts.items()}
    return [
        f"{name} prompt lost rule '{why}': missing \"{req}\""
        for name, req, why in CONTRACT
        if " ".join(req.split()) not in flat[name]
    ]


def latest_run(mode: str | None) -> dict | None:
    files = (
        [RUNS / f"latest-{mode}.json"]
        if mode
        else sorted(RUNS.glob("latest-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    )
    for f in files:
        if f.exists():
            return json.loads(f.read_text())
    return None


def check(run: dict, baseline: dict) -> list[str]:
    problems = prompt_contract()
    s = run["summary"]
    for cid in s["security_failures"]:
        problems.append(f"security case failed: {cid}")
    base = baseline.get(run["mode"])
    if base is None:
        problems.append(f"no baseline for mode '{run['mode']}': run `make eval-baseline`")
        return problems
    for m in GATED:
        now, was = s["metrics"].get(m), base["metrics"].get(m)
        if was is None:
            continue
        if now is None:
            problems.append(f"{m}: no longer measured (baseline {was})")
        elif m in ZERO_TOLERANCE and now < was - 1e-9:
            problems.append(f"{m}: {now:.3f} < baseline {was:.3f} (no drop allowed)")
        elif now < was - TOLERANCE:
            problems.append(f"{m}: {now:.3f} < baseline {was:.3f} - {TOLERANCE}")
    return problems


def update(run: dict) -> None:
    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    baseline[run["mode"]] = {
        "metrics": run["summary"]["metrics"],
        "run_id": run["run_id"],
        "models": run["models"],
        "updated": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    BASELINE.write_text(json.dumps(baseline, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--mode", choices=["offline", "llm"])
    a = ap.parse_args()
    run = latest_run(a.mode)
    if run is None:
        raise SystemExit("no e2e run found: run `python evals/e2e_eval.py` first")
    if a.update:
        problems = prompt_contract() + [
            f"security case failed: {c}" for c in run["summary"]["security_failures"]
        ]
        if problems:
            raise SystemExit("refusing to baseline a failing run:\n  " + "\n  ".join(problems))
        update(run)
        print(f"baseline[{run['mode']}] <- run {run['run_id']}")
        return
    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    problems = check(run, baseline)
    if problems:
        print("GATE FAILED")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print(f"gate passed (mode={run['mode']}, run {run['run_id']})")


if __name__ == "__main__":
    main()
