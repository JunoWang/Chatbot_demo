"""Planner routing accuracy against labeled turns (evals/golden/routing.jsonl).

python evals/routing_eval.py            # LLM planner if a credential exists, else heuristic
python evals/routing_eval.py --heuristic
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from app.agent import planner  # noqa: E402
from app.llm import client as llm  # noqa: E402


def load() -> list[dict]:
    p = REPO / "evals" / "golden" / "routing.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


async def evaluate(use_llm: bool) -> dict:
    rows, confusion = [], Counter()
    for c in load():
        p = await planner.plan(c["text"], use_llm=use_llm)
        rows.append({**c, "predicted": p.route, "source": p.source, "ok": p.route == c["route"]})
        confusion[(c["route"], p.route)] += 1
    acc = sum(r["ok"] for r in rows) / len(rows)
    sources = Counter(r["source"] for r in rows)
    return {
        "accuracy": round(acc, 3),
        "n": len(rows),
        "planner_sources": dict(sources),
        "confusion": {f"{a}->{b}": n for (a, b), n in sorted(confusion.items())},
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heuristic", action="store_true")
    a = ap.parse_args()
    use_llm = not a.heuristic and llm.has_credentials(llm.model_for("planner"))
    r = asyncio.run(evaluate(use_llm))
    print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=2))
    for row in r["rows"]:
        if not row["ok"]:
            print(f"MISS {row['id']} expected={row['route']} got={row['predicted']}: {row['text']}")
    (REPO / "evals" / "reports" / "routing_eval.json").write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
