"""Model comparison: the same golden set on 2-4 candidate answer models.

For each candidate: deterministic e2e metrics, judge groundedness/correctness (if a judge
key is set), p95 latency, and cost per suggestion from token counts. The planner and SQL
models stay fixed so only the answer model varies.

python evals/compare_models.py                                   # default candidates
python evals/compare_models.py --models gemini/gemini-2.5-flash vertex_ai/gemini-2.5-pro
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO))
OUT = REPO / "evals" / "reports" / "model_comparison.json"
DEFAULT = ["gemini/gemini-2.5-flash-lite", "gemini/gemini-2.5-flash", "gemini/gemini-2.5-pro"]


def cost_per_suggestion(rows: list[dict]) -> float | None:
    from app.observability.metrics import _price

    total, n = 0.0, 0
    for r in rows:
        if not r.get("suggestion_id"):
            continue
        n += 1
        for st in r.get("llm_steps", []):
            pr = _price(st["model"] or "")
            if pr is None:
                return None
            total += (st["prompt_tokens"] * pr[0] + st["completion_tokens"] * pr[1]) / 1e6
    return round(total / n, 6) if n else None


async def compare(models: list[str], split: str) -> dict:
    from app.llm import client as llm
    from evals import e2e_eval, judge

    results = []
    for m in models:
        if not llm.has_credentials(m):
            results.append({"model": m, "skipped": "no credential for this provider"})
            continue
        e2e_eval.configure_models(m, None, None)
        run = await e2e_eval.evaluate(split=split, tag=f"answer={m}")
        if judge.available():
            await judge.judge_run(run)
        s = run["summary"]
        results.append(
            {
                "model": m,
                "metrics": s["metrics"],
                "judge": s.get("judge"),
                "p95_ms": s["latency_ms"]["p95"],
                "p50_ms": s["latency_ms"]["p50"],
                "cost_per_suggestion_usd": cost_per_suggestion(run["rows"]),
                "degradation": s["degradation"],
                "run_id": run["run_id"],
            }
        )
    return {
        "split": split,
        "candidates": results,
        "note": "cost uses assumed list prices in backend/app/observability/metrics.py",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT)
    ap.add_argument("--split", default="test", choices=["all", "dev", "test"])
    a = ap.parse_args()
    r = asyncio.run(compare(a.models, a.split))
    OUT.write_text(json.dumps(r, indent=2, default=str))
    for c in r["candidates"]:
        if "skipped" in c:
            print(f"{c['model']:35s} skipped: {c['skipped']}")
            continue
        j = c["judge"] or {}
        print(
            f"{c['model']:35s} citations={c['metrics']['citations']} "
            f"grounded={j.get('groundedness')} correct={j.get('answer_correctness')} "
            f"p95={c['p95_ms']}ms cost=${c['cost_per_suggestion_usd']}"
        )


if __name__ == "__main__":
    main()
