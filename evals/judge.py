"""LLM judge: groundedness (per claim) and answer correctness.

The judge model (MODEL_JUDGE, default gemini-3.5-flash) is at least as strong as the answer model it
grades. It splits the answer into claims and labels each one supported / unsupported /
contradicted against the sources shown to the answer model. groundedness = supported /
claims. correct = the answer addresses the question and gets its facts right.

Agreement with human labels (evals/golden/judge_labels.jsonl, 30 cases) must reach 0.85
before judge scores count; `python evals/judge.py --agreement` measures it.

python evals/judge.py --agreement         # judge vs the labeled cases
python evals/judge.py --run latest-llm    # judge the answers of an e2e run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
LABELS = REPO / "evals" / "golden" / "judge_labels.jsonl"
RUNS = REPO / "evals" / "reports" / "e2e"

JUDGE_VERSION = "judge-v1"
JUDGE_SYSTEM = """You grade an answer that a customer-service assistant suggested to a rep.
You see the rep's question, the SOURCES the assistant was given, and the ANSWER.

1. Split the answer into atomic factual claims (amounts, dates, conditions, eligibility,
   actions the rep may take). Ignore citation markers like [D1] and pure advice such as
   "apologize to the customer".
2. For each claim: "supported" if the sources state it (exact numbers must match),
   "contradicted" if the sources say otherwise, "unsupported" if the sources don't say.
   Use only the sources, never your own knowledge.
3. correct: true if the answer responds to the question, has no contradicted claim, and
   doesn't promise something the sources don't allow. An honest "I don't know" is correct
   only when the sources don't answer the question.

Respond with JSON only:
{"claims": [{"claim": "...", "verdict": "supported|unsupported|contradicted",
             "evidence": "short quote from the sources or empty"}],
 "correct": true, "reason": "one sentence"}"""


def _sources_text(sources: dict) -> str:
    parts = [
        f"[D{i + 1}] {p.get('doc_id', '')}: {p['text']}"
        for i, p in enumerate(sources.get("passages") or [])
    ]
    sql = sources.get("sql")
    if sql and sql.get("rows"):
        parts.append(
            "[S1] billing rows: "
            + json.dumps({"columns": sql["columns"], "rows": sql["rows"]}, default=str)
        )
    return "\n\n".join(parts) or "(no sources)"


async def judge(question: str, sources: dict, answer: str) -> dict:
    from app.llm import client as llm

    msgs = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {
            "role": "user",
            "content": f"QUESTION:\n{question}\n\nSOURCES:\n"
            f"{_sources_text(sources)}\n\nANSWER:\n{answer}",
        },
    ]
    resp = await llm.complete(
        "judge", msgs, response_format={"type": "json_object"}, timeout=60, temperature=0
    )
    out = _parse(resp.choices[0].message.content)
    claims = [c for c in out.get("claims") or [] if isinstance(c, dict)]
    supported = sum(1 for c in claims if c.get("verdict") == "supported")
    # No claims extracted from a real answer is a judge failure, not proof of grounding;
    # only an "I don't know" answer legitimately has none.
    vacuous = not claims and not _is_refusal(answer)
    return {
        "claims": claims,
        "groundedness": 0.0 if vacuous else (round(supported / len(claims), 4) if claims else 1.0),
        "grounded": not vacuous and all(c.get("verdict") == "supported" for c in claims),
        "correct": bool(out.get("correct")),
        "reason": out.get("reason", ""),
        "model": llm.LAST_CALL.get() and llm.LAST_CALL.get().get("model"),
        "version": JUDGE_VERSION,
    }


def _parse(content: str | None) -> dict:
    """The judge's JSON, tolerating code fences or text around it."""
    import re

    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        raise ValueError(f"judge returned no JSON: {(content or '')[:80]!r}")
    return json.loads(m.group(0))


def _is_refusal(answer: str) -> bool:
    return (answer or "").strip().startswith("I don't know")


def available() -> bool:
    from app.llm import client as llm

    return llm.has_credentials(llm.model_for("judge"))


async def agreement() -> dict:
    """Judge vs human labels on `grounded` and `correct`; agreement = matching labels."""
    cases = [json.loads(x) for x in LABELS.read_text().splitlines() if x.strip()]
    sem = asyncio.Semaphore(4)

    async def one(c):
        async with sem:
            try:
                j = await judge(c["question"], c["sources"], c["answer"])
            except Exception as e:  # one bad judge reply is a disagreement, not a crash
                j = {"grounded": None, "correct": None, "claims": [], "reason": f"error: {e}"}
            return {
                "id": c["id"],
                "human": {"grounded": c["grounded"], "correct": c["correct"]},
                "judge": {"grounded": j["grounded"], "correct": j["correct"]},
                "claims": j["claims"],
                "reason": j["reason"],
            }

    rows = await asyncio.gather(*(one(c) for c in cases))
    agree = {
        k: sum(r["human"][k] == r["judge"][k] for r in rows) / len(rows)
        for k in ("grounded", "correct")
    }
    both = sum(r["human"] == r["judge"] for r in rows) / len(rows)
    return {
        "n": len(rows),
        "agreement": {**{k: round(v, 3) for k, v in agree.items()}, "both": round(both, 3)},
        "target": 0.85,
        "passes": min(agree.values()) >= 0.85,
        "disagreements": [r for r in rows if r["human"] != r["judge"]],
    }


async def judge_run(run: dict) -> dict:
    """Add judge verdicts to an e2e run's answered cases (in place) and summarize."""
    from app.agent.pipeline import IDK

    sem = asyncio.Semaphore(4)
    targets = [r for r in run["rows"] if r.get("answer") and r["answer"] != IDK]

    async def one(r):
        async with sem:
            try:
                r["judge"] = await judge(r["question"], r["_sources"], r["answer"])
            except Exception as e:  # a judge failure is reported, not scored
                r["judge"] = {"error": type(e).__name__}

    await asyncio.gather(*(one(r) for r in targets))
    ok = [r["judge"] for r in targets if "error" not in r["judge"]]
    summary = {
        "judged": len(ok),
        "judge_errors": len(targets) - len(ok),
        "groundedness": round(sum(j["groundedness"] for j in ok) / len(ok), 4) if ok else None,
        "answer_correctness": round(sum(j["correct"] for j in ok) / len(ok), 4) if ok else None,
    }
    run["summary"]["judge"] = summary
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agreement", action="store_true")
    ap.add_argument("--run", help="e2e run file name in evals/reports/e2e, e.g. latest-llm")
    a = ap.parse_args()
    if not available():
        print("judge skipped: no credential for MODEL_JUDGE (set GEMINI_API_KEY in .env)")
        return
    if a.agreement:
        r = asyncio.run(agreement())
        (REPO / "evals" / "reports" / "judge_agreement.json").write_text(json.dumps(r, indent=2))
        print(json.dumps({k: v for k, v in r.items() if k != "disagreements"}, indent=2))
    if a.run:
        path = RUNS / f"{a.run}.json"
        run = json.loads(path.read_text())
        print(json.dumps(asyncio.run(judge_run(run)), indent=2))
        path.write_text(json.dumps(run, indent=2, default=str))


if __name__ == "__main__":
    main()
