"""ADK eval: export the golden set as an ADK EvalSet and score tool-call trajectories.

export  evals/golden/cs_agent.evalset.json, validated by ADK's own EvalSet model, usable
        with `adk eval backend/adk_agents/cs_agent evals/golden/cs_agent.evalset.json`.
        Expected tools: search_knowledge_base for docs, billing_lookup for billing.
run     runs every case through the ADK agent graph (InMemoryRunner) and scores the tool
        trajectory with ADK's TrajectoryEvaluator (exact tool names and order, args ignored:
        query rewrites legitimately vary; ANY_ORDER would let extra calls pass). A case passes if its trajectory matches any of
        its acceptable routes.

Without a model key the planner LlmAgent is replaced by a stand-in that returns the
keyword router's plan. That checks the graph's plumbing (the planned tools are the ones
called), not the LLM planner's judgment; the report labels it.

python evals/adk_eval.py --export
python evals/adk_eval.py --run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import AsyncGenerator
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO))
EVALSET = REPO / "evals" / "golden" / "cs_agent.evalset.json"
REPORT = REPO / "evals" / "reports" / "adk_eval.json"

ROUTE_TOOLS = {
    "docs": ["search_knowledge_base"],
    "sql": ["billing_lookup"],
    "both": ["search_knowledge_base", "billing_lookup"],
    "none": [],
}


def _cases() -> list[dict]:
    from evals.e2e_eval import load

    return [c for c in load() if "expect_route" in c]


def _invocation(case: dict, route: str, tool_names: list[str] | None = None):
    from google.adk.evaluation.eval_case import IntermediateData, Invocation
    from google.genai import types

    names = ROUTE_TOOLS[route] if tool_names is None else tool_names
    return Invocation(
        invocation_id=f"{case['id']}-{route}",
        user_content=types.Content(role="user", parts=[types.Part(text=case["question"])]),
        intermediate_data=IntermediateData(
            tool_uses=[types.FunctionCall(name=n, args={}) for n in names]
        ),
    )


def export() -> Path:
    from google.adk.evaluation.eval_case import EvalCase, SessionInput
    from google.adk.evaluation.eval_set import EvalSet

    es = EvalSet(
        eval_set_id="cs_agent_golden",
        name="CS agent golden set",
        description="Generated from evals/golden/e2e.jsonl by evals/adk_eval.py. Expected "
        "trajectory uses the first acceptable route of each case.",
        eval_cases=[
            EvalCase(
                eval_id=c["id"],
                conversation=[_invocation(c, c["expect_route"][0])],
                session_input=SessionInput(
                    app_name="cs_agent",
                    user_id="eval",
                    state={"customer_id": c["customer"], "history": []},
                ),
            )
            for c in _cases()
        ],
    )
    EVALSET.write_text(es.model_dump_json(indent=2, exclude_none=True, by_alias=True))
    EvalSet.model_validate_json(EVALSET.read_text())  # round-trips through ADK's schema
    return EVALSET


# ------------------------------------------------------------------ offline planner stand-in
_QUESTION: dict[str, str] = {}


def _standin_models():
    from google.adk.models import BaseLlm, LlmResponse
    from google.genai import types

    from app.agent import planner

    class KeywordPlannerLlm(BaseLlm):
        model: str = "keyword-router-standin"

        async def generate_content_async(
            self, llm_request, stream: bool = False
        ) -> AsyncGenerator[LlmResponse, None]:
            p = planner.heuristic_plan(_QUESTION["q"]).as_dict()
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            text=json.dumps(
                                {
                                    k: p.get(k)
                                    for k in (
                                        "need_suggestion",
                                        "route",
                                        "sql_tool",
                                        "query_rewrite",
                                        "intent",
                                    )
                                }
                            )
                        )
                    ],
                )
            )

    class NoAnswerLlm(BaseLlm):
        model: str = "no-answer-standin"

        async def generate_content_async(
            self, llm_request, stream: bool = False
        ) -> AsyncGenerator[LlmResponse, None]:
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            text=json.dumps(
                                {"answer": "offline", "citations": [], "confidence": "low"}
                            )
                        )
                    ],
                )
            )

    return KeywordPlannerLlm(), NoAnswerLlm()


async def run(offline: bool) -> dict:
    from google.adk.evaluation.eval_metrics import EvalMetric
    from google.adk.evaluation.trajectory_evaluator import TrajectoryEvaluator

    from app.agent.adk_agent import build_root_agent, run_with_adk
    from app.llm import client as llm

    use_llm = not offline and llm.has_credentials(llm.model_for("planner"))
    root = build_root_agent() if use_llm else build_root_agent(*_standin_models())
    metric = EvalMetric(
        metric_name="tool_trajectory_avg_score",
        threshold=1.0,
        criterion={"threshold": 1.0, "match_type": "EXACT", "ignore_args": True},
    )
    ev = TrajectoryEvaluator(eval_metric=metric)
    rows = []
    for c in _cases():
        _QUESTION["q"] = c["question"]
        try:
            _, events = await run_with_adk(c["customer"], c["question"], root=root)
            called = [fc.name for e in events for fc in (e.get_function_calls() or [])]
        except Exception as e:
            rows.append({"id": c["id"], "ok": False, "error": type(e).__name__})
            continue
        actual = _invocation(c, "none", called)
        scores = {
            r: ev.evaluate_invocations([actual], [_invocation(c, r)]).overall_score
            for r in c["expect_route"]
        }
        rows.append(
            {
                "id": c["id"],
                "category": c["category"],
                "called": called,
                "acceptable": c["expect_route"],
                "scores": scores,
                "ok": any((s or 0) >= 1.0 for s in scores.values()),
            }
        )
    acc = sum(r["ok"] for r in rows) / len(rows)
    return {
        "mode": "llm" if use_llm else "offline (keyword-router stand-in)",
        "trajectory_accuracy": round(acc, 4),
        "n": len(rows),
        "failures": [r for r in rows if not r["ok"]],
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    if a.export or not a.run:
        print("exported", export().relative_to(REPO))
    if a.run:
        r = asyncio.run(run(a.offline))
        REPORT.write_text(json.dumps(r, indent=2, default=str))
        print(f"{r['mode']}: trajectory accuracy {r['trajectory_accuracy']} (n={r['n']})")
        for f in r["failures"]:
            print(
                "  MISS",
                f["id"],
                f.get("called"),
                "acceptable",
                f.get("acceptable"),
                f.get("error", ""),
            )


if __name__ == "__main__":
    main()
