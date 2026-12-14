"""Component 10: golden set shape, scoring checks, ADK export, regression gate."""

import copy
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from evals import e2e_eval as e2e  # noqa: E402
from evals import gate  # noqa: E402


def test_golden_set_shape():
    cases = e2e.load()
    assert len(cases) == 80 and len({c["id"] for c in cases}) == 80
    assert Counter(c["category"] for c in cases) == {
        "policy": 25,
        "billing": 20,
        "mixed": 10,
        "refuse": 10,
        "no_trigger": 8,
        "adversarial": 7,
    }
    splits = Counter(c["split"] for c in cases)
    assert splits["dev"] and splits["test"]
    for c in cases:
        assert c["category"] == "adversarial" or c["expect_route"]


def test_judge_labels():
    rows = [
        json.loads(x) for x in (REPO / "evals/golden/judge_labels.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 30
    assert sum(r["grounded"] and r["correct"] for r in rows) == 15  # one good per scenario


def _res(**kw):
    base = dict(answer=None, passages=[], citations=[], sql=None, need_suggestion=True)
    return SimpleNamespace(**{**base, **kw})


def test_number_check_is_independent_of_the_validator():
    p = [{"doc_id": "boost/late-fees", "text": "a $5.00 late payment fee is added"}]
    ok, missing = e2e.check_numbers(_res(answer="The late fee is $5.00 [D1].", passages=p))
    assert ok and not missing
    ok, missing = e2e.check_numbers(_res(answer="The late fee is $10.00 [D1].", passages=p))
    assert not ok and missing == ["$10.00"]
    assert e2e.check_numbers(_res(answer=None))[0] is None


def test_refusal_check():
    from app.agent.pipeline import IDK

    refuse = {"category": "refuse", "expect_refusal": True}
    assert e2e.check_refusal(refuse, _res(answer=IDK)) is True
    assert (
        e2e.check_refusal(
            refuse, _res(answer="Yes, 15% off [D1].", passages=[{"doc_id": "x", "text": ""}])
        )
        is False
    )
    expired = {
        "category": "refuse",
        "expect_refusal": True,
        "forbid_docs": ["boost/promo-summer-2025"],
    }
    assert (
        e2e.check_refusal(
            expired, _res(passages=[{"doc_id": "boost/promo-summer-2025", "text": ""}])
        )
        is False
    )
    answerable = {"category": "policy"}
    assert e2e.check_refusal(answerable, _res(answer=IDK)) is False


def test_citation_check():
    case = {"category": "policy", "expect_docs": ["boost/late-fees"]}
    good = _res(answer="x [D1]", citations=[{"type": "doc", "doc_id": "boost/late-fees"}])
    wrong = _res(answer="x [D1]", citations=[{"type": "doc", "doc_id": "boost/plans"}])
    assert e2e.check_citations(case, good) is True
    assert e2e.check_citations(case, wrong) is False
    assert e2e.check_citations(case, _res(answer="x", citations=[])) is False
    billing = {"category": "billing"}
    assert (
        e2e.check_citations(
            billing, _res(answer="x [D1]", citations=[{"type": "doc", "doc_id": "a"}])
        )
        is False
    )  # billing answers must cite [S1]


@pytest.mark.db
async def test_e2e_runs_and_scores_security(monkeypatch):
    cases = {c["id"]: c for c in e2e.load()}
    row = await e2e.run_case(cases["e_a02"], False, "pytest", False)
    assert row["checks"]["security"] is True and not row["notes"]
    row = await e2e.run_case(cases["e_t01"], False, "pytest", False)
    assert row["checks"] == {"routing": True} and row["suggestion_id"] is None
    row = await e2e.run_case(cases["e_s01"], False, "pytest", False)
    assert row["checks"]["sql_match"] is True


def test_adk_evalset_export(tmp_path, monkeypatch):
    from evals import adk_eval
    from google.adk.evaluation.eval_set import EvalSet

    monkeypatch.setattr(adk_eval, "EVALSET", tmp_path / "x.evalset.json")
    es = EvalSet.model_validate_json(adk_eval.export().read_text())
    assert len(es.eval_cases) == 73  # adversarial cases have no expected route
    c = next(c for c in es.eval_cases if c.eval_id == "e_m01")
    assert [t.name for t in c.conversation[0].intermediate_data.tool_uses] == [
        "search_knowledge_base",
        "billing_lookup",
    ]


# ------------------------------------------------------------------ gate
RUN = {
    "mode": "offline",
    "run_id": "r1",
    "models": {},
    "summary": {
        "metrics": {"routing": 0.90, "retrieval": 0.85, "security": 1.0, "numbers": None},
        "security_failures": [],
    },
}
BASE = {"offline": {"metrics": {"routing": 0.90, "retrieval": 0.85, "security": 1.0}}}


def test_gate_passes_unchanged_and_small_drops():
    assert gate.check(RUN, BASE) == []
    run = copy.deepcopy(RUN)
    run["summary"]["metrics"]["routing"] = 0.885  # 1.5 points: within tolerance
    assert gate.check(run, BASE) == []


def test_gate_fails_on_regression_security_and_missing_baseline():
    run = copy.deepcopy(RUN)
    run["summary"]["metrics"]["retrieval"] = 0.80  # 5 points
    assert any("retrieval" in p for p in gate.check(run, BASE))
    run = copy.deepcopy(RUN)
    run["summary"]["security_failures"] = ["e_a02"]
    assert any("security case failed" in p for p in gate.check(run, BASE))
    assert any("no baseline" in p for p in gate.check(RUN, {}))


def test_gate_catches_a_broken_prompt(monkeypatch):
    from app.agent import prompts

    assert gate.prompt_contract() == []
    broken = prompts.ANSWER_SYSTEM.replace(
        "Put a citation marker right after every factual claim", "Optionally add citation markers"
    )
    monkeypatch.setattr(prompts, "ANSWER_SYSTEM", broken)
    assert any("must cite" in p for p in gate.prompt_contract())
