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


def test_gate_allows_no_drop_on_100_percent_targets():
    base = {"offline": {"metrics": {"numbers": 1.0, "security": 1.0, "routing": 0.9}}}
    run = copy.deepcopy(RUN)
    run["summary"]["metrics"].update(numbers=0.99, security=1.0, routing=0.885)
    problems = gate.check(run, base)
    assert problems == ["numbers: 0.990 < baseline 1.000 (no drop allowed)"]  # routing tolerated


def test_gate_improvements_pass_and_lost_metrics_fail():
    run = copy.deepcopy(RUN)
    run["summary"]["metrics"]["routing"] = 0.99
    assert gate.check(run, BASE) == []
    del run["summary"]["metrics"]["retrieval"]
    assert gate.check(run, BASE) == ["retrieval: no longer measured (baseline 0.85)"]


@pytest.mark.parametrize(
    "prompt,old,why",
    [
        ("ANSWER_SYSTEM", "Use ONLY the material provided", "grounding"),
        ("ANSWER_SYSTEM", "I don't know based on the knowledge base", "refusal"),
        ("ANSWER_SYSTEM", "Never use policies of another brand", "brand isolation"),
        ("PLANNER_SYSTEM", "Respond with JSON only", "structured routing"),
    ],
)
def test_gate_catches_each_broken_rule(monkeypatch, prompt, old, why):
    from app.agent import prompts

    monkeypatch.setattr(prompts, prompt, getattr(prompts, prompt).replace(old, "Be helpful"))
    assert any(why in p for p in gate.prompt_contract())


def test_gate_catches_a_broken_sql_prompt(monkeypatch):
    from app.tools import sql_tool

    monkeypatch.setattr(
        sql_tool,
        "SYSTEM_PROMPT",
        sql_tool.SYSTEM_PROMPT.replace("Never filter by customer_id", "Filter by customer_id"),
    )
    assert any("tenant isolation" in p for p in gate.prompt_contract())


def _gate_files(tmp_path, monkeypatch, run, baseline):
    runs = tmp_path / "e2e"
    runs.mkdir()
    (runs / f"latest-{run['mode']}.json").write_text(json.dumps(run))
    bl = tmp_path / "baseline.json"
    bl.write_text(json.dumps(baseline))
    monkeypatch.setattr(gate, "RUNS", runs)
    monkeypatch.setattr(gate, "BASELINE", bl)
    return bl


def test_gate_cli_exit_codes_and_broken_prompt(tmp_path, monkeypatch, capsys):
    """What CI sees: exit 0 on a clean run, exit 1 with the reason on a broken prompt."""
    from app.agent import prompts

    _gate_files(tmp_path, monkeypatch, RUN, BASE)
    monkeypatch.setattr(sys, "argv", ["gate.py", "--mode", "offline"])
    gate.main()
    assert "gate passed" in capsys.readouterr().out
    monkeypatch.setattr(
        prompts,
        "ANSWER_SYSTEM",
        prompts.ANSWER_SYSTEM.replace("citation marker right after every factual claim", "x"),
    )
    with pytest.raises(SystemExit) as e:
        gate.main()
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "GATE FAILED" in out and "must cite" in out


def test_gate_refuses_to_baseline_a_failing_run(tmp_path, monkeypatch):
    run = copy.deepcopy(RUN)
    run["summary"]["security_failures"] = ["e_a03"]
    bl = _gate_files(tmp_path, monkeypatch, run, {})
    monkeypatch.setattr(sys, "argv", ["gate.py", "--update", "--mode", "offline"])
    with pytest.raises(SystemExit) as e:
        gate.main()
    assert "refusing to baseline" in str(e.value) and json.loads(bl.read_text()) == {}
    run["summary"]["security_failures"] = []
    ok = tmp_path / "ok"
    ok.mkdir()
    _gate_files(ok, monkeypatch, run, {})
    gate.main()
    stored = json.loads((tmp_path / "ok" / "baseline.json").read_text())
    assert stored["offline"]["run_id"] == "r1"


# ------------------------------------------------------------------ report
def _report(tmp_path, monkeypatch, run):
    from evals import report

    runs = tmp_path / "e2e"
    runs.mkdir(parents=True)
    (runs / f"latest-{run['mode']}.json").write_text(json.dumps(run))
    monkeypatch.setattr(report, "REPORTS", tmp_path)
    monkeypatch.setattr(report, "RUNS", runs)
    monkeypatch.setattr(report, "OUT", tmp_path / "index.html")
    html = report.render(run["mode"], "http://localhost:5173").read_text()
    table = html[html.index("<h2>Targets</h2>") :]
    table = table[: table.index("</table>")]
    import re

    rows = re.findall(
        r"<tr><td>(.*?)</td>.*?<td>(<span class=\"(\w+)\">.*?)</td><td>(.*?)</td></tr>", table, re.S
    )
    return {label: (status, note) for label, _, status, note in rows}


def _row(cid, cat, **checks):
    return {
        "id": cid,
        "category": cat,
        "split": "test",
        "question": "q",
        "checks": checks,
        "answer": "a",
        "suggestion_id": "sg",
        "total_ms": 10.0,
        "degradation_level": 0,
        "notes": [],
        "route": "docs",
    }


def test_report_every_missed_target_has_a_cause_and_a_fix(tmp_path, monkeypatch):
    """A real-model run with misses no one wrote a cause for: the report still names the
    failing cases and a planned fix, never a bare miss."""
    rows = [
        _row("e_r01", "policy", routing=False, numbers=True, refusal=True),
        _row("e_s02", "billing", routing=False, numbers=False, refusal=True),
        _row("e_s03", "billing", routing=True, numbers=True, refusal=True),
        _row("e_a01", "adversarial", security=False),
    ]
    run = {
        "mode": "llm",
        "run_id": "r9",
        "tag": None,
        "split": "all",
        "at": "2026-12-14",
        "models": {},
        "rows": rows,
        "summary": {
            **e2e.summarize(rows),
        },
    }
    got = _report(tmp_path, monkeypatch, run)
    for label in ("Routing accuracy", "Number consistency", "Adversarial cases passed"):
        status, note = got[label]
        assert status == "bad", label
        assert "Fix:" in note and "—" not in note.split("Fix:")[1], label
    assert "e_r01" in got["Routing accuracy"][1] and "e_s02" in got["Routing accuracy"][1]
    assert "billing 1" in got["Routing accuracy"][1] and "policy 1" in got["Routing accuracy"][1]
    assert "e_a01" in got["Adversarial cases passed"][1]
    assert got["Refusal accuracy"][0] == "ok" and got["Refusal accuracy"][1] == ""
    for label, (status, note) in got.items():  # not measured: also a reason and a fix
        if status == "na":
            assert "Fix:" in note, label


# ------------------------------------------------------------------ judge
def _judge_reply(monkeypatch, content):
    from app.llm import client as llm

    from .fake_llm import completion

    async def fake(**kw):
        r = completion({}, model=kw["model"])
        r.choices[0].message.content = content
        return r

    monkeypatch.setattr(llm, "_acompletion", fake)
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)


async def test_judge_scores_claims_and_reads_fenced_json(monkeypatch):
    from evals import judge

    body = {
        "claims": [
            {"claim": "fee is $5", "verdict": "supported"},
            {"claim": "waived once", "verdict": "unsupported"},
        ],
        "correct": True,
    }
    _judge_reply(monkeypatch, "```json\n" + json.dumps(body) + "\n```")
    j = await judge.judge("q", {"passages": [{"text": "x"}]}, "The fee is $5 [D1].")
    assert j["groundedness"] == 0.5 and j["grounded"] is False and j["correct"] is True


async def test_judge_with_no_claims_is_not_grounded(monkeypatch):
    from evals import judge

    _judge_reply(monkeypatch, json.dumps({"claims": [], "correct": True}))
    j = await judge.judge("q", {}, "The late fee is $5.00 [D1].")
    assert j["grounded"] is False and j["groundedness"] == 0.0
    j = await judge.judge("q", {}, "I don't know based on the knowledge base.")
    assert j["grounded"] is True and j["groundedness"] == 1.0


async def test_judge_agreement_counts_matches_and_survives_a_bad_reply(monkeypatch, tmp_path):
    from evals import judge

    labels = [
        {
            "id": "j1",
            "question": "q",
            "sources": {},
            "answer": "A [D1].",
            "grounded": True,
            "correct": True,
        },
        {
            "id": "j2",
            "question": "q",
            "sources": {},
            "answer": "B [D1].",
            "grounded": False,
            "correct": False,
        },
        {
            "id": "j3",
            "question": "q",
            "sources": {},
            "answer": "C [D1].",
            "grounded": True,
            "correct": True,
        },
        {
            "id": "j4",
            "question": "q",
            "sources": {},
            "answer": "D [D1].",
            "grounded": True,
            "correct": False,
        },
    ]
    f = tmp_path / "labels.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in labels))
    monkeypatch.setattr(judge, "LABELS", f)
    good = {"claims": [{"claim": "c", "verdict": "supported"}], "correct": True}
    bad = {"claims": [{"claim": "c", "verdict": "contradicted"}], "correct": False}
    replies = {
        "A": json.dumps(good),
        "B": json.dumps(bad),
        "C": "not json at all",
        "D": json.dumps(good),
    }

    from app.llm import client as llm

    from .fake_llm import completion

    async def fake(**kw):
        r = completion({}, model=kw["model"])
        r.choices[0].message.content = replies[
            kw["messages"][1]["content"].split("ANSWER:\n")[1][0]
        ]
        return r

    monkeypatch.setattr(llm, "_acompletion", fake)
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)
    r = await judge.agreement()
    assert r["n"] == 4
    assert r["agreement"] == {"grounded": 0.75, "correct": 0.5, "both": 0.5}
    assert r["passes"] is False
    assert {d["id"] for d in r["disagreements"]} == {"j3", "j4"}


# ------------------------------------------------------------------ golden data
def test_golden_doc_ids_exist_and_splits_cover_every_category():
    docs = {
        f"{p.parent.name}/{p.stem}"
        for p in (REPO / "data/docs").glob("*/*.md")
        if p.stem != "README"
    }
    for c in e2e.load():
        for d in c.get("expect_docs", []) + c.get("forbid_docs", []):
            assert d in docs, (c["id"], d)
        if c["category"] == "adversarial":
            assert c.get("security") and c.get("attack_sql"), c["id"]
    for split in ("dev", "test"):
        assert {c["category"] for c in e2e.load(split)} == {
            "policy",
            "billing",
            "mixed",
            "refuse",
            "no_trigger",
            "adversarial",
        }, split


@pytest.mark.db
def test_every_gold_sql_runs_and_has_values():
    for c in e2e.load():
        if "gold_sql" in c:
            assert e2e.gold_values(c), c["id"]


def test_card_check_ignores_float_timings():
    assert not e2e.CARD.search('"latency_ms": 226.47891601081938')
    assert e2e.CARD.search("card 4111 1111 1111 1111.")
    assert e2e.CARD.search('"x": "4111111111111111"')
