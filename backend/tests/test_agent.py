"""Component 5: planner, workflow, output validation, ADK graph (LLM mocked)."""

import json
import re

import pytest

from app.agent import pipeline, planner
from app.agent.validate import extract, validate_answer
from app.llm import client as llm
from app.tools.retrieval import Passage

from .fake_llm import FakeAdkLlm, completion


# ------------------------------------------------------------------ validator (pure)
def _p(i, brand="boost", text="A $5.00 late payment fee applies. Due 20 days after."):
    return Passage(
        f"d@v1#{i}",
        f"d@v1#{i}",
        "boost/late-fees",
        1,
        brand,
        "Late Payment Fees",
        "Late Payment Fees > When",
        text,
        0.03,
        0.5,
    )


def test_extract_formats():
    f = extract("Bill rose $15 to $51.99 on December 1, 2026 (12/01) and 7% on 2026-11-30.")
    assert {str(a) for a in f.amounts} == {"15.00", "51.99"}
    assert (2026, 12, 1) in f.dates and (None, 12, 1) in f.dates and (2026, 11, 30) in f.dates
    assert {str(p) for p in f.percents} == {"7"}


def test_validator_number_must_come_from_sources():
    ok = validate_answer("The late fee is $5.00 [D1].", ["D1"], [_p(1)], [], "boost")
    assert ok.ok
    bad = validate_answer("The late fee is $7.50 [D1].", ["D1"], [_p(1)], [], "boost")
    assert not bad.ok and "7.50" in bad.errors[0]


def test_validator_catches_number_not_in_sql_result():
    sql_values = ["promotion", 36.99, 51.99, 15.0]
    assert validate_answer("It went up by $15.00 [S1].", ["S1"], [], sql_values, "boost").ok
    r = validate_answer("It went up by $20.00 [S1].", ["S1"], [], sql_values, "boost")
    assert not r.ok and any("20.00" in e for e in r.errors)


def test_validator_citation_must_be_retrieved():
    r = validate_answer("See policy [D3].", ["D3"], [_p(1)], [], "boost")
    assert not r.ok and "D3" in r.errors[0]
    r = validate_answer("Your bill [S1].", ["S1"], [_p(1)], [], "boost")
    assert not r.ok


def test_validator_brand_must_match():
    r = validate_answer("The fee is $5.00 [D1].", ["D1"], [_p(1, brand="dish")], [], "boost")
    assert not r.ok and "brand" in r.errors[0]


def test_validator_numbers_without_citation():
    assert not validate_answer("It is $5.00.", [], [_p(1)], [], "boost").ok


# ------------------------------------------------------------------ planner
async def test_greeting_triggers_no_model_call(monkeypatch):
    calls = []

    async def fake(*a, **k):
        calls.append(a)
        raise AssertionError("no model call expected")

    monkeypatch.setattr(llm, "complete", fake)
    for t in ["Hi there", "Thanks so much!", "okay", "Hmm, I see", "Alright, that's all, bye"]:
        p = await planner.plan(t)
        assert not p.need_suggestion and p.route == "none" and p.source == "rules"
    assert calls == []


async def test_planner_llm_output_coerced(monkeypatch):
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)

    async def fake(role, msgs, **k):
        return completion(
            {
                "need_suggestion": True,
                "route": "weird",
                "query_rewrite": "x",
                "intent": "other",
                "risk": "extreme",
            }
        )

    monkeypatch.setattr(llm, "complete", fake)
    p = await planner.plan("What is going on with my account")
    assert p.route == "docs" and p.risk == "low"  # unsure -> docs


async def test_planner_falls_back_to_heuristic_on_error(monkeypatch):
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)

    async def boom(*a, **k):
        raise TimeoutError

    monkeypatch.setattr(llm, "complete", boom)
    p = await planner.plan("Why did my bill go up this month?")
    assert p.source == "heuristic" and p.route == "both"
    assert p.sql_tool == "compare_last_two_invoices"


# ------------------------------------------------------------------ end-to-end (DB + mock LLM)
db = pytest.mark.db


def _material_block(msgs, phrase):
    """Marker of the first material block containing `phrase` (D1.., or S1)."""
    text = msgs[1]["content"]
    for m in re.finditer(r"\[(D\d+|S1)\][^\n]*\n(.*?)(?=\n\n\[(?:D\d+|S1)\]|\Z)", text, re.S):
        if phrase in m.group(0):
            return m.group(1)
    return None


def scripted_llm(monkeypatch, plan_obj, answer_fn):
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)
    calls = {"planner": 0, "answer": 0}

    async def fake(role, msgs, **k):
        calls[role] = calls.get(role, 0) + 1
        if role == "planner":
            return completion(plan_obj)
        return completion(answer_fn(msgs, calls["answer"]))

    monkeypatch.setattr(llm, "complete", fake)
    return calls


def _ctx(cid, question):
    ov = pipeline.overview_for(cid)
    return pipeline.TurnContext(cid, ov["brand"], ov, [{"speaker": "customer", "text": question}])


@db
async def test_scenario_billing_dispute_sql_and_rag(monkeypatch):
    q = "Why did my bill go up this month?"

    def answer(msgs, n):
        d = _material_block(msgs, "promotion or discount ended")
        return {
            "answer": f"Your $15.00 loyalty discount ended, so the bill went from $36.99 "
            f"to $51.99 [S1]. When a promotion ends the bill goes up [{d}].",
            "citations": ["S1", d],
            "confidence": "high",
        }

    scripted_llm(
        monkeypatch,
        {
            "need_suggestion": True,
            "route": "both",
            "sql_tool": "compare_last_two_invoices",
            "query_rewrite": "why did my bill go up promotion ended",
            "intent": "bill_explanation",
            "risk": "low",
        },
        answer,
    )
    r = await pipeline.run_turn(_ctx("C001", q), q)
    assert r.degradation_level == 0 and r.validation["ok"], r.validation
    assert r.sql["source"] == "tool:compare_last_two_invoices"
    assert {c["type"] for c in r.citations} == {"sql", "doc"}
    assert [s["name"] for s in r.steps][:1] == ["plan"]
    assert {"retrieve", "sql", "generate", "validate"} <= {s["name"] for s in r.steps}


@db
async def test_scenario_policy_question_and_brand_isolation(monkeypatch):
    q = "How much is the late fee?"

    def answer(msgs, n):
        for amt in ("$10.00", "$5.00"):
            d = _material_block(msgs, f"{amt} late payment fee")
            if d:
                return {
                    "answer": f"The late fee is {amt} [{d}].",
                    "citations": [d],
                    "confidence": "high",
                }
        return {"answer": "I don't know based on the knowledge base.", "citations": []}

    scripted_llm(
        monkeypatch,
        {
            "need_suggestion": True,
            "route": "docs",
            "query_rewrite": "late payment fee amount",
            "intent": "policy_question",
        },
        answer,
    )
    dish = await pipeline.run_turn(_ctx("C006", q), q)
    boost = await pipeline.run_turn(_ctx("C001", q), q)
    assert "$10.00" in dish.answer and dish.validation["ok"]
    assert "$5.00" in boost.answer and boost.validation["ok"]
    assert {p["brand"] for p in dish.passages} == {"dish"}
    assert {p["brand"] for p in boost.passages} == {"boost"}


@db
async def test_scenario_no_material_says_i_dont_know_without_model(monkeypatch):
    calls = scripted_llm(
        monkeypatch,
        {
            "need_suggestion": True,
            "route": "docs",
            "query_rewrite": "qwxz plorb fnord",
            "intent": "other",
        },
        lambda m, n: {},
    )
    r = await pipeline.run_turn(_ctx("C001", "qwxz plorb?"), "qwxz plorb?")
    assert r.answer == pipeline.IDK and calls["answer"] == 0


@db
async def test_wrong_number_regenerated_then_degraded(monkeypatch):
    q = "Why did my bill go up?"
    plan = {
        "need_suggestion": True,
        "route": "sql",
        "sql_tool": "compare_last_two_invoices",
        "query_rewrite": q,
        "intent": "bill_explanation",
    }

    calls = scripted_llm(
        monkeypatch,
        plan,
        lambda m, n: {"answer": "Your bill went up by $20.00 [S1].", "citations": ["S1"]},
    )
    r = await pipeline.run_turn(_ctx("C001", q), q)
    assert calls["answer"] == 2  # generate + one regeneration
    assert r.degradation_level == 2 and r.answer is None
    assert any("20.00" in e for e in r.validation["errors"])

    # second attempt fixes it -> accepted
    calls = scripted_llm(
        monkeypatch,
        plan,
        lambda m, n: {
            "answer": "Your bill went up by $20.00 [S1]."
            if n == 1
            else "Your bill went up by $15.00 [S1].",
            "citations": ["S1"],
        },
    )
    r = await pipeline.run_turn(_ctx("C001", q), q)
    assert r.degradation_level == 0 and "$15.00" in r.answer
    assert [s["name"] for s in r.steps].count("regenerate") == 1


@db
async def test_no_credentials_degrades_to_sources_only(monkeypatch):
    monkeypatch.setattr(llm, "has_credentials", lambda m: False)
    r = await pipeline.run_turn(
        _ctx("C006", "How much is the late fee?"), "How much is the late fee?"
    )
    assert r.degradation_level == 2 and r.answer is None and r.citations


# ------------------------------------------------------------------ ADK graph
@db
async def test_adk_graph_trajectory():
    from app.agent.adk_agent import build_root_agent, run_with_adk

    plan = FakeAdkLlm(
        responder=lambda s: json.dumps(
            {
                "need_suggestion": True,
                "route": "both",
                "sql_tool": "compare_last_two_invoices",
                "query_rewrite": "why did my bill go up promotion ended",
                "intent": "bill_explanation",
                "risk": "low",
            }
        )
    )
    ans = FakeAdkLlm(
        responder=lambda s: json.dumps(
            {
                "answer": "Your $15.00 loyalty discount ended [S1].",
                "citations": ["S1"],
                "confidence": "high",
            }
        )
    )
    state, events = await run_with_adk(
        "C001", "Why did my bill go up?", root=build_root_agent(plan, ans)
    )
    authors = [e.author for e in events]
    assert authors[0] == "context" and authors[-1] == "validator"
    assert {"planner", "gather", "answerer"} <= set(authors)
    calls = [
        p.function_call.name
        for e in events
        if e.content
        for p in e.content.parts
        if p.function_call
    ]
    assert calls == ["search_knowledge_base", "billing_compare_last_two_invoices"]
    assert state["result"]["degradation_level"] == 0
    assert state["result"]["validation"]["ok"]


@db
async def test_adk_graph_skips_small_talk():
    from app.agent.adk_agent import build_root_agent, run_with_adk

    def fail(s):
        raise AssertionError("no model call expected")

    state, events = await run_with_adk(
        "C001",
        "thanks!",
        root=build_root_agent(FakeAdkLlm(responder=fail), FakeAdkLlm(responder=fail)),
    )
    assert state["result"] == {"need_suggestion": False}
