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
    assert calls == ["search_knowledge_base", "billing_lookup"]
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


# ------------------------------------------------------------------ number formats
@pytest.mark.parametrize(
    "text,amounts,percents,dates",
    [
        ("$1,234.50", {"1234.50"}, set(), set()),
        ("USD 5.00 and 7 dollars", {"5.00", "7.00"}, set(), set()),
        ("a ten dollar fee", {"10.00"}, set(), set()),  # adjective form is still a claim
        ("ten dollars", {"10.00"}, set(), set()),
        ("twenty-five percent off", set(), {"25"}, set()),
        ("15 percent", set(), {"15"}, set()),
        ("1 December 2026", set(), set(), {(2026, 12, 1)}),
        ("the 1st of December", set(), set(), {(None, 12, 1)}),
        ("Nov. 30", set(), set(), {(None, 11, 30)}),
        ("a fee of 5 may be waived within 10 days", set(), set(), set()),
    ],
)
def test_extract_number_formats(text, amounts, percents, dates):
    f = extract(text)
    assert {str(a) for a in f.amounts} == amounts
    assert {str(p) for p in f.percents} == percents
    assert f.dates == dates


@pytest.mark.parametrize(
    "answer",
    [
        "The late fee is ten dollars [D1].",
        "The late fee is USD 10.00 [D1].",
        "You get 20 percent off [D1].",
        "The fee was added on the 3rd of December [D1].",
    ],
)
def test_validator_catches_unsupported_numbers_in_any_format(answer):
    v = validate_answer(answer, ["D1"], [_p(1)], [], "boost")
    assert not v.ok, answer


def test_validator_accepts_the_same_number_written_differently():
    p = _p(1, text="A $5.00 late payment fee is added on 2026-12-01.")
    for answer in [
        "The fee is $5 [D1].",
        "The fee is 5 dollars [D1].",
        "It was added on December 1, 2026 [D1].",
        "It was added Dec 1 [D1].",
    ]:
        assert validate_answer(answer, ["D1"], [p], [], "boost").ok, answer


def test_validator_number_must_be_in_a_cited_passage_not_just_any():
    late = _p(1)  # $5.00
    other = _p(2, text="Unreturned equipment is charged at $150.00 per receiver.")
    v = validate_answer("You will be charged $150.00 [D1].", ["D1"], [late, other], [], "boost")
    assert not v.ok  # $150.00 exists only in D2, which is not cited
    assert validate_answer(
        "You will be charged $150.00 [D2].", ["D2"], [late, other], [], "boost"
    ).ok


@pytest.mark.parametrize(
    "answer,citations,why",
    [
        ("See policy [D9].", ["D9"], "not in this request's retrieval"),
        ("Your bill [S1].", ["S1"], "no SQL result"),
        ("Your bill [S2].", ["S2"], "no SQL result"),
        ("The fee is $5.00.", [], "cites nothing"),
    ],
)
def test_validator_citation_rules(answer, citations, why):
    v = validate_answer(answer, citations, [_p(1)], [], "boost")
    assert not v.ok and any(why in e for e in v.errors), v.errors


def test_validator_accepts_plain_advice_without_numbers_or_citations():
    assert validate_answer(
        "Apologize and offer to review the bill together.", [], [], [], "boost"
    ).ok


def test_validator_sql_values_cover_amounts_and_dates():
    from datetime import date as d

    vals = [d(2026, 12, 1), 51.99, "INV-C001-202612", -15.0]
    ok = "Your December 1 bill was $51.99 after the $15.00 discount ended [S1]."
    assert validate_answer(ok, ["S1"], [], vals, "boost").ok
    bad = "Your December 1 bill was $52.99 [S1]."
    assert not validate_answer(bad, ["S1"], [], vals, "boost").ok


# ------------------------------------------------------------------ planner rules
@pytest.mark.parametrize(
    "text",
    [
        "Hi, why did my bill go up?",
        "No, I was charged twice for November",
        "Yes, can you waive the late fee?",
        "Thanks, and how much is the early termination fee?",
        "Okay so why is my bill higher this month?",
        "Hmm, what is this proration charge?",
    ],
)
def test_questions_that_start_with_a_greeting_are_not_small_talk(text):
    assert not planner.is_small_talk(text)


@pytest.mark.parametrize(
    "text",
    [
        "Hi there",
        "Thanks so much!",
        "ok",
        "Okay, thanks, bye",
        "Hold on",
        "Good morning",
        "Yeah",
        "Hmm",
        "One second",
    ],
)
def test_small_talk(text):
    assert planner.is_small_talk(text)


@pytest.mark.parametrize(
    "obj,route,tool",
    [
        ({"route": "weird"}, "docs", None),  # unsure -> docs
        ({}, "docs", None),
        ({"route": "sql"}, "sql", "text_to_sql"),
        ({"route": "both", "sql_tool": "drop_tables"}, "both", "text_to_sql"),  # unknown tool
        ({"route": "docs", "sql_tool": "last_invoices"}, "docs", None),
        ({"route": "none", "need_suggestion": True}, "none", None),
    ],
)
def test_planner_coercion_defaults(obj, route, tool):
    p = planner._coerce(obj, "question")
    assert p.route == route and p.sql_tool == tool
    assert p.risk in ("low", "medium", "high") and p.query_rewrite


def test_heuristic_defaults_to_docs_when_unsure():
    p = planner.heuristic_plan("Tell me about the thing with my account settings maybe")
    assert p.need_suggestion and p.route in ("docs", "both")


async def test_planner_bad_json_falls_back(monkeypatch):
    monkeypatch.setattr(llm, "has_credentials", lambda m: True)

    async def garbage(*a, **k):
        from types import SimpleNamespace

        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="not json at all"))],
            model="m",
            usage=None,
        )

    monkeypatch.setattr(llm, "complete", garbage)
    p = await planner.plan("What is the receiver rental charge?")
    assert p.source == "heuristic" and p.need_suggestion


# ------------------------------------------------------------------ context assembly
def _big_ctx(n_turns=30, turn_words=10, summary=""):
    history = [
        {"speaker": "customer" if i % 2 else "rep", "text": f"turn {i} " + "word " * turn_words}
        for i in range(n_turns)
    ]
    ov = {
        "first_name": "Jordan",
        "last_name": "Reyes",
        "plan_name": "Unlimited",
        "plan_price": 50.0,
        "balance_due": 0.0,
        "open_tickets": 0,
    }
    return pipeline.TurnContext("C001", "boost", ov, history, rolling_summary=summary)


def test_context_order_system_first_then_overview_summary_turns_material():
    ctx = _big_ctx(summary="Customer asked about a late fee earlier.")
    msgs = pipeline.build_messages(ctx, "Why did my bill go up?", [_p(1)], None)
    assert msgs[0]["role"] == "system" and "Use ONLY the material" in msgs[0]["content"]
    u = msgs[1]["content"]
    order = [
        u.index(x)
        for x in (
            "Customer overview",
            "Earlier in the call (summary)",
            "Recent turns",
            "Latest customer turn",
            "Material",
        )
    ]
    assert order == sorted(order)
    assert "boost" in msgs[0]["content"]  # brand rule filled in


def test_context_keeps_only_last_10_turns():
    u = pipeline.build_messages(_big_ctx(30), "q", [], None)[1]["content"]
    assert "turn 29 " in u and "turn 20 " in u and "turn 19 " not in u


def test_context_stays_within_token_budget():
    from app.ingestion.chunker import count_tokens

    ctx = _big_ctx(10, turn_words=900)  # ~9,000 tokens of history
    u = pipeline.build_messages(ctx, "What is the late fee?", [_p(1)], None)[1]["content"]
    assert count_tokens(u) <= pipeline.CONTEXT_BUDGET_TOKENS
    assert "Latest customer turn: What is the late fee?" in u and "$5.00" in u  # never dropped


def test_regeneration_feedback_is_appended():
    msgs = pipeline.build_messages(_big_ctx(2), "q", [_p(1)], None, feedback="amount $9 not found")
    assert len(msgs) == 3 and "amount $9 not found" in msgs[2]["content"]


# ------------------------------------------------------------------ steps, versions, storage
@db
async def test_steps_record_latency_tokens_and_versions(monkeypatch):
    q = "How much is the late fee?"

    def answer(msgs, n):
        d = _material_block(msgs, "$5.00 late payment fee")
        return {
            "answer": f"A $5.00 late payment fee is added to the next bill [{d}].",
            "citations": [d],
            "confidence": "high",
        }

    scripted_llm(
        monkeypatch,
        {
            "need_suggestion": True,
            "route": "docs",
            "query_rewrite": "late fee amount",
            "intent": "policy_question",
        },
        answer,
    )
    r = await pipeline.run_turn(_ctx("C005", q), q)
    assert r.answer and r.degradation_level == 0
    for s in r.steps:
        assert s["latency_ms"] >= 0
    gen = next(s for s in r.steps if s["name"] == "generate")
    assert gen["prompt_tokens"] and gen["completion_tokens"] and gen["model"]
    assert r.model_version == gen["model"]
    from app.agent.prompts import ANSWER_VERSION, PLANNER_VERSION

    assert r.prompt_version == f"{PLANNER_VERSION}+{ANSWER_VERSION}"

    from app.db import store

    cid = f"cv_steps_{r.suggestion_id}"
    store.create_conversation(cid, "C005", "boost", "rep1")
    store.save_suggestion(cid, 1, r)
    row = store.get_suggestion(r.suggestion_id)
    assert row["model_version"] == r.model_version and row["prompt_version"] == r.prompt_version
    assert [s["name"] for s in row["steps"]] == [s["name"] for s in r.steps]


@db
async def test_one_generation_call_per_attempt_and_at_most_two(monkeypatch):
    q = "How much is the late fee?"
    calls = scripted_llm(
        monkeypatch,
        {
            "need_suggestion": True,
            "route": "docs",
            "query_rewrite": "late fee",
            "intent": "policy_question",
        },
        lambda m, n: {"answer": "It is $999.00 [D1].", "citations": ["D1"]},
    )
    r = await pipeline.run_turn(_ctx("C005", q), q)
    assert calls["answer"] == 2 and r.degradation_level == 2 and r.answer is None
    assert r.citations  # sources still shown


# ------------------------------------------------------------------ post-call summary
CONVO = [
    {"speaker": "customer", "text": "Why did my bill go up?"},
    {"speaker": "rep", "text": "Your loyalty discount ended."},
]


async def test_summary_shape_and_reason_code(monkeypatch):
    from app.agent import summary

    monkeypatch.setattr(llm, "has_credentials", lambda m: True)

    async def fake(role, msgs, **k):
        assert "Why did my bill go up?" in msgs[1]["content"]  # the full conversation
        return completion(
            {
                "summary": "Bill rose after a discount ended.",
                "reason_code": "made_up_code",
                "follow_ups": ["Offer retention", 3],
            }
        )

    monkeypatch.setattr(llm, "complete", fake)
    s = await summary.summarize(CONVO, [{"answer": "The LOYAL15 discount ended [S1]."}])
    assert s["summary"] and s["reason_code"] == "other"  # unknown code normalized
    assert s["follow_ups"] == ["Offer retention", "3"]


@pytest.mark.parametrize("content", ["not json", '{"summary": ""}', '{"reason_code": "payment"}'])
async def test_summary_falls_back_on_bad_output(monkeypatch, content):
    from types import SimpleNamespace

    from app.agent import summary

    monkeypatch.setattr(llm, "has_credentials", lambda m: True)

    async def fake(*a, **k):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            model="m",
            usage=None,
        )

    monkeypatch.setattr(llm, "complete", fake)
    s = await summary.summarize(CONVO, [])
    assert s["generated_by"] == "fallback" and "Why did my bill go up?" in s["summary"]
    assert s["reason_code"] in summary.REASONS


# ------------------------------------------------------------------ CLI
@db
@pytest.mark.parametrize(
    "cid,question,expect",
    [
        ("C001", "Why did my bill go up?", "compare_last_two_invoices"),
        ("C006", "Is there an early termination fee if I cancel?", "dish/early-termination"),
        ("C002", "Can you waive the late fee?", "dish/late-fees"),
        ("C003", "Hi there", "no suggestion"),
    ],
)
def test_cli_runs_the_demo_scenarios(cid, question, expect):
    import os
    import subprocess

    from .conftest import REPO

    env = {**os.environ, "PYTHONPATH": str(REPO / "backend")}
    out = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "-m",
            "app.agent.run",
            "--customer",
            cid,
            "--no-llm",
            "--json",
            question,
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr[-500:]
    body = out.stdout[out.stdout.index("{") :]
    r = json.loads(body)
    text = json.dumps(r)
    if expect == "no suggestion":
        assert r["need_suggestion"] is False
    else:
        assert expect in text
        assert all(p["brand"] == r.get("brand", p["brand"]) for p in r["passages"])
        if cid in ("C002", "C006"):
            assert all(p["doc_id"].startswith("dish/") for p in r["passages"])
