"""Planner: deterministic pre-filter, then a small model emits a structured plan.

If the model is unavailable, a keyword router is used instead (degradation), and the
default route when unsure is "docs".
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import asdict, dataclass

from app.agent.prompts import PLANNER_SYSTEM
from app.llm import client as llm

ROUTES = {"docs", "sql", "both", "none"}
SQL_TOOLS = {
    "compare_last_two_invoices",
    "last_invoices",
    "payment_history",
    "current_promotions",
    "open_tickets",
    "text_to_sql",
}

_SMALL_TALK = re.compile(
    r"^\s*(hi|hello|hey|good (morning|afternoon|evening)|thanks?( you)?( so much)?|thank you|"
    r"ok(ay)?|sure|yes|yeah|yep|no|nope|got it|great|perfect|cool|alright|all right|bye|"
    r"goodbye|have a (good|nice|great) (day|one)|one (sec|second|moment)|hold on|"
    r"uh+|um+|hmm+|mm+|right|i see|sounds good|that'?s (all|it)|you too)"
    r"[\s.,!?]*(thanks?|thank you|bye)?[\s.,!?]*$",
    re.I,
)


@dataclass
class Plan:
    need_suggestion: bool
    route: str
    sql_tool: str | None
    query_rewrite: str
    intent: str
    risk: str
    source: str  # rules | llm | heuristic

    def as_dict(self) -> dict:
        return asdict(self)


_SMALL_TALK_WORDS = set(
    [
        "hi",
        "hello",
        "hey",
        "there",
        "thanks",
        "thank",
        "you",
        "so",
        "much",
        "ok",
        "okay",
        "sure",
        "yes",
        "yeah",
        "yep",
        "yup",
        "no",
        "nope",
        "got",
        "it",
        "great",
        "perfect",
        "cool",
        "alright",
        "all",
        "right",
        "that's",
        "thats",
        "it",
        "bye",
        "goodbye",
        "have",
        "a",
        "good",
        "nice",
        "great",
        "day",
        "one",
        "sec",
        "second",
        "moment",
        "hold",
        "on",
        "uh",
        "um",
        "hmm",
        "mm",
        "i",
        "see",
        "sounds",
        "too",
        "please",
        "wait",
        "just",
        "morning",
        "afternoon",
        "evening",
        "fine",
        "awesome",
        "appreciate",
        "appreciated",
        "welcome",
        "oh",
        "ah",
        "well",
        "let",
        "me",
        "check",
    ]
)


def is_small_talk(text: str) -> bool:
    """Greetings, acknowledgements and fillers: no suggestion, no model call."""
    if len(text.strip()) < 3 or _SMALL_TALK.match(text):
        return True
    words = re.findall(r"[a-z']+", text.lower())
    return 0 < len(words) <= 8 and all(w in _SMALL_TALK_WORDS for w in words)


_BILLING_SELF = re.compile(
    r"\b(my|i|i'm|i've|me)\b.*\b(bill|invoice|charge[ds]?|charged|pay(ment|ed)?|paid|"
    r"balance|owe|late fee|fee|refund|promotion|discount|promo|ticket|card)\b"
    r"|\b(bill|charge|invoice)\b.*\b(went up|go up|higher|increase|more|twice|double)\b",
    re.I,
)
_POLICY = re.compile(
    r"\b(policy|how (do|can|much|long)|what is|what's|can i|do you|is there|"
    r"allowed|rule|fee|waive|cancel|return|refund|activate|install)\b",
    re.I,
)


def heuristic_plan(text: str) -> Plan:
    t = text.lower()
    self_billing = bool(_BILLING_SELF.search(t))
    tool = None
    if self_billing:
        if re.search(r"went up|go up|higher|increase|more than|different|difference", t):
            tool, intent = "compare_last_two_invoices", "bill_explanation"
        elif re.search(r"twice|double|duplicate|charged two", t):
            tool, intent = "payment_history", "billing_dispute"
        elif re.search(r"promo|discount", t):
            tool, intent = "current_promotions", "bill_explanation"
        elif re.search(r"ticket|complain", t):
            tool, intent = "open_tickets", "account"
        elif re.search(r"paid|payment|card", t):
            tool, intent = "payment_history", "payment"
        else:
            tool, intent = "text_to_sql", "bill_explanation"
        route = "both" if (_POLICY.search(t) or tool != "text_to_sql") else "sql"
    else:
        route, intent = "docs", "policy_question"
    risk = "high" if re.search(r"cancel|lawyer|sue|fraud|another account", t) else "low"
    expansion = {
        "compare_last_two_invoices": "why did my bill go up promotion discount ended",
        "payment_history": "duplicate payment charged twice refund"
        if intent == "billing_dispute"
        else "payment",
        "current_promotions": "promotion discount ends",
        "open_tickets": "billing dispute ticket",
    }.get(tool or "", "")
    if "late fee" in t or "late charge" in t:
        expansion += " late payment fee"
    query = f"{text} {expansion}".strip()
    return Plan(True, route, tool, query, intent, risk, "heuristic")


def _coerce(obj: dict, text: str) -> Plan:
    route = obj.get("route") if obj.get("route") in ROUTES else "docs"
    need = bool(obj.get("need_suggestion", route != "none")) and route != "none"
    tool = obj.get("sql_tool") if obj.get("sql_tool") in SQL_TOOLS else None
    if route in ("sql", "both") and tool is None:
        tool = "text_to_sql"
    if route == "docs":
        tool = None
    return Plan(
        need,
        route if need else "none",
        tool,
        (obj.get("query_rewrite") or text).strip(),
        obj.get("intent") or "other",
        obj.get("risk") if obj.get("risk") in ("low", "medium", "high") else "low",
        "llm",
    )


async def plan(
    text: str, history: list[dict] | None = None, *, use_llm: bool = True, usage: dict | None = None
) -> Plan:
    if is_small_talk(text):
        return Plan(False, "none", None, "", "other", "low", "rules")
    if not use_llm or not llm.has_credentials(llm.model_for("planner")):
        return heuristic_plan(text)
    ctx = "\n".join(f"{m['speaker']}: {m['text']}" for m in (history or [])[-6:])
    msgs = [
        {"role": "system", "content": PLANNER_SYSTEM},
        {"role": "user", "content": f"Recent turns:\n{ctx}\n\nLatest customer turn: {text}"},
    ]
    try:
        from app.config import get_settings

        t = get_settings().timeout_planner_s
        resp = await asyncio.wait_for(
            llm.complete("planner", msgs, response_format={"type": "json_object"}, timeout=t),
            timeout=t * 2.5,  # room for one retry or the backup; else keyword router
        )
        if usage is not None:
            usage.update(llm.usage_of(resp))
        m = re.search(r"\{.*\}", resp.choices[0].message.content or "", re.S)
        return _coerce(json.loads(m.group(0)), text)
    except Exception:
        p = heuristic_plan(text)
        return p
