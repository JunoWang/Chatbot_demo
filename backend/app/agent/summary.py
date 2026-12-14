"""Post-call summary: full conversation -> {summary, reason_code, follow_ups}."""

from __future__ import annotations

import json
import re

from app.agent.prompts import SUMMARY_SYSTEM
from app.llm import client as llm

REASONS = {
    "billing_inquiry",
    "billing_dispute",
    "payment",
    "plan_change",
    "technical",
    "account",
    "cancellation",
    "other",
}


def _fallback(messages: list[dict], suggestions: list[dict]) -> dict:
    cust = [m["text"] for m in messages if m["speaker"] == "customer"]
    first = cust[0] if cust else ""
    answered = [s["answer"] for s in suggestions if s.get("answer")]
    return {
        "summary": (
            f'Customer said: "{first[:200]}". '
            + (
                f"Agent suggestion: {answered[-1][:300]}"
                if answered
                else "No agent suggestion was generated."
            )
        ),
        "reason_code": "other",
        "follow_ups": [],
        "generated_by": "fallback",
    }


async def summarize(messages: list[dict], suggestions: list[dict]) -> dict:
    if not llm.has_credentials(llm.model_for("answer")):
        return _fallback(messages, suggestions)
    convo = "\n".join(f"{m['speaker']}: {m['text']}" for m in messages)
    sugg = "\n".join(f"- {s['answer']}" for s in suggestions if s.get("answer"))
    try:
        resp = await llm.complete(
            "answer",
            [
                {"role": "system", "content": SUMMARY_SYSTEM},
                {
                    "role": "user",
                    "content": f"Conversation:\n{convo}\n\nAgent suggestions:\n{sugg}",
                },
            ],
            response_format={"type": "json_object"},
            timeout=20,
        )
        obj = json.loads(re.search(r"\{.*\}", resp.choices[0].message.content, re.S).group(0))
        if not isinstance(obj.get("summary"), str) or not obj["summary"].strip():
            return _fallback(messages, suggestions)
        if obj.get("reason_code") not in REASONS:
            obj["reason_code"] = "other"
        obj["follow_ups"] = [str(x) for x in obj.get("follow_ups") or []]
        obj["generated_by"] = llm.usage_of(resp)["model"] or llm.model_for("answer")
        return obj
    except Exception:
        return _fallback(messages, suggestions)
