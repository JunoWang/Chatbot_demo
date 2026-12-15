"""Operational metrics over a recent window, and full trace lookup per suggestion."""

from __future__ import annotations

from app.db.conn import app_conn

# USD per 1M tokens (input, output). Assumed list prices for the demo; update as needed.
PRICES = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
}


def _price(model: str) -> tuple[float, float] | None:
    for k, v in PRICES.items():  # longest keys first matters: flash-lite before flash
        if k in (model or ""):
            return v
    return None


def metrics(window_minutes: int = 60) -> dict:
    with app_conn() as c:
        lat = c.execute(
            "SELECT count(*) AS n, "
            "percentile_cont(0.5) WITHIN GROUP (ORDER BY total_ms) AS p50, "
            "percentile_cont(0.95) WITHIN GROUP (ORDER BY total_ms) AS p95, "
            "count(*) FILTER (WHERE degradation_level > 0) AS degraded "
            "FROM suggestions WHERE created_at > now() - make_interval(mins => %s)",
            (window_minutes,),
        ).fetchone()
        errors = c.execute(
            "SELECT count(*) AS n FROM sse_events WHERE event_type = 'error' "
            "AND created_at > now() - make_interval(mins => %s)",
            (window_minutes,),
        ).fetchone()
        fb = c.execute(
            "SELECT count(*) AS n, count(*) FILTER (WHERE verdict IN ('accept','accept_edited')) "
            "AS accepted FROM feedback WHERE created_at > now() - make_interval(mins => %s)",
            (window_minutes,),
        ).fetchone()
        tokens = c.execute(
            "SELECT model, count(*) AS calls, coalesce(sum(prompt_tokens),0) AS pt, "
            "coalesce(sum(completion_tokens),0) AS ct, count(*) FILTER (WHERE error IS NOT NULL) "
            "AS failed FROM llm_calls WHERE at > now() - make_interval(mins => %s) "
            "GROUP BY model ORDER BY calls DESC",
            (window_minutes,),
        ).fetchall()
    n = lat["n"] or 0
    cost = 0.0
    by_model = []
    for t in tokens:
        pr = _price(t["model"])
        c_usd = (t["pt"] * pr[0] + t["ct"] * pr[1]) / 1e6 if pr else None
        cost += c_usd or 0.0
        by_model.append({**t, "cost_usd": None if c_usd is None else round(c_usd, 4)})
    turns = n + errors["n"]
    return {
        "window_minutes": window_minutes,
        "suggestions": n,
        "latency_ms": {"p50": lat["p50"], "p95": lat["p95"]},
        "error_rate": round(errors["n"] / turns, 4) if turns else None,
        "degradation_rate": round(lat["degraded"] / n, 4) if n else None,
        "acceptance_rate": round(fb["accepted"] / fb["n"], 4) if fb["n"] else None,
        "feedback": fb["n"],
        "llm": by_model,
        "token_cost_usd": round(cost, 4),
        "price_note": "assumed list prices per 1M tokens in observability/metrics.py",
    }


def trace(suggestion_id: str) -> dict | None:
    with app_conn() as c:
        s = c.execute(
            "SELECT * FROM suggestions WHERE suggestion_id = %s", (suggestion_id,)
        ).fetchone()
        if not s:
            return None
        tid = s["trace_id"]
        spans = c.execute(
            "SELECT span_id, parent_span_id, name, start_at, duration_ms, "
            "attributes, status FROM spans WHERE trace_id = %s ORDER BY start_at",
            (tid,),
        ).fetchall()
        calls = c.execute(
            "SELECT at, step, model, prompt_version, prompt_tokens, "
            "completion_tokens, latency_ms, retries, error, retrieved, "
            "input_redacted, output_redacted FROM llm_calls "
            "WHERE suggestion_id = %s ORDER BY at",
            (suggestion_id,),
        ).fetchall()
        audits = c.execute(
            "SELECT at, actor, customer_id, action, detail FROM audits "
            "WHERE trace_id = %s ORDER BY at",
            (tid,),
        ).fetchall()
        fb = c.execute(
            "SELECT verdict, reason, created_at FROM feedback WHERE suggestion_id = %s",
            (suggestion_id,),
        ).fetchall()
    return {
        "suggestion_id": suggestion_id,
        "trace_id": tid,
        "conversation_id": s["conversation_id"],
        "route": s["route"],
        "intent": s["intent"],
        "degradation_level": s["degradation_level"],
        "model_version": s["model_version"],
        "prompt_version": s["prompt_version"],
        "total_ms": s["total_ms"],
        "steps": s["steps"],
        "retrieved_chunks": (s["validation"] or {}).get("passages", []),
        "validation": s["validation"],
        "spans": spans,
        "llm_calls": calls,
        "audits": audits,
        "feedback": fb,
    }
