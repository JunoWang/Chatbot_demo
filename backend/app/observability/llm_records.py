"""LLM call records (table llm_calls): one row per model call, inputs/outputs redacted.

The pipeline sets CALL_CTX (trace, suggestion, step, prompt version, retrieved chunks);
llm.complete() records each call with that context. Writes run in background threads.
The demo stores rows in Postgres; the same rows could stream to BigQuery.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
from typing import Any

from app.observability.redact import redact

CALL_CTX: contextvars.ContextVar[dict | None] = contextvars.ContextVar("CALL_CTX", default=None)
_bg: set[asyncio.Task] = set()
MAX_TEXT = 20_000


def set_context(**kw: Any) -> contextvars.Token:
    cur = dict(CALL_CTX.get() or {})
    cur.update(kw)
    return CALL_CTX.set(cur)


def _messages_text(messages: list[dict]) -> str:
    return "\n\n".join(f"[{m.get('role')}] {m.get('content')}" for m in messages)[:MAX_TEXT]


def _write(row: dict) -> None:
    try:
        from app.db.conn import app_conn

        with app_conn() as c:
            c.execute(
                "INSERT INTO llm_calls (trace_id, suggestion_id, step, model, prompt_version, "
                "input_redacted, output_redacted, prompt_tokens, completion_tokens, latency_ms, "
                "retries, error, retrieved, at) VALUES (%(trace_id)s, %(suggestion_id)s, %(step)s, "
                "%(model)s, %(prompt_version)s, %(input)s, %(output)s, %(pt)s, %(ct)s, "
                "%(latency_ms)s, %(retries)s, %(error)s, %(retrieved)s, %(at)s)",
                row,
            )
    except Exception:
        pass


def record(
    *,
    role: str,
    model: str | None,
    messages: list[dict],
    output: str | None,
    usage: dict | None,
    latency_ms: float,
    retries: int,
    error: str | None,
) -> None:
    from datetime import UTC, datetime, timedelta

    ctx = CALL_CTX.get() or {}
    row = {
        # When the call started. Rows are written by background threads, so the
        # database's now() would order them by write time, not call time.
        "at": datetime.now(UTC) - timedelta(milliseconds=latency_ms),
        "trace_id": ctx.get("trace_id"),
        "suggestion_id": ctx.get("suggestion_id"),
        "step": ctx.get("step") or role,
        "model": model or "none",
        "prompt_version": ctx.get("prompt_version"),
        "input": redact(_messages_text(messages)),
        "output": redact(output[:MAX_TEXT]) if output else None,
        "pt": (usage or {}).get("prompt_tokens"),
        "ct": (usage or {}).get("completion_tokens"),
        "latency_ms": int(latency_ms),
        "retries": retries,
        "error": error,
        "retrieved": json.dumps(ctx.get("retrieved")) if ctx.get("retrieved") else None,
    }
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        _write(row)
        return
    t = loop.create_task(asyncio.to_thread(_write, row))
    _bg.add(t)
    t.add_done_callback(_bg.discard)


async def drain() -> None:
    while _bg:
        await asyncio.gather(*list(_bg), return_exceptions=True)
