"""PII redaction applied before anything is logged or stored in LLM call records."""

from __future__ import annotations

import re
from typing import Any

_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL]"),
    # 13-19 digit card numbers, optionally grouped by spaces or dashes; not the fraction
    # of a float such as latency_ms=226.47891601081938
    (re.compile(r"(?<!\.)\b(?:\d[ -]?){12,18}\d\b(?!\.\d)"), "[CARD]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    # Not inside a word or after a decimal point: hex trace ids and float timings carry
    # 10-digit runs that are not phone numbers.
    (
        re.compile(r"(?<![\w.])(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\w)"),
        "[PHONE]",
    ),
    # Credentials: the SSE stream takes its login token in the query string, so access
    # logs would otherwise carry it; also bearer headers and API keys.
    (re.compile(r"(?i)\b(token|access_token|api_key|key)=[^&\s\"']+"), r"\1=[REDACTED]"),
    (re.compile(r"(?i)\bBearer\s+[\w.~+/=-]+"), "Bearer [REDACTED]"),
]


def redact(text: str) -> str:
    if not text:
        return text
    for pat, repl in _PATTERNS:
        text = pat.sub(repl, text)
    return text


def redact_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [redact_obj(v) for v in obj]
    return obj
