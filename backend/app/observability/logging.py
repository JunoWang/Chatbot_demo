"""Structured JSON logs (structlog) with trace context and PII redaction."""

from __future__ import annotations

import logging
import sys

import structlog

from app.observability.redact import redact_obj

_configured = False


def _add_trace(_, __, event: dict) -> dict:
    from opentelemetry import trace

    ctx = trace.get_current_span().get_span_context()
    if ctx.is_valid:
        event.setdefault("trace_id", format(ctx.trace_id, "032x"))
        event.setdefault("span_id", format(ctx.span_id, "016x"))
    return event


def _redact(_, __, event: dict) -> dict:
    return redact_obj(event)


def configure(level: str = "INFO", stream=None) -> None:
    global _configured
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _add_trace,
            _redact,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level)),
        logger_factory=structlog.PrintLoggerFactory(file=stream or sys.stdout),
        cache_logger_on_first_use=False,
    )
    _configured = True


def get_logger(name: str = "app"):
    if not _configured:
        configure()
    return structlog.get_logger(name)
