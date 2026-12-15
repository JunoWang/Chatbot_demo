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


# Server loggers that write through the standard library: routed into the same JSON
# lines (with redaction) instead of uvicorn's plain-text format.
STDLIB_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access", "fastapi", "httpx")


def _stdlib_handler(stream) -> logging.Handler:
    h = logging.StreamHandler(stream or sys.stdout)
    h.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=[
                structlog.stdlib.add_logger_name,
                structlog.processors.add_log_level,
                structlog.processors.TimeStamper(fmt="iso", utc=True),
                _add_trace,
            ],
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                structlog.processors.format_exc_info,
                _redact,
                structlog.processors.JSONRenderer(),
            ],
        )
    )
    h._cs_agent = True  # type: ignore[attr-defined]
    return h


def configure(level: str = "INFO", stream=None) -> None:
    global _configured
    handler = _stdlib_handler(stream)
    for name in STDLIB_LOGGERS:
        lg = logging.getLogger(name)
        lg.handlers = [h for h in lg.handlers if not getattr(h, "_cs_agent", False)]
        if name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
            lg.handlers = []  # replace uvicorn's plain-text handlers
        lg.addHandler(handler)
        lg.propagate = False
        if lg.level == logging.NOTSET or name == "httpx":
            lg.setLevel(logging.WARNING if name == "httpx" else logging.getLevelName(level))
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _add_trace,
            structlog.processors.format_exc_info,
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
