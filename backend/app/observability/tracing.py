"""OpenTelemetry tracing: one span tree per suggestion.

Spans go to the `spans` table (so the debug drawer and trace lookup can read them), to the
console when OTEL_CONSOLE=1, and to Cloud Trace when OTEL_EXPORTER=gcp.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from datetime import UTC, datetime

from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

from app.observability.redact import redact_obj

_provider: TracerProvider | None = None


class PostgresSpanExporter(SpanExporter):
    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            from app.db.conn import app_conn

            with app_conn() as c:
                for s in spans:
                    ctx = s.get_span_context()
                    c.execute(
                        "INSERT INTO spans (trace_id, span_id, parent_span_id, name, start_at, "
                        "duration_ms, attributes, status) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) "
                        "ON CONFLICT DO NOTHING",
                        (
                            format(ctx.trace_id, "032x"),
                            format(ctx.span_id, "016x"),
                            format(s.parent.span_id, "016x") if s.parent else None,
                            s.name,
                            datetime.fromtimestamp(s.start_time / 1e9, UTC),
                            (s.end_time - s.start_time) / 1e6,
                            json.dumps(redact_obj(dict(s.attributes or {})), default=str),
                            "error" if s.status.status_code.name == "ERROR" else "ok",
                        ),
                    )
            return SpanExportResult.SUCCESS
        except Exception:
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        return None


def setup() -> TracerProvider:
    global _provider
    if _provider is not None:
        return _provider
    _provider = TracerProvider()
    _provider.add_span_processor(
        BatchSpanProcessor(PostgresSpanExporter(), schedule_delay_millis=200)
    )
    if os.environ.get("OTEL_CONSOLE") == "1":
        _provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    if os.environ.get("OTEL_EXPORTER") == "gcp":
        # Optional (`gcp` extra): without it, spans still go to Postgres and the app starts.
        try:
            from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
        except ImportError:
            logging.getLogger(__name__).warning(
                "OTEL_EXPORTER=gcp but opentelemetry-exporter-gcp-trace is not installed"
            )
        else:
            _provider.add_span_processor(BatchSpanProcessor(CloudTraceSpanExporter()))
    trace.set_tracer_provider(_provider)
    return _provider


def tracer():
    setup()
    return trace.get_tracer("cs-agent")


def flush() -> None:
    if _provider is not None:
        _provider.force_flush(5000)


def current_trace_id() -> str | None:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None
