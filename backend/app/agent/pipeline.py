"""The agent workflow for one customer turn:

    plan -> gather (retrieval and/or SQL, in parallel) -> answer -> validate
         -> (regenerate once) -> (degrade to sources only)

Each step records latency and tokens. The ADK agent (adk_agent.py) runs these same
functions as ADK agents so `adk web` shows the trajectory; the API calls run_turn()
directly or through ADK, depending on AGENT_ENGINE.

Degradation levels (component 8 extends these):
  0 normal · 1 backup model · 2 sources only · 3 overview + keyword search · 4 unavailable
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from app.agent import planner as planner_mod
from app.agent.prompts import ANSWER_SYSTEM, ANSWER_VERSION, PLANNER_VERSION
from app.agent.validate import ValidationResult, validate_answer
from app.ingestion.chunker import count_tokens
from app.llm import client as llm
from app.observability import llm_records, tracing
from app.observability.logging import get_logger
from app.tools import retrieval, sql_tool

CONTEXT_BUDGET_TOKENS = 5000
PASSAGE_BUDGET_TOKENS = 2500
# The pipeline stops calling models this long before the turn deadline, leaving time to
# return the sources-only result; and won't start a model call with less than this left.
DEADLINE_MARGIN_S = 0.5
MIN_GENERATE_S = 0.5
IDK = (
    "I don't know based on the knowledge base. No policy covers this; check with a "
    "supervisor before promising anything."
)

Emit = Callable[[str, dict], Awaitable[None]]
log = get_logger("agent")


async def _noop_emit(event: str, data: dict) -> None:
    return None


@dataclass
class Step:
    name: str
    latency_ms: float
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    detail: dict = field(default_factory=dict)


@dataclass
class TurnResult:
    suggestion_id: str
    trace_id: str
    plan: dict
    need_suggestion: bool
    answer: str | None = None
    citations: list[dict] = field(default_factory=list)
    confidence: str | None = None
    passages: list[dict] = field(default_factory=list)
    sql: dict | None = None
    validation: dict = field(default_factory=dict)
    degradation_level: int = 0
    degradation_reason: str | None = None
    steps: list[dict] = field(default_factory=list)
    model_version: str | None = None
    prompt_version: str = f"{PLANNER_VERSION}+{ANSWER_VERSION}"
    total_ms: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class TurnContext:
    customer_id: str
    brand: str
    overview: dict
    history: list[dict] = field(default_factory=list)  # [{speaker, text}]
    rolling_summary: str = ""
    conversation_id: str | None = None
    rep_id: str = "rep"


def _attr(v: Any) -> Any:
    if isinstance(v, str | bool | int | float):
        return v
    return json.dumps(v, default=str)[:2000]


class _Timer:
    """Times a step, records it in `steps`, opens an OTel span, logs one JSON line,
    and tags LLM call records made inside it with the step name."""

    def __init__(self, steps: list[Step], name: str, **detail: Any) -> None:
        self.step = Step(name, 0.0, detail=dict(detail))
        steps.append(self.step)

    def __enter__(self) -> Step:
        self._cm = tracing.tracer().start_as_current_span(self.step.name)
        self._span = self._cm.__enter__()
        self._tok = llm_records.set_context(step=self.step.name)
        self.t0 = time.perf_counter()
        return self.step

    def __exit__(self, *exc: Any) -> None:
        self.step.latency_ms = round((time.perf_counter() - self.t0) * 1000, 1)
        sp = self._span
        sp.set_attribute("latency_ms", self.step.latency_ms)
        for k, v in self.step.detail.items():
            if v is not None:
                sp.set_attribute(f"detail.{k}", _attr(v))
        if self.step.model:
            sp.set_attribute("llm.model", self.step.model)
        if self.step.prompt_tokens is not None:
            sp.set_attribute("llm.prompt_tokens", self.step.prompt_tokens)
            sp.set_attribute("llm.completion_tokens", self.step.completion_tokens or 0)
        ctx = llm_records.CALL_CTX.get() or {}
        log.info(
            "step",
            step=self.step.name,
            latency_ms=self.step.latency_ms,
            conversation_id=ctx.get("conversation_id"),
            suggestion_id=ctx.get("suggestion_id"),
            model=self.step.model,
        )
        llm_records.CALL_CTX.reset(self._tok)
        self._cm.__exit__(*exc)


# ------------------------------------------------------------------ context
def overview_for(customer_id: str) -> dict:
    res = sql_tool.get_customer_overview(customer_id)
    recs = res.records()
    if not recs:
        raise LookupError(f"unknown customer {customer_id}")
    return recs[0]


def format_passages(passages: list) -> str:
    out, used = [], 0
    for i, p in enumerate(passages):
        block = (
            f"[D{i + 1}] {p.title} › {p.section_path} (doc {p.doc_id} v{p.doc_version})\n{p.text}"
        )
        n = count_tokens(block)
        if used + n > PASSAGE_BUDGET_TOKENS and out:
            break
        out.append(block)
        used += n
    return "\n\n".join(out)


def format_sql(res: sql_tool.SQLResult | None) -> str:
    if res is None or not res.columns:
        return ""
    head = " | ".join(res.columns)
    rows = "\n".join(" | ".join("" if v is None else str(v) for v in r) for r in res.rows[:30])
    src = res.source + (f" ({res.explanation})" if res.explanation else "")
    return f"[S1] Customer billing data from {src}:\n{head}\n{rows or '(no rows)'}"


def build_messages(
    ctx: TurnContext,
    question: str,
    passages: list,
    sql: sql_tool.SQLResult | None,
    feedback: str | None = None,
) -> list[dict]:
    """System prompt first (cacheable), then overview, history, summary, material."""
    ov = ctx.overview
    overview = (
        f"Customer {ov.get('first_name', '')} {ov.get('last_name', '')}, brand "
        f"{ctx.brand}, plan {ov.get('plan_name')} at ${ov.get('plan_price')}/mo, "
        f"balance due ${ov.get('balance_due')}, open tickets {ov.get('open_tickets')}."
    )
    turns = "\n".join(f"{m['speaker']}: {m['text']}" for m in ctx.history[-10:])
    material = "\n\n".join(x for x in (format_sql(sql), format_passages(passages)) if x)
    user = (
        f"Customer overview: {overview}\n\n"
        + (
            f"Earlier in the call (summary): {ctx.rolling_summary}\n\n"
            if ctx.rolling_summary
            else ""
        )
        + f"Recent turns:\n{turns}\n\nLatest customer turn: {question}\n\n"
        f"Material:\n{material or '(none)'}"
    )
    # Trim history first if over budget.
    while count_tokens(user) > CONTEXT_BUDGET_TOKENS and "\n" in turns:
        turns = turns.split("\n", 1)[1]
        user = user.replace(
            user[user.index("Recent turns:") : user.index("Latest customer")],
            f"Recent turns:\n{turns}\n\n",
        )
    msgs = [
        {"role": "system", "content": ANSWER_SYSTEM.format(brand=ctx.brand)},
        {"role": "user", "content": user},
    ]
    if feedback:
        msgs.append(
            {
                "role": "user",
                "content": f"Your previous answer failed validation: {feedback}. Rewrite it using "
                "only numbers and citations present in the material. JSON only.",
            }
        )
    return msgs


def _parse_answer(content: str) -> dict:
    m = re.search(r"\{.*\}", content or "", re.S)
    obj = json.loads(m.group(0)) if m else {"answer": (content or "").strip()}
    cits = obj.get("citations") or []
    obj["citations"] = [str(c).strip("[] ") for c in cits if c]
    obj["confidence"] = (
        obj.get("confidence") if obj.get("confidence") in ("high", "medium", "low") else "medium"
    )
    return obj


# ------------------------------------------------------------------ steps
async def gather(
    plan: planner_mod.Plan,
    ctx: TurnContext,
    steps: list[Step],
    emit: Emit = _noop_emit,
    use_llm: bool = True,
) -> tuple[retrieval.RetrievalResult | None, sql_tool.SQLResult | None]:
    async def do_docs():
        with _Timer(steps, "retrieve") as st:
            try:
                r = await retrieval.search(plan.query_rewrite, ctx.brand, top_k=5)
            except Exception as e:  # retrieval slow/down -> no passages
                st.detail.update(error=type(e).__name__)
                return retrieval.RetrievalResult(
                    plan.query_rewrite, ctx.brand, "none", embedding_failed=True
                )
            st.detail.update(
                confident=r.confident,
                top_similarity=r.top_similarity,
                mode=r.mode,
                embed_ms=round(r.embed_ms, 1),
                embedding_failed=r.embedding_failed,
                chunks=[(p.chunk_id, round(p.score, 4)) for p in r.passages],
            )
            return r

    async def do_sql():
        from app.config import get_settings

        await emit("progress", {"stage": "sql", "message": "Looking up billing…"})
        with _Timer(steps, "sql", tool=plan.sql_tool) as st:
            try:
                if plan.sql_tool and plan.sql_tool in sql_tool.TOOLS:
                    coro = asyncio.to_thread(sql_tool.TOOLS[plan.sql_tool], ctx.customer_id)
                elif not use_llm or not llm.has_credentials(llm.model_for("sql")):
                    # No SQL model: don't attempt a call that cannot succeed.
                    r = sql_tool._fallback(ctx.customer_id, [])
                    r.error = "billing lookup needs the SQL model (not configured)"
                    st.detail.update(source=r.source, rows=len(r.rows), error=r.error)
                    return r
                else:
                    coro = sql_tool.text_to_sql(
                        plan.query_rewrite, ctx.customer_id, actor=ctx.rep_id
                    )
                r = await asyncio.wait_for(coro, timeout=get_settings().timeout_sql_s)
            except Exception as e:  # SQL down/slow -> overview card (degradation ladder)
                r = sql_tool._fallback(ctx.customer_id, [])
                r.error = f"billing lookup failed: {type(e).__name__}"
            st.detail.update(
                source=r.source,
                rows=len(r.rows),
                retries=r.retries,
                blocked=r.blocked,
                sql=r.sql,
                error=r.error,
            )
            if r.source.startswith("tool:") or r.source == "template":
                await asyncio.to_thread(
                    sql_tool._security_log,
                    ctx.rep_id,
                    ctx.customer_id,
                    "sql.execute",
                    {"tool": plan.sql_tool, "sql": r.sql, "rows": len(r.rows)},
                    tracing.current_trace_id(),
                )
            return r

    tasks = []
    if plan.route in ("docs", "both"):
        tasks.append(do_docs())
    if plan.route in ("sql", "both"):
        tasks.append(do_sql())
    out = await asyncio.gather(*tasks, return_exceptions=True)
    docs = sql = None
    for r in out:
        if isinstance(r, retrieval.RetrievalResult):
            docs = r
        elif isinstance(r, sql_tool.SQLResult):
            sql = r
    return docs, sql


async def generate(
    ctx: TurnContext,
    question: str,
    passages: list,
    sql: sql_tool.SQLResult | None,
    steps: list[Step],
    feedback: str | None = None,
    deadline: float | None = None,
) -> dict:
    """`deadline` (time.perf_counter() value): the model calls, retry and backup included,
    must finish by then so the turn can still fall back to sources inside its deadline."""
    from app.config import get_settings

    timeout = get_settings().timeout_generate_s
    budget = timeout * 2
    if deadline is not None:
        budget = min(budget, deadline - time.perf_counter())
        if budget < MIN_GENERATE_S:
            raise llm.LLMUnavailable("out of time for this turn")
        timeout = min(timeout, budget)
    with _Timer(steps, "generate" if feedback is None else "regenerate") as st:
        resp = await llm.complete(
            "answer",
            build_messages(ctx, question, passages, sql, feedback),
            response_format={"type": "json_object"},
            timeout=timeout,
            budget=budget,
        )
        call = llm.LAST_CALL.get() or {}
        st.detail.update(
            backup=call.get("backup", False),
            retries=call.get("retries", 0),
            errors=call.get("errors", []),
        )
        u = llm.usage_of(resp)
        st.model, st.prompt_tokens, st.completion_tokens = (
            u["model"],
            u["prompt_tokens"],
            u["completion_tokens"],
        )
        return _parse_answer(resp.choices[0].message.content)


def _sql_values(sql: sql_tool.SQLResult | None) -> list:
    if not sql or not sql.ok:
        return []
    return [v for row in sql.rows for v in row]


def _citations(markers: list[str], passages: list, sql: sql_tool.SQLResult | None) -> list:
    out = []
    for m in markers:
        if m.startswith("D") and m[1:].isdigit() and int(m[1:]) <= len(passages):
            p = passages[int(m[1:]) - 1]
            out.append(
                {
                    "marker": m,
                    "type": "doc",
                    "chunk_id": p.chunk_id,
                    "doc_id": p.doc_id,
                    "doc_version": p.doc_version,
                    "title": p.title,
                    "section_path": p.section_path,
                    "text": p.text,
                }
            )
        elif m == "S1" and sql is not None:
            out.append({"marker": m, "type": "sql", "source": sql.source, "sql": sql.sql})
    return out


# ------------------------------------------------------------------ the turn
async def run_turn(
    ctx: TurnContext,
    question: str,
    *,
    emit: Emit = _noop_emit,
    use_llm: bool = True,
    trace_id: str | None = None,
) -> TurnResult:
    """One suggestion = one trace: a root span with a child span per step."""
    sid = f"sg_{uuid.uuid4().hex[:12]}"
    with tracing.tracer().start_as_current_span("suggestion") as span:
        tid = tracing.current_trace_id() or trace_id or uuid.uuid4().hex
        span.set_attribute("suggestion_id", sid)
        span.set_attribute("customer_id", ctx.customer_id)
        span.set_attribute("brand", ctx.brand)
        if ctx.conversation_id:
            span.set_attribute("conversation_id", ctx.conversation_id)
        tok = llm_records.set_context(
            trace_id=tid,
            suggestion_id=sid,
            conversation_id=ctx.conversation_id,
            prompt_version=f"{PLANNER_VERSION}+{ANSWER_VERSION}",
        )
        try:
            res = await _run_turn(
                ctx, question, emit=emit, use_llm=use_llm, trace_id=tid, suggestion_id=sid
            )
        finally:
            llm_records.CALL_CTX.reset(tok)
        span.set_attribute("route", res.plan.get("route", ""))
        span.set_attribute("degradation_level", res.degradation_level)
        span.set_attribute("total_ms", res.total_ms)
    log.info(
        "suggestion",
        suggestion_id=sid,
        trace_id=tid,
        conversation_id=ctx.conversation_id,
        route=res.plan.get("route"),
        degradation_level=res.degradation_level,
        latency_ms=res.total_ms,
        validated=res.validation.get("ok"),
    )
    return res


async def _run_turn(
    ctx: TurnContext,
    question: str,
    *,
    emit: Emit,
    use_llm: bool,
    trace_id: str,
    suggestion_id: str,
) -> TurnResult:
    from app.config import get_settings

    t_start = time.perf_counter()
    deadline = t_start + get_settings().turn_deadline_s - DEADLINE_MARGIN_S
    steps: list[Step] = []
    res = TurnResult(suggestion_id=suggestion_id, trace_id=trace_id, plan={}, need_suggestion=False)

    with _Timer(steps, "plan") as st:
        usage: dict = {}
        p = await planner_mod.plan(question, ctx.history, use_llm=use_llm, usage=usage)
        st.model = usage.get("model")
        st.prompt_tokens, st.completion_tokens = (
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )
        st.detail.update(route=p.route, source=p.source, intent=p.intent)
    res.plan = p.as_dict()
    res.need_suggestion = p.need_suggestion
    if not p.need_suggestion:
        return _finish(res, steps, t_start)

    docs, sql = await gather(p, ctx, steps, emit, use_llm=use_llm)
    passages = docs.passages if docs else []
    res.passages = [asdict(x) for x in passages]
    if sql is not None:
        res.sql = {
            "ok": sql.ok,
            "source": sql.source,
            "sql": sql.sql,
            "columns": sql.columns,
            "rows": sql.rows,
            "explanation": sql.explanation,
            "retries": sql.retries,
            "blocked": sql.blocked,
            "empty": sql.empty,
            "attempts": [asdict(a) for a in sql.attempts],
        }

    # Degraded inputs: embedding down (keyword search only) or billing lookup failed.
    inputs_degraded = bool(
        (docs and docs.embedding_failed) or (sql is not None and sql.source == "fallback_overview")
    )
    notes = [
        x
        for x in (
            (docs and docs.embedding_failed and "keyword search only"),
            (sql is not None and sql.error),
        )
        if x
    ]

    # Nothing to ground an answer on -> say so without calling the model.
    has_sql = sql is not None and sql.ok and bool(sql.rows)
    if not passages and not has_sql:
        if sql is not None and sql.source == "fallback_overview":
            # The billing lookup failed: show the overview card, don't claim "no policy".
            return _sources_only(res, steps, t_start, sql.error or "billing lookup failed", level=3)
        res.answer, res.confidence = IDK, "low"
        res.validation = {"ok": True, "errors": [], "cited": [], "note": "no material"}
        res.degradation_reason = "; ".join(notes) or None
        return _finish(res, steps, t_start)

    if not use_llm or not llm.has_credentials(llm.model_for("answer")):
        return _sources_only(
            res,
            steps,
            t_start,
            "answer model unavailable",
            level=3 if inputs_degraded else 2,
            notes=notes,
        )

    llm_records.set_context(retrieved=[[p.chunk_id, round(p.score, 4)] for p in passages])
    try:
        out = await generate(ctx, question, passages, sql, steps, deadline=deadline)
        with _Timer(steps, "validate"):
            v = validate_answer(
                out["answer"], out["citations"], passages, _sql_values(sql), ctx.brand
            )
        if not v.ok:
            out = await generate(
                ctx, question, passages, sql, steps, feedback="; ".join(v.errors), deadline=deadline
            )
            with _Timer(steps, "validate"):
                v = validate_answer(
                    out["answer"], out["citations"], passages, _sql_values(sql), ctx.brand
                )
    except Exception as e:
        if isinstance(e, llm.LLMUnavailable):
            reason = (
                "out of time for this turn" if "out of time" in str(e) else "all models unavailable"
            )
        else:
            reason = f"generation failed: {type(e).__name__}"
        return _sources_only(
            res, steps, t_start, reason, level=3 if inputs_degraded else 2, notes=notes
        )

    if not v.ok:
        res.validation = v.as_dict()
        return _sources_only(res, steps, t_start, "validation failed twice", notes=notes)
    res.answer, res.confidence = out["answer"], out["confidence"]
    res.citations = _citations(v.cited, passages, sql)
    res.validation = v.as_dict()
    gen = [s for s in steps if s.name in ("generate", "regenerate")]
    res.model_version = gen[-1].model if gen else None
    if gen and gen[-1].detail.get("backup"):
        res.degradation_level = 1
        notes.insert(0, f"backup model {res.model_version}")
    res.degradation_reason = "; ".join(notes) or None
    return _finish(res, steps, t_start)


def _sources_only(
    res: TurnResult,
    steps: list[Step],
    t0: float,
    reason: str,
    *,
    level: int = 2,
    notes: list[str] | None = None,
) -> TurnResult:
    """Ladder levels 2-3: show the retrieved passages / billing table, no generated answer."""
    res.degradation_level = level
    res.degradation_reason = "; ".join([reason, *(notes or [])])
    res.answer = None
    res.confidence = "low"
    res.citations = [
        {
            "marker": f"D{i + 1}",
            "type": "doc",
            "chunk_id": p["chunk_id"],
            "doc_id": p["doc_id"],
            "doc_version": p["doc_version"],
            "title": p["title"],
            "section_path": p["section_path"],
            "text": p["text"],
        }
        for i, p in enumerate(res.passages)
    ]
    return _finish(res, steps, t0)


def _finish(res: TurnResult, steps: list[Step], t0: float) -> TurnResult:
    res.steps = [asdict(s) for s in steps]
    res.total_ms = round((time.perf_counter() - t0) * 1000, 1)
    return res


def check_answer(
    answer: str, citations: list[str], passages: list, sql_values: list, brand: str
) -> ValidationResult:
    """Public hook used by tests and the ADK validator agent."""
    return validate_answer(answer, citations, passages, sql_values, brand)
