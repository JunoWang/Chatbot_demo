"""The agent workflow as a Google ADK agent graph.

    root (SequentialAgent)
      ├─ context    BaseAgent  customer scope, overview, small-talk filter (no LLM)
      ├─ planner    LlmAgent   structured output -> state["plan"]
      ├─ gather     BaseAgent  retrieval and/or SQL in parallel; emits function_call /
      │                        function_response events so the trajectory is visible
      ├─ answerer   LlmAgent   structured output -> state["draft"]
      └─ validator  BaseAgent  deterministic checks, one regeneration, then degrade

It reuses the same functions as pipeline.run_turn(), so both paths behave the same.
Run `adk web backend/adk_agents` to inspect trajectories; prefix the message with the
customer id, e.g. "C001: Why did my bill go up?".
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator
from dataclasses import asdict
from typing import Any, Literal

from google.adk.agents import BaseAgent, LlmAgent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.events import Event, EventActions
from google.genai import types
from pydantic import BaseModel, Field

from app.agent import pipeline
from app.agent import planner as planner_mod
from app.agent.prompts import PLANNER_SYSTEM
from app.llm import client as llm
from app.tools import retrieval, sql_tool

CUSTOMER_PREFIX = re.compile(r"^\s*\[?(C\d{3,6})\]?\s*[:\-]\s*(.*)$", re.S)


class PlanSchema(BaseModel):
    need_suggestion: bool
    route: Literal["docs", "sql", "both", "none"]
    sql_tool: str | None = None
    query_rewrite: str
    intent: str
    risk: Literal["low", "medium", "high"] = "low"


class AnswerSchema(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"


def _text(content: types.Content | None) -> str:
    if not content or not content.parts:
        return ""
    return "".join(p.text or "" for p in content.parts)


def _event(
    agent: BaseAgent,
    ctx: InvocationContext,
    *,
    text: str | None = None,
    parts: list[types.Part] | None = None,
    state: dict | None = None,
    role: str = "model",
) -> Event:
    content = None
    if parts or text:
        content = types.Content(role=role, parts=parts or [types.Part(text=text)])
    return Event(
        author=agent.name,
        invocation_id=ctx.invocation_id,
        content=content,
        actions=EventActions(state_delta=state or {}),
    )


def _ctx_from_state(state: dict) -> pipeline.TurnContext:
    return pipeline.TurnContext(
        customer_id=state["customer_id"],
        brand=state["brand"],
        overview=state["overview"],
        history=state.get("history", []),
        rolling_summary=state.get("rolling_summary", ""),
        rep_id=state.get("rep_id", "adk"),
    )


# ------------------------------------------------------------------ context
class ContextAgent(BaseAgent):
    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        text = _text(ctx.user_content)
        cid = state.get("customer_id")
        m = CUSTOMER_PREFIX.match(text)
        if m:
            cid, text = m.group(1), m.group(2).strip()
        if not cid:
            yield _event(
                self,
                ctx,
                text="Start the message with a customer id, e.g. 'C001: Why did my bill go up?'",
                state={"skip": True},
            )
            return
        ov = pipeline.overview_for(cid)
        history = list(state.get("history", [])) + [{"speaker": "customer", "text": text}]
        delta: dict[str, Any] = {
            "customer_id": cid,
            "brand": ov["brand"],
            "overview": ov,
            "question": text,
            "history": history[-20:],
            "skip": False,
            "plan": None,
            "draft": None,
            "result": None,
        }
        if planner_mod.is_small_talk(text):
            delta["skip"] = True
            delta["plan"] = planner_mod.Plan(
                False, "none", None, "", "other", "low", "rules"
            ).as_dict()
        yield _event(self, ctx, state=delta)


def _skip_if(flag_key: str):
    def cb(callback_context: CallbackContext) -> types.Content | None:
        st = callback_context.state
        if st.get("skip") or (flag_key == "answer" and st.get("no_material")):
            return types.Content(role="model", parts=[types.Part(text="")])
        return None

    return cb


def _planner_instruction(rc: ReadonlyContext) -> str:
    st = rc.state
    turns = "\n".join(f"{m['speaker']}: {m['text']}" for m in st.get("history", [])[-6:])
    return (
        PLANNER_SYSTEM.replace("{", "{{").replace("}", "}}")
        + f"\n\nRecent turns:\n{turns}\n\nLatest customer turn: {st.get('question', '')}"
    )


# ------------------------------------------------------------------ gather
class GatherAgent(BaseAgent):
    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        st = ctx.session.state
        if st.get("skip"):
            return
        raw = st.get("plan")
        if isinstance(raw, str):
            raw = json.loads(raw)
        plan = planner_mod._coerce(raw or {}, st["question"])
        if not plan.need_suggestion:
            yield _event(self, ctx, state={"skip": True, "plan": plan.as_dict()})
            return
        calls = []
        if plan.route in ("docs", "both"):
            calls.append(
                types.Part.from_function_call(
                    name="search_knowledge_base",
                    args={"query": plan.query_rewrite, "brand": st["brand"], "top_k": 5},
                )
            )
        if plan.route in ("sql", "both"):
            calls.append(
                types.Part.from_function_call(
                    name=f"billing_{plan.sql_tool or 'text_to_sql'}",
                    args={"question": plan.query_rewrite},
                )
            )
        yield _event(self, ctx, parts=calls)

        steps: list[pipeline.Step] = []
        docs, sql = await pipeline.gather(plan, _ctx_from_state(st), steps)
        passages = [asdict(p) for p in (docs.passages if docs else [])]
        sql_d = None
        if sql is not None:
            sql_d = {
                "ok": sql.ok,
                "source": sql.source,
                "sql": sql.sql,
                "columns": sql.columns,
                "rows": sql.rows,
                "explanation": sql.explanation,
                "retries": sql.retries,
                "blocked": sql.blocked,
            }
        responses = []
        if plan.route in ("docs", "both"):
            responses.append(
                types.Part.from_function_response(
                    name="search_knowledge_base",
                    response={
                        "confident": bool(docs and docs.confident),
                        "chunks": [p["chunk_id"] for p in passages],
                    },
                )
            )
        if plan.route in ("sql", "both"):
            responses.append(
                types.Part.from_function_response(
                    name=f"billing_{plan.sql_tool or 'text_to_sql'}",
                    response={
                        "source": sql_d and sql_d["source"],
                        "rows": len(sql_d["rows"]) if sql_d else 0,
                    },
                )
            )
        has_sql = bool(sql_d and sql_d["ok"] and sql_d["rows"])
        yield _event(
            self,
            ctx,
            parts=responses,
            role="user",
            state={
                "plan": plan.as_dict(),
                "passages": passages,
                "sql": sql_d,
                "steps": [asdict(s) for s in steps],
                "no_material": not passages and not has_sql,
            },
        )


def _answer_instruction(rc: ReadonlyContext) -> str:
    st = rc.state
    ctx = _ctx_from_state(st)
    passages = [retrieval.Passage(**p) for p in st.get("passages") or []]
    sql = _sql_obj(st.get("sql"))
    msgs = pipeline.build_messages(ctx, st["question"], passages, sql)
    text = msgs[0]["content"] + "\n\n" + msgs[1]["content"]
    return text.replace("{", "{{").replace("}", "}}")


def _sql_obj(d: dict | None) -> sql_tool.SQLResult | None:
    if not d:
        return None
    return sql_tool.SQLResult(
        ok=d["ok"],
        source=d["source"],
        columns=d["columns"],
        rows=d["rows"],
        sql=d["sql"],
        explanation=d.get("explanation"),
    )


# ------------------------------------------------------------------ validator
class ValidatorAgent(BaseAgent):
    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        st = ctx.session.state
        if st.get("skip"):
            yield _event(self, ctx, state={"result": {"need_suggestion": False}})
            return
        passages = [retrieval.Passage(**p) for p in st.get("passages") or []]
        sql = _sql_obj(st.get("sql"))
        if st.get("no_material"):
            result = {"answer": pipeline.IDK, "confidence": "low", "degradation_level": 0}
            yield _event(self, ctx, text=result["answer"], state={"result": result})
            return
        draft = st.get("draft")
        if isinstance(draft, str):
            draft = pipeline._parse_answer(draft)
        values = pipeline._sql_values(sql)
        v = (
            pipeline.check_answer(
                draft["answer"], draft.get("citations", []), passages, values, st["brand"]
            )
            if draft
            else None
        )
        regenerated = False
        if v is None or not v.ok:
            try:
                steps: list[pipeline.Step] = []
                draft = await pipeline.generate(
                    _ctx_from_state(st),
                    st["question"],
                    passages,
                    sql,
                    steps,
                    feedback="; ".join(v.errors) if v else None,
                )
                regenerated = True
                v = pipeline.check_answer(
                    draft["answer"], draft["citations"], passages, values, st["brand"]
                )
            except Exception as e:
                v = None
                err = type(e).__name__
        if v is not None and v.ok:
            result = {
                "answer": draft["answer"],
                "confidence": draft["confidence"],
                "citations": pipeline._citations(v.cited, passages, sql),
                "validation": v.as_dict(),
                "regenerated": regenerated,
                "degradation_level": 0,
            }
            yield _event(self, ctx, text=draft["answer"], state={"result": result})
        else:
            result = {
                "answer": None,
                "confidence": "low",
                "degradation_level": 2,
                "degradation_reason": "validation failed twice"
                if v
                else f"generation failed: {err}",
                "validation": v.as_dict() if v else {},
                "citations": [
                    {"marker": f"D{i + 1}", "chunk_id": p.chunk_id, "title": p.title}
                    for i, p in enumerate(passages)
                ],
            }
            yield _event(
                self,
                ctx,
                text="(sources only) "
                + "; ".join(
                    f"[D{i + 1}] {p.title} › {p.section_path}" for i, p in enumerate(passages)
                ),
                state={"result": result},
            )


# ------------------------------------------------------------------ build
def _model(role: str):
    from google.adk.models.lite_llm import LiteLlm

    return LiteLlm(model=llm.model_for(role))


def build_root_agent(planner_model: Any = None, answer_model: Any = None) -> SequentialAgent:
    planner = LlmAgent(
        name="planner",
        model=planner_model or _model("planner"),
        instruction=_planner_instruction,
        output_schema=PlanSchema,
        output_key="plan",
        include_contents="none",
        before_agent_callback=_skip_if("plan"),
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )
    answerer = LlmAgent(
        name="answerer",
        model=answer_model or _model("answer"),
        instruction=_answer_instruction,
        output_schema=AnswerSchema,
        output_key="draft",
        include_contents="none",
        before_agent_callback=_skip_if("answer"),
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )
    return SequentialAgent(
        name="cs_agent",
        sub_agents=[
            ContextAgent(name="context"),
            planner,
            GatherAgent(name="gather"),
            answerer,
            ValidatorAgent(name="validator"),
        ],
    )


async def run_with_adk(
    customer_id: str,
    question: str,
    *,
    root: SequentialAgent | None = None,
    history: list[dict] | None = None,
) -> tuple[dict, list[Event]]:
    """Run one turn through an ADK InMemoryRunner; returns (final state, events)."""
    from google.adk.runners import InMemoryRunner

    root = root or build_root_agent()
    runner = InMemoryRunner(agent=root, app_name="cs_agent")
    session = await runner.session_service.create_session(
        app_name="cs_agent",
        user_id="rep",
        state={"customer_id": customer_id, "history": history or []},
    )
    events = []
    async for ev in runner.run_async(
        user_id="rep",
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text=question)]),
    ):
        events.append(ev)
    final = await runner.session_service.get_session(
        app_name="cs_agent", user_id="rep", session_id=session.id
    )
    return dict(final.state), events
