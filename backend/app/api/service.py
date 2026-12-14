"""Real-time conversation handling.

- Events are idempotent on (conversation_id, seq).
- Customer sentences are debounced (800 ms): a burst of half-sentences triggers one
  analysis over all customer text since the last analysis.
- A new customer sentence cancels in-flight analysis; if part of a suggestion was
  already streamed, a suggestion.retracted event is sent.
- Suggestions are validated before streaming (no unvalidated number ever reaches the rep),
  then streamed as suggestion.delta chunks followed by suggestion.done.
- Writes to Postgres happen in background tasks and never block the stream.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from dataclasses import dataclass, field

from app.agent import pipeline
from app.agent.summary import summarize
from app.api.events import bus
from app.config import get_settings
from app.db import store

# The answer is validated before any of it is sent, then typed out at a pace a rep can
# see (about 0.8 s for 40 words). At 20 ms per chunk the whole card arrived within one
# browser frame or hiccup and looked like a single block. The first chunk goes out at
# once, so time to first text is unchanged.
DELTA_WORDS = 3
DELTA_PAUSE_S = 0.06


class ConversationEnded(Exception):
    """The conversation was ended; no more events, questions or summaries."""


@dataclass
class ConvState:
    conversation_id: str
    customer_id: str
    brand: str
    rep_id: str
    overview: dict
    last_analyzed_seq: int = 0
    pending_seqs: list[int] = field(default_factory=list)
    debounce: asyncio.Task | None = None
    inflight: asyncio.Task | None = None
    inflight_streamed: str | None = None  # suggestion id with deltas already sent
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class ConversationService:
    def __init__(self) -> None:
        self.convs: dict[str, ConvState] = {}
        self._bg: set[asyncio.Task] = set()
        self._tasks: set[asyncio.Task] = set()
        self.analyses_started = 0  # for tests/metrics

    # ------------------------------------------------------------------ helpers
    def _background(self, fn, *args) -> None:
        t = asyncio.create_task(asyncio.to_thread(fn, *args))
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    async def drain(self) -> None:
        while self._bg:
            await asyncio.gather(*list(self._bg), return_exceptions=True)
        await bus.drain()

    async def _state(self, conversation_id: str) -> ConvState:
        st = self.convs.get(conversation_id)
        if st:
            return st
        row = await asyncio.to_thread(store.get_conversation, conversation_id)
        if not row:
            raise KeyError(conversation_id)
        if row["status"] == "ended":
            raise ConversationEnded(conversation_id)
        ov = await asyncio.to_thread(pipeline.overview_for, row["customer_id"])
        st = ConvState(conversation_id, row["customer_id"], row["brand"], row["rep_id"], ov)
        msgs = await asyncio.to_thread(store.messages, conversation_id)
        st.last_analyzed_seq = max((m["seq"] for m in msgs), default=0)
        self.convs[conversation_id] = st
        return st

    # ------------------------------------------------------------------ lifecycle
    async def create(self, customer_id: str, rep_id: str) -> dict:
        ov = await asyncio.to_thread(pipeline.overview_for, customer_id)
        cid = f"cv_{uuid.uuid4().hex[:12]}"
        await asyncio.to_thread(store.create_conversation, cid, customer_id, ov["brand"], rep_id)
        self.convs[cid] = ConvState(cid, customer_id, ov["brand"], rep_id, ov)
        await bus.publish(cid, "overview", {"customer_id": customer_id, "overview": ov})
        return {
            "conversation_id": cid,
            "customer_id": customer_id,
            "brand": ov["brand"],
            "overview": ov,
        }

    async def push_event(self, conversation_id: str, seq: int, speaker: str, text: str) -> dict:
        st = await self._state(conversation_id)
        inserted = await asyncio.to_thread(store.add_message, conversation_id, seq, speaker, text)
        if not inserted:
            return {"accepted": False, "duplicate": True}
        if speaker != "customer":
            return {"accepted": True, "duplicate": False, "analysis": "not scheduled"}
        st.pending_seqs.append(seq)
        if st.inflight and not st.inflight.done():
            st.inflight.cancel()  # the customer kept talking; start over
        if st.debounce and not st.debounce.done():
            st.debounce.cancel()
        st.debounce = asyncio.create_task(self._debounced(st))
        return {"accepted": True, "duplicate": False, "analysis": "scheduled"}

    async def _debounced(self, st: ConvState) -> None:
        await asyncio.sleep(get_settings().debounce_ms / 1000)
        st.inflight = asyncio.create_task(self._analyze(st, question=None))

    async def ask(self, conversation_id: str, question: str) -> dict:
        """Rep's ad-hoc question: runs now, not debounced, not cancelled by speech."""
        st = await self._state(conversation_id)
        t = asyncio.create_task(self._analyze(st, question=question, ad_hoc=True))
        self._tasks.add(t)  # keep a reference so the task is not garbage-collected
        t.add_done_callback(self._tasks.discard)
        return {"accepted": True}

    # ------------------------------------------------------------------ analysis
    async def _analyze(self, st: ConvState, question: str | None, ad_hoc: bool = False) -> None:
        sid = None
        streamed = False
        try:
            msgs = await asyncio.to_thread(store.messages, st.conversation_id)
            history = [{"speaker": m["speaker"], "text": m["text"]} for m in msgs]
            trigger = max((m["seq"] for m in msgs), default=0)
            if question is None:
                new = [
                    m["text"]
                    for m in msgs
                    if m["speaker"] == "customer" and m["seq"] > st.last_analyzed_seq
                ]
                if not new:
                    return
                question = " ".join(new)
            self.analyses_started += 1
            older = [f"{m['speaker']}: {m['text']}" for m in history[:-10]]
            ctx = pipeline.TurnContext(
                customer_id=st.customer_id,
                brand=st.brand,
                overview=st.overview,
                history=history,
                rolling_summary=" / ".join(older)[-600:],
                conversation_id=st.conversation_id,
                rep_id=st.rep_id,
            )

            async def emit(kind: str, data: dict) -> None:
                await bus.publish(st.conversation_id, kind, data)

            t0 = time.perf_counter()
            await emit("progress", {"stage": "planning", "ad_hoc": ad_hoc})
            r = await asyncio.wait_for(
                self._run(ctx, question, emit), timeout=get_settings().turn_deadline_s
            )
            if not r.need_suggestion:
                if not ad_hoc:
                    st.last_analyzed_seq = trigger
                await emit("progress", {"stage": "idle", "reason": "no suggestion needed"})
                return
            sid = r.suggestion_id
            d = r.as_dict()
            d["ad_hoc"] = ad_hoc
            d["question"] = question
            if r.answer:
                words = r.answer.split(" ")
                for i in range(0, len(words), DELTA_WORDS):
                    chunk = " ".join(words[i : i + DELTA_WORDS])
                    await emit(
                        "suggestion.delta",
                        {
                            "suggestion_id": sid,
                            "text": (" " if i else "") + chunk,
                            "first": i == 0,
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000),
                        },
                    )
                    if not ad_hoc:
                        st.inflight_streamed = sid
                    streamed = True
                    await asyncio.sleep(DELTA_PAUSE_S)
            await emit("suggestion.done", d)
            # Only now is the question answered; a retracted card leaves it open so the
            # next analysis still covers it.
            if not ad_hoc:
                st.last_analyzed_seq = trigger
            st.inflight_streamed = None
            self._background(store.save_suggestion, st.conversation_id, trigger, d)
        except asyncio.CancelledError:
            if streamed and sid:
                await bus.publish(
                    st.conversation_id,
                    "suggestion.retracted",
                    {"suggestion_id": sid, "reason": "customer kept talking"},
                )
            raise
        except TimeoutError:
            await bus.publish(
                st.conversation_id,
                "error",
                {"code": "deadline", "message": "Assist timed out for this turn"},
            )
        except Exception as e:
            # Ladder level 4: nothing usable (e.g. database down). Say so plainly.
            await bus.publish(
                st.conversation_id,
                "error",
                {
                    "code": "unavailable",
                    "degradation_level": 4,
                    "message": f"Assist unavailable for this turn ({type(e).__name__}). "
                    "Continue the call; suggestions resume automatically.",
                },
            )

    async def _run(self, ctx: pipeline.TurnContext, question: str, emit) -> pipeline.TurnResult:
        if get_settings().agent_engine == "adk":
            from app.agent.adk_agent import run_with_adk

            state, _ = await run_with_adk(ctx.customer_id, question, history=ctx.history[:-1])
            res = state.get("result") or {}
            r = pipeline.TurnResult(
                suggestion_id=f"sg_{uuid.uuid4().hex[:12]}",
                trace_id=uuid.uuid4().hex,
                plan=state.get("plan") or {},
                need_suggestion=bool(res.get("answer") or res.get("citations")),
            )
            r.answer, r.confidence = res.get("answer"), res.get("confidence")
            r.citations = res.get("citations") or []
            r.degradation_level = res.get("degradation_level", 0)
            r.validation = res.get("validation") or {}
            r.passages = state.get("passages") or []
            r.sql = state.get("sql")
            r.steps = state.get("steps") or []
            return r
        return await pipeline.run_turn(ctx, question, emit=emit)

    # ------------------------------------------------------------------ end
    async def end(self, conversation_id: str) -> dict:
        st = await self._state(conversation_id)
        for t in (st.debounce, st.inflight):
            if t and not t.done():
                t.cancel()
                with contextlib.suppress(BaseException):
                    await t
        msgs = await asyncio.to_thread(store.messages, conversation_id)
        sugg = await asyncio.to_thread(store.suggestions, conversation_id)
        summary = await summarize(
            [{"speaker": m["speaker"], "text": m["text"]} for m in msgs],
            [{"answer": s["answer"]} for s in sugg],
        )
        text = summary["summary"]
        emb = None
        try:
            from app.llm import client as llm

            emb = (await llm.embed([text], task="RETRIEVAL_DOCUMENT"))[0]
            model = get_settings().model_embedding
        except Exception:
            model = None
        await asyncio.to_thread(store.end_conversation, conversation_id, summary, text, emb, model)
        await bus.publish(conversation_id, "summary.done", summary)
        self.convs.pop(conversation_id, None)
        return summary


service = ConversationService()
