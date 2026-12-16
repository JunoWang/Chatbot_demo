"""HTTP API (design doc 5.6)."""

from __future__ import annotations

import asyncio
import hmac
import re
from typing import Literal

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from app.api.auth import REPS, Rep, issue_token
from app.api.events import bus
from app.api.search import search_history
from app.api.service import ConversationEnded, service
from app.config import REPO_ROOT, get_settings
from app.db import store

router = APIRouter(prefix="/api")
DEMO_CUSTOMERS = {
    "C001": "Promotion expired: bill up $15",
    "C002": "Duplicate charge in November",
    "C003": "Late fee after paying late",
    "C004": "Prorated package upgrade",
    "C005": "Open ticket: roaming charge dispute",
    "C006": "Normal account (control)",
}


class LoginIn(BaseModel):
    rep_id: str
    password: str


@router.post("/login")
async def login(body: LoginIn) -> dict:
    ok = hmac.compare_digest(body.password.encode(), get_settings().demo_password.encode())
    if body.rep_id not in REPS or not ok:
        raise HTTPException(401, "invalid login")
    return {"token": issue_token(body.rep_id), "rep_id": body.rep_id, "name": REPS[body.rep_id]}


@router.get("/customers")
async def customers(rep: str = Rep) -> list[dict]:
    from app.agent.pipeline import overview_for

    out = []
    for cid, scenario in DEMO_CUSTOMERS.items():
        ov = await asyncio.to_thread(overview_for, cid)
        out.append(
            {
                "customer_id": cid,
                "scenario": scenario,
                "brand": ov["brand"],
                "name": f"{ov['first_name']} {ov['last_name']}",
            }
        )
    return out


@router.get("/scripts")
async def scripts(rep: str = Rep) -> list[dict]:
    import json

    folder = REPO_ROOT / "data" / "conversations"
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


class CreateIn(BaseModel):
    customer_id: str = Field(pattern=r"^C\d{3,6}$")


@router.post("/conversations", status_code=201)
async def create_conversation(body: CreateIn, rep: str = Rep) -> dict:
    try:
        return await service.create(body.customer_id, rep)
    except LookupError:
        raise HTTPException(404, "unknown customer") from None


class EventIn(BaseModel):
    seq: int = Field(ge=1)
    speaker: Literal["customer", "rep"]
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text is blank")
        return v.strip()


ENDED = HTTPException(409, "conversation has ended")


@router.post("/conversations/{conversation_id}/events", status_code=202)
async def push_event(conversation_id: str, body: EventIn, rep: str = Rep) -> dict:
    try:
        return await service.push_event(conversation_id, body.seq, body.speaker, body.text)
    except KeyError:
        raise HTTPException(404, "unknown conversation") from None
    except ConversationEnded:
        raise ENDED from None


@router.get("/conversations/{conversation_id}/stream")
async def stream(
    conversation_id: str,
    request: Request,
    rep: str = Rep,
    last_event_id: str | None = Header(default=None),
) -> StreamingResponse:
    if not await asyncio.to_thread(store.get_conversation, conversation_id):
        raise HTTPException(404, "unknown conversation")
    raw = last_event_id or request.query_params.get("last_event_id") or "0"
    after = int(raw) if raw.isdigit() else 0  # a malformed id replays from the start
    q = bus.subscribe(conversation_id)

    async def gen():
        try:
            yield "retry: 1500\n\nevent: ping\ndata: {}\n\n"
            sent = after
            for ev in await asyncio.to_thread(bus.replay, conversation_id, after):
                yield ev.encode()
                sent = ev.id
            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=5)
                except TimeoutError:
                    # Heartbeat the client can see (comments are invisible to EventSource);
                    # no id, so it does not move Last-Event-ID.
                    yield "event: ping\ndata: {}\n\n"
                    continue
                if ev.id <= sent:
                    continue
                yield ev.encode()
                sent = ev.id
        finally:
            bus.unsubscribe(conversation_id, q)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=1000)


@router.post("/conversations/{conversation_id}/ask", status_code=202)
async def ask(conversation_id: str, body: AskIn, rep: str = Rep) -> dict:
    try:
        return await service.ask(conversation_id, body.question)
    except KeyError:
        raise HTTPException(404, "unknown conversation") from None
    except ConversationEnded:
        raise ENDED from None


class FeedbackIn(BaseModel):
    verdict: Literal["accept", "accept_edited", "reject"]
    reason: str | None = None
    edited_text: str | None = None

    @model_validator(mode="after")
    def _edit_has_text(self) -> FeedbackIn:
        if self.verdict == "accept_edited" and not (self.edited_text or "").strip():
            raise ValueError("accept_edited needs edited_text")
        return self


@router.post("/suggestions/{suggestion_id}/feedback", status_code=201)
async def feedback(suggestion_id: str, body: FeedbackIn, rep: str = Rep) -> dict:
    await service.drain()  # the suggestion row may still be being written
    if not await asyncio.to_thread(store.get_suggestion, suggestion_id):
        raise HTTPException(404, "unknown suggestion")
    await asyncio.to_thread(
        store.add_feedback, suggestion_id, rep, body.verdict, body.reason, body.edited_text
    )
    return {"ok": True}


@router.post("/conversations/{conversation_id}/end")
async def end(conversation_id: str, rep: str = Rep) -> dict:
    try:
        await service.drain()
        return await service.end(conversation_id)
    except KeyError:
        raise HTTPException(404, "unknown conversation") from None
    except ConversationEnded:
        raise ENDED from None


class SummaryIn(BaseModel):
    summary: str = Field(min_length=10, max_length=4000)


@router.post("/conversations/{conversation_id}/summary")
async def confirm_summary(conversation_id: str, body: SummaryIn, rep: str = Rep) -> dict:
    """The rep confirms the post-call summary, edited or not; search uses the new text."""
    from app.config import get_settings
    from app.llm import client as llm

    conv = await asyncio.to_thread(store.get_conversation, conversation_id)
    if not conv:
        raise HTTPException(404, "unknown conversation")
    try:
        emb = (await llm.embed([body.summary], task="RETRIEVAL_DOCUMENT"))[0]
        model = get_settings().model_embedding
    except Exception:
        emb, model = None, None
    s = await asyncio.to_thread(
        store.confirm_summary, conversation_id, body.summary, rep, emb, model
    )
    if s is None:
        raise HTTPException(409, "end the conversation first")
    return s


@router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str, rep: str = Rep) -> dict:
    conv = await asyncio.to_thread(store.get_conversation, conversation_id)
    if not conv:
        raise HTTPException(404, "unknown conversation")
    conv.pop("summary_embedding", None)
    return {
        "conversation": conv,
        "messages": await asyncio.to_thread(store.messages, conversation_id),
        "suggestions": await asyncio.to_thread(store.suggestions, conversation_id),
    }


@router.get("/search")
async def search(q: str, limit: int = 10, rep: str = Rep) -> list[dict]:
    return await search_history(q, limit)


class DocIn(BaseModel):
    brand: Literal["boost", "dish"]
    doc_type: Literal["policy", "faq", "procedure", "plan"]
    title: str = Field(min_length=3, max_length=200)
    body: str = Field(min_length=20, max_length=100_000)
    effective_from: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    effective_to: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")


@router.post("/documents", status_code=201)
async def upload_document(body: DocIn, rep: str = Rep) -> dict:
    from app.ingestion.run import ingest_dir

    slug = re.sub(r"[^a-z0-9]+", "-", body.title.lower()).strip("-")[:60]
    if len(slug) < 3:
        raise HTTPException(422, "title needs at least a few letters or digits")
    path = REPO_ROOT / "data" / "docs" / body.brand / f"upload-{slug}.md"
    path.write_text(
        f"---\nbrand: {body.brand}\ndoc_type: {body.doc_type}\ntitle: {body.title}\n"
        f"effective_from: {body.effective_from}\neffective_to: {body.effective_to or ''}\n---\n"
        f"# {body.title}\n\n{body.body.strip()}\n",
        encoding="utf-8",
    )
    stats = await ingest_dir(REPO_ROOT / "data" / "docs")
    return {"doc_id": f"{body.brand}/upload-{slug}", "ingestion": stats.as_dict()}


# ---------------------------------------------------------------- fault injection (demo)
def _demo_only() -> None:
    from app.config import get_settings

    if not get_settings().demo_mode:
        raise HTTPException(404, "not found")


@router.get("/admin/faults")
async def get_faults(rep: str = Rep) -> dict:
    from app.llm import resilience

    _demo_only()
    return resilience.faults()


@router.post("/admin/faults")
async def set_faults(body: dict[str, bool], rep: str = Rep) -> dict:
    from app.llm import resilience

    _demo_only()
    return resilience.set_faults(**body)


@router.get("/admin/breakers")
async def breakers(rep: str = Rep) -> dict:
    from app.llm import resilience

    return resilience.breaker_states()


# ---------------------------------------------------------------- observability
@router.get("/suggestions/{suggestion_id}/trace")
async def suggestion_trace(suggestion_id: str, rep: str = Rep) -> dict:
    from app.observability import llm_records, metrics, tracing

    await service.drain()
    await llm_records.drain()
    await asyncio.to_thread(tracing.flush)
    t = await asyncio.to_thread(metrics.trace, suggestion_id)
    if not t:
        raise HTTPException(404, "unknown suggestion")
    return t


@router.get("/metrics")
async def get_metrics(window_minutes: int = 60, rep: str = Rep) -> dict:
    from app.observability import metrics

    return await asyncio.to_thread(metrics.metrics, window_minutes)
