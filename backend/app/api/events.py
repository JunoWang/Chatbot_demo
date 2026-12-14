"""Per-conversation SSE event log with in-process fan-out and Last-Event-ID replay.

Events get increasing ids per conversation. They are kept in memory for live fan-out and
replay, and written to sse_events asynchronously so a reconnect after a restart can
still replay. The demo runs one backend process; with several instances this would move
to Redis or Pub/Sub.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from dataclasses import dataclass

from app.db.conn import app_conn

KEEP = 500  # events kept in memory per conversation


@dataclass
class SSEEvent:
    id: int
    type: str
    data: dict

    def encode(self) -> str:
        return f"id: {self.id}\nevent: {self.type}\ndata: {json.dumps(self.data, default=str)}\n\n"


class EventBus:
    def __init__(self) -> None:
        self._log: dict[str, list[SSEEvent]] = defaultdict(list)
        self._next: dict[str, int] = defaultdict(int)
        self._subs: dict[str, set[asyncio.Queue]] = defaultdict(set)
        self._bg: set[asyncio.Task] = set()

    async def publish(self, conversation_id: str, type_: str, data: dict) -> SSEEvent:
        if conversation_id not in self._next:
            start = await asyncio.to_thread(self._max_id, conversation_id)
            # Another publish may have started the counter while we waited.
            self._next[conversation_id] = max(self._next.get(conversation_id, 0), start)
        self._next[conversation_id] += 1
        ev = SSEEvent(self._next[conversation_id], type_, data)
        log = self._log[conversation_id]
        log.append(ev)
        del log[:-KEEP]
        for q in list(self._subs[conversation_id]):
            q.put_nowait(ev)
        t = asyncio.create_task(asyncio.to_thread(self._persist, conversation_id, ev))
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)
        return ev

    def subscribe(self, conversation_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subs[conversation_id].add(q)
        return q

    def unsubscribe(self, conversation_id: str, q: asyncio.Queue) -> None:
        self._subs[conversation_id].discard(q)

    def replay(self, conversation_id: str, after_id: int) -> list[SSEEvent]:
        mem = [e for e in self._log.get(conversation_id, []) if e.id > after_id]
        if mem and mem[0].id == after_id + 1:
            return mem
        return self._load(conversation_id, after_id)  # older than memory, or after restart

    async def drain(self) -> None:
        if self._bg:
            await asyncio.gather(*list(self._bg), return_exceptions=True)

    # -- persistence
    @staticmethod
    def _persist(conversation_id: str, ev: SSEEvent) -> None:
        try:
            with app_conn() as c:
                c.execute(
                    "INSERT INTO sse_events (conversation_id, event_id, event_type, data) "
                    "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                    (conversation_id, ev.id, ev.type, json.dumps(ev.data, default=str)),
                )
        except Exception:
            pass

    @staticmethod
    def _max_id(conversation_id: str) -> int:
        try:
            with app_conn() as c:
                r = c.execute(
                    "SELECT coalesce(max(event_id), 0) AS m FROM sse_events "
                    "WHERE conversation_id = %s",
                    (conversation_id,),
                ).fetchone()
                return int(r["m"])
        except Exception:
            return 0

    @staticmethod
    def _load(conversation_id: str, after_id: int) -> list[SSEEvent]:
        with app_conn() as c:
            rows = c.execute(
                "SELECT event_id, event_type, data FROM sse_events "
                "WHERE conversation_id = %s AND event_id > %s ORDER BY event_id",
                (conversation_id, after_id),
            ).fetchall()
        return [SSEEvent(r["event_id"], r["event_type"], r["data"]) for r in rows]


bus = EventBus()
