"""App-database writes and reads for conversations, messages, suggestions, feedback."""

from __future__ import annotations

import json
from typing import Any

from app.db.conn import app_conn


def create_conversation(conversation_id: str, customer_id: str, brand: str, rep_id: str) -> None:
    with app_conn() as c:
        c.execute(
            "INSERT INTO conversations (conversation_id, customer_id, brand, rep_id) "
            "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
            (conversation_id, customer_id, brand, rep_id),
        )


def get_conversation(conversation_id: str) -> dict | None:
    with app_conn() as c:
        return c.execute(
            "SELECT * FROM conversations WHERE conversation_id = %s", (conversation_id,)
        ).fetchone()


def add_message(conversation_id: str, seq: int, speaker: str, text: str) -> bool:
    """Idempotent on (conversation_id, seq). Returns False if it already existed."""
    with app_conn() as c:
        cur = c.execute(
            "INSERT INTO messages (conversation_id, seq, speaker, text) "
            "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
            (conversation_id, seq, speaker, text),
        )
        return cur.rowcount == 1


def messages(conversation_id: str) -> list[dict]:
    with app_conn() as c:
        return c.execute(
            "SELECT seq, speaker, text, created_at FROM messages "
            "WHERE conversation_id = %s ORDER BY seq",
            (conversation_id,),
        ).fetchall()


def save_suggestion(conversation_id: str, trigger_seq: int | None, r: Any) -> None:
    d = r.as_dict() if hasattr(r, "as_dict") else r
    with app_conn() as c:
        c.execute(
            """INSERT INTO suggestions (suggestion_id, conversation_id, trigger_seq, trace_id,
                   route, intent, answer, citations, sql_result, confidence, validation,
                   degradation_level, status, steps, model_version, prompt_version, total_ms)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (suggestion_id) DO NOTHING""",
            (
                d["suggestion_id"],
                conversation_id,
                trigger_seq,
                d["trace_id"],
                d["plan"].get("route"),
                d["plan"].get("intent"),
                d.get("answer"),
                json.dumps(d.get("citations") or []),
                json.dumps(d.get("sql"), default=str),
                d.get("confidence"),
                json.dumps(
                    {
                        **(d.get("validation") or {}),
                        "degradation_reason": d.get("degradation_reason"),
                        "passages": [p["chunk_id"] for p in d.get("passages") or []],
                    }
                ),
                d.get("degradation_level", 0),
                d.get("status", "done"),
                json.dumps(d.get("steps") or [], default=str),
                d.get("model_version"),
                d.get("prompt_version"),
                d.get("total_ms"),
            ),
        )


def suggestions(conversation_id: str) -> list[dict]:
    with app_conn() as c:
        return c.execute(
            "SELECT * FROM suggestions WHERE conversation_id = %s ORDER BY created_at",
            (conversation_id,),
        ).fetchall()


def get_suggestion(suggestion_id: str) -> dict | None:
    with app_conn() as c:
        return c.execute(
            "SELECT * FROM suggestions WHERE suggestion_id = %s", (suggestion_id,)
        ).fetchone()


def add_feedback(
    suggestion_id: str, rep_id: str, verdict: str, reason: str | None, edited_text: str | None
) -> None:
    with app_conn() as c:
        c.execute(
            "INSERT INTO feedback (suggestion_id, rep_id, verdict, reason, edited_text) "
            "VALUES (%s, %s, %s, %s, %s)",
            (suggestion_id, rep_id, verdict, reason, edited_text),
        )


def end_conversation(
    conversation_id: str,
    summary: dict,
    summary_text: str,
    embedding: list[float] | None,
    model: str | None,
) -> None:
    import numpy as np
    from pgvector.psycopg import register_vector

    with app_conn() as c:
        register_vector(c)
        c.execute(
            "UPDATE conversations SET status = 'ended', ended_at = now(), summary = %s, "
            "summary_text = %s, summary_embedding = %s, summary_embedding_model = %s "
            "WHERE conversation_id = %s",
            (
                json.dumps(summary),
                summary_text,
                np.asarray(embedding, np.float32) if embedding else None,
                model,
                conversation_id,
            ),
        )


def confirm_summary(
    conversation_id: str,
    summary_text: str,
    rep_id: str,
    embedding: list[float] | None,
    model: str | None,
) -> dict | None:
    """The rep's confirmed (possibly edited) post-call summary. Returns the new summary,
    or None if the conversation has not ended."""
    import numpy as np
    from pgvector.psycopg import register_vector

    with app_conn() as c:
        register_vector(c)
        row = c.execute(
            "SELECT summary FROM conversations WHERE conversation_id = %s AND status = 'ended'",
            (conversation_id,),
        ).fetchone()
        if not row or row["summary"] is None:
            return None
        s = dict(row["summary"])
        s["edited"] = summary_text.strip() != (s.get("generated_summary") or s["summary"]).strip()
        s.setdefault("generated_summary", s["summary"])
        from datetime import UTC, datetime

        s.update(
            summary=summary_text.strip(),
            confirmed_by=rep_id,
            confirmed_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        if embedding is not None:
            c.execute(
                "UPDATE conversations SET summary = %s, summary_text = %s, "
                "summary_embedding = %s, summary_embedding_model = %s "
                "WHERE conversation_id = %s",
                (
                    json.dumps(s),
                    s["summary"],
                    np.asarray(embedding, np.float32),
                    model,
                    conversation_id,
                ),
            )
        else:
            c.execute(
                "UPDATE conversations SET summary = %s, summary_text = %s "
                "WHERE conversation_id = %s",
                (json.dumps(s), s["summary"], conversation_id),
            )
        return s
