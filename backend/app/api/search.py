"""Chat history search: full-text over messages + vector over conversation summaries."""

from __future__ import annotations

import numpy as np
from pgvector.psycopg import register_vector

from app.config import get_settings
from app.db.conn import app_conn
from app.tools.retrieval import embed_query, to_tsquery_text


async def search_history(q: str, limit: int = 10) -> list[dict]:
    try:
        qv = await embed_query(q)
    except Exception:
        qv = None
    model = get_settings().model_embedding
    with app_conn() as c:
        register_vector(c)
        kw = c.execute(
            """SELECT m.conversation_id, max(ts_rank_cd(m.tsv, to_tsquery('english', %(t)s))) AS rank,
                      (array_agg(m.text ORDER BY ts_rank_cd(m.tsv, to_tsquery('english', %(t)s)) DESC))[1]
                        AS snippet
               FROM messages m WHERE m.tsv @@ to_tsquery('english', %(t)s)
               GROUP BY m.conversation_id ORDER BY rank DESC LIMIT %(n)s""",
            {"t": to_tsquery_text(q), "n": limit},
        ).fetchall()
        sem = []
        if qv is not None:
            sem = c.execute(
                """SELECT conversation_id, 1 - (summary_embedding <=> %(v)s) AS sim, summary_text
                   FROM conversations WHERE summary_embedding IS NOT NULL
                     AND summary_embedding_model = %(m)s
                   ORDER BY summary_embedding <=> %(v)s LIMIT %(n)s""",
                {"v": np.asarray(qv, np.float32), "m": model, "n": limit},
            ).fetchall()
        hits: dict[str, dict] = {}
        for i, r in enumerate(kw):
            h = hits.setdefault(
                r["conversation_id"],
                {"conversation_id": r["conversation_id"], "score": 0.0, "matched": []},
            )
            h["score"] += 1 / (60 + i + 1)
            h["matched"].append("keyword")
            h["snippet"] = r["snippet"]
        for i, r in enumerate(sem):
            h = hits.setdefault(
                r["conversation_id"],
                {"conversation_id": r["conversation_id"], "score": 0.0, "matched": []},
            )
            h["score"] += 1 / (60 + i + 1)
            h["matched"].append("meaning")
            h["summary"] = r["summary_text"]
            h["similarity"] = round(float(r["sim"]), 3)
        ids = list(hits)
        if ids:
            for r in c.execute(
                "SELECT conversation_id, customer_id, brand, started_at, status, "
                "summary->>'reason_code' AS reason_code, summary_text "
                "FROM conversations WHERE conversation_id = ANY(%s)",
                (ids,),
            ):
                hits[r["conversation_id"]].update(
                    customer_id=r["customer_id"],
                    brand=r["brand"],
                    started_at=r["started_at"],
                    status=r["status"],
                    reason_code=r["reason_code"],
                    summary=hits[r["conversation_id"]].get("summary") or r["summary_text"],
                )
    return sorted(hits.values(), key=lambda h: -h["score"])[:limit]
