"""Hybrid retrieval: vector top-20 + full-text top-20 fused with RRF, in one SQL statement.

The WHERE clause enforces brand, status = active and today's date inside the
document's effective range, so other-brand and expired policy can never be returned.
Matched child chunks expand to their parent chunk; results are deduplicated by parent.
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Literal

import psycopg
from pgvector.psycopg import register_vector

from app.config import get_settings
from app.llm import client as llm
from app.llm.local_embed import STOP

Mode = Literal["hybrid", "vector", "fts"]
RRF_K = 60
CANDIDATES = 20

_FILTER = """
    status = 'active' AND kind <> 'parent' AND brand = %(brand)s
    AND effective_from <= %(today)s AND (effective_to IS NULL OR effective_to >= %(today)s)
"""

_VEC = f"""
vec AS (
    SELECT chunk_id, sim, row_number() OVER (ORDER BY dist) AS r FROM (
        SELECT chunk_id, embedding <=> %(q)s AS dist, 1 - (embedding <=> %(q)s) AS sim
        FROM chunks WHERE {_FILTER} AND embedding IS NOT NULL
        ORDER BY embedding <=> %(q)s LIMIT {CANDIDATES}) s
)"""

_FTS = f"""
fts AS (
    SELECT chunk_id, row_number() OVER (ORDER BY rank DESC, chunk_id) AS r FROM (
        SELECT chunk_id, ts_rank_cd(tsv, to_tsquery('english', %(tsq)s)) AS rank
        FROM chunks WHERE {_FILTER} AND tsv @@ to_tsquery('english', %(tsq)s)
        ORDER BY rank DESC LIMIT {CANDIDATES}) s
)"""

_EMPTY_VEC = (
    "vec AS (SELECT NULL::text AS chunk_id, NULL::float AS sim, NULL::bigint AS r WHERE false)"
)
_EMPTY_FTS = "fts AS (SELECT NULL::text AS chunk_id, NULL::bigint AS r WHERE false)"

_SELECT = f"""
SELECT c.chunk_id, c.doc_id, c.doc_version, c.brand, c.title, c.section_path, c.kind,
       c.effective_to,
       coalesce(p.chunk_id, c.chunk_id) AS parent_id,
       coalesce(p.text, c.text) AS text,
       coalesce(1.0 / ({RRF_K} + vec.r), 0) + coalesce(1.0 / ({RRF_K} + fts.r), 0) AS rrf,
       vec.sim, vec.r AS vec_rank, fts.r AS fts_rank
FROM (SELECT chunk_id FROM vec UNION SELECT chunk_id FROM fts) u
JOIN chunks c USING (chunk_id)
LEFT JOIN vec USING (chunk_id)
LEFT JOIN fts USING (chunk_id)
LEFT JOIN chunks p ON p.chunk_id = c.parent_chunk_id
ORDER BY rrf DESC, c.chunk_id
"""


@dataclass
class Passage:
    chunk_id: str
    parent_id: str
    doc_id: str
    doc_version: int
    brand: str
    title: str
    section_path: str
    text: str
    score: float
    similarity: float | None


@dataclass
class RetrievalResult:
    query: str
    brand: str
    mode: str
    passages: list[Passage] = field(default_factory=list)
    confident: bool = False
    top_similarity: float | None = None
    latency_ms: float = 0.0  # SQL only, excluding query embedding
    embed_ms: float = 0.0
    embedding_failed: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ query embedding cache
_CACHE: dict[tuple[str, str], tuple[float, list[float]]] = {}
CACHE_TTL_S = 600.0


async def embed_query(text: str) -> list[float]:
    key = (get_settings().model_embedding, text)
    hit = _CACHE.get(key)
    now = time.monotonic()
    from app.observability import tracing

    if hit and now - hit[0] < CACHE_TTL_S:
        with tracing.tracer().start_as_current_span("embed") as sp:
            sp.set_attribute("cache_hit", True)
        return hit[1]
    import asyncio

    from app.llm import resilience

    br = resilience.breaker("embedding")
    if not br.allow():
        raise RuntimeError("embedding circuit open")
    try:
        with tracing.tracer().start_as_current_span("embed") as sp:
            sp.set_attribute("model", get_settings().model_embedding)
            sp.set_attribute("cache_hit", False)
            vec = (
                await asyncio.wait_for(
                    llm.embed([text], task="RETRIEVAL_QUERY"),
                    timeout=get_settings().timeout_embedding_s,
                )
            )[0]
        br.record(True)
    except Exception:
        br.record(False)
        raise
    _CACHE[key] = (now, vec)
    if len(_CACHE) > 5000:
        for k in sorted(_CACHE, key=lambda k: _CACHE[k][0])[:1000]:
            _CACHE.pop(k, None)
    return vec


def to_tsquery_text(query: str) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in STOP and len(w) > 1]
    return " | ".join(dict.fromkeys(words)) or "zzzznomatch"


def term_coverage(query: str, chunk_id: str, conninfo: str | None = None) -> float:
    """Share of the query's content terms (those with a lexeme) found in the chunk."""
    terms = [t for t in to_tsquery_text(query).split(" | ") if t != "zzzznomatch"]
    if not terms:
        return 0.0
    hit, total = (
        _get_conn(conninfo)
        .execute(
            """SELECT count(*) FILTER (WHERE c.tsv @@ to_tsquery('english', t)), count(*)
           FROM unnest(%s::text[]) AS t, chunks c
           WHERE c.chunk_id = %s AND numnode(to_tsquery('english', t)) > 0""",
            (terms, chunk_id),
        )
        .fetchone()
    )
    return hit / total if total else 0.0


# ------------------------------------------------------------------ search
def _conn(conninfo: str | None) -> psycopg.Connection:
    conn = psycopg.connect(conninfo or get_settings().app_database_url, autocommit=True)
    register_vector(conn)
    conn.execute("SET hnsw.ef_search = 100")
    return conn


_POOL: dict[str, psycopg.Connection] = {}


def _get_conn(conninfo: str | None) -> psycopg.Connection:
    key = conninfo or get_settings().app_database_url
    conn = _POOL.get(key)
    if conn is None or conn.closed:
        conn = _POOL[key] = _conn(key)
    return conn


def search_sync(
    query: str,
    brand: str,
    qvec: list[float] | None,
    *,
    top_k: int = 5,
    mode: Mode = "hybrid",
    today: date | None = None,
    conninfo: str | None = None,
    gate: bool = True,
) -> RetrievalResult:
    """gate=False returns passages even when not confident (used by evals)."""
    import numpy as np

    s = get_settings()
    use_vec = mode in ("hybrid", "vector") and qvec is not None
    use_fts = mode in ("hybrid", "fts")
    sql = "WITH " + (_VEC if use_vec else _EMPTY_VEC) + ",\n" + (_FTS if use_fts else _EMPTY_FTS)
    sql += _SELECT
    params = {
        "brand": brand,
        "today": today or date.today(),
        "tsq": to_tsquery_text(query),
        "q": qvec,
    }
    t0 = time.perf_counter()
    if qvec is not None:
        params["q"] = np.asarray(qvec, dtype=np.float32)
    rows = _get_conn(conninfo).execute(sql, params).fetchall()
    latency = (time.perf_counter() - t0) * 1000

    seen: dict[str, Passage] = {}
    for (
        chunk_id,
        doc_id,
        ver,
        b,
        title,
        section,
        _kind,
        _eto,
        parent_id,
        text,
        rrf,
        sim,
        _vr,
        _fr,
    ) in rows:
        if parent_id in seen:
            continue
        seen[parent_id] = Passage(
            chunk_id,
            parent_id,
            doc_id,
            ver,
            b,
            title,
            section,
            text,
            round(float(rrf), 6),
            None if sim is None else float(sim),
        )
        if len(seen) == top_k:
            break
    passages = list(seen.values())
    sims = [p.similarity for p in passages if p.similarity is not None]
    top_sim = max(sims) if sims else None
    if use_vec:
        confident = bool(passages) and top_sim is not None and top_sim >= s.retrieval_min_similarity
    else:
        # Keyword-only: any shared word would count as a match ("security cameras" hits
        # the account-security policy), so require term coverage instead.
        confident = bool(passages) and (
            term_coverage(query, passages[0].chunk_id, conninfo) >= s.retrieval_fts_min_coverage
        )
    keep = passages if (confident or not gate) else []
    return RetrievalResult(query, brand, mode, keep, confident, top_sim, latency)


async def search(
    query: str,
    brand: str,
    top_k: int = 5,
    *,
    mode: Mode = "hybrid",
    today: date | None = None,
    conninfo: str | None = None,
    gate: bool = True,
) -> RetrievalResult:
    """Top-k passages for `query` within `brand`; empty + confident=False if nothing fits.

    Embedding down or slower than its timeout -> full-text only. The SQL itself is bounded
    by the retrieval timeout and runs off the event loop."""
    import asyncio

    t0 = time.perf_counter()
    qvec = None
    embedding_failed = False
    if mode != "fts":
        try:
            qvec = await embed_query(query)
        except Exception:
            mode = "fts"  # degradation ladder: keyword search only
            embedding_failed = True
    embed_ms = (time.perf_counter() - t0) * 1000
    res = await asyncio.wait_for(
        asyncio.to_thread(
            search_sync,
            query,
            brand,
            qvec,
            top_k=top_k,
            mode=mode,
            today=today,
            conninfo=conninfo,
            gate=gate,
        ),
        timeout=get_settings().timeout_retrieval_s,
    )
    res.embed_ms = embed_ms
    res.embedding_failed = embedding_failed
    return res
