"""Incremental knowledge-base ingestion.

    python -m app.ingestion.run data/docs/

- A document whose file hash is unchanged is skipped (no parsing, no embedding calls).
- A changed document gets a new version. Chunks whose content_hash (and embedding
  model) match a chunk of the previous version reuse its embedding; only changed chunks
  are embedded. Writing the new version and superseding the old one is one transaction.
- Active documents whose file disappeared are retired.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from app.config import get_settings
from app.ingestion.chunker import ChunkConfig, chunk_document, sha
from app.ingestion.parser import Document, load_document
from app.llm import client as llm

EMBED_BATCH = 64


@dataclass
class Stats:
    added: int = 0
    updated: int = 0
    skipped: int = 0
    retired: int = 0
    chunks_written: int = 0
    chunks_embedded: int = 0
    chunks_reused: int = 0
    embed_calls: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return self.__dict__


async def _embed_batched(texts: list[str]) -> tuple[list[list[float]], int]:
    vecs: list[list[float]] = []
    calls = 0
    for i in range(0, len(texts), EMBED_BATCH):
        vecs.extend(await llm.embed(texts[i : i + EMBED_BATCH], task="RETRIEVAL_DOCUMENT"))
        calls += 1
    return vecs, calls


async def ingest_document(
    conn: psycopg.Connection, doc: Document, cfg: ChunkConfig, stats: Stats
) -> None:
    model = get_settings().model_embedding
    file_hash = sha(doc.raw + f"|child={cfg.child_tokens}|parent={cfg.parent_tokens}")
    cur = conn.execute(
        "SELECT id, version, content_hash FROM documents WHERE doc_id = %s AND status = 'active'",
        (doc.doc_id,),
    ).fetchone()
    if cur and cur[2] == file_hash:
        # Unchanged file; still re-embed if the embedding model changed.
        stale = conn.execute(
            "SELECT count(*) FROM chunks WHERE document_id = %s AND kind <> 'parent' "
            "AND embedding_model IS DISTINCT FROM %s",
            (cur[0], model),
        ).fetchone()[0]
        if not stale:
            stats.skipped += 1
            return

    chunks = chunk_document(doc, cfg)
    # Reuse embeddings for identical chunk text from any earlier version of this doc.
    reuse: dict[str, list[float]] = {}
    hashes = [c.content_hash for c in chunks if c.searchable]
    if hashes:
        for h, emb in conn.execute(
            "SELECT DISTINCT ON (content_hash) content_hash, embedding FROM chunks "
            "WHERE doc_id = %s AND content_hash = ANY(%s) AND embedding IS NOT NULL "
            "AND embedding_model = %s",
            (doc.doc_id, hashes, model),
        ):
            reuse[h] = emb
    need = [c for c in chunks if c.searchable and c.content_hash not in reuse]
    vecs, calls = await _embed_batched([c.context_text for c in need]) if need else ([], 0)
    stats.embed_calls += calls
    stats.chunks_embedded += len(need)
    stats.chunks_reused += sum(1 for c in chunks if c.searchable and c.content_hash in reuse)
    new_vec = {c.content_hash: v for c, v in zip(need, vecs, strict=True)}

    # Next version across all statuses: a retired doc that comes back must not reuse v1.
    version = conn.execute(
        "SELECT coalesce(max(version), 0) + 1 FROM documents WHERE doc_id = %s", (doc.doc_id,)
    ).fetchone()[0]
    with conn.transaction():
        if cur:
            conn.execute("UPDATE documents SET status = 'superseded' WHERE id = %s", (cur[0],))
            conn.execute(
                "UPDATE chunks SET status = 'superseded' WHERE document_id = %s", (cur[0],)
            )
        doc_pk = conn.execute(
            """INSERT INTO documents (doc_id, version, brand, doc_type, title, source_path,
                   effective_from, effective_to, content_hash, status)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'active') RETURNING id""",
            (
                doc.doc_id,
                version,
                doc.brand,
                doc.doc_type,
                doc.title,
                doc.path,
                doc.effective_from,
                doc.effective_to,
                file_hash,
            ),
        ).fetchone()[0]
        ids = {c.seq: f"{doc.doc_id}@v{version}#{c.seq}" for c in chunks}
        for c in chunks:  # parents come before their children in seq order
            emb = None
            if c.searchable:
                emb = reuse.get(c.content_hash) or new_vec[c.content_hash]
            conn.execute(
                """INSERT INTO chunks (chunk_id, document_id, doc_id, doc_version, brand,
                       doc_type, title, section_path, kind, parent_chunk_id, seq, text,
                       context_text, token_count, content_hash, embedding, embedding_model,
                       effective_from, effective_to, status)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'active')""",
                (
                    ids[c.seq],
                    doc_pk,
                    doc.doc_id,
                    version,
                    doc.brand,
                    doc.doc_type,
                    doc.title,
                    c.section_path,
                    c.kind,
                    ids[c.parent_seq] if c.parent_seq is not None else None,
                    c.seq,
                    c.text,
                    c.context_text,
                    c.token_count,
                    c.content_hash,
                    emb,
                    model if emb is not None else None,
                    doc.effective_from,
                    doc.effective_to,
                ),
            )
        stats.chunks_written += len(chunks)
    if cur:
        stats.updated += 1
    else:
        stats.added += 1


async def ingest_dir(
    docs_dir: Path, cfg: ChunkConfig | None = None, conninfo: str | None = None
) -> Stats:
    cfg = cfg or ChunkConfig()
    stats = Stats()
    docs_dir = docs_dir.resolve()
    docs = []
    unreadable: list[str] = []  # files that exist but failed to parse
    for p in sorted(docs_dir.rglob("*.md")):
        try:
            if d := load_document(p, docs_dir):
                docs.append(d)
        except Exception as e:  # one bad file must not stop the run
            doc_id = str(p.relative_to(docs_dir).with_suffix("")).replace("\\", "/")
            unreadable.append(doc_id)
            stats.errors.append(f"{doc_id}: {e!r}")
    with psycopg.connect(conninfo or get_settings().app_database_url, autocommit=True) as conn:
        register_vector(conn)
        for doc in docs:
            try:
                await ingest_document(conn, doc, cfg, stats)
            except Exception as e:  # keep going; report at the end
                stats.errors.append(f"{doc.doc_id}: {e!r}")
        # A file that failed to parse is still present: keep its live version searchable
        # instead of retiring it because of a typo.
        present = [d.doc_id for d in docs] + unreadable
        with conn.transaction():
            gone = conn.execute(
                "UPDATE documents SET status = 'retired' WHERE status = 'active' "
                "AND NOT (doc_id = ANY(%s)) RETURNING id",
                (present,),
            ).fetchall()
            for (pk,) in gone:
                conn.execute("UPDATE chunks SET status = 'retired' WHERE document_id = %s", (pk,))
        stats.retired = len(gone)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("docs_dir", type=Path)
    ap.add_argument("--child-tokens", type=int, default=250)
    ap.add_argument("--parent-tokens", type=int, default=800)
    args = ap.parse_args()
    stats = asyncio.run(
        ingest_dir(args.docs_dir, ChunkConfig(args.child_tokens, args.parent_tokens))
    )
    print(json.dumps(stats.as_dict(), indent=2))
    if stats.errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
