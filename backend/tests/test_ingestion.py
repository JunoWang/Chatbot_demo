"""Component 2: chunker rules and incremental, versioned ingestion."""

import shutil

import psycopg
import pytest

from app.ingestion.chunker import ChunkConfig, chunk_document
from app.ingestion.parser import load_document
from app.ingestion.run import ingest_dir
from app.llm.client import EMBED_STATS

from .conftest import REPO

DOCS = REPO / "data" / "docs"


def _doc(rel):
    return load_document(DOCS / rel, DOCS)


def test_readme_is_not_a_document():
    assert load_document(DOCS / "README.md", DOCS) is None


def test_front_matter_and_expiry():
    d = _doc("boost/promo-summer-2025.md")
    assert d.brand == "boost" and d.doc_type == "policy"
    assert str(d.effective_to) == "2025-09-30"
    assert d.doc_id == "boost/promo-summer-2025"


def test_tables_are_not_split():
    # Tiny child size forces splitting everywhere a split is allowed.
    for rel in ["boost/plans.md", "boost/taxes-fees.md", "dish/equipment-returns.md"]:
        chunks = chunk_document(_doc(rel), ChunkConfig(child_tokens=20, parent_tokens=40))
        tables = [c for c in chunks if "| ---" in c.text and c.kind == "child"]
        assert tables, rel
        for c in tables:
            lines = [ln for ln in c.text.splitlines() if ln.startswith("|")]
            src = _doc(rel).raw
            block = "\n".join(lines)
            assert block in src  # whole contiguous table
            assert sum(ln.startswith("| ---") for ln in lines) == 1  # one table header


def test_step_lists_are_not_split():
    for rel in ["boost/activation.md", "dish/troubleshooting.md", "boost/billing-disputes.md"]:
        chunks = chunk_document(_doc(rel), ChunkConfig(child_tokens=20, parent_tokens=40))
        steps = [c for c in chunks if "1. " in c.text]
        assert steps, rel
        for c in steps:
            nums = [ln.split(".")[0] for ln in c.text.splitlines() if ln[:1].isdigit()]
            assert nums == [str(i) for i in range(1, len(nums) + 1)]
            assert len(nums) >= 5


def test_procedure_kept_whole():
    chunks = chunk_document(_doc("boost/activation.md"))
    assert len(chunks) == 1 and chunks[0].kind == "whole"


def test_faq_one_chunk_per_pair():
    d = _doc("boost/billing-faq.md")
    questions = d.raw.count("\n### ")
    chunks = chunk_document(d)
    assert len(chunks) == questions
    for c in chunks:
        assert c.text.startswith("Q: ") and c.text.count("Q: ") == 1 and "\nA: " in c.text


def test_context_prefix_and_parent_links():
    chunks = chunk_document(_doc("dish/late-fees.md"))
    for c in chunks:
        assert c.context_text.startswith("DISH TV · Late Payment Fees · ")
        if c.kind == "child":
            assert chunks[c.parent_seq].kind == "parent"


@pytest.mark.db
async def test_incremental_ingestion(app_test_db, tmp_path):
    docs = tmp_path / "docs"
    shutil.copytree(DOCS, docs)

    first = await ingest_dir(docs, conninfo=app_test_db)
    assert first.added == 40 and not first.errors
    with psycopg.connect(app_test_db) as c:
        n, missing = c.execute(
            "SELECT count(*), count(*) FILTER (WHERE kind <> 'parent' AND embedding IS NULL) "
            "FROM chunks WHERE status = 'active'"
        ).fetchone()
    assert n >= 200 and missing == 0

    calls = EMBED_STATS["calls"]
    second = await ingest_dir(docs, conninfo=app_test_db)
    assert second.skipped == 40 and second.chunks_embedded == 0
    assert EMBED_STATS["calls"] == calls  # zero embedding calls

    # Edit one paragraph in one doc.
    p = docs / "dish" / "late-fees.md"
    p.write_text(p.read_text().replace("at least 2 years", "at least 3 years"))
    third = await ingest_dir(docs, conninfo=app_test_db)
    assert third.updated == 1 and third.skipped == 39
    assert third.chunks_embedded == 1  # only the edited section's child
    assert third.chunks_reused >= 1
    with psycopg.connect(app_test_db) as c:
        rows = c.execute(
            "SELECT version, status FROM documents WHERE doc_id = 'dish/late-fees' ORDER BY version"
        ).fetchall()
        assert rows == [(1, "superseded"), (2, "active")]
        assert (
            c.execute(
                "SELECT count(*) FROM chunks WHERE doc_id = 'dish/late-fees' "
                "AND doc_version = 1 AND status <> 'superseded'"
            ).fetchone()[0]
            == 0
        )

    # Remove a doc -> retired.
    (docs / "dish" / "vacation-hold.md").unlink()
    fourth = await ingest_dir(docs, conninfo=app_test_db)
    assert fourth.retired == 1
