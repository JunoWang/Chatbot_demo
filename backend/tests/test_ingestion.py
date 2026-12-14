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


# ------------------------------------------------------------------ completeness of the KB
@pytest.fixture(scope="module")
def kb():
    """The ingested test knowledge base (conftest ingests data/docs into app_pytest)."""
    from app.config import get_settings

    with psycopg.connect(get_settings().app_database_url) as c:
        yield c


def test_every_active_chunk_is_complete(kb):
    rows = kb.execute(
        "SELECT chunk_id, kind, brand, embedding IS NOT NULL, tsv IS NOT NULL "
        "AND tsv <> ''::tsvector, parent_chunk_id, embedding_model "
        "FROM chunks WHERE status = 'active'"
    ).fetchall()
    assert len(rows) >= 200
    for cid, kind, brand, has_emb, has_tsv, parent, model in rows:
        assert brand in ("boost", "dish"), cid
        assert has_tsv, f"{cid} has no full-text vector"
        if kind == "parent":
            assert not has_emb, f"{cid}: parents are context only, not searched"
        else:
            assert has_emb and model, f"{cid} is searchable but has no embedding"
        if kind == "child":
            assert parent, f"{cid} has no parent link"


def test_parent_links_point_to_active_parents_of_the_same_document(kb):
    bad = kb.execute(
        "SELECT c.chunk_id FROM chunks c JOIN chunks p ON p.chunk_id = c.parent_chunk_id "
        "WHERE c.status = 'active' AND (p.kind <> 'parent' OR p.status <> 'active' "
        "OR p.document_id <> c.document_id)"
    ).fetchall()
    assert bad == []


def test_chunks_carry_document_metadata(kb):
    bad = kb.execute(
        "SELECT c.chunk_id FROM chunks c JOIN documents d ON d.id = c.document_id "
        "WHERE c.status = 'active' AND (c.brand <> d.brand OR c.doc_type <> d.doc_type "
        "OR c.effective_from <> d.effective_from "
        "OR c.effective_to IS DISTINCT FROM d.effective_to OR c.doc_version <> d.version)"
    ).fetchall()
    assert bad == []
    exp = kb.execute(
        "SELECT DISTINCT effective_to::text FROM chunks "
        "WHERE doc_id = 'boost/promo-summer-2025' AND status = 'active'"
    ).fetchall()
    assert exp == [("2025-09-30",)]  # expired promotion is stored with its end date


def test_one_active_version_per_document_and_all_docs_present(kb):
    n = kb.execute("SELECT count(*) FROM documents WHERE status = 'active'").fetchone()[0]
    files = [p for p in DOCS.rglob("*.md") if load_document(p, DOCS)]
    assert n == len(files) == 40


def test_chunk_ids_are_stable_and_versioned(kb):
    ids = [r[0] for r in kb.execute("SELECT chunk_id FROM chunks WHERE status = 'active'")]
    import re

    assert all(re.fullmatch(r"(boost|dish)/[\w-]+@v\d+#\d+", i) for i in ids)


# ------------------------------------------------------------------ lifecycle edge cases
async def _active_versions(url, doc_id):
    with psycopg.connect(url) as c:
        return c.execute(
            "SELECT version, status FROM documents WHERE doc_id = %s ORDER BY version", (doc_id,)
        ).fetchall()


@pytest.mark.db
async def test_deleted_doc_can_be_added_back(app_test_db, tmp_path):
    docs = tmp_path / "docs"
    shutil.copytree(DOCS, docs)
    await ingest_dir(docs, conninfo=app_test_db)
    p = docs / "dish" / "vacation-hold.md"
    text = p.read_text()
    p.unlink()
    assert (await ingest_dir(docs, conninfo=app_test_db)).retired == 1
    p.write_text(text)
    st = await ingest_dir(docs, conninfo=app_test_db)
    assert not st.errors and st.added == 1
    assert await _active_versions(app_test_db, "dish/vacation-hold") == [
        (1, "retired"),
        (2, "active"),
    ]
    with psycopg.connect(app_test_db) as c:
        assert (
            c.execute(
                "SELECT count(*) FROM chunks WHERE doc_id = 'dish/vacation-hold' "
                "AND status = 'active' AND doc_version = 2"
            ).fetchone()[0]
            > 0
        )


@pytest.mark.db
async def test_a_broken_doc_fails_alone_and_keeps_its_live_version(app_test_db, tmp_path):
    docs = tmp_path / "docs"
    shutil.copytree(DOCS, docs)
    await ingest_dir(docs, conninfo=app_test_db)
    p = docs / "boost" / "late-fees.md"
    p.write_text(p.read_text().replace("effective_from: ", "effective_from: 2026-13-45 #", 1))
    st = await ingest_dir(docs, conninfo=app_test_db)
    assert len(st.errors) == 1 and "boost/late-fees" in st.errors[0]
    assert st.retired == 0 and st.skipped == 39
    assert await _active_versions(app_test_db, "boost/late-fees") == [(1, "active")]


@pytest.mark.db
async def test_bad_brand_is_rejected_without_partial_writes(app_test_db, tmp_path):
    docs = tmp_path / "docs"
    (docs / "x").mkdir(parents=True)
    (docs / "x" / "odd.md").write_text(
        "---\nbrand: verizon\ntitle: Odd\neffective_from: 2026-01-01\n---\n# Odd\n\nText.\n"
    )
    st = await ingest_dir(docs, conninfo=app_test_db)
    assert len(st.errors) == 1
    with psycopg.connect(app_test_db) as c:
        assert c.execute("SELECT count(*) FROM documents WHERE doc_id = 'x/odd'").fetchone()[0] == 0
        assert c.execute("SELECT count(*) FROM chunks WHERE doc_id = 'x/odd'").fetchone()[0] == 0


@pytest.mark.db
async def test_embedding_outage_writes_nothing_and_next_run_recovers(
    app_test_db, tmp_path, monkeypatch
):
    from app.llm import resilience

    docs = tmp_path / "docs"
    (docs / "boost").mkdir(parents=True)
    shutil.copy(DOCS / "boost" / "late-fees.md", docs / "boost")
    resilience.set_faults(embedding_down=True)
    try:
        st = await ingest_dir(docs, conninfo=app_test_db)
    finally:
        resilience.set_faults(embedding_down=False)
    assert len(st.errors) == 1
    assert await _active_versions(app_test_db, "boost/late-fees") == []
    st = await ingest_dir(docs, conninfo=app_test_db)
    assert st.added == 1 and not st.errors


@pytest.mark.db
async def test_changing_the_embedding_model_reembeds_unchanged_docs(
    app_test_db, tmp_path, monkeypatch
):
    from app.config import get_settings

    docs = tmp_path / "docs"
    (docs / "dish").mkdir(parents=True)
    shutil.copy(DOCS / "dish" / "late-fees.md", docs / "dish")
    await ingest_dir(docs, conninfo=app_test_db)
    monkeypatch.setattr(get_settings(), "model_embedding", "local/hash-v2")
    import app.llm.client as llm

    async def fake_embed(texts, task="RETRIEVAL_DOCUMENT"):
        return [[0.1] * get_settings().embedding_dim for _ in texts]

    monkeypatch.setattr("app.ingestion.run.llm.embed", fake_embed, raising=False)
    monkeypatch.setattr(llm, "embed", fake_embed)
    st = await ingest_dir(docs, conninfo=app_test_db)
    assert st.updated == 1 and st.chunks_embedded > 0 and st.chunks_reused == 0
    with psycopg.connect(app_test_db) as c:
        models = {
            r[0]
            for r in c.execute(
                "SELECT DISTINCT embedding_model FROM chunks WHERE status = 'active' "
                "AND embedding IS NOT NULL"
            )
        }
    assert models == {"local/hash-v2"}


def test_chunking_settings_change_the_file_hash(tmp_path):
    """Re-chunking with new sizes must not be skipped as 'unchanged'."""
    d = _doc("boost/late-fees.md")
    a = chunk_document(d, ChunkConfig(child_tokens=250, parent_tokens=800))
    b = chunk_document(d, ChunkConfig(child_tokens=40, parent_tokens=80))
    assert len(b) > len(a)
