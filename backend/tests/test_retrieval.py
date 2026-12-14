"""Component 3: hybrid retrieval with brand/expiry filters, parent expansion, confidence."""

import pytest

from app.config import get_settings
from app.llm import client as llm
from app.tools import retrieval

pytestmark = pytest.mark.db

LOCAL_EMBED = get_settings().model_embedding.startswith("local/")


@pytest.fixture(scope="module", autouse=True)
def _kb():
    import psycopg

    with psycopg.connect(get_settings().app_database_url) as c:
        if not c.execute("SELECT count(*) FROM chunks WHERE status='active'").fetchone()[0]:
            pytest.skip("knowledge base not ingested (make seed)")


@pytest.mark.parametrize("mode", ["hybrid", "vector", "fts"])
async def test_brand_filter(mode):
    for brand in ("boost", "dish"):
        res = await retrieval.search("late fee waive refund cancel", brand, mode=mode, gate=False)
        assert res.passages
        assert {p.brand for p in res.passages} == {brand}


async def test_expired_policy_never_returned():
    res = await retrieval.search("Summer 2025 double data promotion bonus", "boost", gate=False)
    assert all(p.doc_id != "boost/promo-summer-2025" for p in res.passages)
    res = await retrieval.search("free premium movie channels prepaid card", "dish", gate=False)
    assert all(p.doc_id != "dish/promo-free-premium-2025" for p in res.passages)


async def test_brand_specific_answer():
    boost = await retrieval.search("How much is the late fee?", "boost")
    dish = await retrieval.search("How much is the late fee?", "dish")
    boost_text = " ".join(p.text for p in boost.passages)
    dish_text = " ".join(p.text for p in dish.passages)
    assert "$5.00 late payment fee" in boost_text and "$10.00 late payment fee" not in boost_text
    assert "$10.00 late payment fee" in dish_text and "$5.00 late payment fee" not in dish_text


async def test_return_shape_and_parent_dedupe():
    res = await retrieval.search("charged twice duplicate payment refund", "boost", top_k=5)
    assert res.confident and 0 < len(res.passages) <= 5
    p = res.passages[0]
    assert p.chunk_id.startswith(p.doc_id + "@v")
    assert p.title and p.section_path and p.text and p.doc_version >= 1 and p.score > 0
    assert len({x.parent_id for x in res.passages}) == len(res.passages)


async def test_latency_under_50ms():
    q = await retrieval.embed_query("What is the receiver rental charge?")
    times = []
    for _ in range(30):
        r = retrieval.search_sync("What is the receiver rental charge?", "dish", q)
        times.append(r.latency_ms)
    times.sort()
    assert times[int(0.95 * (len(times) - 1))] <= 50


async def test_query_embedding_cache():
    before = llm.EMBED_STATS["calls"]
    await retrieval.search("unique cache probe question about receivers", "dish")
    await retrieval.search("unique cache probe question about receivers", "dish")
    assert llm.EMBED_STATS["calls"] == before + 1


async def test_embedding_down_falls_back_to_fts(monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("embedding outage")

    monkeypatch.setattr(retrieval, "embed_query", boom)
    res = await retrieval.search("receiver rental charge", "dish")
    assert res.mode == "fts" and res.passages


async def test_no_match_returns_no_confident_result():
    res = await retrieval.search("qwxz plorb fnord", "boost")
    assert not res.confident and res.passages == []


@pytest.mark.xfail(
    LOCAL_EMBED,
    strict=False,
    reason="local/hash embedder matches the word 'discount'; needs a real model",
)
async def test_uncovered_topic_no_confident_result():
    res = await retrieval.search("Do you offer a discount for military veterans?", "boost")
    assert not res.confident


# ------------------------------------------------------------------ acceptance on the golden set
def _eval():
    import sys

    from .conftest import REPO

    sys.path.insert(0, str(REPO))
    from evals import retrieval_eval

    return retrieval_eval


@pytest.mark.parametrize("mode", ["hybrid", "vector", "fts"])
async def test_golden_set_has_no_filter_violations(mode):
    r = await _eval().evaluate(mode)
    assert r["filter_violation_rate"] == 0.0


async def test_golden_set_recall_meets_target():
    r = await _eval().evaluate("hybrid")
    assert r["cases"] >= 35
    assert r["recall_at_5"] >= 0.90
    assert r["latency_p95_ms"] <= 50


def test_comparison_report_shows_hybrid_against_each_mode():
    from .conftest import REPO

    md = (REPO / "evals" / "reports" / "retrieval_comparison.md").read_text()
    for mode in ("| vector |", "| fts |", "| hybrid |"):
        assert md.count(mode) == 3, f"{mode} should appear once per chunk size"


# ------------------------------------------------------------------ filters follow the date
async def test_date_filter_uses_today():
    from datetime import date

    q = "Summer 2025 double data promotion bonus"
    during = await retrieval.search(q, "boost", today=date(2025, 7, 15), gate=False, mode="fts")
    after = await retrieval.search(q, "boost", today=date(2026, 12, 13), gate=False, mode="fts")
    assert "boost/promo-summer-2025" in {p.doc_id for p in during.passages}
    assert "boost/promo-summer-2025" not in {p.doc_id for p in after.passages}


async def test_nothing_before_a_policy_takes_effect():
    from datetime import date

    res = await retrieval.search(
        "late fee waive refund", "boost", today=date(1999, 1, 1), gate=False, mode="fts"
    )
    assert res.passages == []


@pytest.mark.parametrize("brand", ["verizon", "", "boost' OR '1'='1"])
async def test_unknown_brand_returns_nothing(brand):
    res = await retrieval.search("late fee", brand, gate=False)
    assert res.passages == [] and not res.confident


async def test_superseded_and_retired_versions_are_never_returned(app_test_db, tmp_path):
    import shutil

    from app.ingestion.run import ingest_dir

    from .conftest import REPO

    docs = tmp_path / "docs"
    (docs / "dish").mkdir(parents=True)
    for name in ("late-fees.md", "refunds.md"):
        shutil.copy(REPO / "data" / "docs" / "dish" / name, docs / "dish")
    await ingest_dir(docs, conninfo=app_test_db)
    p = docs / "dish" / "late-fees.md"
    p.write_text(p.read_text().replace("$10.00 late payment fee", "$12.00 late payment fee"))
    (docs / "dish" / "refunds.md").unlink()
    await ingest_dir(docs, conninfo=app_test_db)

    res = await retrieval.search(
        "late payment fee amount refund duplicate",
        "dish",
        conninfo=app_test_db,
        gate=False,
        mode="fts",
    )
    assert res.passages
    assert all(x.doc_id == "dish/late-fees" and x.doc_version == 2 for x in res.passages)
    text = " ".join(x.text for x in res.passages)
    assert "$12.00" in text and "$10.00 late payment fee" not in text


# ------------------------------------------------------------------ ranking and shape
@pytest.mark.parametrize("k", [1, 3, 5])
async def test_top_k_and_score_order(k):
    res = await retrieval.search("late fee waive payment due date", "boost", top_k=k, gate=False)
    assert len(res.passages) == k
    scores = [p.score for p in res.passages]
    assert scores == sorted(scores, reverse=True)
    assert all(0 < s <= 2 / (retrieval.RRF_K + 1) + 1e-9 for s in scores)


async def test_child_match_expands_to_parent_text():
    import psycopg

    res = await retrieval.search("charged twice duplicate payment refund", "boost", gate=False)
    with psycopg.connect(get_settings().app_database_url) as c:
        for p in res.passages:
            kind, child_text, parent = c.execute(
                "SELECT kind, text, parent_chunk_id FROM chunks WHERE chunk_id = %s", (p.chunk_id,)
            ).fetchone()
            if kind == "child":
                assert p.parent_id == parent and len(p.text) >= len(child_text)
            else:
                assert p.parent_id == p.chunk_id and p.text == child_text


async def test_hybrid_scores_combine_both_signals():
    res = await retrieval.search("receiver rental charge per month", "dish", gate=False)
    single = 1 / (retrieval.RRF_K + 1)
    assert res.passages[0].score > single  # found by both vector and full text


# ------------------------------------------------------------------ cache
async def test_query_cache_expires(monkeypatch):
    calls = llm.EMBED_STATS["calls"]
    q = "cache expiry probe about satellite dishes"
    await retrieval.embed_query(q)
    real = retrieval.time.monotonic
    monkeypatch.setattr(retrieval.time, "monotonic", lambda: real() + retrieval.CACHE_TTL_S + 1)
    await retrieval.embed_query(q)
    assert llm.EMBED_STATS["calls"] == calls + 2


async def test_query_cache_is_keyed_by_embedding_model(monkeypatch):
    """After an embedding-model switch, cached vectors from the old model must not be used."""
    q = "cache model probe about autopay"
    await retrieval.embed_query(q)
    calls = llm.EMBED_STATS["calls"]
    await retrieval.embed_query(q)
    assert llm.EMBED_STATS["calls"] == calls  # same model: cache hit
    monkeypatch.setattr(get_settings(), "model_embedding", "local/hash-v2")
    await retrieval.embed_query(q)
    assert llm.EMBED_STATS["calls"] == calls + 1  # new model: miss


# ------------------------------------------------------------------ hostile and odd input
@pytest.mark.parametrize(
    "q",
    [
        "",
        "   ",
        "?!",
        "'; DROP TABLE chunks; --",
        "late & fee | (waive) ! :*",
        "frais de retard ¿cuánto es? 遅延料金",
        "late fee " * 500,
    ],
)
async def test_odd_queries_do_not_error(q):
    res = await retrieval.search(q, "boost")
    assert isinstance(res.passages, list)
    import psycopg

    with psycopg.connect(get_settings().app_database_url) as c:
        assert c.execute("SELECT count(*) FROM chunks").fetchone()[0] > 0


def test_tsquery_text_is_safe_and_deduplicated():
    assert retrieval.to_tsquery_text("The late, LATE fee!") == "late | fee"
    assert retrieval.to_tsquery_text("") == "zzzznomatch"
    # tsquery operators and quotes are stripped; only plain words joined by OR remain
    t = retrieval.to_tsquery_text("fee' & waive | !refund :* (credit)")
    assert t == "fee | waive | refund | credit"


# ------------------------------------------------------------------ concurrency and timeouts
async def test_concurrent_searches_keep_brands_apart():
    import asyncio

    qs = [("How much is the late fee?", b) for b in ("boost", "dish")] * 15
    results = await asyncio.gather(*(retrieval.search(q, b, gate=False) for q, b in qs))
    for (_, b), r in zip(qs, results, strict=True):
        assert r.passages and {p.brand for p in r.passages} == {b}


async def test_retrieval_timeout_is_enforced(monkeypatch):
    import asyncio

    monkeypatch.setattr(get_settings(), "timeout_retrieval_s", 1e-6)
    with pytest.raises(asyncio.TimeoutError):
        await retrieval.search("receiver rental charge", "dish")


# ------------------------------------------------------------------ keyword-only confidence
@pytest.mark.parametrize(
    "q",
    [
        "Do you offer a discount for military veterans?",
        "Do you sell home security cameras?",
        "Is there a student discount?",
    ],
)
async def test_keyword_only_mode_rejects_uncovered_topics(q):
    """During an embedding outage a single shared word must not make a result 'confident'."""
    res = await retrieval.search(q, "boost", mode="fts")
    assert not res.confident and res.passages == []


@pytest.mark.parametrize(
    "q,brand,doc",
    [
        ("How much is the late fee if I pay after the due date?", "boost", "boost/late-fees"),
        ("What is the receiver rental charge?", "dish", "dish/billing-faq"),
        ("Is there an early termination fee if I cancel?", "boost", "boost/early-termination"),
    ],
)
async def test_keyword_only_mode_still_answers_covered_topics(q, brand, doc):
    res = await retrieval.search(q, brand, mode="fts")
    assert res.confident and doc in {p.doc_id for p in res.passages}


def test_term_coverage_ignores_words_without_lexemes():
    import psycopg

    with psycopg.connect(get_settings().app_database_url) as c:
        cid = c.execute(
            "SELECT chunk_id FROM chunks WHERE doc_id = 'boost/late-fees' "
            "AND status = 'active' AND text LIKE '%%$5.00 late payment fee%%' "
            "AND kind <> 'parent' LIMIT 1"
        ).fetchone()[0]
    assert retrieval.term_coverage("late fee", cid) == 1.0
    assert retrieval.term_coverage("", cid) == 0.0
