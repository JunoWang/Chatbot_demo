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
