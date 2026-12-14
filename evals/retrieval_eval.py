"""Retrieval eval: Recall@5, MRR, filter violations, no-result accuracy, latency.

    python evals/retrieval_eval.py                 # evaluate the current app DB, hybrid
    python evals/retrieval_eval.py --compare       # 3 chunk sizes x 3 modes -> report

Golden cases (evals/golden/retrieval.jsonl):
  expect = [{doc_id, section?}, ...]  any one hit in top 5 counts as recalled
  expect = []                         topic not covered -> must be "no confident result"
  expect = null                       only checked for filter violations (expired promos)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

import psycopg  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.ingestion.chunker import ChunkConfig  # noqa: E402
from app.ingestion.run import ingest_dir  # noqa: E402
from app.tools import retrieval  # noqa: E402

GOLDEN = REPO / "evals" / "golden" / "retrieval.jsonl"
REPORTS = REPO / "evals" / "reports"


def load_golden() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]


def _hit(p, exp: dict) -> bool:
    return p.doc_id == exp["doc_id"] and (
        "section" not in exp or exp["section"].lower() in (p.section_path + " " + p.text).lower()
    )


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


async def evaluate(
    mode: str = "hybrid", conninfo: str | None = None, *, k: int = 5, threshold: float | None = None
) -> dict:
    conninfo = conninfo or get_settings().app_database_url
    today = date.today()
    cases = load_golden()
    with psycopg.connect(conninfo) as c:
        docs = {
            (r[0], r[1]): r[2:]
            for r in c.execute(
                "SELECT doc_id, version, brand, status, effective_from, effective_to FROM documents"
            )
        }
    # Warm up the connection and query cache so latency reflects steady state.
    await retrieval.search("warm up", "boost", mode=mode, conninfo=conninfo)

    recall, rr, latencies, rows = [], [], [], []
    violations = total_passages = 0
    neg_ok, neg_n, sims_pos, sims_neg = 0, 0, [], []
    pos_confident: list[bool] = []
    for case in cases:
        res = await retrieval.search(
            case["question"], case["brand"], top_k=k, mode=mode, conninfo=conninfo, gate=False
        )
        thr = get_settings().retrieval_min_similarity if threshold is None else threshold
        if mode == "fts":  # keyword-only confidence = query-term coverage (see retrieval.py)
            confident = res.confident
        else:
            confident = bool(res.passages) and (
                res.top_similarity is not None and res.top_similarity >= thr
            )
        latencies.append(res.latency_ms)
        passages = res.passages
        raw = res
        for p in passages:
            total_passages += 1
            brand, status, efrom, eto = docs[(p.doc_id, p.doc_version)]
            if (
                brand != case["brand"]
                or status != "active"
                or efrom > today
                or (eto is not None and eto < today)
            ):
                violations += 1
        exp = case["expect"]
        row = {
            "id": case["id"],
            "question": case["question"],
            "brand": case["brand"],
            "top": [f"{p.doc_id} :: {p.section_path}" for p in passages],
            "top_similarity": raw.top_similarity,
            "confident": confident,
        }
        if exp is None:
            pass
        elif exp == []:
            neg_n += 1
            neg_ok += not confident
            if raw.top_similarity is not None:
                sims_neg.append(raw.top_similarity)
            row["ok"] = not confident
        else:
            rank = next(
                (i + 1 for i, p in enumerate(passages) if any(_hit(p, e) for e in exp)), None
            )
            ok = rank is not None
            pos_confident.append(confident)
            recall.append(1.0 if ok else 0.0)
            rr.append(1.0 / rank if ok else 0.0)
            if raw.top_similarity is not None:
                sims_pos.append(raw.top_similarity)
            row.update(rank=rank, ok=ok)
        rows.append(row)

    return {
        "mode": mode,
        "cases": len(cases),
        "recall_at_5": round(statistics.mean(recall), 3),
        "mrr": round(statistics.mean(rr), 3),
        "filter_violation_rate": round(violations / max(1, total_passages), 4),
        "no_result_accuracy": round(neg_ok / max(1, neg_n), 3),
        # share of answerable questions that clear the confidence cutoff
        "answerable_confident_rate": round(statistics.mean(pos_confident), 3),
        "latency_p50_ms": round(_pct(latencies, 0.5), 2),
        "latency_p95_ms": round(_pct(latencies, 0.95), 2),
        "min_positive_similarity": round(min(sims_pos), 3) if sims_pos else None,
        "max_negative_similarity": round(max(sims_neg), 3) if sims_neg else None,
        "rows": rows,
    }


def _scratch_db(name: str) -> str:
    s = get_settings()
    url = urlunsplit(urlsplit(s.app_database_url)._replace(path=f"/{name}"))
    with psycopg.connect(s.database_url, autocommit=True) as c:
        c.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        c.execute(f"CREATE DATABASE {name}")
    env = {**os.environ, "APP_DATABASE_URL": url, "PYTHONPATH": str(REPO / "backend")}
    subprocess.run(
        ["alembic", "-c", "backend/app/db/alembic.ini", "-n", "app", "upgrade", "head"],
        cwd=REPO,
        env=env,
        check=True,
        capture_output=True,
    )
    return url


SIZES = [(120, 400), (250, 800), (500, 1500)]
MODES = ["vector", "fts", "hybrid"]


async def compare() -> list[dict]:
    results = []
    for child, parent in SIZES:
        url = _scratch_db(f"app_eval_{child}")
        await ingest_dir(REPO / "data" / "docs", ChunkConfig(child, parent), conninfo=url)
        for mode in MODES:
            r = await evaluate(mode, url)
            r["chunking"] = f"child {child} / parent {parent}"
            results.append(r)
            print(
                f"{r['chunking']:26s} {mode:7s} R@5={r['recall_at_5']:.3f} "
                f"MRR={r['mrr']:.3f} viol={r['filter_violation_rate']} "
                f"p95={r['latency_p95_ms']}ms"
            )
        retrieval._POOL.pop(url, None)
    return results


def write_report(results: list[dict], path: Path) -> None:
    m = get_settings().model_embedding
    lines = [
        "# Retrieval eval: chunk size × search mode",
        "",
        f"Embedding model: `{m}` · golden cases: {results[0]['cases']} · "
        f"generated {date.today()} by `evals/retrieval_eval.py --compare`",
        "",
        "| Chunking | Mode | Recall@5 | MRR | Filter violations | No-result acc. "
        "| Answerable confident | p50 ms | p95 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        nr = "n/a" if r["no_result_accuracy"] is None else f"{r['no_result_accuracy']:.2f}"
        ac = (
            "n/a"
            if r["answerable_confident_rate"] is None
            else f"{r['answerable_confident_rate']:.2f}"
        )
        lines.append(
            f"| {r['chunking']} | {r['mode']} | {r['recall_at_5']:.3f} | {r['mrr']:.3f} "
            f"| {r['filter_violation_rate']:.2%} | {nr} | {ac} | {r['latency_p50_ms']} "
            f"| {r['latency_p95_ms']} |"
        )
    key = lambda r: (r["recall_at_5"], r["mrr"])  # noqa: E731
    top = max(key(r) for r in results)
    best_rows = [r for r in results if key(r) == top]
    best_modes = sorted({r["mode"] for r in best_rows})
    best_sizes = [r["chunking"] for r in best_rows]
    default = "child 250 / parent 800"
    best = next((r for r in best_rows if r["chunking"] == default), best_rows[0])
    if len(set(best_sizes)) > 1:
        size_note = (
            f"Chunk size made no difference ({', '.join(best_sizes)} tie): most "
            "sections are shorter than the smallest child size, so chunks barely "
            f"change. Keeping the default ({default})."
        )
    else:
        size_note = f"Chosen chunk size: {best_sizes[0]}."
    lines += [
        "",
        f"**Chosen:** {best['mode']} search "
        f"(Recall@5 {best['recall_at_5']:.3f}, MRR {best['mrr']:.3f}); best mode(s): "
        f"{', '.join(best_modes)}. {size_note}",
        "",
    ]
    if m.startswith("local/"):
        lines += [
            "> These numbers use the offline `local/hash` embedder (word overlap, no "
            "semantics), because no embedding API key is configured yet. Re-run with a "
            "real embedding model before relying on the vector or hybrid figures.",
            "",
        ]
    lines += [
        "Latency is the retrieval SQL only, excluding the query embedding call.",
        "Recall@5 and MRR ignore the confidence cutoff. No-result accuracy is the share "
        "of uncovered topics below the cutoff; answerable confident is the share of "
        "answerable questions above it. Neither applies to full-text-only search, "
        "which has no similarity score.",
        "",
        f"Confidence cutoff: {get_settings().retrieval_min_similarity} (top cosine similarity).",
        "",
    ]
    misses = [row for row in best["rows"] if row.get("ok") is False]
    if misses:
        lines += ["## Misses for the best configuration", ""]
        for row in misses:
            lines.append(
                f"- `{row['id']}` ({row['brand']}) {row['question']} — top: "
                f"{row['top'][:2]} sim={row['top_similarity']}"
            )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--mode", default="hybrid")
    args = ap.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)
    if args.compare:
        results = asyncio.run(compare())
        write_report(results, REPORTS / "retrieval_comparison.md")
        (REPORTS / "retrieval_comparison.json").write_text(
            json.dumps(results, indent=2, default=str)
        )
        print(f"wrote {REPORTS / 'retrieval_comparison.md'}")
    else:
        r = asyncio.run(evaluate(args.mode))
        print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=2))
        for row in r["rows"]:
            if row.get("ok") is False:
                print("MISS", row["id"], row["question"], row["top"][:2], row["top_similarity"])


if __name__ == "__main__":
    main()
