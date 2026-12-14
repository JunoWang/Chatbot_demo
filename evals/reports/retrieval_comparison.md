# Retrieval eval: chunk size × search mode

Embedding model: `local/hash` · golden cases: 42 · generated 2026-12-13 by `evals/retrieval_eval.py --compare`

| Chunking | Mode | Recall@5 | MRR | Filter violations | No-result acc. | Answerable confident | p50 ms | p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| child 120 / parent 400 | vector | 0.944 | 0.829 | 0.00% | 0.50 | 0.92 | 0.32 | 0.6 |
| child 120 / parent 400 | fts | 0.972 | 0.903 | 0.00% | 1.00 | 0.83 | 0.38 | 0.56 |
| child 120 / parent 400 | hybrid | 1.000 | 0.868 | 0.00% | 0.50 | 0.92 | 0.55 | 0.74 |
| child 250 / parent 800 | vector | 0.944 | 0.829 | 0.00% | 0.50 | 0.92 | 0.3 | 0.54 |
| child 250 / parent 800 | fts | 0.972 | 0.903 | 0.00% | 1.00 | 0.83 | 0.37 | 0.57 |
| child 250 / parent 800 | hybrid | 1.000 | 0.868 | 0.00% | 0.50 | 0.92 | 0.55 | 0.76 |
| child 500 / parent 1500 | vector | 0.944 | 0.829 | 0.00% | 0.50 | 0.92 | 0.3 | 0.53 |
| child 500 / parent 1500 | fts | 0.972 | 0.903 | 0.00% | 1.00 | 0.83 | 0.38 | 0.57 |
| child 500 / parent 1500 | hybrid | 1.000 | 0.868 | 0.00% | 0.50 | 0.92 | 0.55 | 0.75 |

**Chosen:** hybrid search (Recall@5 1.000, MRR 0.868); best mode(s): hybrid. Chunk size made no difference (child 120 / parent 400, child 250 / parent 800, child 500 / parent 1500 tie): most sections are shorter than the smallest child size, so chunks barely change. Keeping the default (child 250 / parent 800).

> These numbers use the offline `local/hash` embedder (word overlap, no semantics), because no embedding API key is configured yet. Re-run with a real embedding model before relying on the vector or hybrid figures.

Latency is the retrieval SQL only, excluding the query embedding call.
Recall@5 and MRR ignore the confidence cutoff. No-result accuracy is the share of uncovered topics below the cutoff; answerable confident is the share of answerable questions above it. Neither applies to full-text-only search, which has no similarity score.

Confidence cutoff: 0.25 (top cosine similarity).

## Misses for the best configuration

- `n01` (boost) Do you offer a discount for military veterans? — top: ['boost/promotions :: Promotion and Discount Rules > How monthly discounts work', 'boost/promotions :: Promotion and Discount Rules > Stacking'] sim=0.4720184803009033
- `n02` (dish) Is there a veterans discount on TV packages? — top: ['dish/plan-changes :: Package Changes and Proration > Promotions', 'dish/plans :: DISH TV Packages > Add-ons'] sim=0.37194180488586426
