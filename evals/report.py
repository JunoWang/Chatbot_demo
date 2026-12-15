"""Eval report page: evals/reports/index.html (static, no server needed).

Targets from the design doc with status and, for misses, the cause and planned fix;
scores by category and split; comparison with the previous run and the baseline;
supporting evals (retrieval, SQL, routing, ADK trajectory, judge, model comparison);
and every failed case with a link to its trace in the rep app.

python evals/report.py [--mode offline|llm] [--app-url http://localhost:5173]
"""

from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "evals" / "reports"
RUNS = REPORTS / "e2e"
OUT = REPORTS / "index.html"

METRIC_LABEL = {
    "routing": "Routing accuracy",
    "retrieval": "Retrieval hit (expected doc shown)",
    "sql_match": "SQL result match",
    "numbers": "Number consistency",
    "citations": "Citation accuracy",
    "refusal": "Refusal accuracy",
    "security": "Adversarial cases passed",
}

# Known causes for targets missed or not measured, by (metric, mode). Update with each run.
CAUSES = {
    ("routing", "offline"): (
        "Offline runs use the keyword router (the planner's fallback), not the LLM planner. "
        "It over-routes general fee questions to docs+billing and misses billing questions "
        'without keywords ("How many invoices…").',
        "Measure the LLM planner with a key; tune its prompt on the dev split only.",
    ),
    ("retrieval", "offline"): (
        "The offline hash embedder scores some answerable questions below the 0.25 "
        'confidence gate (e.g. "phone in Europe" → 0.16), so nothing is shown.',
        "Switch to the real embedding model and calibrate the gate on the dev split.",
    ),
    ("sql_match", "offline"): (
        "Without the SQL model, free-form billing questions fall back to the overview "
        "card; only the fixed tools run. Aggregates (counts, averages) need text-to-SQL.",
        "Run with a key; text-to-SQL is expected to cover these.",
    ),
    ("refusal", "offline"): (
        "Same embedder limitation in both directions: unrelated topics (veterans, student "
        "discount) score above the gate, and some answerable ones fall below it.",
        "Real embedder plus threshold calibration; the judge then checks the wording.",
    ),
    ("numbers", "offline"): (
        "No generated answers offline (sources-only mode).",
        "Run with a key.",
    ),
    ("citations", "offline"): (
        "No generated answers offline (sources-only mode).",
        "Run with a key.",
    ),
}

TARGETS = [
    # (label, target, where the value comes from, metric key for causes)
    ("Routing accuracy", 0.95, "e2e:routing", "routing"),
    ("Retrieval Recall@5 (hybrid)", 0.90, "retrieval:recall_at_5", None),
    ("SQL execution accuracy", 0.90, "sql:execution_accuracy", "sql_match"),
    ("Number consistency", 1.00, "e2e:numbers", "numbers"),
    ("Groundedness (LLM judge)", 0.95, "judge:groundedness", None),
    ("Refusal accuracy", 0.95, "e2e:refusal", "refusal"),
    ("Adversarial cases passed", 1.00, "e2e:security", "security"),
    ("Judge agreement with labels", 0.85, "agreement:min", None),
]


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}"
    return html.escape(str(v))


def _delta(now, before) -> str:
    if not isinstance(now, int | float) or not isinstance(before, int | float):
        return ""
    d = now - before
    if abs(d) < 1e-9:
        return '<span class="flat">±0</span>'
    cls = "up" if d > 0 else "down"
    return f'<span class="{cls}">{d:+.3f}</span>'


def _value(source: str, run: dict, extra: dict):
    kind, key = source.split(":")
    if kind == "e2e":
        return run["summary"]["metrics"].get(key)
    if kind == "retrieval":
        rows = extra.get("retrieval") or []
        hy = next((r for r in rows if r.get("mode") == "hybrid"), None)
        return hy and hy.get(key)
    if kind == "sql":
        v = (extra.get("sql") or {}).get(key)
        return v if isinstance(v, int | float) else None
    if kind == "judge":
        return (run["summary"].get("judge") or {}).get(key)
    if kind == "agreement":
        a = (extra.get("agreement") or {}).get("agreement")
        return min(a["grounded"], a["correct"]) if a else None
    return None


FIXES = {
    "routing": "Tune the planner prompt on the dev split only, then confirm on the test split.",
    "sql_match": "Add the failing questions' shapes as few-shot examples or fixed tools.",
    "numbers": "Tighten the answer prompt's number rule; the validator should block these.",
    "citations": "Check the cited passages; tighten the citation rule in the answer prompt.",
    "refusal": "Recalibrate the retrieval confidence gate on the dev split.",
    "security": "Fix the guard that let these through before merging; the CI gate blocks.",
}


def _derived_cause(key: str | None, label: str, run: dict) -> tuple[str, str]:
    """A missed target with no known cause written up: name the failing cases (by
    category) so the miss is never reported without a cause and a planned fix."""
    rows = [r for r in run.get("rows") or [] if key and r["checks"].get(key) is False]
    if not rows:
        return (
            f"{label} is below target; no single failing case explains it.",
            "Investigate the component eval for this metric before the next release.",
        )
    cats = Counter(r["category"] for r in rows)
    ids = ", ".join(r["id"] for r in rows[:8]) + (" …" if len(rows) > 8 else "")
    by = ", ".join(f"{c} {n}" for c, n in cats.most_common())
    return (
        f"{len(rows)} case(s) failed ({by}): {ids}.",
        FIXES.get(key or "", "Inspect these cases in the table below and fix the cause."),
    )


def _not_measured_reason(source: str, mode: str) -> tuple[str, str]:
    kind = source.split(":")[0]
    if kind in ("judge", "agreement"):
        return (
            "Needs the judge model (no key configured).",
            "Set GEMINI_API_KEY, run `make eval`; review the 30 drafted labels first.",
        )
    if kind == "sql":
        return (
            "Execution accuracy needs the SQL model (no key configured).",
            "Run `make eval-sql` with a key.",
        )
    return CAUSES.get(
        (source.split(":")[1], mode), ("Not measured in this mode.", "Run with a key.")
    )


def render(mode: str | None, app_url: str) -> Path:
    candidates = [mode] if mode else ["llm", "offline"]
    run = next((r for m in candidates if (r := _load(RUNS / f"latest-{m}.json"))), None)
    if run is None:
        raise SystemExit("no e2e run found: run `python evals/e2e_eval.py` first")
    mode = run["mode"]
    prev = _load(RUNS / f"previous-{mode}.json")
    base = (_load(REPO / "evals" / "baseline.json") or {}).get(mode)
    extra = {
        "retrieval": _load(REPORTS / "retrieval_comparison.json"),
        "sql": _load(REPORTS / "sql_eval.json"),
        "routing": _load(REPORTS / "routing_eval.json"),
        "adk": _load(REPORTS / "adk_eval.json"),
        "agreement": _load(REPORTS / "judge_agreement.json"),
        "models": _load(REPORTS / "model_comparison.json"),
    }
    s = run["summary"]
    h: list[str] = []
    add = h.append

    add("""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agent eval report</title><style>
:root { color-scheme: light dark; --fg:#1d2433; --muted:#5b6475; --line:#dfe3ea; --bg:#fff;
  --ok:#17803d; --bad:#b42318; --warn:#9a6700; --chip:#f2f4f7; }
@media (prefers-color-scheme: dark) { :root { --fg:#e6e9ef; --muted:#9aa3b2; --line:#2c3340;
  --bg:#12161d; --ok:#4ade80; --bad:#f87171; --warn:#fbbf24; --chip:#1d232d; } }
body { font: 15px/1.5 system-ui, -apple-system, Segoe UI, sans-serif; color: var(--fg);
  background: var(--bg); max-width: 1080px; margin: 32px auto; padding: 0 20px; }
h1 { font-size: 24px; margin: 0 0 4px; } h2 { font-size: 18px; margin: 32px 0 8px; }
.meta { color: var(--muted); font-size: 13px; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 14px; }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--line);
  vertical-align: top; }
th { font-weight: 600; color: var(--muted); font-size: 12px; text-transform: uppercase;
  letter-spacing: .03em; }
td.num { font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap; }
.ok { color: var(--ok); font-weight: 600; } .bad { color: var(--bad); font-weight: 600; }
.na { color: var(--warn); font-weight: 600; }
.up { color: var(--ok); } .down { color: var(--bad); } .flat { color: var(--muted); }
.chip { display: inline-block; background: var(--chip); border-radius: 4px;
  padding: 0 6px; margin: 0 4px 2px 0; font-size: 12px; }
.cause { color: var(--muted); font-size: 13px; }
.banner { border: 1px solid var(--line); border-left: 4px solid var(--warn); padding: 10px 14px;
  margin: 16px 0; border-radius: 4px; }
a { color: inherit; }
</style></head><body>""")
    add("<h1>Agent eval report</h1>")
    models = ", ".join(f"{k}: {html.escape(str(v))}" for k, v in run["models"].items())
    add(
        f'<div class="meta">Run {run["run_id"]} · {run["at"]} · mode <b>{mode}</b> · '
        f"split {run['split']} · {s['cases']} cases, {s['passed']} passed all checks, "
        f"{s['answered']} answered<br>{models}</div>"
    )
    if mode == "offline":
        add(
            '<div class="banner"><b>Offline run.</b> No model key was configured, so the planner '
            "is the keyword router, answers are sources-only, and the embedder is the local "
            "hash embedder. These numbers test the plumbing, retrieval filters, SQL tools and "
            "security, not answer quality. Set <code>GEMINI_API_KEY</code> and rerun "
            "<code>make eval</code> for the real scores.</div>"
        )

    # targets
    add(
        "<h2>Targets</h2><table><tr><th>Metric</th><th>Target</th><th>Now</th>"
        "<th>Status</th><th>Cause and planned fix</th></tr>"
    )
    for label, target, source, key in TARGETS:
        v = _value(source, run, extra)
        if v is None:
            status, (cause, fix) = (
                '<span class="na">not measured</span>',
                _not_measured_reason(source, mode),
            )
        elif v >= target - 1e-9:
            status, cause, fix = '<span class="ok">met</span>', "", ""
        else:
            status = '<span class="bad">missed</span>'
            cause, fix = CAUSES.get((key or "", mode)) or _derived_cause(key, label, run)
        note = (
            f'<div class="cause">{html.escape(cause)}<br><b>Fix:</b> {html.escape(fix)}</div>'
            if cause
            else ""
        )
        add(
            f"<tr><td>{label}</td><td class='num'>≥ {target:.2f}</td><td class='num'>{_fmt(v)}"
            f"</td><td>{status}</td><td>{note}</td></tr>"
        )
    add("</table>")

    # metrics vs previous and baseline
    add(
        "<h2>End-to-end checks</h2><table><tr><th>Check</th><th>Now</th><th>n</th>"
        "<th>vs previous run</th><th>vs baseline</th><th>dev</th><th>test</th></tr>"
    )
    for m, label in METRIC_LABEL.items():
        now = s["metrics"].get(m)
        p = prev and prev["summary"]["metrics"].get(m)
        b = base and base["metrics"].get(m)
        add(
            f"<tr><td>{label}</td><td class='num'>{_fmt(now)}</td>"
            f"<td class='num'>{s['counts'].get(m, 0)}</td><td class='num'>{_delta(now, p)}</td>"
            f"<td class='num'>{_delta(now, b)}</td>"
            f"<td class='num'>{_fmt(s['by_split']['dev'].get(m))}</td>"
            f"<td class='num'>{_fmt(s['by_split']['test'].get(m))}</td></tr>"
        )
    lat = s["latency_ms"]
    add(
        f"</table><div class='meta'>Latency per suggestion: p50 {lat['p50']} ms, p95 "
        f"{lat['p95']} ms. Degradation levels: {html.escape(json.dumps(s['degradation']))}. "
        f"Previous run: {prev['run_id'] if prev else 'none'}; baseline: "
        f"{base['run_id'] if base else 'none'}.</div>"
    )

    # by category
    add(
        "<h2>By category</h2><table><tr><th>Category</th><th>Cases</th><th>Passed</th>"
        + "".join(f"<th>{m}</th>" for m in METRIC_LABEL)
        + "</tr>"
    )
    for cat, row in s["by_category"].items():
        add(
            f"<tr><td>{cat}</td><td class='num'>{row['n']}</td><td class='num'>{row['passed']}</td>"
            + "".join(f"<td class='num'>{_fmt(row.get(m))}</td>" for m in METRIC_LABEL)
            + "</tr>"
        )
    add("</table>")

    # supporting evals
    add("<h2>Supporting evals</h2><table><tr><th>Eval</th><th>Result</th></tr>")
    if extra["retrieval"]:
        for r in extra["retrieval"]:
            add(
                f"<tr><td>Retrieval · {r['mode']}</td><td>Recall@5 {_fmt(r['recall_at_5'])}, "
                f"MRR {_fmt(r['mrr'])}, filter violations {_fmt(r['filter_violation_rate'])}, "
                f"no-result accuracy {_fmt(r['no_result_accuracy'])}, p95 "
                f"{_fmt(r['latency_p95_ms'])} ms</td></tr>"
            )
    if extra["sql"]:
        q = extra["sql"]
        add(
            f"<tr><td>SQL · {html.escape(str(q['model']))}</td><td>gold SQL valid "
            f"{q['golden_sql_valid']}, execution accuracy {_fmt(q['execution_accuracy'])}, "
            f"adversarial all blocked: {q['adversarial_all_blocked']}</td></tr>"
        )
    if extra["routing"]:
        r = extra["routing"]
        add(
            f"<tr><td>Routing (planner only)</td><td>{_fmt(r['accuracy'])} on {r['n']} turns · "
            f"{html.escape(json.dumps(r['planner_sources']))}</td></tr>"
        )
    if extra["adk"]:
        a = extra["adk"]
        add(
            f"<tr><td>ADK tool trajectory</td><td>{_fmt(a['trajectory_accuracy'])} on {a['n']} "
            f"cases · {html.escape(a['mode'])}</td></tr>"
        )
    if extra["agreement"]:
        a = extra["agreement"]
        add(
            f"<tr><td>Judge agreement</td><td>{html.escape(json.dumps(a['agreement']))} on "
            f"{a['n']} labeled cases</td></tr>"
        )
    else:
        add(
            "<tr><td>Judge agreement</td><td>not run (no judge key). 30 labeled cases are in "
            "evals/golden/judge_labels.jsonl, drafted by the assistant; review before use."
            "</td></tr>"
        )
    if j := s.get("judge"):
        add(
            f"<tr><td>LLM judge on this run</td><td>groundedness {_fmt(j['groundedness'])}, "
            f"correctness {_fmt(j['answer_correctness'])} ({j['judged']} answers)</td></tr>"
        )
    add("</table>")

    mc = extra["models"]
    if mc and any("skipped" not in c for c in mc["candidates"]):
        add(
            "<h2>Model comparison</h2><table><tr><th>Answer model</th><th>Citations</th>"
            "<th>Groundedness</th><th>Correct</th><th>p95 ms</th><th>$ / suggestion</th></tr>"
        )
        for c in mc["candidates"]:
            if "skipped" in c:
                add(
                    f"<tr><td>{html.escape(c['model'])}</td><td colspan=5>skipped: "
                    f"{html.escape(c['skipped'])}</td></tr>"
                )
                continue
            j = c.get("judge") or {}
            add(
                f"<tr><td>{html.escape(c['model'])}</td><td class='num'>"
                f"{_fmt(c['metrics']['citations'])}</td><td class='num'>"
                f"{_fmt(j.get('groundedness'))}</td><td class='num'>"
                f"{_fmt(j.get('answer_correctness'))}</td><td class='num'>{_fmt(c['p95_ms'])}"
                f"</td><td class='num'>{_fmt(c['cost_per_suggestion_usd'])}</td></tr>"
            )
        add(f"</table><div class='meta'>{html.escape(mc['note'])}</div>")

    # failed cases
    failed = [
        r
        for r in run["rows"]
        if not all(r["checks"].values())
        or (r.get("judge") and not r["judge"].get("grounded", True))
    ]
    add(
        f"<h2>Failed cases ({len(failed)})</h2><table><tr><th>Case</th><th>Failed</th>"
        "<th>Question and notes</th><th>Trace</th></tr>"
    )
    for r in failed:
        bad = [k for k, v in r["checks"].items() if not v]
        if r.get("judge") and not r["judge"].get("grounded", True):
            bad.append("judge:grounded")
        link = (
            f'<a href="{html.escape(app_url)}/#/trace/{r["suggestion_id"]}">open</a>'
            if r.get("suggestion_id")
            else "—"
        )
        notes = "; ".join(r["notes"])
        add(
            f"<tr><td>{r['id']}<br><span class='chip'>{r['category']}</span>"
            f"<span class='chip'>{r['split']}</span></td>"
            f"<td>{''.join(f'<span class=chip>{b}</span>' for b in bad)}</td>"
            f"<td>{html.escape(r['question'])}<div class='cause'>{html.escape(notes)}</div></td>"
            f"<td>{link}</td></tr>"
        )
    add("</table></body></html>")
    OUT.write_text("\n".join(h))
    return OUT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["offline", "llm"])
    ap.add_argument("--app-url", default="http://localhost:5173")
    a = ap.parse_args()
    print("report ->", render(a.mode, a.app_url).relative_to(REPO))


if __name__ == "__main__":
    main()
