import { useEffect, useState } from "react";
import { api } from "../api";

type Span = { span_id: string; parent_span_id: string | null; name: string; duration_ms: number;
  start_at: string;
  attributes: Record<string, unknown>; status: string };
type Call = { step: string; model: string; prompt_version: string; prompt_tokens: number | null;
  completion_tokens: number | null; latency_ms: number; retries: number; error: string | null;
  input_redacted: string; output_redacted: string | null };
type Trace = { suggestion_id: string; trace_id: string; route: string; intent: string;
  degradation_level: number; model_version: string | null; prompt_version: string;
  total_ms: number | null; retrieved_chunks: number[]; validation: Record<string, unknown>;
  spans: Span[]; llm_calls: Call[]; audits: { at: string; actor: string; action: string;
  detail: Record<string, unknown> }[]; feedback: { verdict: string; reason: string | null }[] };

/** ms since epoch with microsecond precision (Date.parse drops sub-millisecond digits). */
function ms(iso: string): number {
  const frac = iso.match(/\.(\d+)/)?.[1];
  return Date.parse(iso.replace(/\.\d+/, "")) + (frac ? Number(`0.${frac}`) * 1000 : 0);
}

function depthOf(s: Span, byId: Map<string, Span>): number {
  let d = 0, p = s.parent_span_id;
  while (p && byId.has(p) && d < 10) { d++; p = byId.get(p)!.parent_span_id; }
  return d;
}

/** Full trace of one suggestion: span tree, LLM calls (redacted), audits. #/trace/<id> */
export default function TracePage({ id }: { id: string }) {
  const [t, setT] = useState<Trace | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => {
    api.trace(id).then((x) => setT(x as unknown as Trace)).catch((e) => setErr(String(e)));
  }, [id]);
  if (err) return <div className="p-6 text-red-700">Trace not found: {err}</div>;
  if (!t) return <div className="p-6 text-slate-500">Loading trace…</div>;
  const byId = new Map(t.spans.map((s) => [s.span_id, s]));
  // Waterfall: bar offset = start relative to the earliest span, width = duration.
  const t0 = Math.min(...t.spans.map((s) => ms(s.start_at)));
  const end = Math.max(...t.spans.map((s) => ms(s.start_at) - t0 + s.duration_ms));
  const span = Math.max(1, end);
  return (
    <div className="h-full overflow-auto p-6 space-y-6 text-sm">
      <div>
        <h1 className="text-lg font-semibold">Suggestion {t.suggestion_id}</h1>
        <div className="text-slate-500 font-mono text-xs">trace {t.trace_id}</div>
        <div className="mt-2 flex flex-wrap gap-2">
          {[["route", t.route], ["intent", t.intent], ["level", t.degradation_level],
            ["model", t.model_version ?? "none"], ["prompt", t.prompt_version],
            ["total", t.total_ms != null ? `${Math.round(t.total_ms)} ms` : "—"]].map(([k, v]) => (
            <span key={String(k)} className="bg-slate-100 rounded px-2 py-0.5">
              <span className="text-slate-500">{k}</span> {String(v)}</span>))}
        </div>
      </div>
      <section>
        <h2 className="font-semibold mb-2">Spans</h2>
        {t.spans.length === 0 && <div className="text-slate-500">No spans recorded.</div>}
        <div className="space-y-1">
          {t.spans.map((s) => (
            <div key={s.span_id} className="flex items-center gap-3">
              <div className="w-48 shrink-0 truncate" style={{ paddingLeft: depthOf(s, byId) * 14 }}>
                {s.name}</div>
              <div className="flex-1 bg-slate-100 rounded h-3 relative">
                <div className={`absolute h-3 rounded ${s.status === "error" ? "bg-red-400" : "bg-sky-500"}`}
                  style={{ left: `${((ms(s.start_at) - t0) / span) * 100}%`,
                    width: `${Math.max(0.5, (s.duration_ms / span) * 100)}%` }} />
              </div>
              <div className="w-20 text-right tabular-nums">{s.duration_ms.toFixed(1)} ms</div>
            </div>))}
        </div>
      </section>
      <section>
        <h2 className="font-semibold mb-2">LLM calls ({t.llm_calls.length})</h2>
        {t.llm_calls.map((c, i) => (
          <details key={i} className="border rounded mb-2">
            <summary className="px-3 py-2 cursor-pointer">
              <b>{c.step}</b> · {c.model} · {c.latency_ms} ms · {c.prompt_tokens ?? "?"}→
              {c.completion_tokens ?? "?"} tokens{c.retries ? ` · ${c.retries} retry` : ""}
              {c.error && <span className="text-red-700"> · {c.error}</span>}
            </summary>
            <pre className="px-3 py-2 whitespace-pre-wrap text-xs bg-slate-50">{c.input_redacted}</pre>
            {c.output_redacted && <pre className="px-3 py-2 whitespace-pre-wrap text-xs">
              {c.output_redacted}</pre>}
          </details>))}
      </section>
      <section>
        <h2 className="font-semibold mb-2">Audit</h2>
        {t.audits.length === 0 ? <div className="text-slate-500">No SQL audit rows.</div> :
          t.audits.map((a, i) => (
            <div key={i} className="font-mono text-xs">{a.at} {a.actor} {a.action}{" "}
              {JSON.stringify(a.detail)}</div>))}
      </section>
      <section>
        <h2 className="font-semibold mb-2">Validation</h2>
        <pre className="text-xs bg-slate-50 p-3 rounded whitespace-pre-wrap">
          {JSON.stringify(t.validation, null, 2)}</pre>
      </section>
    </div>
  );
}
