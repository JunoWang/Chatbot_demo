import { useEffect, useState } from "react";
import { api, type SuggestionDone } from "../api";

/** Per-suggestion internals: route, per-step latency and tokens, retrieved chunks.
 *  Reads the stored trace (component 9) when available, else the streamed result. */
export default function DebugDrawer({ d }: { d: SuggestionDone }) {
  const [trace, setTrace] = useState<any>(null);
  useEffect(() => { api.trace(d.suggestion_id).then(setTrace).catch(() => setTrace(null)); }, [d.suggestion_id]);
  const steps = (trace?.steps as SuggestionDone["steps"]) ?? d.steps;
  const max = Math.max(1, ...steps.map((s) => s.latency_ms));
  return (
    <div className="rounded bg-slate-900 text-slate-100 p-2 text-[11px] space-y-2">
      <div>route <b>{d.plan.route}</b> · intent {d.plan.intent} · planner {d.plan.source}{d.plan.sql_tool ? ` · tool ${d.plan.sql_tool}` : ""}</div>
      <table className="w-full">
        <tbody>
          {steps.map((s, i) => (
            <tr key={i}>
              <td className="pr-2 w-20">{s.name}</td>
              <td className="w-full"><div className="h-2 bg-sky-400 rounded" style={{ width: `${(100 * s.latency_ms) / max}%` }} /></td>
              <td className="pl-2 text-right whitespace-nowrap">{s.latency_ms.toFixed(0)} ms</td>
              <td className="pl-2 text-right whitespace-nowrap text-slate-400">{s.prompt_tokens != null ? `${s.prompt_tokens}/${s.completion_tokens} tok` : ""}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div>total {d.total_ms.toFixed(0)} ms · model {d.model_version ?? "—"} · prompt {d.prompt_version}</div>
      {d.passages.length > 0 && (
        <div className="text-slate-300">chunks: {d.passages.map((p) => `${p.chunk_id} (${p.score.toFixed(4)})`).join(", ")}</div>
      )}
      {trace?.llm_calls && <div className="text-slate-400">{(trace.llm_calls as unknown[]).length} LLM call record(s) · trace {d.trace_id.slice(0, 12)}</div>}
    </div>
  );
}
