import { useEffect, useState } from "react";
import { api, type Step, type SuggestionDone } from "../api";

export type LlmCall = {
  step: string; model: string; prompt_version: string | null; prompt_tokens: number | null;
  completion_tokens: number | null; latency_ms: number; retries: number; error: string | null;
  retrieved: [string, number][] | null;
};
export type Trace = {
  suggestion_id: string; trace_id: string; steps: Step[]; model_version: string | null;
  prompt_version: string; total_ms: number; degradation_level: number;
  retrieved_chunks: string[]; llm_calls: LlmCall[];
};

const RETRIES = 6;
const RETRY_MS = 700;

/** Per-suggestion internals, read from the stored records (component 9): the suggestion
 *  row's steps, the LLM call records and the retrieved chunks. The records are written in
 *  the background just after the card completes, so a miss is retried briefly; until
 *  they arrive the drawer shows the streamed result and says so. */
export default function DebugDrawer({ d }: { d: SuggestionDone }) {
  const [trace, setTrace] = useState<Trace | null>(null);
  const [missing, setMissing] = useState(false);
  useEffect(() => {
    let stop = false;
    let timer: number | undefined;
    setTrace(null); setMissing(false);
    const load = async (left: number) => {
      try {
        const t = (await api.trace(d.suggestion_id)) as unknown as Trace;
        if (!stop) setTrace(t);
      } catch {
        if (stop) return;
        if (left > 0) timer = window.setTimeout(() => load(left - 1), RETRY_MS);
        else setMissing(true);
      }
    };
    load(RETRIES);
    return () => { stop = true; window.clearTimeout(timer); };
  }, [d.suggestion_id]);

  const steps = trace?.steps ?? d.steps;
  const max = Math.max(1, ...steps.map((s) => s.latency_ms));
  const gen = trace?.llm_calls.filter((c) => c.retrieved).at(-1);
  const chunks: [string, number | null][] = gen?.retrieved
    ?? trace?.retrieved_chunks.map((c) => [c, null] as [string, null])
    ?? d.passages.map((p) => [p.chunk_id, p.score]);
  return (
    <div className="rounded bg-slate-900 text-slate-100 p-2 text-[11px] space-y-2" aria-label="debug drawer">
      <div>route <b>{d.plan.route}</b> · intent {d.plan.intent} · planner {d.plan.source}{d.plan.sql_tool ? ` · tool ${d.plan.sql_tool}` : ""}</div>
      <div className="text-slate-400">
        {trace ? `from stored trace ${trace.trace_id.slice(0, 12)}` : missing ? "stored trace not found; showing the streamed result" : "loading stored trace…"}
      </div>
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
      <div>total {(trace?.total_ms ?? d.total_ms).toFixed(0)} ms · model {(trace ? trace.model_version : d.model_version) ?? "—"} · prompt {trace?.prompt_version ?? d.prompt_version}</div>
      {chunks.length > 0 && (
        <div className="text-slate-300">chunks: {chunks.map(([id, sc]) => (sc == null ? id : `${id} (${sc.toFixed(4)})`)).join(", ")}</div>
      )}
      {trace && trace.llm_calls.length > 0 && (
        <table className="w-full text-slate-300" aria-label="llm calls">
          <tbody>
            {trace.llm_calls.map((c, i) => (
              <tr key={i}>
                <td className="pr-2">{c.step}</td>
                <td className="pr-2">{c.model}</td>
                <td className="pr-2 text-right">{c.latency_ms} ms</td>
                <td className="pr-2">{c.retries ? `${c.retries} retr${c.retries > 1 ? "ies" : "y"}` : ""}</td>
                <td className="text-amber-300">{c.error ?? ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
