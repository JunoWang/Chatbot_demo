import { useState } from "react";
import { api, type Citation } from "../api";
import type { Card } from "../useStream";
import DebugDrawer from "./DebugDrawer";

const LEVEL: Record<number, string> = {
  1: "Backup model", 2: "Sources only — no answer generated", 3: "Overview + keyword search only", 4: "Assist unavailable",
};

export default function SuggestionCard({ card }: { card: Card }) {
  const d = card.done;
  const [open, setOpen] = useState<Citation | null>(null);
  // Sources-only (no answer generated): the material itself is the suggestion, so show it.
  const sourcesOnly = !!d && !d.answer && (d.degradation_level ?? 0) >= 2;
  const [showSql, setShowSql] = useState(sourcesOnly);
  const [debug, setDebug] = useState(false);
  const [fb, setFb] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const [edited, setEdited] = useState(card.text);
  const [reason, setReason] = useState("");
  const [fbErr, setFbErr] = useState("");
  const low = d?.confidence === "low";
  const level = d?.degradation_level ?? 0;
  const invalid = d && d.validation && d.validation.ok === false;

  const border = card.status === "retracted" ? "border-slate-200 opacity-50"
    : level >= 2 ? "border-amber-400" : low ? "border-amber-300" : "border-sky-300";

  async function send(verdict: string) {
    if (!d) return;
    setFbErr("");
    try {
      await api.feedback(d.suggestion_id, verdict, verdict === "reject" ? reason || "not helpful" : undefined,
        verdict === "accept_edited" ? edited : undefined);
      setFb(verdict);
      setEditing(false);
    } catch {
      setFbErr("Feedback not saved (assist unavailable). Try again.");
    }
  }
  // Start editing from the full answer, not the text streamed when the card first mounted.
  const startEdit = () => { setEdited(card.text); setEditing(true); };

  return (
    <div data-suggestion-id={card.id} className={`rounded-lg bg-white border-2 ${border} p-3 text-sm space-y-2`}>
      <div className="flex items-center gap-2 text-[11px] text-slate-500">
        {d?.ad_hoc && <span className="px-1.5 rounded bg-violet-100 text-violet-800">rep question</span>}
        {d && <span className="px-1.5 rounded bg-slate-100">{d.plan.route === "both" ? "billing + policy" : d.plan.route === "sql" ? "billing" : "policy"}</span>}
        {d?.confidence && <span className={low ? "text-amber-700" : ""}>confidence {d.confidence}</span>}
        {card.status === "retracted" && <span className="text-slate-500">retracted — customer kept talking</span>}
        {d && <button className="ml-auto underline" onClick={() => setDebug((x) => !x)}>debug</button>}
      </div>
      {level > 0 && <div className="text-xs rounded bg-amber-50 text-amber-800 px-2 py-1">⚠ {LEVEL[level]}{d?.degradation_reason ? ` (${d.degradation_reason})` : ""}</div>}
      {invalid && level === 0 && <div className="text-xs rounded bg-amber-50 text-amber-800 px-2 py-1">Validation warning: {d!.validation.errors?.join("; ")}</div>}
      {editing ? (
        <textarea className="w-full border rounded p-2 text-sm h-24" value={edited} onChange={(e) => setEdited(e.target.value)} />
      ) : card.text ? (
        <p className={`leading-relaxed ${card.status === "streaming" ? "streaming" : ""} ${card.status === "retracted" ? "line-through" : ""}`}>{card.text}</p>
      ) : null}

      {sourcesOnly && d!.citations.some((c) => c.type === "doc") && (
        <div className="space-y-1" aria-label="retrieved passages">
          {d!.citations.filter((c) => c.type === "doc").map((c) => (
            <div key={c.marker} className="rounded border bg-slate-50 p-2 text-xs">
              <div className="font-medium">[{c.marker}] {c.title} › {c.section_path}</div>
              <div className="whitespace-pre-wrap line-clamp-4">{c.text}</div>
            </div>
          ))}
        </div>
      )}
      {d && d.citations.length > 0 && !sourcesOnly && (
        <div className="flex flex-wrap gap-1">
          {d.citations.map((c) => (
            <button key={c.marker} onClick={() => (c.type === "sql" ? setShowSql(true) : setOpen(open?.marker === c.marker ? null : c))}
              className="text-[11px] px-1.5 py-0.5 rounded bg-slate-100 hover:bg-slate-200">
              [{c.marker}] {c.type === "sql" ? "billing data" : c.title}
            </button>
          ))}
        </div>
      )}
      {open && (
        <div className="rounded border bg-slate-50 p-2 text-xs whitespace-pre-wrap">
          <div className="font-medium mb-1">{open.title} › {open.section_path} <span className="text-slate-400">({open.doc_id} v{open.doc_version})</span></div>
          {open.text}
        </div>
      )}
      {d?.sql && d.sql.columns.length > 0 && (
        <div className="text-xs">
          <button className="underline text-slate-500" onClick={() => setShowSql((x) => !x)}>{showSql ? "hide" : "show"} billing data · view SQL</button>
          {showSql && (
            <div className="mt-1 space-y-1">
              <div className="overflow-x-auto">
                <table className="min-w-full border text-[11px]">
                  <thead className="bg-slate-100"><tr>{d.sql.columns.map((c) => <th key={c} className="px-1 text-left font-medium">{c}</th>)}</tr></thead>
                  <tbody>{d.sql.rows.slice(0, 12).map((r, i) => <tr key={i} className="border-t">{r.map((v, j) => <td key={j} className="px-1">{String(v ?? "")}</td>)}</tr>)}</tbody>
                </table>
              </div>
              <pre className="bg-slate-900 text-slate-100 rounded p-2 overflow-x-auto text-[10px]">{d.sql.sql?.trim()}</pre>
              <div className="text-slate-400">source {d.sql.source}{d.sql.retries ? ` · ${d.sql.retries} retries` : ""}</div>
            </div>
          )}
        </div>
      )}

      {d && card.status === "done" && (
        <div className="flex items-center gap-1 pt-1 text-xs">
          {fb ? <span className="text-slate-500">Feedback saved: {fb.replace("_", " ")}</span> : editing ? (
            <>
              <button disabled={!edited.trim()} className="px-2 py-1 rounded bg-sky-600 text-white disabled:opacity-40" onClick={() => send("accept_edited")}>Save edit</button>
              <button className="px-2 py-1 rounded border" onClick={() => setEditing(false)}>Cancel</button>
            </>
          ) : (
            <>
              <button className="px-2 py-1 rounded border hover:bg-emerald-50" onClick={() => send("accept")}>✓ Use</button>
              {d.answer && <button className="px-2 py-1 rounded border hover:bg-sky-50" onClick={startEdit}>✎ Edit & use</button>}
              <select className="ml-auto border rounded px-1 py-1" value={reason} onChange={(e) => setReason(e.target.value)}>
                <option value="">reason…</option><option>wrong</option><option>not relevant</option><option>too slow</option><option>wrong brand</option>
              </select>
              <button className="px-2 py-1 rounded border hover:bg-red-50" onClick={() => send("reject")}>👎</button>
            </>
          )}
        </div>
      )}
      {fbErr && <div role="alert" className="text-xs text-red-700">{fbErr}</div>}
      {debug && d && <DebugDrawer d={d} />}
    </div>
  );
}
