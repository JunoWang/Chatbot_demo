import { useState } from "react";
import { api, type Overview, type Summary } from "../api";
import type { useStream } from "../useStream";
import SuggestionCard from "./SuggestionCard";
import FaultPanel from "./FaultPanel";

const money = (n: number | null | undefined) => (n == null ? "—" : `$${Number(n).toFixed(2)}`);

function OverviewCard({ o }: { o: Overview }) {
  return (
    <div className="rounded-lg bg-white border p-3 text-sm">
      <div className="flex items-baseline justify-between">
        <span className="font-semibold">{o.first_name} {o.last_name}</span>
        <span className={`text-xs px-2 py-0.5 rounded-full ${o.brand === "boost" ? "bg-orange-100 text-orange-800" : "bg-red-100 text-red-800"}`}>
          {o.brand === "boost" ? "Boost Mobile" : "DISH TV"}
        </span>
      </div>
      <dl className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 text-xs">
        <dt className="text-slate-500">Plan</dt><dd>{o.plan_name} · {money(o.plan_price)}/mo</dd>
        <dt className="text-slate-500">Balance due</dt><dd>{money(o.balance_due)}</dd>
        <dt className="text-slate-500">Last invoice</dt><dd>{o.last_invoice_date}</dd>
        <dt className="text-slate-500">AutoPay</dt><dd>{o.autopay ? "On" : "Off"}</dd>
        <dt className="text-slate-500">Promotions</dt><dd>{o.active_promotions} active</dd>
        <dt className="text-slate-500">Open tickets</dt><dd className={o.open_tickets ? "text-amber-700 font-medium" : ""}>{o.open_tickets}</dd>
      </dl>
    </div>
  );
}

function SummaryCard({ conv, s, onChange }: { conv: string; s: Summary; onChange: (s: Summary) => void }) {
  const [confirmed, setConfirmed] = useState(!!s.confirmed_by);
  const [saving, setSaving] = useState(false);
  const [err, setErr] = useState("");
  async function confirm() {
    setSaving(true); setErr("");
    try { onChange(await api.confirmSummary(conv, s.summary)); setConfirmed(true); }
    catch { setErr("Summary not saved. Try again."); }
    finally { setSaving(false); }
  }
  return (
    <div className="rounded-lg bg-white border-2 border-emerald-500 p-3 text-sm space-y-2">
      <div className="font-semibold">Post-call summary {confirmed && <span className="text-emerald-700 text-xs">· saved{s.edited ? " (edited)" : ""}</span>}</div>
      <textarea disabled={confirmed} className="w-full border rounded p-2 text-sm h-28" value={s.summary} onChange={(e) => onChange({ ...s, summary: e.target.value })} />
      <div className="text-xs"><span className="text-slate-500">Reason code:</span> {s.reason_code}</div>
      {s.follow_ups.length > 0 && (
        <ul className="list-disc ml-4 text-xs">{s.follow_ups.map((f, i) => <li key={i}>{f}</li>)}</ul>
      )}
      {!confirmed && <button disabled={saving || s.summary.trim().length < 10} className="px-3 py-1 rounded bg-emerald-600 text-white text-xs disabled:opacity-40" onClick={confirm}>{saving ? "Saving…" : "Confirm summary"}</button>}
      {err && <div role="alert" className="text-xs text-red-700">{err}</div>}
      <div className="text-[10px] text-slate-400">conversation {conv} · {s.generated_by}</div>
    </div>
  );
}

const STAGE: Record<string, string> = { planning: "Understanding the question…", sql: "Looking up billing…" };

export default function Sidebar({ conv, stream }: { conv: string | null; stream: ReturnType<typeof useStream> }) {
  const [q, setQ] = useState("");
  const [ending, setEnding] = useState(false);
  const [actionErr, setActionErr] = useState("");
  const { cards, progress, overview, summary, error, link } = stream;
  const down = link === "unavailable";
  return (
    <aside className="flex flex-col min-h-0 bg-slate-50">
      <div className="px-3 py-2 border-b flex items-center gap-2 text-xs">
        <span className={`h-2 w-2 rounded-full ${link === "live" ? "bg-emerald-500" : down ? "bg-red-500" : "bg-amber-400"}`} />
        <span className="font-medium">Agent assist</span>
        <span className="text-slate-500">{conv ? link : "idle"}</span>
        <FaultPanel />
      </div>
      {down && (
        <div className="m-3 rounded bg-red-50 border border-red-200 p-3 text-sm text-red-800">
          <b>Assist unavailable.</b> Keep helping the customer; suggestions resume automatically when the service is back.
        </div>
      )}
      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        {overview && <OverviewCard o={overview} />}
        {progress && STAGE[progress] && (
          <div className="text-xs text-slate-500 flex items-center gap-2">
            <span className="h-3 w-3 border-2 border-slate-400 border-t-transparent rounded-full animate-spin" />{STAGE[progress]}
          </div>
        )}
        {error && <div className="text-xs text-red-700 bg-red-50 rounded p-2">{error}</div>}
        {summary && conv && <SummaryCard conv={conv} s={summary} onChange={stream.setSummary} />}
        {cards.map((c) => <SuggestionCard key={c.id} card={c} />)}
        {conv && !cards.length && !progress && <p className="text-xs text-slate-400">Suggestions appear here while the customer talks.</p>}
      </div>
      <div className="p-3 border-t space-y-2">
        {actionErr && <div role="alert" className="text-xs text-red-700">{actionErr}</div>}
        <form className="flex gap-2" onSubmit={async (e) => {
          e.preventDefault();
          if (!conv || !q.trim()) return;
          setActionErr("");
          try { await api.ask(conv, q.trim()); setQ(""); }
          catch { setActionErr("Question not sent (assist unavailable). Try again."); }
        }}>
          <input disabled={!conv || down} className="flex-1 border rounded px-3 py-2 text-sm" placeholder="Ask the assistant…" value={q} onChange={(e) => setQ(e.target.value)} />
          <button disabled={!conv || down} className="px-3 rounded bg-slate-900 text-white text-sm disabled:opacity-40">Ask</button>
        </form>
        <button disabled={!conv || ending || !!summary} className="w-full text-sm py-1.5 rounded border border-slate-300 hover:bg-white disabled:opacity-40"
          onClick={async () => {
            if (!conv) return;
            setEnding(true); setActionErr("");
            try { stream.setSummary(await api.end(conv)); }
            catch { setActionErr("Could not end the call (assist unavailable). Try again."); }
            finally { setEnding(false); }
          }}>
          {ending ? "Summarizing…" : "End call & summarize"}
        </button>
      </div>
    </aside>
  );
}
