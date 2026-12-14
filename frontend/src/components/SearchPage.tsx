import { useState } from "react";
import { api, type SearchHit } from "../api";

export default function SearchPage() {
  const [q, setQ] = useState("");
  const [hits, setHits] = useState<SearchHit[] | null>(null);
  return (
    <div className="max-w-3xl mx-auto p-6 space-y-4">
      <form className="flex gap-2" onSubmit={async (e) => { e.preventDefault(); if (q.trim()) setHits(await api.search(q.trim())); }}>
        <input className="flex-1 border rounded px-3 py-2" placeholder="Search past calls by keyword or meaning, e.g. 'charged twice'" value={q} onChange={(e) => setQ(e.target.value)} />
        <button className="px-4 rounded bg-slate-900 text-white">Search</button>
      </form>
      {hits && hits.length === 0 && <p className="text-slate-500 text-sm">No matching conversations.</p>}
      {hits?.map((h) => (
        <div key={h.conversation_id} className="bg-white rounded-lg border p-3 text-sm space-y-1">
          <div className="flex gap-2 text-xs text-slate-500">
            <span className="font-medium text-slate-800">{h.customer_id}</span>
            <span>{h.brand === "boost" ? "Boost Mobile" : "DISH TV"}</span>
            <span>{new Date(h.started_at).toLocaleString()}</span>
            {h.reason_code && <span className="px-1.5 rounded bg-slate-100">{h.reason_code}</span>}
            <span className="ml-auto">matched by {h.matched.join(" + ")}</span>
          </div>
          {h.summary && <p>{h.summary}</p>}
          {h.snippet && <p className="text-slate-500 italic">“{h.snippet}”</p>}
        </div>
      ))}
    </div>
  );
}
