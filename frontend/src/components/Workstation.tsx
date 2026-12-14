import { useEffect, useRef, useState } from "react";
import { api, type DemoCustomer, type Script } from "../api";
import { useStream } from "../useStream";
import Sidebar from "./Sidebar";

type Turn = { seq: number; speaker: "customer" | "rep"; text: string; sent: boolean };

export default function Workstation() {
  const [customers, setCustomers] = useState<DemoCustomer[]>([]);
  const [scripts, setScripts] = useState<Script[]>([]);
  const [customer, setCustomer] = useState("C001");
  const [scriptId, setScriptId] = useState("");
  const [conv, setConv] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(2500);
  const [draft, setDraft] = useState("");
  const [speaker, setSpeaker] = useState<"customer" | "rep">("customer");
  const [loadErr, setLoadErr] = useState("");
  const stream = useStream(conv);
  const seq = useRef(0);
  const cursor = useRef(0);

  useEffect(() => {
    api.customers().then(setCustomers).catch(() => setLoadErr("Backend unavailable: start it with make up."));
    api.scripts().then(setScripts).catch(() => {});
  }, []);

  const script = scripts.find((s) => s.id === scriptId);

  async function start(cid = customer) {
    setPlaying(false);
    let c;
    try { c = await api.createConversation(cid); setLoadErr(""); }
    catch { setLoadErr("Could not start a call: assist backend unavailable."); return null; }
    stream.setOverview(c.overview);
    seq.current = 0; cursor.current = 0;
    setTurns([]);
    setConv(c.conversation_id);
    return c.conversation_id;
  }

  // Send one turn. If the backend is down the turn stays in the transcript and is resent later.
  async function say(sp: "customer" | "rep", text: string, cv = conv) {
    if (!cv) return;
    const t: Turn = { seq: ++seq.current, speaker: sp, text, sent: false };
    setTurns((ts) => [...ts, t]);
    try { await api.pushEvent(cv, t.seq, sp, text); t.sent = true; } catch { /* retried below */ }
    setTurns((ts) => ts.map((x) => (x.seq === t.seq ? { ...t } : x)));
  }

  // Resend unsent turns when the stream comes back (server dedupes on seq).
  useEffect(() => {
    if (stream.link !== "live" || !conv) return;
    turns.filter((t) => !t.sent).forEach(async (t) => {
      try { await api.pushEvent(conv, t.seq, t.speaker, t.text); setTurns((ts) => ts.map((x) => x.seq === t.seq ? { ...x, sent: true } : x)); } catch {}
    });
  }, [stream.link]); // eslint-disable-line react-hooks/exhaustive-deps

  // Replay the selected script line by line.
  useEffect(() => {
    if (!playing || !script || !conv) return;
    if (cursor.current >= script.turns.length) { setPlaying(false); return; }
    const t = script.turns[cursor.current];
    const delay = cursor.current === 0 ? 300 : t.speaker === "customer" &&
      script.turns[cursor.current - 1]?.speaker === "customer" ? 350 : speed;
    const h = window.setTimeout(() => { cursor.current++; say(t.speaker, t.text); }, delay);
    return () => window.clearTimeout(h);
  }, [playing, turns.length, script, conv]); // eslint-disable-line react-hooks/exhaustive-deps

  async function playScript() {
    if (!script) return;
    setCustomer(script.customer_id);
    if (await start(script.customer_id)) setPlaying(true);
  }

  return (
    <div className="h-full grid grid-cols-[1fr_460px]">
      {/* Left: conversation */}
      <section className="flex flex-col min-h-0 border-r bg-white">
        <div className="p-3 border-b flex flex-wrap items-center gap-2 text-sm">
          <select className="border rounded px-2 py-1" value={customer} onChange={(e) => setCustomer(e.target.value)}>
            {customers.map((c) => (
              <option key={c.customer_id} value={c.customer_id}>
                {c.customer_id} · {c.name} · {c.brand === "boost" ? "Boost" : "DISH"} — {c.scenario}
              </option>
            ))}
          </select>
          <button className="px-3 py-1 rounded border hover:bg-slate-50" onClick={() => start()}>New call</button>
          <span className="mx-2 text-slate-300">|</span>
          <select className="border rounded px-2 py-1" value={scriptId} onChange={(e) => setScriptId(e.target.value)}>
            <option value="">Demo script…</option>
            {scripts.map((s) => <option key={s.id} value={s.id}>{s.title}</option>)}
          </select>
          <button disabled={!script} className="px-3 py-1 rounded bg-slate-900 text-white disabled:opacity-40" onClick={playScript}>▶ Play</button>
          {playing && <button className="px-3 py-1 rounded border" onClick={() => setPlaying(false)}>Pause</button>}
          <label className="flex items-center gap-1 text-slate-500">
            pace <input type="range" min={800} max={6000} step={200} value={speed} onChange={(e) => setSpeed(+e.target.value)} />
          </label>
        </div>
        {script && <p className="px-4 py-2 text-xs bg-amber-50 text-amber-800 border-b">{script.scenario}</p>}
        {loadErr && <p className="px-4 py-2 text-sm bg-red-50 text-red-700">{loadErr}</p>}
        <div className="flex-1 overflow-y-auto p-4 space-y-2">
          {!conv && <p className="text-slate-400 text-sm">Pick a customer and start a call, or play a demo script.</p>}
          {turns.map((t) => (
            <div key={t.seq} className={`flex ${t.speaker === "rep" ? "justify-end" : ""}`}>
              <div className={`max-w-[75%] rounded-lg px-3 py-2 text-sm ${t.speaker === "rep" ? "bg-sky-600 text-white" : "bg-slate-100"}`}>
                <div className="text-[10px] uppercase tracking-wide opacity-60">{t.speaker}{!t.sent && " · not sent yet"}</div>
                {t.text}
              </div>
            </div>
          ))}
        </div>
        <form className="p-3 border-t flex gap-2" onSubmit={(e) => { e.preventDefault(); if (draft.trim()) { say(speaker, draft.trim()); setDraft(""); } }}>
          <select className="border rounded px-2 text-sm" value={speaker} onChange={(e) => setSpeaker(e.target.value as "customer" | "rep")}>
            <option value="customer">Customer says</option>
            <option value="rep">Rep says</option>
          </select>
          <input disabled={!conv} className="flex-1 border rounded px-3 py-2 text-sm" placeholder={conv ? "Type a line…" : "Start a call first"} value={draft} onChange={(e) => setDraft(e.target.value)} />
          <button disabled={!conv} className="px-4 rounded bg-slate-900 text-white text-sm disabled:opacity-40">Send</button>
        </form>
      </section>
      {/* Right: agent sidebar */}
      <Sidebar conv={conv} stream={stream} />
    </div>
  );
}
