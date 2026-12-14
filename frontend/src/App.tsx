import { useEffect, useState } from "react";
import { getToken } from "./api";
import Login from "./components/Login";
import Workstation from "./components/Workstation";
import SearchPage from "./components/SearchPage";
import TracePage from "./components/TracePage";

const traceFromHash = () => location.hash.match(/^#\/trace\/([\w-]+)/)?.[1] ?? null;

export default function App() {
  const [authed, setAuthed] = useState(!!getToken());
  const [page, setPage] = useState<"desk" | "search">("desk");
  const [traceId, setTraceId] = useState(traceFromHash());
  useEffect(() => {
    const on = () => setTraceId(traceFromHash());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  if (!authed) return <Login onDone={() => setAuthed(true)} />;
  return (
    <div className="h-screen flex flex-col text-slate-800">
      <header className="h-12 shrink-0 bg-slate-900 text-white flex items-center px-4 gap-6">
        <span className="font-semibold tracking-tight">Agent Assist</span>
        <span className="text-xs text-slate-400">Demo · synthetic data · fictional policies</span>
        <nav className="ml-auto flex gap-1 text-sm">
          {(["desk", "search"] as const).map((p) => (
            <button key={p} onClick={() => { setPage(p); history.replaceState(null, "", "#"); setTraceId(null); }}
              className={`px-3 py-1 rounded ${page === p && !traceId ? "bg-slate-700" : "hover:bg-slate-800"}`}>
              {p === "desk" ? "Workstation" : "Chat history"}
            </button>
          ))}
          <button className="px-3 py-1 rounded hover:bg-slate-800 text-slate-400"
            onClick={() => { sessionStorage.clear(); location.reload(); }}>Sign out</button>
        </nav>
      </header>
      <main className="flex-1 min-h-0">
        {traceId ? <TracePage id={traceId} /> : page === "desk" ? <Workstation /> : <SearchPage />}
      </main>
    </div>
  );
}
