import { useState } from "react";
import { api, setToken } from "../api";

export default function Login({ onDone }: { onDone: () => void }) {
  const [rep, setRep] = useState("rep1");
  const [pw, setPw] = useState("demo");
  const [err, setErr] = useState("");
  async function submit(e: React.FormEvent) {
    e.preventDefault();
    try { setToken((await api.login(rep, pw)).token); onDone(); }
    catch { setErr("Login failed. Demo accounts: rep1 / rep2, password demo."); }
  }
  return (
    <div className="h-screen grid place-items-center">
      <form onSubmit={submit} className="bg-white rounded-lg shadow p-8 w-80 space-y-4">
        <h1 className="text-lg font-semibold">Agent Assist sign in</h1>
        <input className="w-full border rounded px-3 py-2" value={rep} onChange={(e) => setRep(e.target.value)} />
        <input className="w-full border rounded px-3 py-2" type="password" value={pw} onChange={(e) => setPw(e.target.value)} />
        {err && <p className="text-sm text-red-600">{err}</p>}
        <button className="w-full bg-slate-900 text-white rounded py-2">Sign in</button>
        <p className="text-xs text-slate-500">Demo login. Production would use Identity-Aware Proxy.</p>
      </form>
    </div>
  );
}
