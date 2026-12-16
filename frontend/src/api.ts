// Typed client for the FastAPI backend.
export const API_BASE: string = import.meta.env.VITE_API_BASE ?? "";

export type Overview = {
  customer_id: string; brand: "boost" | "dish"; first_name: string; last_name: string;
  account_status: string; autopay: boolean; plan_name: string; plan_price: number;
  balance_due: number; last_invoice_date: string; active_promotions: number; open_tickets: number;
};
export type DemoCustomer = { customer_id: string; scenario: string; brand: string; name: string };
export type Script = {
  id: string; title: string; scenario: string; customer_id: string;
  turns: { speaker: "customer" | "rep"; text: string }[];
};
export type Citation = {
  marker: string; type?: "doc" | "sql"; chunk_id?: string; doc_id?: string; doc_version?: number;
  title?: string; section_path?: string; text?: string; source?: string; sql?: string;
};
export type Step = {
  name: string; latency_ms: number; model: string | null; prompt_tokens: number | null;
  completion_tokens: number | null; detail: Record<string, unknown>;
};
export type SuggestionDone = {
  suggestion_id: string; trace_id: string; question?: string; ad_hoc?: boolean;
  plan: { route: string; intent: string; risk: string; sql_tool: string | null; source: string };
  answer: string | null; citations: Citation[]; confidence: "high" | "medium" | "low" | null;
  passages: { chunk_id: string; doc_id: string; title: string; section_path: string; text: string; score: number }[];
  sql: { ok: boolean; source: string; sql: string | null; columns: string[]; rows: unknown[][]; retries: number; blocked: string | null } | null;
  validation: { ok?: boolean; errors?: string[] };
  degradation_level: number; degradation_reason: string | null;
  steps: Step[]; model_version: string | null; prompt_version: string; total_ms: number;
};
export type Summary = {
  summary: string; reason_code: string; follow_ups: string[]; generated_by?: string;
  confirmed_by?: string; edited?: boolean;
};
export type SearchHit = {
  conversation_id: string; customer_id: string; brand: string; started_at: string;
  status: string; reason_code: string | null; summary: string | null; snippet?: string;
  matched: string[]; score: number;
};

let token = sessionStorage.getItem("token") ?? "";
export const getToken = () => token;
export const setToken = (t: string) => { token = t; sessionStorage.setItem("token", t); };

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const r = await fetch(API_BASE + path, {
    method,
    headers: { "Content-Type": "application/json", ...(token ? { Authorization: `Bearer ${token}` } : {}) },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${method} ${path} → ${r.status}`);
  return r.json() as Promise<T>;
}

export const api = {
  login: (rep_id: string, password: string) =>
    call<{ token: string; rep_id: string; name: string }>("POST", "/api/login", { rep_id, password }),
  customers: () => call<DemoCustomer[]>("GET", "/api/customers"),
  scripts: () => call<Script[]>("GET", "/api/scripts"),
  createConversation: (customer_id: string) =>
    call<{ conversation_id: string; brand: string; overview: Overview }>("POST", "/api/conversations", { customer_id }),
  pushEvent: (conv: string, seq: number, speaker: string, text: string) =>
    call<{ accepted: boolean; duplicate: boolean }>("POST", `/api/conversations/${conv}/events`, { seq, speaker, text }),
  ask: (conv: string, question: string) => call("POST", `/api/conversations/${conv}/ask`, { question }),
  feedback: (sid: string, verdict: string, reason?: string, edited_text?: string) =>
    call("POST", `/api/suggestions/${sid}/feedback`, { verdict, reason, edited_text }),
  end: (conv: string) => call<Summary>("POST", `/api/conversations/${conv}/end`),
  confirmSummary: (conv: string, summary: string) =>
    call<Summary>("POST", `/api/conversations/${conv}/summary`, { summary }),
  search: (q: string) => call<SearchHit[]>("GET", `/api/search?q=${encodeURIComponent(q)}`),
  health: async () => {
    // Not /healthz: Cloud Run's front end reserves paths ending in "z" and answers 404.
    try { return (await fetch(API_BASE + "/api/health", { cache: "no-store" })).ok; } catch { return false; }
  },
  faults: () => call<Record<string, boolean>>("GET", "/api/admin/faults"),
  setFaults: (f: Record<string, boolean>) => call<Record<string, boolean>>("POST", "/api/admin/faults", f),
  trace: (sid: string) => call<Record<string, unknown>>("GET", `/api/suggestions/${sid}/trace`),
};

export function streamUrl(conv: string) {
  return `${API_BASE}/api/conversations/${conv}/stream?token=${encodeURIComponent(token)}`;
}
