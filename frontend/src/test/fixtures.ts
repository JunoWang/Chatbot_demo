import type { SuggestionDone } from "../api";

export function done(over: Partial<SuggestionDone> = {}): SuggestionDone {
  return {
    suggestion_id: "sg_1", trace_id: "t1", question: "Why did my bill go up?",
    plan: { route: "both", intent: "bill_explanation", risk: "low", sql_tool: "compare_last_two_invoices", source: "llm" },
    answer: "Your $15.00 loyalty discount ended, so the bill went from $36.99 to $51.99 [S1].",
    citations: [
      { marker: "S1", type: "sql", source: "tool:compare_last_two_invoices" },
      { marker: "D1", type: "doc", doc_id: "boost/promotions", doc_version: 1, title: "Promotions",
        section_path: "Promotions > When a promotion ends", text: "When a promotion or discount ended, the bill goes up." },
    ],
    confidence: "high", passages: [],
    sql: { ok: true, source: "tool:compare_last_two_invoices", sql: "SELECT issue_date, total FROM v_invoices",
           columns: ["issue_date", "total"], rows: [["2026-11-01", 36.99], ["2026-12-01", 51.99]], retries: 0, blocked: null },
    validation: { ok: true, errors: [] }, degradation_level: 0, degradation_reason: null,
    steps: [{ name: "plan", latency_ms: 12, model: "m", prompt_tokens: 10, completion_tokens: 5, detail: {} }],
    model_version: "m", prompt_version: "p1+a1", total_ms: 900,
    ...over,
  };
}
