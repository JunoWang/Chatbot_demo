import { render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { api } from "../api";
import DebugDrawer, { type Trace } from "../components/DebugDrawer";
import { done } from "./fixtures";

// Stored values differ from the streamed ones, so the test can tell which were shown.
const stored: Trace = {
  suggestion_id: "sg_1", trace_id: "abcdef0123456789abcdef0123456789",
  steps: [
    { name: "plan", latency_ms: 321, model: "gemini/flash", prompt_tokens: 40, completion_tokens: 9, detail: {} },
    { name: "generate", latency_ms: 987, model: "gemini/flash-lite", prompt_tokens: 900, completion_tokens: 60, detail: {} },
  ],
  model_version: "gemini/flash-lite", prompt_version: "planner-v1+answer-v1", total_ms: 1450,
  degradation_level: 1, retrieved_chunks: ["boost/promotions#3"],
  llm_calls: [
    { step: "plan", model: "gemini/flash", prompt_version: "planner-v1+answer-v1", prompt_tokens: 40,
      completion_tokens: 9, latency_ms: 300, retries: 0, error: null, retrieved: null },
    { step: "generate", model: "gemini/flash-lite", prompt_version: "planner-v1+answer-v1", prompt_tokens: 900,
      completion_tokens: 60, latency_ms: 950, retries: 1, error: null, retrieved: [["boost/promotions#3", 0.0331]] },
  ],
};

describe("DebugDrawer", () => {
  it("shows steps, model, prompt version, chunks and LLM calls from the stored records", async () => {
    const spy = vi.spyOn(api, "trace").mockResolvedValue(stored as never);
    render(<DebugDrawer d={done()} />);
    await screen.findByText(/from stored trace abcdef012345/);
    expect(spy).toHaveBeenCalledWith("sg_1");
    const text = screen.getByLabelText("debug drawer").textContent!;
    expect(text).toContain("321 ms");
    expect(text).toContain("987 ms");
    expect(text).toContain("900/60 tok");
    expect(text).toContain("total 1450 ms");
    expect(text).toContain("model gemini/flash-lite");
    expect(text).toContain("prompt planner-v1+answer-v1");
    expect(text).toContain("boost/promotions#3 (0.0331)");
    const calls = screen.getByLabelText("llm calls").textContent!;
    expect(calls).toContain("generate");
    expect(calls).toContain("950 ms");
    expect(calls).toContain("1 retry");
  });

  it("retries while the record is still being written", async () => {
    const spy = vi.spyOn(api, "trace")
      .mockRejectedValueOnce(new Error("404"))
      .mockResolvedValue(stored as never);
    render(<DebugDrawer d={done()} />);
    expect(screen.getByText(/loading stored trace/)).toBeTruthy();
    expect(screen.getByLabelText("debug drawer").textContent).toContain("12 ms"); // streamed meanwhile
    await screen.findByText(/from stored trace/, undefined, { timeout: 3000 });
    expect(spy).toHaveBeenCalledTimes(2);
  });

  it("says when no stored trace exists and keeps the streamed result", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      vi.spyOn(api, "trace").mockRejectedValue(new Error("404"));
      render(<DebugDrawer d={done()} />);
      await vi.advanceTimersByTimeAsync(10_000);
      await waitFor(() => expect(screen.getByText(/stored trace not found/)).toBeTruthy());
      expect(screen.getByLabelText("debug drawer").textContent).toContain("total 900 ms");
    } finally {
      vi.useRealTimers();
    }
  });
});
