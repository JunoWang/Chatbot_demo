import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { api } from "../api";
import SuggestionCard from "../components/SuggestionCard";
import { done } from "./fixtures";

const full = done();

describe("SuggestionCard", () => {
  it("shows streaming text without feedback buttons", () => {
    render(<SuggestionCard card={{ id: "sg_1", text: "Your $15.00", status: "streaming" }} />);
    expect(screen.getByText("Your $15.00")).toHaveProperty("className", expect.stringContaining("streaming"));
    expect(screen.queryByText("✓ Use")).toBeNull();
  });

  it("edits the full answer even if the card mounted mid-stream", async () => {
    const { rerender } = render(<SuggestionCard card={{ id: "sg_1", text: "Your", status: "streaming" }} />);
    rerender(<SuggestionCard card={{ id: "sg_1", text: full.answer!, status: "done", done: full }} />);
    await userEvent.click(screen.getByText("✎ Edit & use"));
    expect((screen.getByRole("textbox") as HTMLTextAreaElement).value).toBe(full.answer);
  });

  it("sends edited text with accept_edited", async () => {
    const fb = vi.spyOn(api, "feedback").mockResolvedValue({});
    render(<SuggestionCard card={{ id: "sg_1", text: full.answer!, status: "done", done: full }} />);
    await userEvent.click(screen.getByText("✎ Edit & use"));
    const box = screen.getByRole("textbox");
    await userEvent.clear(box);
    await userEvent.type(box, "Your discount ended.");
    await userEvent.click(screen.getByText("Save edit"));
    expect(fb).toHaveBeenCalledWith("sg_1", "accept_edited", undefined, "Your discount ended.");
    expect(screen.getByText(/Feedback saved: accept edited/)).toBeTruthy();
  });

  it("thumbs down sends the chosen reason", async () => {
    const fb = vi.spyOn(api, "feedback").mockResolvedValue({});
    render(<SuggestionCard card={{ id: "sg_1", text: full.answer!, status: "done", done: full }} />);
    await userEvent.selectOptions(screen.getByRole("combobox"), "wrong brand");
    await userEvent.click(screen.getByText("👎"));
    expect(fb).toHaveBeenCalledWith("sg_1", "reject", "wrong brand", undefined);
  });

  it("says so when feedback could not be saved", async () => {
    vi.spyOn(api, "feedback").mockRejectedValue(new Error("down"));
    render(<SuggestionCard card={{ id: "sg_1", text: full.answer!, status: "done", done: full }} />);
    await userEvent.click(screen.getByText("✓ Use"));
    expect(screen.getByRole("alert").textContent).toMatch(/not saved/);
    expect(screen.getByText("✓ Use")).toBeTruthy(); // can try again
  });

  it("opens the cited passage and the billing data with its SQL", async () => {
    render(<SuggestionCard card={{ id: "sg_1", text: full.answer!, status: "done", done: full }} />);
    await userEvent.click(screen.getByText(/\[D1\] Promotions/));
    expect(screen.getByText(/the bill goes up/)).toBeTruthy();
    expect(screen.getByText(/boost\/promotions v1/)).toBeTruthy();
    await userEvent.click(screen.getByText(/\[S1\] billing data/));
    expect(screen.getByRole("table").textContent).toContain("51.99");
    expect(screen.getByText(/SELECT issue_date, total FROM v_invoices/)).toBeTruthy();
  });

  it("marks low confidence, degraded and invalid answers", () => {
    const { rerender } = render(<SuggestionCard card={{ id: "a", text: "x", status: "done", done: done({ confidence: "low" }) }} />);
    expect(screen.getByText("confidence low")).toBeTruthy();
    rerender(<SuggestionCard card={{ id: "b", text: "", status: "done", done: done({ answer: null, degradation_level: 2, degradation_reason: "validation failed twice" }) }} />);
    expect(screen.getByText(/Sources only/)).toBeTruthy();
    expect(screen.getByText(/validation failed twice/)).toBeTruthy();
    expect(screen.queryByText("✎ Edit & use")).toBeNull(); // nothing to edit
    rerender(<SuggestionCard card={{ id: "c", text: "x", status: "done", done: done({ validation: { ok: false, errors: ["amount $9 not found"] } }) }} />);
    expect(screen.getByText(/Validation warning: amount \$9 not found/)).toBeTruthy();
  });

  it("all models down: shows the retrieved passages and the billing table, says no answer", () => {
    const d = done({
      answer: null, confidence: "low", degradation_level: 2, degradation_reason: "all models unavailable",
      citations: full.citations.filter((c) => c.type === "doc"),
    });
    render(<SuggestionCard card={{ id: "sg_1", text: "", status: "done", done: d }} />);
    expect(screen.getByText(/Sources only — no answer generated/)).toBeTruthy();
    expect(screen.getByText(/all models unavailable/)).toBeTruthy();
    // The passage text is visible without clicking, and so is the billing table.
    const passages = screen.getByLabelText("retrieved passages");
    expect(passages.textContent).toContain("Promotions › Promotions > When a promotion ends");
    expect(passages.textContent).toContain("the bill goes up");
    expect(screen.getByRole("table").textContent).toContain("51.99");
  });

  it("backup model: the answer is shown and marked", () => {
    render(<SuggestionCard card={{ id: "sg_1", text: full.answer!, status: "done",
      done: done({ degradation_level: 1, degradation_reason: "backup model gemini/flash-lite", model_version: "gemini/flash-lite" }) }} />);
    expect(screen.getByText(/Backup model \(backup model gemini\/flash-lite\)/)).toBeTruthy();
    expect(screen.getByText(full.answer!)).toBeTruthy();
    expect(screen.queryByLabelText("retrieved passages")).toBeNull();
  });

  it("shows a retracted card struck through without feedback", () => {
    render(<SuggestionCard card={{ id: "sg_1", text: "Half an answer", status: "retracted" }} />);
    expect(screen.getByText(/retracted/)).toBeTruthy();
    expect(screen.getByText("Half an answer").className).toContain("line-through");
  });

  it("opens the debug drawer with route and per-step latency and tokens", async () => {
    render(<SuggestionCard card={{ id: "sg_1", text: full.answer!, status: "done", done: full }} />);
    await userEvent.click(screen.getByText("debug"));
    const text = document.body.textContent!;
    expect(text).toMatch(/both/);
    expect(text).toMatch(/12/); // plan latency ms
  });
});
