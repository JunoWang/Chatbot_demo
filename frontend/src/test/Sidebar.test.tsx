import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { api } from "../api";
import Sidebar from "../components/Sidebar";
import type { useStream } from "../useStream";

type S = ReturnType<typeof useStream>;
const base = (over: Partial<S> = {}): S => ({
  cards: [], progress: null, overview: null, setOverview: vi.fn(), summary: null, setSummary: vi.fn(),
  error: null, link: "live", ...over,
});

describe("Sidebar", () => {
  it("shows the overview card", () => {
    render(<Sidebar conv="cv_1" stream={base({ overview: {
      customer_id: "C001", brand: "boost", first_name: "Jordan", last_name: "Reyes", account_status: "active",
      autopay: true, plan_name: "Unlimited", plan_price: 50, balance_due: 51.99, last_invoice_date: "2026-12-01",
      active_promotions: 0, open_tickets: 1 } })} />);
    expect(screen.getByText("Jordan Reyes")).toBeTruthy();
    expect(screen.getByText("Boost Mobile")).toBeTruthy();
    expect(screen.getByText("$51.99")).toBeTruthy();
  });

  it("shows 'assist unavailable' and disables asking when the backend is down", () => {
    vi.spyOn(api, "faults").mockRejectedValue(new Error("down"));
    render(<Sidebar conv="cv_1" stream={base({ link: "unavailable" })} />);
    expect(screen.getByText("Assist unavailable.")).toBeTruthy();
    expect((screen.getByPlaceholderText("Ask the assistant…") as HTMLInputElement).disabled).toBe(true);
  });

  it("shows billing progress", () => {
    render(<Sidebar conv="cv_1" stream={base({ progress: "sql" })} />);
    expect(screen.getByText("Looking up billing…")).toBeTruthy();
  });

  it("reports a rep question that could not be sent and keeps the text", async () => {
    vi.spyOn(api, "ask").mockRejectedValue(new Error("down"));
    render(<Sidebar conv="cv_1" stream={base()} />);
    const box = screen.getByPlaceholderText("Ask the assistant…");
    await userEvent.type(box, "What is the late fee?{enter}");
    expect(screen.getByRole("alert").textContent).toMatch(/not sent/);
    expect((box as HTMLInputElement).value).toBe("What is the late fee?");
  });

  it("ends the call, then saves the edited summary", async () => {
    const summary = { summary: "Bill rose after the loyalty discount ended.", reason_code: "billing_inquiry", follow_ups: ["Offer retention"] };
    vi.spyOn(api, "end").mockResolvedValue(summary);
    const setSummary = vi.fn();
    const { rerender } = render(<Sidebar conv="cv_1" stream={base({ setSummary })} />);
    await userEvent.click(screen.getByText("End call & summarize"));
    expect(setSummary).toHaveBeenCalledWith(summary);

    const confirm = vi.spyOn(api, "confirmSummary").mockResolvedValue({ ...summary, summary: "Edited.", confirmed_by: "rep1", edited: true });
    rerender(<Sidebar conv="cv_1" stream={base({ setSummary, summary: { ...summary, summary: "Edited text here." } })} />);
    expect(screen.getByText("Offer retention")).toBeTruthy();
    await userEvent.click(screen.getByText("Confirm summary"));
    expect(confirm).toHaveBeenCalledWith("cv_1", "Edited text here.");
    expect(screen.getByText(/saved/)).toBeTruthy();
  });

  it("keeps the summary editable when saving fails", async () => {
    vi.spyOn(api, "confirmSummary").mockRejectedValue(new Error("down"));
    render(<Sidebar conv="cv_1" stream={base({ summary: { summary: "Customer asked about a bill.", reason_code: "other", follow_ups: [] } })} />);
    await userEvent.click(screen.getByText("Confirm summary"));
    expect(screen.getByRole("alert").textContent).toMatch(/not saved/);
    expect((screen.getByDisplayValue("Customer asked about a bill.") as HTMLTextAreaElement).disabled).toBe(false);
  });
});
