import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api";
import { useStream } from "../useStream";
import { FakeEventSource } from "./fakeEventSource";
import { done } from "./fixtures";

beforeEach(() => {
  FakeEventSource.all = [];
  vi.stubGlobal("EventSource", FakeEventSource);
  vi.spyOn(api, "health").mockResolvedValue(true);
});
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

describe("useStream", () => {
  it("streams deltas into one card, then completes it", () => {
    const { result } = renderHook(() => useStream("cv_1"));
    const es = FakeEventSource.last;
    act(() => { es.open(); es.emit("suggestion.delta", { suggestion_id: "sg_1", text: "Your $15.00" }, 2); });
    expect(result.current.cards).toEqual([{ id: "sg_1", text: "Your $15.00", status: "streaming" }]);
    act(() => es.emit("suggestion.delta", { suggestion_id: "sg_1", text: " discount ended" }, 3));
    expect(result.current.cards[0].text).toBe("Your $15.00 discount ended");
    const d = done();
    act(() => es.emit("suggestion.done", d, 4));
    expect(result.current.cards[0]).toMatchObject({ status: "done", text: d.answer });
    expect(result.current.link).toBe("live");
  });

  it("marks a retracted card and keeps newer cards on top", () => {
    const { result } = renderHook(() => useStream("cv_1"));
    const es = FakeEventSource.last;
    act(() => {
      es.emit("suggestion.delta", { suggestion_id: "sg_1", text: "Half" }, 1);
      es.emit("suggestion.retracted", { suggestion_id: "sg_1" }, 2);
      es.emit("suggestion.delta", { suggestion_id: "sg_2", text: "New" }, 3);
    });
    expect(result.current.cards.map((c) => [c.id, c.status])).toEqual([["sg_2", "streaming"], ["sg_1", "retracted"]]);
  });

  it("ignores replayed events it has already applied", () => {
    const { result } = renderHook(() => useStream("cv_1"));
    const es = FakeEventSource.last;
    act(() => {
      es.emit("suggestion.delta", { suggestion_id: "sg_1", text: "A" }, 1);
      es.emit("suggestion.delta", { suggestion_id: "sg_1", text: "A" }, 1);
      es.emit("suggestion.delta", { suggestion_id: "sg_1", text: "B" }, 2);
    });
    expect(result.current.cards[0].text).toBe("AB");
  });

  it("reconnects after a drop, resumes after the last id, and loses nothing", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const { result } = renderHook(() => useStream("cv_1"));
    const first = FakeEventSource.last;
    act(() => { first.open(); first.emit("suggestion.delta", { suggestion_id: "sg_1", text: "Your" }, 5); });
    await act(async () => { first.fail(); });
    expect(first.closed).toBe(true);
    expect(result.current.link).toBe("reconnecting");
    await act(async () => { await vi.advanceTimersByTimeAsync(3100); });
    const second = FakeEventSource.last;
    expect(second).not.toBe(first);
    expect(second.url).toContain("last_event_id=5");
    act(() => {
      second.open();
      second.emit("suggestion.delta", { suggestion_id: "sg_1", text: " bill" }, 6); // missed while away
      second.emit("suggestion.done", done({ answer: "Your bill" }), 7);
    });
    expect(result.current.cards).toHaveLength(1);
    expect(result.current.cards[0]).toMatchObject({ text: "Your bill", status: "done" });
    expect(result.current.link).toBe("live");
  });

  it("says unavailable while the backend is down, then recovers", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const health = vi.spyOn(api, "health").mockResolvedValue(false);
    const { result } = renderHook(() => useStream("cv_1"));
    await act(async () => { FakeEventSource.last.fail(); });
    await waitFor(() => expect(result.current.link).toBe("unavailable"));
    const opened = FakeEventSource.all.length;
    await act(async () => { await vi.advanceTimersByTimeAsync(3100); });
    expect(FakeEventSource.all.length).toBe(opened); // no stream opened while down
    health.mockResolvedValue(true);
    await act(async () => { await vi.advanceTimersByTimeAsync(6500); });
    act(() => FakeEventSource.last.open());
    expect(result.current.link).toBe("live");
  });

  it("treats a silent stream as dropped", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const { result } = renderHook(() => useStream("cv_1"));
    const first = FakeEventSource.last;
    act(() => first.open());
    await act(async () => { await vi.advanceTimersByTimeAsync(14_500); });
    expect(first.closed).toBe(true);
    expect(["reconnecting", "live"]).toContain(result.current.link);
  });

  it("shows server errors and clears progress", () => {
    const { result } = renderHook(() => useStream("cv_1"));
    const es = FakeEventSource.last;
    act(() => es.emit("progress", { stage: "sql" }, 1));
    expect(result.current.progress).toBe("sql");
    act(() => es.emit("error", { code: "unavailable", message: "Assist unavailable for this turn" }, 2));
    expect(result.current.progress).toBeNull();
    expect(result.current.error).toMatch(/unavailable/);
  });

  it("clears a turn's error when the next turn starts or a suggestion arrives", () => {
    const { result } = renderHook(() => useStream("cv_1"));
    const es = FakeEventSource.last;
    act(() => es.emit("error", { code: "deadline", message: "Assist timed out for this turn" }, 1));
    expect(result.current.error).toMatch(/timed out/);
    act(() => es.emit("progress", { stage: "sql" }, 2));
    expect(result.current.error).toMatch(/timed out/); // a later stage of the same turn keeps it
    act(() => es.emit("progress", { stage: "planning" }, 3));
    expect(result.current.error).toBeNull();
    act(() => es.emit("error", { code: "unavailable", message: "Assist unavailable for this turn" }, 4));
    act(() => es.emit("suggestion.done", done({ suggestion_id: "sg_9" }), 5));
    expect(result.current.error).toBeNull();
  });

  it("starts clean for a new conversation", () => {
    const { result, rerender } = renderHook(({ c }) => useStream(c), { initialProps: { c: "cv_1" } });
    act(() => FakeEventSource.last.emit("suggestion.delta", { suggestion_id: "sg_1", text: "A" }, 9));
    rerender({ c: "cv_2" });
    expect(result.current.cards).toEqual([]);
    expect(FakeEventSource.all[0].closed).toBe(true);
    expect(FakeEventSource.last.url).toContain("cv_2");
    expect(FakeEventSource.last.url).toContain("last_event_id=0");
  });
});
