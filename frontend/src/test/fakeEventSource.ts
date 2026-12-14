// A controllable EventSource for tests.
type L = (e: { data?: string; lastEventId?: string }) => void;

export class FakeEventSource {
  static all: FakeEventSource[] = [];
  url: string;
  closed = false;
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  private listeners: Record<string, L[]> = {};
  constructor(url: string) { this.url = url; FakeEventSource.all.push(this); }
  addEventListener(type: string, fn: L) { (this.listeners[type] ??= []).push(fn); }
  close() { this.closed = true; }
  open() { this.onopen?.(); }
  emit(type: string, data: unknown, id?: number) {
    for (const fn of this.listeners[type] ?? []) fn({ data: JSON.stringify(data), lastEventId: id ? String(id) : "" });
  }
  fail() { this.onerror?.(); }
  static get last() { return FakeEventSource.all[FakeEventSource.all.length - 1]; }
}
