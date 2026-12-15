import { useEffect, useRef, useState } from "react";
import { api, streamUrl, type Overview, type SuggestionDone, type Summary } from "./api";

export type Card = {
  id: string;
  text: string;
  status: "streaming" | "done" | "retracted";
  done?: SuggestionDone;
};
export type Link = "connecting" | "live" | "reconnecting" | "unavailable";

const SILENCE_MS = 12_000; // server pings every 5 s
const RETRY_MS = 3_000;

/** Subscribes to the conversation's SSE stream with its own liveness check: a proxy or
 *  load balancer can keep a dead stream open, so silence (no ping) counts as a drop.
 *  On reconnect it resumes after the last event id it saw; the server replays the rest. */
export function useStream(conv: string | null) {
  const [cards, setCards] = useState<Card[]>([]);
  const [progress, setProgress] = useState<string | null>(null);
  const [overview, setOverview] = useState<Overview | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [link, setLink] = useState<Link>("connecting");
  const lastId = useRef(0);

  useEffect(() => {
    if (!conv) return;
    setCards([]); setProgress(null); setSummary(null); setError(null); setLink("connecting");
    lastId.current = 0;
    let es: EventSource | null = null;
    let lastSeen = Date.now();
    let closed = false;
    let retryTimer: number | undefined;

    const handlers: Record<string, (d: any) => void> = {
      overview: (d) => setOverview(d.overview),
      // A turn-level error ("timed out", "unavailable") lasts until the next turn starts.
      progress: (d) => { setProgress(d.stage === "idle" ? null : d.stage); if (d.stage === "planning") setError(null); },
      "suggestion.delta": (d) => {
        setProgress(null);
        setError(null);
        setCards((cs) => {
          const i = cs.findIndex((c) => c.id === d.suggestion_id);
          if (i < 0) return [{ id: d.suggestion_id, text: d.text, status: "streaming" }, ...cs];
          const next = [...cs];
          next[i] = { ...next[i], text: next[i].text + d.text };
          return next;
        });
      },
      "suggestion.done": (d: SuggestionDone) => {
        setProgress(null);
        setError(null);
        setCards((cs) => {
          const card: Card = { id: d.suggestion_id, text: d.answer ?? "", status: "done", done: d };
          const i = cs.findIndex((c) => c.id === d.suggestion_id);
          if (i < 0) return [card, ...cs];
          const next = [...cs];
          next[i] = card;
          return next;
        });
      },
      "suggestion.retracted": (d) =>
        setCards((cs) => cs.map((c) => (c.id === d.suggestion_id ? { ...c, status: "retracted" } : c))),
      error: (d) => { setProgress(null); setError(d.message); },
      "summary.done": (d) => setSummary(d),
    };

    const open = () => {
      if (closed) return;
      es = new EventSource(`${streamUrl(conv)}&last_event_id=${lastId.current}`);
      es.onopen = () => { lastSeen = Date.now(); setLink("live"); };
      es.addEventListener("ping", () => { lastSeen = Date.now(); setLink("live"); });
      for (const [type, fn] of Object.entries(handlers)) {
        es.addEventListener(type, (e: MessageEvent) => {
          lastSeen = Date.now();
          if (!e.data) return; // connection-level "error" events carry no data
          const id = Number(e.lastEventId);
          if (id) {
            if (id <= lastId.current) return; // already applied (replay overlap)
            lastId.current = id;
          }
          fn(JSON.parse(e.data));
        });
      }
      es.onerror = () => drop();
    };

    const drop = async () => {
      es?.close();
      es = null;
      if (closed) return;
      setLink("reconnecting");
      window.clearTimeout(retryTimer);
      const up = await api.health();
      if (!up) setLink("unavailable");
      retryTimer = window.setTimeout(() => (up ? open() : drop()), RETRY_MS);
    };

    open();
    let ticks = 0;
    const watchdog = window.setInterval(async () => {
      if (!es) return;
      if (Date.now() - lastSeen > SILENCE_MS) return drop();
      // A draining or half-dead backend can keep an old stream open; check health too.
      if (++ticks % 3 === 0 && !(await api.health())) drop();
    }, 2000);
    return () => { closed = true; es?.close(); window.clearInterval(watchdog); window.clearTimeout(retryTimer); };
  }, [conv]);

  return { cards, progress, overview, setOverview, summary, setSummary, error, link };
}
