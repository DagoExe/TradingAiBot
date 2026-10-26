import { useCallback, useEffect, useRef, useState } from "react";

// The token rides in the address bar: Telegram opens the Mini App with
// ?token=… already appended (TelegramNotifier._webapp_url).
const TOKEN = new URLSearchParams(location.search).get("token") || "";

// The directory this page was loaded from — "/" at the domain root,
// "/trading/" under a tailscale-serve --set-path prefix. Read from the real
// address bar, so the page never needs to know the mount point.
const BASE = location.pathname.replace(/\/?$/, "/");

export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const rel = path.replace(/^\//, "");
  const url = BASE + rel + (TOKEN ? (rel.includes("?") ? "&" : "?") + "token=" + encodeURIComponent(TOKEN) : "");
  const r = await fetch(url, {
    headers: TOKEN ? { Authorization: "Bearer " + TOKEN } : {},
    cache: "no-store",
    signal,
  });
  if (r.status === 401) throw new Error("Token della dashboard mancante o errato (aggiungi ?token=… all'indirizzo).");
  if (!r.ok) throw new Error("HTTP " + r.status);
  return (await r.json()) as T;
}

export interface Poll<T> {
  data: T | undefined;
  error: string | null;
  refresh: () => void;
}

/**
 * Fetch *path* now and every *everyMs* after. `null` turns the poll off —
 * which is how a hidden tab avoids paying for data nobody is looking at.
 *
 * Polling also stops while the page itself is hidden (phone locked, Mini App
 * minimised) and resumes with an immediate fetch when it comes back: the
 * dashboard runs on a headless laptop, and a forgotten tab used to cost it
 * an analyzer run every minute, all night.
 *
 * The last good payload is kept on error, so a dropped request leaves the
 * numbers on screen and the status pill says they are old.
 */
export function usePoll<T>(path: string | null, everyMs: number): Poll<T> {
  const [data, setData] = useState<T>();
  const [error, setError] = useState<string | null>(null);
  const inFlight = useRef<AbortController | null>(null);

  const run = useCallback(() => {
    if (!path || document.hidden) return;
    inFlight.current?.abort();
    const ctl = new AbortController();
    inFlight.current = ctl;
    getJson<T>(path, ctl.signal)
      .then((d) => {
        if (ctl.signal.aborted) return;
        setData(d);
        setError(null);
      })
      .catch((e: unknown) => {
        if (ctl.signal.aborted) return;
        setError(e instanceof Error ? e.message : String(e));
      });
  }, [path]);

  useEffect(() => {
    if (!path) return;
    run();
    const id = window.setInterval(run, everyMs);
    const onVisible = () => { if (!document.hidden) run(); };
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      window.clearInterval(id);
      document.removeEventListener("visibilitychange", onVisible);
      inFlight.current?.abort();
    };
  }, [path, everyMs, run]);

  return { data, error, refresh: run };
}
