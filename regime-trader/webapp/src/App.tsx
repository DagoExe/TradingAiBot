import { useCallback, useEffect, useState } from "react";
import { Banners, Header } from "./components/Header.tsx";
import { PositionSheet } from "./components/PositionSheet.tsx";
import { TabBar } from "./components/TabBar.tsx";
import type { TabKey } from "./components/TabBar.tsx";
import { usePoll } from "./lib/api.ts";
import { botStatus } from "./lib/derive.ts";
import type { HistoryPayload, PerformancePayload, StatePayload, TradesPayload } from "./lib/types.ts";
import { Activity } from "./views/Activity.tsx";
import { Home } from "./views/Home.tsx";
import type { RangeKey } from "./views/Home.tsx";
import { Pro } from "./views/Pro.tsx";

// Per-viewer conveniences only. Storage can be missing or throw (private
// mode, a Telegram webview with storage off); the page works without it.
function remembered<T extends string>(key: string, allowed: readonly T[], fallback: T): T {
  try {
    const v = localStorage.getItem(key) as T | null;
    return v && allowed.includes(v) ? v : fallback;
  } catch {
    return fallback;
  }
}
function remember(key: string, value: string) {
  try { localStorage.setItem(key, value); } catch { /* not persisted, still works */ }
}

const TAB_KEYS = ["home", "activity", "pro"] as const;
const RANGE_KEYS = ["session", "1d", "7d", "30d", "all"] as const;

export function App() {
  const [tab, setTabState] = useState<TabKey>(() => remembered("rt.tab", TAB_KEYS, "home"));
  const [range, setRangeState] = useState<RangeKey>(() => remembered("rt.range", RANGE_KEYS, "session"));
  const [open, setOpen] = useState<string | null>(null);

  const setTab = (t: TabKey) => { setTabState(t); remember("rt.tab", t); window.scrollTo({ top: 0 }); };
  const setRange = (r: RangeKey) => { setRangeState(r); remember("rt.range", r); };
  const close = useCallback(() => setOpen(null), []);

  // Each endpoint is polled only while a visible tab shows it. The heavy two
  // (/api/performance runs the full analyzer, /api/trades re-reads the whole
  // log) change on the scale of a trade, not of a refresh, so once a minute.
  const state = usePoll<StatePayload>("/api/state", 5000);
  const history = usePoll<HistoryPayload>(
    tab !== "activity" ? `/api/history?limit=5000&range=${encodeURIComponent(range)}` : null, 5000,
  );
  const trades = usePoll<TradesPayload>(tab !== "home" ? "/api/trades?limit=500" : null, 60000);
  const performance = usePoll<PerformancePayload>(tab === "pro" ? "/api/performance" : null, 60000);

  const status = botStatus(state.data, state.error);
  const position = state.data?.positions?.find((p) => p.symbol === open);

  // A position that closes while its sheet is open takes the sheet with it.
  useEffect(() => { if (open && state.data && !position) setOpen(null); }, [open, state.data, position]);

  return (
    <>
      <Header state={state.data} status={status} />
      <main className="mx-auto max-w-5xl space-y-4 px-4 pb-[calc(96px+var(--safe-bottom))] pt-4">
        <Banners state={state.data} apiError={state.error} />
        {tab === "home" && (
          <Home state={state.data} history={history.data} range={range} onRange={setRange} onOpen={setOpen} />
        )}
        {tab === "activity" && <Activity state={state.data} trades={trades.data} />}
        {tab === "pro" && (
          <Pro state={state.data} history={history.data} range={range} onRange={setRange}
               performance={performance.data} trades={trades.data} />
        )}
      </main>
      <TabBar value={tab} onChange={setTab} />
      <PositionSheet position={position} onClose={close} />
    </>
  );
}
