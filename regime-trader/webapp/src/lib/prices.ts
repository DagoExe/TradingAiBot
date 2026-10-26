import { usePoll } from "./api.ts";
import type { BarsPayload, FillsPayload } from "./types.ts";

/** One symbol's bars and the bot's fills on it, refreshed together. */
export function usePriceData(symbol: string | null, everyMs = 15000) {
  const bars = usePoll<BarsPayload>(
    "/api/bars?limit=300" + (symbol ? "&symbol=" + encodeURIComponent(symbol) : ""), everyMs,
  );
  // Until the bars say which symbol is primary, there is nothing to ask for.
  const resolved = symbol ?? bars.data?.symbol ?? null;
  const fills = usePoll<FillsPayload>(resolved ? "/api/fills?symbol=" + encodeURIComponent(resolved) : null, everyMs);
  // The server answers an unknown symbol with its primary one, and the bars
  // of the previous symbol linger for one poll after a switch: either way,
  // bars that are not the requested symbol's are never drawn as if they were.
  let data = bars.data;
  if (data && symbol && data.symbol !== symbol) {
    data = data.symbols.includes(symbol)
      ? undefined
      : { ...data, available: false, bars: [], message: `Il bot non segue le barre di ${symbol}.` };
  }
  return {
    bars: data,
    // Fills for another symbol linger for one poll after a switch; never draw them.
    fills: fills.data?.symbol === resolved ? fills.data.fills : [],
    symbol: resolved,
  };
}

export const isIntraday = (timeframe: string | undefined) => /min|hour|^\d+[mh]$/i.test(timeframe ?? "");
