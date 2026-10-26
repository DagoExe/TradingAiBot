// Data shaping for the two chart components, kept apart from them so it can
// be tested without a DOM: which bar a fill belongs to, and how the capital
// splits into donut slices.

import { num, parseTs } from "./format.ts";
import type { Bar, Fill, Position } from "./types.ts";

// ── Fills on bars ──────────────────────────────────────────────────────────

export interface BarFills {
  /** Index into the bars array. */
  index: number;
  buys: Fill[];
  sells: Fill[];
}

/**
 * Attach every fill to the bar it happened in: the last bar that opened at
 * or before it. A chart marker can only sit on a bar, and a daily bar is
 * stamped 04:00 UTC while the fill happened at 15:32 — matching on equal
 * times would drop every marker. Fills older than the first bar are off the
 * chart and dropped; several on one bar share one marker per side.
 */
export function fillsByBar(bars: Bar[], fills: Fill[]): BarFills[] {
  const times = bars.map((b) => parseTs(b.timestamp)?.getTime() ?? NaN);
  const out = new Map<number, BarFills>();
  for (const f of fills) {
    const t = parseTs(f.timestamp)?.getTime();
    if (t === undefined || !times.length || t < times[0]) continue;
    // Binary search for the last bar time <= t.
    let lo = 0, hi = times.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (times[mid] <= t) lo = mid; else hi = mid - 1;
    }
    const slot = out.get(lo) ?? { index: lo, buys: [], sells: [] };
    (f.side === "buy" ? slot.buys : slot.sells).push(f);
    out.set(lo, slot);
  }
  return [...out.values()].sort((a, b) => a.index - b.index);
}

/** The P&L a bar's sells realised together — what colours the sell marker. */
export function realised(sells: Fill[]): number {
  return sells.reduce((s, f) => s + num(f.realised_pl), 0);
}

// ── Allocation donut ───────────────────────────────────────────────────────

/**
 * Categorical slots for holdings, validated (dataviz validate_palette.js,
 * dark, on the card surface #141414): every adjacent pair clears CVD ΔE 13
 * and normal-vision ΔE 19. Green, aqua and red are left out on purpose —
 * those mean gain and loss on this page — so four hues, not eight.
 */
export const HOLDING_COLORS = ["#3987e5", "#c98500", "#9085e9", "#d55181"] as const;
export const OTHERS_COLOR = "#8a8a8a";
export const CASH_COLOR = "#4a4a4a";

export interface Slice {
  key: string;
  label: string;
  value: number;
  /** Fraction of the donut. */
  share: number;
  color: string;
  /** Symbols folded into this slice ("Altri"). */
  members?: string[];
}

/**
 * Holdings and cash as donut slices: the biggest four by value get a hue
 * each, the rest fold into one "Altri" slice — a fifth hue would no longer
 * be told apart from the first four — and cash closes the ring in grey.
 *
 * Hues are dealt in alphabetical order of the four symbols, not by size, so
 * two holdings swapping places in value do not swap colours.
 */
export function allocationSlices(rows: Position[], cash: number, maxHoldings = HOLDING_COLORS.length): Slice[] {
  const held = rows.filter((r) => num(r.market_value) > 0)
    .sort((a, b) => num(b.market_value) - num(a.market_value));
  const top = held.slice(0, maxHoldings);
  const rest = held.slice(maxHoldings);
  const colorOf = new Map(top.map((r) => r.symbol).sort().map((s, i) => [s, HOLDING_COLORS[i]]));

  const slices: Omit<Slice, "share">[] = top.map((r) => ({
    key: r.symbol, label: r.symbol, value: num(r.market_value), color: colorOf.get(r.symbol)!,
  }));
  if (rest.length) {
    slices.push({
      // One leftover holding is named, not called "Altri (1)".
      key: "_others", label: rest.length === 1 ? rest[0].symbol : `Altri (${rest.length})`, color: OTHERS_COLOR,
      value: rest.reduce((s, r) => s + num(r.market_value), 0), members: rest.map((r) => r.symbol),
    });
  }
  // Negative cash is borrowed money, not a slice of the pie; the card says so
  // in words instead.
  if (cash > 0) slices.push({ key: "_cash", label: "Liquidità", value: cash, color: CASH_COLOR });

  const total = slices.reduce((s, x) => s + x.value, 0);
  return slices.map((x) => ({ ...x, share: total > 0 ? x.value / total : 0 }));
}
