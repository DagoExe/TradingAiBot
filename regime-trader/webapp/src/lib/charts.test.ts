import { test } from "node:test";
import assert from "node:assert/strict";

import { CASH_COLOR, HOLDING_COLORS, allocationSlices, fillsByBar, realised } from "./charts.ts";
import type { Bar, Fill, Position } from "./types.ts";

const bar = (ts: string): Bar => ({ timestamp: ts, open: 1, high: 1, low: 1, close: 1, volume: 1 });
const fill = (ts: string, side: "buy" | "sell", pl: number | null = null): Fill => ({
  timestamp: ts, kind: side === "buy" ? "OPEN" : "CLOSE", side, qty: 1, price: 1, realised_pl: pl,
});
const pos = (symbol: string, value: number) => ({ symbol, market_value: value } as Position);

const daily = [bar("2026-10-01 04:00:00+00:00"), bar("2026-10-02 04:00:00+00:00"), bar("2026-10-05 04:00:00+00:00")];

test("a fill lands on the bar it happened in, not on an equal timestamp", () => {
  const out = fillsByBar(daily, [fill("2026-10-01T15:32:00Z", "buy"), fill("2026-10-03T15:00:00Z", "sell")]);
  assert.deepEqual(out.map((b) => [b.index, b.buys.length, b.sells.length]), [[0, 1, 0], [1, 0, 1]]);
});

test("fills before the first bar are off the chart; after the last, on the last", () => {
  const out = fillsByBar(daily, [fill("2026-09-01T15:00:00Z", "buy"), fill("2026-10-09T15:00:00Z", "buy")]);
  assert.deepEqual(out.map((b) => b.index), [2]);
  assert.deepEqual(fillsByBar([], [fill("2026-10-01T15:00:00Z", "buy")]), []);
});

test("several fills on one bar share it, and their P&L is summed", () => {
  const [only] = fillsByBar(daily, [fill("2026-10-02T14:00:00Z", "sell", 30), fill("2026-10-02T16:00:00Z", "sell", -50)]);
  assert.equal(only.sells.length, 2);
  assert.equal(realised(only.sells), -20);
});

test("the four biggest holdings get a hue, the rest fold into Altri, cash closes the ring", () => {
  const s = allocationSlices([pos("A", 50), pos("B", 40), pos("C", 30), pos("D", 20), pos("E", 5), pos("F", 5)], 50);
  assert.deepEqual(s.map((x) => x.label), ["A", "B", "C", "D", "Altri (2)", "Liquidità"]);
  assert.deepEqual(s[4].members, ["E", "F"]);
  assert.equal(s[5].color, CASH_COLOR);
  assert.equal(s.reduce((t, x) => t + x.share, 0), 1);
});

test("colours follow the symbol, not its rank by value", () => {
  const before = allocationSlices([pos("SPY", 50), pos("QQQ", 40)], 0);
  const after = allocationSlices([pos("SPY", 40), pos("QQQ", 50)], 0);
  const colour = (s: typeof before, k: string) => s.find((x) => x.key === k)!.color;
  assert.equal(colour(before, "SPY"), colour(after, "SPY"));
  assert.equal(colour(before, "QQQ"), HOLDING_COLORS[0]);
});

test("a single leftover holding keeps its name", () => {
  const s = allocationSlices([pos("A", 5), pos("B", 4), pos("C", 3), pos("D", 2), pos("E", 1)], 0);
  assert.equal(s[4].label, "E");
});

test("borrowed cash is not a slice", () => {
  assert.deepEqual(allocationSlices([pos("SPY", 100)], -20).map((x) => x.key), ["SPY"]);
  assert.deepEqual(allocationSlices([], 0), []);
});
