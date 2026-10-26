// Run with `npm test` (Node's built-in runner; Node strips the types).

import { test } from "node:test";
import assert from "node:assert/strict";

import { allocation, botStatus, exitPlan, marketMood, sinceStart, todayChange } from "./derive.ts";
import { money, parseTs, pct, signedMoney, signedPct, tone } from "./format.ts";
import type { Position, StatePayload } from "./types.ts";

const live: StatePayload = {
  available: true, stale: false, halt: { present: false },
  risk: { cb_level: "NONE" }, trading: { signals_paused: false },
};

function position(over: Partial<Position> = {}): Position {
  return {
    symbol: "SPY", qty: 1, avg_entry_price: 100, current_price: 100, market_value: 100,
    unrealised_pl: 0, unrealised_pl_pct: 0, stop_price: 95, weight_pct: 0.1,
    regime_at_entry: "NEUTRAL", holding_bars: 3, target_value: null,
    trim_above_price: 110, closing_next: false, ...over,
  };
}

test("a healthy snapshot reads as running", () => {
  assert.equal(botStatus(live, null).kind, "running");
  assert.equal(botStatus(live, null).ok, true);
});

test("an unreachable API wins over everything, the halt lock included", () => {
  assert.equal(botStatus({ ...live, halt: { present: true } }, "HTTP 502").kind, "offline");
});

test("the halt lock wins over a breaker that reports NONE after a restart", () => {
  assert.equal(botStatus({ ...live, halt: { present: true } }, null).kind, "halted");
  assert.equal(botStatus({ available: false, halt: { present: true } }, null).kind, "halted");
});

test("stale, paused and reduced are each told apart", () => {
  assert.equal(botStatus({ ...live, stale: true }, null).kind, "stale");
  assert.equal(botStatus({ ...live, trading: { signals_paused: true } }, null).kind, "paused");
  assert.equal(botStatus({ ...live, risk: { cb_level: "REDUCE_50" } }, null).kind, "reduced");
  assert.equal(botStatus({ ...live, risk: { cb_level: "HALT_ALL" } }, null).kind, "halted");
  assert.equal(botStatus({ available: false }, null).kind, "waiting");
});

test("today is measured from the day's open equity, not from pnl_today", () => {
  const c = todayChange({ nav: 101_000, daily_open_equity: 100_000, pnl_today: 9_999 });
  assert.deepEqual(c, { amount: 1_000, pct: 0.01 });
  assert.equal(todayChange({ nav: 101_000 }), null);
});

test("since-start needs a configured starting capital", () => {
  assert.equal(sinceStart({ nav: 90_000 }), null);
  assert.deepEqual(sinceStart({ nav: 90_000, starting_capital: 100_000 }), { amount: -10_000, pct: -0.1 });
});

test("allocation falls back to gross exposure for a symbols-only snapshot", () => {
  const legacy = position({ market_value: 0 });
  assert.equal(allocation({ cash: 50, gross_exposure: 150 }, [legacy]).invested, 150);
  assert.equal(allocation({ cash: 100 }, [position({ market_value: 300 })]).investedShare, 0.75);
  assert.equal(allocation({ cash: -50 }, [position({ market_value: 300 })]).investedShare, 1);
});

test("market mood never guesses for an unknown label", () => {
  assert.equal(marketMood("STRONG_BULL"), "In salita");
  assert.equal(marketMood("LOW"), "Calmo");
  assert.equal(marketMood("UNKNOWN"), "Non ancora noto");
  assert.equal(marketMood(undefined), "Non ancora noto");
});

test("the exit plan names both exits and flags a stop within 2%", () => {
  const near = exitPlan(position({ current_price: 96, stop_price: 95 }));
  assert.deepEqual(near.map((l) => l.kind), ["stop", "trim"]);
  assert.equal(near[0].urgency, "soon");
  assert.equal(exitPlan(position())[0].urgency, undefined);
});

test("a missing stop and a closing position are both called out", () => {
  const lines = exitPlan(position({ stop_price: null, closing_next: true, trim_above_price: null }));
  assert.deepEqual(lines.map((l) => [l.kind, l.urgency]), [["closing", "now"], ["stop", "soon"], ["trim", undefined]]);
});

test("money and percentages never print a negative zero", () => {
  assert.equal(money(-0.001), "$0.00");
  assert.equal(signedMoney(-0.001), "+$0.00");
  assert.equal(signedMoney(-12.5), "-$12.50");
  assert.equal(pct(-0.00001), "0.00%");
  assert.equal(signedPct(0.0123), "+1.23%");
  assert.equal(signedPct(-0.0123), "-1.23%");
  assert.equal(tone(-0.001), "flat");
  assert.equal(tone(null), "flat");
});

test("naive timestamps are read as UTC, like the bot writes them", () => {
  assert.equal(parseTs("2026-10-07T21:59:16")?.toISOString(), "2026-10-07T21:59:16.000Z");
  assert.equal(parseTs("2026-10-07 04:00:00+00:00")?.toISOString(), "2026-10-07T04:00:00.000Z");
  assert.equal(parseTs("garbage"), null);
});
