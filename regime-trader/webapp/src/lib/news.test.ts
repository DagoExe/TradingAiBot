// Run with `npm test` (Node's built-in runner; Node strips the types).

import { test } from "node:test";
import assert from "node:assert/strict";

import {
  blockedDays, eventLabelIt, heldToday, newsMode, reasonIt, sessionDay, sourceName, sourcesDown,
} from "./news.ts";
import type { NewsBlock } from "./types.ts";

const block: NewsBlock = {
  enabled: true, enforce: true, action: "block",
  sources: [
    { name: "calendar_file", needed: true, configured: true, ok: true },
    { name: "finnhub", needed: true, configured: true, ok: false, error: "HTTP 401" },
    { name: "sec_edgar", needed: true, configured: false, ok: null },
    { name: "alpaca_news", needed: false, configured: true, ok: false },
  ],
  today: [
    { symbol: "SPY", action: "block", enforced: true, reasons: "FOMC later this session" },
    { symbol: "QQQ", action: "allow", unavailable: "news_sentiment" },
    { symbol: "AAPL", action: "scale", enforced: true, reasons: "sentiment -0.41 over 5 headlines in 24h" },
  ],
};

test("the three states of the filter", () => {
  assert.equal(newsMode(undefined), "off");
  assert.equal(newsMode({ enabled: false }), "off");
  assert.equal(newsMode({ enabled: true, enforce: false }), "shadow");
  assert.equal(newsMode(block), "enforced");
});

test("held back today = a block or a scale, never a row that only reports a source", () => {
  assert.deepEqual(heldToday(block).map((v) => v.symbol), ["SPY", "AAPL"]);
  assert.deepEqual(heldToday(undefined), []);
});

test("only a source a rule needs can be 'down'; a missing credential counts", () => {
  assert.deepEqual(sourcesDown(block).map((s) => s.name), ["finnhub", "sec_edgar"]);
  assert.deepEqual(sourcesDown({ enabled: false, sources: block.sources }), []);
  assert.equal(sourceName("sec_edgar"), "SEC EDGAR");
  assert.equal(sourceName("something_new"), "something_new");
});

test("event labels in Italian", () => {
  assert.equal(eventLabelIt("FOMC"), "Riunione Fed (FOMC)");
  assert.equal(eventLabelIt("CPI"), "Inflazione USA (CPI)");
  assert.equal(eventLabelIt("NFP"), "Lavoro USA (NFP)");
  assert.equal(eventLabelIt("AAPL earnings"), "Trimestrale AAPL");
  assert.equal(eventLabelIt(undefined), "Evento");
});

test("every shape a reason can take is translated", () => {
  assert.equal(reasonIt("FOMC later this session"), "Riunione Fed (FOMC): oggi, a mercato aperto");
  assert.equal(reasonIt("CPI in 1 session"), "Inflazione USA (CPI): tra 1 seduta");
  assert.equal(reasonIt("NFP in 2 sessions"), "Lavoro USA (NFP): tra 2 sedute");
  assert.equal(reasonIt("AAPL earnings before this open"), "Trimestrale AAPL: uscito prima dell'apertura");
  assert.equal(reasonIt("AAPL earnings 1 session ago"), "Trimestrale AAPL: 1 seduta fa");
  assert.equal(reasonIt("sentiment -0.41 over 5 headlines in 24h"),
               "notizie molto negative (punteggio -0,41 su 5 titoli in 24 h)");
  assert.equal(reasonIt("META 8-K 2.05 filed 2024-02-13 10:00"),
               "META: comunicazione 8-K alla SEC (voce 2.05) del 13 feb");
});

test("several reasons, and one the page does not know", () => {
  assert.equal(reasonIt("CPI in 1 session; MSFT earnings in 1 session"),
               "Inflazione USA (CPI): tra 1 seduta · Trimestrale MSFT: tra 1 seduta");
  assert.equal(reasonIt("something new"), "something new");
  assert.equal(reasonIt(undefined), "");
});

test("a session date never slips to the day before", () => {
  assert.equal(sessionDay("2026-09-30"), "30 set");
  assert.equal(sessionDay("2026-01-01"), "1 gen");
  assert.equal(sessionDay("not a date"), "—");
  assert.equal(blockedDays(["2026-09-30"]), "30 set");
  assert.equal(blockedDays(["2026-09-30", "2026-10-01"]), "30 set e 1 ott");
  assert.equal(blockedDays([]), "");
});
