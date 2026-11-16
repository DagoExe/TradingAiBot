// The news / event filter block of /api/state, turned into what the page
// says.  The bot writes its reasons in English, for the log; the page is in
// Italian, so the handful of shapes a reason can take are translated here.

import type { NewsBlock, NewsSource, NewsVerdict } from "./types.ts";

export type NewsMode = "off" | "shadow" | "enforced";

/** off: not running.  shadow: it watches and logs.  enforced: it stops entries. */
export function newsMode(news: NewsBlock | undefined): NewsMode {
  if (!news?.enabled) return "off";
  return news.enforce ? "enforced" : "shadow";
}

export const NEWS_MODE_LABEL: Record<NewsMode, string> = {
  off: "spento",
  shadow: "solo osservazione",
  enforced: "attivo",
};

/** Today's verdicts that stopped (or would have stopped) a purchase. */
export function heldToday(news: NewsBlock | undefined): NewsVerdict[] {
  return (news?.today ?? []).filter((v) => v.action === "block" || v.action === "scale");
}

/** Sources a switched-on rule needs and cannot use right now. */
export function sourcesDown(news: NewsBlock | undefined): NewsSource[] {
  if (!news?.enabled) return [];
  return (news.sources ?? []).filter((s) => s.needed && !(s.ok && s.configured !== false));
}

export const SOURCE_NAME: Record<string, string> = {
  calendar_file: "Calendario macro (file)",
  alpaca_news: "Notizie Alpaca",
  sec_edgar: "SEC EDGAR",
  finnhub: "Finnhub (earnings)",
  news_sentiment: "Modello di sentiment",
};

export function sourceName(name: string | undefined): string {
  return SOURCE_NAME[name ?? ""] ?? name ?? "?";
}

/** "FOMC" → "Riunione Fed (FOMC)", "AAPL earnings" → "Trimestrale AAPL". */
export function eventLabelIt(label: string | undefined): string {
  const l = (label ?? "").trim();
  if (l === "FOMC") return "Riunione Fed (FOMC)";
  if (l === "CPI") return "Inflazione USA (CPI)";
  if (l === "NFP") return "Lavoro USA (NFP)";
  const earnings = /^(\S+) earnings$/.exec(l);
  if (earnings) return `Trimestrale ${earnings[1]}`;
  return l || "Evento";
}

const sessions = (n: number) => (n === 1 ? "1 seduta" : `${n} sedute`);

function onePartIt(part: string): string {
  let m = /^(.*) later this session$/.exec(part);
  if (m) return `${eventLabelIt(m[1])}: oggi, a mercato aperto`;
  m = /^(.*) before this open$/.exec(part);
  if (m) return `${eventLabelIt(m[1])}: uscito prima dell'apertura`;
  m = /^(.*) in (\d+) sessions?$/.exec(part);
  if (m) return `${eventLabelIt(m[1])}: tra ${sessions(Number(m[2]))}`;
  m = /^(.*) (\d+) sessions? ago$/.exec(part);
  if (m) return `${eventLabelIt(m[1])}: ${sessions(Number(m[2]))} fa`;
  m = /^sentiment ([+-]?[\d.]+) over (\d+) headlines in (\d+)h$/.exec(part);
  if (m) return `notizie molto negative (punteggio ${m[1].replace(".", ",")} su ${m[2]} titoli in ${m[3]} h)`;
  m = /^(\S+) 8-K (.+) filed (\d{4}-\d{2}-\d{2}) (\d{2}:\d{2})$/.exec(part);
  if (m) return `${m[1]}: comunicazione 8-K alla SEC (voce ${m[2]}) del ${sessionDay(m[3])}`;
  return part;
}

/** A filter reason ("CPI in 1 session; AAPL earnings in 1 session") in Italian. */
export function reasonIt(reason: string | undefined): string {
  return (reason ?? "").split("; ").filter(Boolean).map(onePartIt).join(" · ");
}

const DAY = new Intl.DateTimeFormat("it-IT", { day: "numeric", month: "short", timeZone: "UTC" });

/**
 * A session date ("2026-09-30") as "30 set".  Built at noon UTC and printed
 * in UTC, so that no viewer's time zone can move it to the day before.
 */
export function sessionDay(iso: string | undefined): string {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso ?? "");
  if (!m) return "—";
  return DAY.format(new Date(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]), 12)));
}

/** "30 set" or "30 set e 1 ott" — the sessions an event stops purchases in. */
export function blockedDays(days: string[] | undefined): string {
  const list = (days ?? []).map(sessionDay);
  if (list.length <= 1) return list.join("");
  return `${list.slice(0, -1).join(", ")} e ${list[list.length - 1]}`;
}
