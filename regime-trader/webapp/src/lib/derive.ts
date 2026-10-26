// What the page says, computed from what the server sends. Pure functions,
// so the decisions that matter (is the bot running? what did today make?)
// are unit-tested in derive.test.ts rather than eyeballed.

import { money, num, pct } from "./format.ts";
import type { Portfolio, Position, StatePayload } from "./types.ts";

// ── Bot status ─────────────────────────────────────────────────────────────

export type StatusKind = "running" | "paused" | "reduced" | "stale" | "waiting" | "halted" | "offline";

export interface BotStatus {
  kind: StatusKind;
  /** One or two words for the pill. */
  label: string;
  /** False for anything the owner should notice. */
  ok: boolean;
}

/**
 * The single answer to "is the bot doing its job?". It replaces four
 * separate header badges (mode, paused, halted, connection dot) and the
 * circuit-breaker level, which disagreed with each other after a restart.
 *
 * Order matters. An unreachable API makes everything else on screen old
 * news, so it wins. The halt lock wins over the breaker level: the level is
 * not persisted, the lock is, and the lock is what rejects entries.
 */
export function botStatus(state: StatePayload | undefined, apiError: string | null): BotStatus {
  if (apiError) return { kind: "offline", label: "Non raggiungibile", ok: false };
  if (!state) return { kind: "waiting", label: "Connessione…", ok: false };
  if (state.halt?.present) return { kind: "halted", label: "Bloccato", ok: false };
  if (!state.available) return { kind: "waiting", label: "In attesa del bot", ok: false };
  if (state.stale) return { kind: "stale", label: "Dati non aggiornati", ok: false };
  const level = String(state.risk?.cb_level || "NONE").toUpperCase();
  if (level.includes("HALT")) return { kind: "halted", label: "Bloccato", ok: false };
  if (state.trading?.signals_paused) return { kind: "paused", label: "In pausa", ok: false };
  if (level.includes("REDUCE")) return { kind: "reduced", label: "Rischio ridotto", ok: false };
  return { kind: "running", label: "Attivo", ok: true };
}

// ── Money ──────────────────────────────────────────────────────────────────

export interface Change {
  amount: number;
  /** Fraction of the base it is measured from. */
  pct: number;
}

/**
 * What the account made since today's open — realised and unrealised
 * together, which is what "today" means to an owner.
 *
 * Not pnl_today: that field is the total open (unrealised) P&L despite its
 * name, so a position bought last month and up 10% would show as a 10% day.
 */
export function todayChange(p: Portfolio | undefined): Change | null {
  const nav = num(p?.nav), open = num(p?.daily_open_equity);
  if (nav <= 0 || open <= 0) return null;
  return { amount: nav - open, pct: (nav - open) / open };
}

/** Everything since the account was funded; null when starting_capital is unset. */
export function sinceStart(p: Portfolio | undefined): Change | null {
  const nav = num(p?.nav), start = num(p?.starting_capital);
  if (nav <= 0 || start <= 0) return null;
  return { amount: nav - start, pct: (nav - start) / start };
}

export interface Allocation {
  invested: number;
  cash: number;
  /** invested / (invested + cash), for the split bar. */
  investedShare: number;
}

export function allocation(p: Portfolio | undefined, rows: Position[]): Allocation {
  let invested = rows.reduce((s, r) => s + num(r.market_value), 0);
  // A legacy snapshot lists symbols without values; the exposure figure is
  // the best the page has.
  if (!invested && num(p?.gross_exposure)) invested = num(p?.gross_exposure);
  const cash = num(p?.cash);
  const total = Math.max(invested, 0) + Math.max(cash, 0);
  return { invested, cash, investedShare: total > 0 ? Math.max(invested, 0) / total : 0 };
}

/** Biggest holding first — the order an owner scans a portfolio in. */
export function byValue(rows: Position[]): Position[] {
  return rows.slice().sort((a, b) => num(b.market_value) - num(a.market_value));
}

// ── Market mood ────────────────────────────────────────────────────────────

/**
 * The HMM label in words. Neutral wording on purpose, never green or red:
 * colour on this page means gain or loss, and "bull market" is neither.
 */
export function marketMood(name: string | undefined): string {
  const n = String(name || "").toUpperCase();
  const exact: Record<string, string> = {
    CRASH: "In forte calo",
    STRONG_BEAR: "In discesa",
    WEAK_BEAR: "Debole",
    NEUTRAL: "Laterale",
    WEAK_BULL: "In leggera salita",
    STRONG_BULL: "In salita",
    EUPHORIA: "Euforico",
    LOW: "Calmo",
    MID: "Nervoso",
    HIGH: "Agitato",
  };
  if (exact[n]) return exact[n];
  if (n.includes("BULL")) return "In salita";
  if (n.includes("BEAR")) return "In discesa";
  if (n.includes("CRASH") || n.includes("STRESS")) return "In forte calo";
  return "Non ancora noto";
}

// ── Exit plan ──────────────────────────────────────────────────────────────

export interface ExitLine {
  kind: "closing" | "stop" | "trim";
  text: string;
  /** "now": happening this bar. "soon": worth watching. */
  urgency?: "now" | "soon";
}

/**
 * "When does the bot sell this one", in words. Every position has two
 * exits — the stop that closes it, the trim that cuts it back when it grows
 * past its target — and both are stated as a price and as the move from here.
 */
export function exitPlan(p: Position): ExitLine[] {
  const price = num(p.current_price);
  const lines: ExitLine[] = [];

  if (p.closing_next) {
    lines.push({
      kind: "closing", urgency: "now",
      text: "La sto chiudendo adesso: ci sono più posizioni aperte del consentito e questa è fra le più in perdita.",
    });
  }

  if (p.stop_price && price > 0) {
    const down = Math.max((price - p.stop_price) / price, 0);
    lines.push({
      kind: "stop", urgency: down <= 0.02 ? "soon" : undefined,
      text: `Vendo tutto se scende a ${money(p.stop_price)}: da qui manca il ${pct(down, 1)}.`,
    });
  } else {
    lines.push({
      kind: "stop", urgency: "soon",
      text: "Nessun prezzo di sicurezza impostato: questa posizione non ha un'uscita automatica.",
    });
  }

  if (p.trim_above_price && price > 0) {
    if (p.trim_above_price <= price) {
      lines.push({
        kind: "trim", urgency: "soon",
        text: "Ne vendo una parte alla riapertura del mercato: è più grande di quanto dovrebbe.",
      });
    } else {
      lines.push({
        kind: "trim",
        text: `Ne vendo una parte se sale a ${money(p.trim_above_price)}, cioè +${pct((p.trim_above_price - price) / price, 1)} da qui.`,
      });
    }
  } else {
    lines.push({ kind: "trim", text: "Il peso giusto per questa posizione lo calcolo alla prossima barra." });
  }

  return lines;
}
