// Number and time formatting. Money stays en-US ("$1,234.56") so the page and
// the Telegram messages print the same figure the same way; words are Italian.

const USD = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

/** A finite number, or 0. JSON from an old snapshot can carry null anywhere. */
export function num(v: unknown): number {
  const n = Number(v);
  return Number.isFinite(n) ? n : 0;
}

/** Rounds away the -0 that would otherwise print as "-$0.00". */
function cents(v: unknown): number {
  const n = num(v);
  return Math.abs(n) < 0.005 ? 0 : n;
}

export function money(v: unknown): string {
  return USD.format(cents(v));
}

export function signedMoney(v: unknown): string {
  const n = cents(v);
  return (n >= 0 ? "+" : "") + USD.format(n);
}

/** *v* is a fraction: 0.0123 → "1.23%". */
export function pct(v: unknown, digits = 2): string {
  const n = num(v) * 100;
  return (Math.abs(n) < 0.5 * 10 ** -digits ? 0 : n).toFixed(digits) + "%";
}

export function signedPct(v: unknown, digits = 2): string {
  const s = pct(v, digits);
  return s.startsWith("-") ? s : "+" + s;
}

export function ratio(v: unknown): string {
  return num(v).toFixed(2);
}

/** Fractional shares to at most four places, without trailing zeros. */
export function shares(q: unknown): string {
  return num(q).toLocaleString("en-US", { maximumFractionDigits: 4 });
}

export type Tone = "gain" | "loss" | "flat";

/** The only colour decision on the page: up is green, down is red. */
export function tone(v: unknown): Tone {
  const n = cents(v);
  return n > 0 ? "gain" : n < 0 ? "loss" : "flat";
}

export const TONE_TEXT: Record<Tone, string> = {
  gain: "text-gain",
  loss: "text-loss",
  flat: "text-dim",
};

/**
 * Parse the server's timestamps. They come in three spellings — ISO with a
 * "Z", ISO with an offset, and naive ISO that is UTC by convention (the bot
 * writes utcnow()) — plus pandas' space-separated form for bars.
 */
export function parseTs(ts: unknown): Date | null {
  if (!ts) return null;
  let s = String(ts).trim().replace(" ", "T");
  if (!/(Z|[+-]\d\d:?\d\d)$/.test(s)) s += "Z";
  const d = new Date(s);
  return Number.isNaN(d.getTime()) ? null : d;
}

const TIME = new Intl.DateTimeFormat("it-IT", { hour: "2-digit", minute: "2-digit" });
const DAY_TIME = new Intl.DateTimeFormat("it-IT", {
  day: "numeric", month: "short", hour: "2-digit", minute: "2-digit",
});
const DAY = new Intl.DateTimeFormat("it-IT", { day: "numeric", month: "short" });

/** Local "15:04" today, "26 ott, 15:04" on any other day. */
export function when(ts: unknown, now: Date = new Date()): string {
  const d = parseTs(ts);
  if (!d) return "—";
  return d.toDateString() === now.toDateString() ? TIME.format(d) : DAY_TIME.format(d);
}

export function day(ts: unknown): string {
  const d = parseTs(ts);
  return d ? DAY.format(d) : "—";
}

/** A duration in words: "40 s", "12 min", "3 h", "4 g". */
export function duration(seconds: unknown): string {
  const s = Math.max(0, num(seconds));
  if (s < 60) return Math.round(s) + " s";
  if (s < 3600) return Math.round(s / 60) + " min";
  if (s < 86400) return (s / 3600).toFixed(s < 36000 ? 1 : 0).replace(".0", "") + " h";
  return Math.round(s / 86400) + " g";
}
