// The handful of primitives every view is built from. Nothing here picks a
// colour except <Amount>, and it only ever picks gain or loss.

import type { ReactNode } from "react";
import { TONE_TEXT, signedMoney, signedPct, tone } from "../lib/format.ts";

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(" ");
}

export function Card({ children, className }: { children: ReactNode; className?: string }) {
  return <section className={cx("min-w-0 rounded-2xl bg-surface p-4 sm:p-5", className)}>{children}</section>;
}

export function Heading({ children, aside }: { children: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-3 flex items-baseline justify-between gap-3">
      <h2 className="text-[15px] font-semibold text-fg">{children}</h2>
      {aside != null && <div className="text-xs text-dim">{aside}</div>}
    </div>
  );
}

/** A P&L figure: signed, and green or red by its own sign. */
export function Amount({ value, pctValue, className }: { value: number; pctValue?: number; className?: string }) {
  return (
    <span className={cx(TONE_TEXT[tone(value)], className)}>
      {signedMoney(value)}
      {pctValue !== undefined && <span className="ml-1.5 opacity-90">({signedPct(pctValue)})</span>}
    </span>
  );
}

/** A percentage that is itself a gain or a loss. */
export function Percent({ value, digits = 2, className }: { value: number; digits?: number; className?: string }) {
  return <span className={cx(TONE_TEXT[tone(value)], className)}>{signedPct(value, digits)}</span>;
}

export function Stat({ label, children, hint, muted }: {
  label: string; children: ReactNode; hint?: string;
  /** Greyed: a figure the sample is too small to state as fact. */
  muted?: boolean;
}) {
  return (
    <div className="min-w-0 rounded-xl bg-raised px-3 py-2.5">
      <div className="truncate text-[11px] text-dim">{label}</div>
      <div className={cx("mt-0.5 truncate text-base font-semibold", muted && "text-faint")}>{children}</div>
      {hint && <div className="mt-0.5 text-[11px] leading-snug text-faint">{hint}</div>}
    </div>
  );
}

export function StatGrid({ children }: { children: ReactNode }) {
  return <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">{children}</div>;
}

export interface Segment<K extends string> { key: K; label: string }

export function Segmented<K extends string>({
  items, value, onChange, label,
}: { items: Segment<K>[]; value: K; onChange: (k: K) => void; label: string }) {
  return (
    <div role="tablist" aria-label={label} className="flex gap-1 overflow-x-auto">
      {items.map((it) => (
        <button
          key={it.key}
          type="button"
          role="tab"
          aria-selected={it.key === value}
          onClick={() => onChange(it.key)}
          className={cx(
            "shrink-0 rounded-full px-3 py-1.5 text-xs font-medium transition-colors",
            it.key === value ? "bg-fg text-ink" : "text-dim hover:bg-raised hover:text-fg",
          )}
        >
          {it.label}
        </button>
      ))}
    </div>
  );
}

/**
 * A usage bar: neutral until it reaches *warnAt* of its limit, then amber.
 * Pass `warnAt={Infinity}` for a bar where full is good (a probability).
 */
export function Meter({ fraction, label, warnAt = 0.66 }: { fraction: number; label: string; warnAt?: number }) {
  const f = Math.max(0, Math.min(1, fraction));
  return (
    <div className="h-1.5 overflow-hidden rounded-full bg-raised" role="meter" aria-label={label}
         aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(f * 100)}>
      <div className={cx("h-full rounded-full transition-[width] duration-500", f >= warnAt ? "bg-warn" : "bg-dim")}
           style={{ width: `${f * 100}%` }} />
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="py-6 text-center text-sm text-dim">{children}</p>;
}

export interface Column<R> {
  head: string;
  cell: (r: R) => ReactNode;
  /** Left-aligned (the label column); figures are right-aligned. */
  left?: boolean;
}

/** A dense table for Pro Mode. Scrolls sideways inside its card on a phone. */
export function Table<R>({ rows, columns, empty = "Ancora nulla da mostrare." }: {
  rows: R[]; columns: Column<R>[]; empty?: string;
}) {
  if (!rows.length) return <Empty>{empty}</Empty>;
  return (
    <div className="-mx-4 overflow-x-auto px-4 sm:-mx-5 sm:px-5">
      <table className="w-full min-w-max border-collapse text-[13px]">
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c.head} className={cx("whitespace-nowrap border-b border-line px-2 pb-2 text-[11px] font-medium text-dim first:pl-0 last:pr-0",
                                             c.left ? "text-left" : "text-right")}>
                {c.head}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-b border-line/60 last:border-0">
              {columns.map((c) => (
                <td key={c.head} className={cx("whitespace-nowrap px-2 py-2 first:pl-0 last:pr-0", c.left ? "text-left" : "text-right")}>
                  {c.cell(r)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
