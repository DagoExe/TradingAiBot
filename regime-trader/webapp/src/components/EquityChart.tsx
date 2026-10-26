import { useMemo, useState } from "react";
import type { PointerEvent } from "react";
import { TONE_TEXT, money, num, signedMoney, signedPct, tone, when } from "../lib/format.ts";
import type { HistoryPoint } from "../lib/types.ts";
import { cx } from "./ui.tsx";

const W = 800;
const PAD = 6;

const STROKE = { gain: "var(--color-gain)", loss: "var(--color-loss)", flat: "var(--color-dim)" };

/**
 * The account's value over the selected range. The line is green or red by
 * whether the range ended above or below where it started — the same
 * question the hero figure answers for today. Drag or hover to read any
 * point; the readout replaces the range summary while you do.
 */
export function EquityChart({ points, height = 180 }: { points: HistoryPoint[]; height?: number }) {
  const series = useMemo(() => points.filter((p) => num(p.nav) > 0), [points]);
  const [hover, setHover] = useState<number | null>(null);

  if (series.length < 2) {
    return (
      <div className="flex items-center justify-center text-sm text-dim" style={{ height }}>
        {series.length ? "Raccolgo i primi dati…" : "Ancora nessuno storico per questo periodo."}
      </div>
    );
  }

  const navs = series.map((p) => p.nav);
  let lo = Math.min(...navs), hi = Math.max(...navs);
  const span = hi - lo || Math.max(hi * 0.001, 1);
  lo -= span * 0.1;
  hi += span * 0.1;

  const n = series.length, H = height;
  const x = (i: number) => PAD + (i / (n - 1)) * (W - 2 * PAD);
  const y = (v: number) => H - PAD - ((v - lo) / (hi - lo)) * (H - 2 * PAD);

  let line = "";
  for (let i = 0; i < n; i++) line += `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(navs[i]).toFixed(1)} `;
  const area = `${line}L${x(n - 1).toFixed(1)} ${H} L${x(0).toFixed(1)} ${H} Z`;

  const first = navs[0], last = navs[n - 1];
  const t = tone(last - first);
  const stroke = STROKE[t];
  const at = hover ?? n - 1;

  function onMove(e: PointerEvent<HTMLDivElement>) {
    const r = e.currentTarget.getBoundingClientRect();
    const f = (e.clientX - r.left) / r.width;
    setHover(Math.max(0, Math.min(n - 1, Math.round(f * (n - 1)))));
  }

  return (
    <div>
      <div className="mb-2 h-5 text-[13px]">
        {hover === null ? (
          <span className={TONE_TEXT[t]}>
            {signedMoney(last - first)} ({signedPct((last - first) / first)})
            <span className="ml-1.5 text-dim">nel periodo</span>
          </span>
        ) : (
          <span>
            <span className="font-medium">{money(navs[at])}</span>
            <span className="ml-1.5 text-dim">{when(series[at].timestamp)}</span>
          </span>
        )}
      </div>

      <div
        className="relative touch-pan-y select-none"
        onPointerMove={onMove}
        onPointerDown={onMove}
        onPointerLeave={() => setHover(null)}
        onPointerCancel={() => setHover(null)}
      >
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="block w-full" style={{ height }}
             role="img" aria-label={`Valore del conto da ${money(first)} a ${money(last)}`}>
          <defs>
            <linearGradient id="eqfill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={stroke} stopOpacity=".22" />
              <stop offset="100%" stopColor={stroke} stopOpacity="0" />
            </linearGradient>
          </defs>
          <path d={area} fill="url(#eqfill)" />
          <path d={`M${PAD} ${y(first).toFixed(1)} L${W - PAD} ${y(first).toFixed(1)}`} stroke="var(--color-line)"
                strokeWidth="1" strokeDasharray="3 5" fill="none" vectorEffect="non-scaling-stroke" />
          <path d={line} fill="none" stroke={stroke} strokeWidth="2" strokeLinejoin="round"
                vectorEffect="non-scaling-stroke" />
        </svg>
        {/* Marker and crosshair are HTML, not SVG: the SVG is stretched
            non-uniformly to fill its box, which would draw a circle as an
            ellipse. */}
        {hover !== null && (
          <div className="pointer-events-none absolute inset-y-0 w-px bg-dim/50"
               style={{ left: `${(x(at) / W) * 100}%` }} />
        )}
        <div className={cx("pointer-events-none absolute h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-4 ring-ink")}
             style={{ left: `${(x(at) / W) * 100}%`, top: `${(y(navs[at]) / H) * 100}%`, background: stroke }} />
      </div>
    </div>
  );
}
