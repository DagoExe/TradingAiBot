import { useState } from "react";
import type { ReactNode } from "react";
import { Card, Empty, Heading, Segmented } from "../../components/ui.tsx";
import { usePoll } from "../../lib/api.ts";
import { money, signedPct, when } from "../../lib/format.ts";
import type { BarsPayload, Position } from "../../lib/types.ts";

const W = 1000, H = 340;
const L = 8, R = 66, T = 12;        // right margin holds the price axis
const PH = 236;                     // price plot height
const VT = T + PH + 18, VH = 40;    // volume band
const UP = "var(--color-gain)", DOWN = "var(--color-loss)";

/** OHLC candles with volume and the open position's entry and stop. */
export function CandlesCard({ positions, className }: { positions: Position[]; className?: string }) {
  const [symbol, setSymbol] = useState<string | null>(null);
  const { data } = usePoll<BarsPayload>(
    "/api/bars?limit=300" + (symbol ? "&symbol=" + encodeURIComponent(symbol) : ""), 15000,
  );
  const current = symbol ?? data?.symbol ?? null;
  const pos = positions.find((p) => p.symbol === current);
  const bars = data?.bars ?? [];
  const first = bars[0], last = bars[bars.length - 1];

  return (
    <Card className={className}>
      <Heading aside={last && first?.close
        ? `${data?.timeframe} · ${bars.length} barre · ${money(last.close)} (${signedPct((last.close - first.close) / first.close)})`
        : data?.timeframe}>
        Candele OHLC
      </Heading>
      {(data?.symbols.length ?? 0) > 0 && current && (
        <div className="mb-3">
          <Segmented label="Titolo" value={current} onChange={setSymbol}
                     items={(data?.symbols ?? []).map((s) => ({ key: s, label: s }))} />
        </div>
      )}
      {data?.available && bars.length >= 2
        ? <Candles payload={data} pos={pos} />
        : <Empty>{data?.message || (data ? "Ancora nessuna barra per questo titolo." : "Carico le barre…")}</Empty>}
    </Card>
  );
}

function Candles({ payload, pos }: { payload: BarsPayload; pos: Position | undefined }) {
  const bars = payload.bars;
  let hi = -Infinity, lo = Infinity, maxVol = 0;
  for (const b of bars) {
    hi = Math.max(hi, b.high);
    lo = Math.min(lo, b.low);
    maxVol = Math.max(maxVol, b.volume);
  }
  // Entry / stop overlays must stay inside the visible price range.
  for (const v of [pos?.avg_entry_price, pos?.stop_price]) {
    if (v && v > 0) { hi = Math.max(hi, v); lo = Math.min(lo, v); }
  }
  const span = hi - lo || Math.max(hi * 0.01, 1);
  hi += span * 0.06;
  lo -= span * 0.06;

  const n = bars.length, plotW = W - L - R, step = plotW / n;
  const cw = Math.max(1, Math.min(14, step * 0.68));
  const x = (i: number) => L + step * (i + 0.5);
  const y = (v: number) => T + PH - ((v - lo) / (hi - lo)) * PH;
  const out: ReactNode[] = [];

  for (let g = 0; g <= 4; g++) {
    const price = lo + (hi - lo) * (g / 4), gy = y(price);
    out.push(
      <line key={`g${g}`} x1={L} y1={gy} x2={W - R} y2={gy} stroke="var(--color-line)" strokeWidth={1}
            strokeDasharray={g === 0 ? undefined : "3 5"} vectorEffect="non-scaling-stroke" />,
      <text key={`gl${g}`} x={W - R + 6} y={gy + 3.5} fill="var(--color-faint)" fontSize={11}>{price.toFixed(2)}</text>,
    );
  }

  bars.forEach((b, i) => {
    const up = b.close >= b.open, c = up ? UP : DOWN, cx = x(i);
    if (maxVol) {
      const vh = Math.max(1, (b.volume / maxVol) * VH);
      out.push(<rect key={`v${i}`} x={cx - cw / 2} y={VT + VH - vh} width={cw} height={vh} fill={c} opacity={0.25} />);
    }
    const top = y(Math.max(b.open, b.close)), bot = y(Math.min(b.open, b.close));
    out.push(
      <line key={`w${i}`} x1={cx} y1={y(b.high)} x2={cx} y2={y(b.low)} stroke={c} strokeWidth={1} vectorEffect="non-scaling-stroke" />,
      <rect key={`b${i}`} x={cx - cw / 2} y={top} width={cw} height={Math.max(1, bot - top)} fill={c} fillOpacity={0.55}
            stroke={c} strokeWidth={1} vectorEffect="non-scaling-stroke" />,
    );
  });

  const overlay = (value: number | null | undefined, label: string) => {
    if (!value || value <= 0) return;
    const ly = y(value);
    out.push(
      <line key={`o${label}`} x1={L} y1={ly} x2={W - R} y2={ly} stroke="var(--color-fg)" strokeOpacity={0.6}
            strokeWidth={1} strokeDasharray="5 4" vectorEffect="non-scaling-stroke" />,
      <text key={`ol${label}`} x={L + 4} y={ly - 4} fill="var(--color-dim)" fontSize={10}>{label} {value.toFixed(2)}</text>,
    );
  };
  overlay(pos?.avg_entry_price, "ingresso");
  overlay(pos?.stop_price, "stop");

  const last = bars[n - 1], ly = y(last.close);
  out.push(
    <rect key="lc" x={W - R + 2} y={ly - 8} width={R - 6} height={16} rx={3} fill={last.close >= last.open ? UP : DOWN} />,
    <text key="lcl" x={W - R + 6} y={ly + 3.5} fill="var(--color-ink)" fontSize={11} fontWeight={700}>{last.close.toFixed(2)}</text>,
  );
  [0, Math.floor((n - 1) / 2), n - 1].forEach((i, k) => {
    out.push(
      <text key={`t${k}`} x={x(i)} y={H - 6} fill="var(--color-faint)" fontSize={11}
            textAnchor={k === 0 ? "start" : k === 2 ? "end" : "middle"}>{when(bars[i].timestamp)}</text>,
    );
  });

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full" style={{ aspectRatio: `${W} / ${H}` }}
         role="img" aria-label={`Candele di ${payload.symbol}`}>
      {out}
    </svg>
  );
}
