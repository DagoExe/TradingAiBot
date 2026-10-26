import { useEffect, useMemo, useRef, useState } from "react";
import {
  CandlestickSeries, ColorType, CrosshairMode, HistogramSeries, LineSeries, LineStyle, TickMarkType,
  createChart, createSeriesMarkers,
} from "lightweight-charts";
import type {
  IChartApi, IPriceLine, ISeriesApi, ISeriesMarkersPluginApi, SeriesMarker, SeriesType, Time, UTCTimestamp,
} from "lightweight-charts";
import { fillsByBar, realised } from "../lib/charts.ts";
import type { BarFills } from "../lib/charts.ts";
import { TONE_TEXT, money, parseTs, shares, signedMoney, signedPct, tone, when } from "../lib/format.ts";
import type { Bar, Fill, Position } from "../lib/types.ts";
import { cx } from "./ui.tsx";

export type PriceMode = "line" | "candles";

/** The Phase 2 theme tokens, read off :root — the chart draws on a canvas and cannot use var(). */
function palette() {
  const css = getComputedStyle(document.documentElement);
  const v = (name: string, fallback: string) => css.getPropertyValue(name).trim() || fallback;
  return {
    fg: v("--color-fg", "#f5f5f5"), dim: v("--color-dim", "#a3a3a3"), faint: v("--color-faint", "#7a7a7a"),
    line: v("--color-line", "#262626"), raised: v("--color-raised", "#1d1d1d"),
    gain: v("--color-gain", "#00d47e"), loss: v("--color-loss", "#ff5a5f"), warn: v("--color-warn", "#f5a524"),
    font: v("--font-sans", "system-ui, sans-serif"),
  };
}

const toTime = (b: Bar) => Math.floor((parseTs(b.timestamp)?.getTime() ?? 0) / 1000) as UTCTimestamp;
const asDate = (t: Time) => new Date((t as number) * 1000);

const DAY = new Intl.DateTimeFormat("it-IT", { day: "numeric", month: "short" });
const MONTH = new Intl.DateTimeFormat("it-IT", { month: "short" });
const CLOCK = new Intl.DateTimeFormat("it-IT", { hour: "2-digit", minute: "2-digit" });

/**
 * One symbol's price with the bot's executions on it. Buys are neutral
 * up-arrows under the bar; sells are down-arrows over it, green when the sale
 * realised a gain and red when it realised a loss — the page's only colour
 * rule, applied to the one thing on this chart that is a P&L.
 *
 * Polled data arrives every few seconds. The chart is built once; a refresh
 * that only moves the last bar is applied with update(), so the line does
 * not redraw from scratch and a zoom the reader set is left alone.
 */
export function PriceChart({ symbol, bars, fills, position, mode = "line", height = 220, intraday = false }: {
  symbol: string;
  bars: Bar[];
  fills: Fill[];
  position?: Position;
  mode?: PriceMode;
  height?: number;
  intraday?: boolean;
}) {
  const box = useRef<HTMLDivElement>(null);
  const chart = useRef<IChartApi | null>(null);
  const main = useRef<ISeriesApi<SeriesType> | null>(null);
  const volume = useRef<ISeriesApi<"Histogram"> | null>(null);
  const markers = useRef<ISeriesMarkersPluginApi<Time> | null>(null);
  const priceLines = useRef<IPriceLine[]>([]);
  const shape = useRef({ key: "", first: 0, length: 0 });
  const [hover, setHover] = useState<number | null>(null);

  const byBar = useMemo(() => fillsByBar(bars, fills), [bars, fills]);
  const atBar = useMemo(() => new Map(byBar.map((b) => [b.index, b])), [byBar]);
  const t = bars.length >= 2 ? tone(bars[bars.length - 1].close - bars[0].close) : "flat";

  // The chart itself: created once, sized by its box.
  useEffect(() => {
    const c = palette();
    const api = createChart(box.current!, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: "transparent" },
        textColor: c.faint, fontFamily: c.font, fontSize: 11,
        attributionLogo: true,         // required by the library's licence
      },
      grid: { vertLines: { visible: false }, horzLines: { color: c.line, style: LineStyle.Dotted } },
      rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.12, bottom: 0.12 } },
      timeScale: { borderVisible: false, fixLeftEdge: true, fixRightEdge: true,
        tickMarkFormatter: (time: Time, type: TickMarkType) => {
          const d = asDate(time);
          if (type === TickMarkType.Year) return String(d.getFullYear());
          if (type === TickMarkType.Month) return MONTH.format(d);
          if (type === TickMarkType.DayOfMonth) return DAY.format(d);
          return CLOCK.format(d);
        },
      },
      crosshair: {
        mode: CrosshairMode.Magnet,
        vertLine: { color: c.dim, width: 1, style: LineStyle.Solid, labelBackgroundColor: c.raised },
        horzLine: { color: c.dim, width: 1, style: LineStyle.Dashed, labelBackgroundColor: c.raised },
      },
      localization: {
        locale: "it-IT",
        priceFormatter: (p: number) => p.toFixed(2),
        timeFormatter: (time: Time) => when(asDate(time).toISOString()),
      },
      // A vertical swipe on a phone scrolls the page, not the chart.
      handleScroll: { vertTouchDrag: false },
      handleScale: { axisPressedMouseMove: { price: false, time: true } },
    });
    api.subscribeCrosshairMove((p) => {
      setHover(p.logical === undefined || p.point === undefined ? null : Math.round(p.logical));
    });
    chart.current = api;
    return () => {
      api.remove();
      chart.current = main.current = volume.current = markers.current = null;
      priceLines.current = [];
    };
  }, []);

  // Daily bars carry a meaningless 04:00 UTC stamp; only intraday shows a clock.
  useEffect(() => {
    chart.current?.applyOptions({ timeScale: { timeVisible: intraday } });
  }, [intraday]);

  // The series for the chosen mode; switching mode rebuilds them.
  useEffect(() => {
    const api = chart.current;
    if (!api) return;
    const c = palette();
    if (mode === "candles") {
      main.current = api.addSeries(CandlestickSeries, {
        upColor: c.gain, downColor: c.loss, borderVisible: false, wickUpColor: c.gain, wickDownColor: c.loss,
        priceLineVisible: false,
      });
      volume.current = api.addSeries(HistogramSeries, { priceScaleId: "vol", priceFormat: { type: "volume" },
        lastValueVisible: false, priceLineVisible: false });
      api.priceScale("vol").applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
    } else {
      main.current = api.addSeries(LineSeries, {
        lineWidth: 2, priceLineVisible: false, crosshairMarkerRadius: 4,
        crosshairMarkerBorderColor: "transparent",
      });
    }
    markers.current = createSeriesMarkers(main.current, []);
    shape.current = { key: "", first: 0, length: 0 };     // force a full setData below
    return () => {
      markers.current?.detach();
      if (main.current) api.removeSeries(main.current);
      if (volume.current) api.removeSeries(volume.current);
      main.current = volume.current = markers.current = null;
      priceLines.current = [];
    };
  }, [mode]);

  // Data, markers and price lines on every refresh.
  useEffect(() => {
    const api = chart.current, series = main.current;
    if (!api || !series || !bars.length) return;
    const c = palette();
    const times = bars.map(toTime);
    const line = bars.map((b, i) => ({ time: times[i], value: b.close }));
    const candles = bars.map((b, i) => ({ time: times[i], open: b.open, high: b.high, low: b.low, close: b.close }));
    const vols = bars.map((b, i) => ({ time: times[i], value: b.volume,
      color: (b.close >= b.open ? c.gain : c.loss) + "40" }));

    const key = `${symbol}|${mode}`;
    const prev = shape.current;
    const sameSeries = prev.key === key && prev.first === times[0];
    if (sameSeries && (bars.length === prev.length || bars.length === prev.length + 1)) {
      // The common refresh: the last bar moved, or one new bar arrived.
      const i = bars.length - 1;
      series.update(mode === "candles" ? candles[i] : line[i]);
      volume.current?.update(vols[i]);
    } else {
      series.setData(mode === "candles" ? candles : line);
      volume.current?.setData(vols);
      if (prev.key !== key) api.timeScale().fitContent();
    }
    shape.current = { key, first: times[0], length: bars.length };

    if (mode === "line") series.applyOptions({ color: t === "loss" ? c.loss : t === "gain" ? c.gain : c.dim });

    const ms: SeriesMarker<Time>[] = [];
    for (const b of byBar) {
      if (b.buys.length) {
        ms.push({ time: times[b.index], position: "belowBar", shape: "arrowUp", color: c.fg,
          text: b.buys.length > 1 ? `A×${b.buys.length}` : "A" });
      }
      if (b.sells.length) {
        const pl = realised(b.sells);
        ms.push({ time: times[b.index], position: "aboveBar", shape: "arrowDown",
          color: pl < 0 ? c.loss : pl > 0 ? c.gain : c.dim,
          text: b.sells.length > 1 ? `V×${b.sells.length}` : "V" });
      }
    }
    markers.current?.setMarkers(ms);

    for (const pl of priceLines.current) series.removePriceLine(pl);
    priceLines.current = [];
    const level = (price: number | null | undefined, title: string, color: string) => {
      if (price && price > 0) {
        priceLines.current.push(series.createPriceLine({
          price, title, color, lineWidth: 1, lineStyle: LineStyle.Dashed, axisLabelVisible: true,
        }));
      }
    };
    level(position?.avg_entry_price, "ingresso", c.dim);
    level(position?.stop_price, "stop", c.warn);
    level(position?.trim_above_price, "riduco", c.faint);
  }, [bars, byBar, position, mode, symbol, t]);

  const i = hover !== null && hover >= 0 && hover < bars.length ? hover : null;
  return (
    <div>
      <Readout bars={bars} index={i} fills={i !== null ? atBar.get(i) : undefined} />
      <div ref={box} style={{ height }} className="w-full" role="img"
           aria-label={`Prezzo di ${symbol} con acquisti e vendite del bot`} />
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-dim">
        <span><span className="text-fg">▲ A</span> acquisto</span>
        <span>▼ V vendita: <span className="text-gain">guadagno</span> / <span className="text-loss">perdita</span></span>
        {position && <span>linee: ingresso, stop, riduzione</span>}
      </div>
    </div>
  );
}

/** The line above the chart: the window's change, or the hovered bar and its fills. */
function Readout({ bars, index, fills }: { bars: Bar[]; index: number | null; fills?: BarFills }) {
  if (bars.length < 2) return <div className="mb-2 h-5" />;
  if (index === null) {
    const first = bars[0].close, last = bars[bars.length - 1].close;
    return (
      <div className="mb-2 h-5 text-[13px]">
        <span className="font-medium">{money(last)}</span>
        <span className={cx("ml-1.5", TONE_TEXT[tone(last - first)])}>{signedPct((last - first) / first)}</span>
        <span className="ml-1.5 text-dim">nel periodo</span>
      </div>
    );
  }
  const b = bars[index];
  const qty = (fs: Fill[]) => shares(fs.reduce((s, f) => s + f.qty, 0));
  return (
    <div className="mb-2 h-5 truncate text-[13px]">
      <span className="font-medium">{money(b.close)}</span>
      <span className="ml-1.5 text-dim">{when(b.timestamp)}</span>
      {fills?.buys.length ? <span className="ml-2">· comprate {qty(fills.buys)}</span> : null}
      {fills?.sells.length ? (
        <span className="ml-2">· vendute {qty(fills.sells)}{" "}
          <span className={TONE_TEXT[tone(realised(fills.sells))]}>{signedMoney(realised(fills.sells))}</span>
        </span>
      ) : null}
    </div>
  );
}
