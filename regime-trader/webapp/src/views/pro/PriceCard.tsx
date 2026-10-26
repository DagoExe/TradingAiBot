import { useState } from "react";
import { PriceChart } from "../../components/PriceChart.tsx";
import type { PriceMode } from "../../components/PriceChart.tsx";
import { Card, Empty, Heading, Segmented } from "../../components/ui.tsx";
import { isIntraday, usePriceData } from "../../lib/prices.ts";
import type { Position } from "../../lib/types.ts";

/** Any symbol the bot trades, as a line or as candles with volume. */
export function PriceCard({ positions, className }: { positions: Position[]; className?: string }) {
  const [symbol, setSymbol] = useState<string | null>(null);
  const [mode, setMode] = useState<PriceMode>("line");
  const { bars, fills, symbol: current } = usePriceData(symbol);
  const rows = bars?.bars ?? [];

  return (
    <Card className={className}>
      <Heading aside={bars?.timeframe ? `${bars.timeframe} · ${rows.length} barre` : undefined}>Prezzo e operazioni</Heading>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        {(bars?.symbols.length ?? 0) > 0 && current && (
          <Segmented label="Titolo" value={current} onChange={setSymbol}
                     items={(bars?.symbols ?? []).map((s) => ({ key: s, label: s }))} />
        )}
        <div className="ml-auto">
          <Segmented<PriceMode> label="Tipo di grafico" value={mode} onChange={setMode}
                                items={[{ key: "line", label: "Linea" }, { key: "candles", label: "Candele" }]} />
        </div>
      </div>
      {bars?.available && rows.length >= 2 && current
        ? <PriceChart symbol={current} bars={rows} fills={fills} mode={mode} height={300}
                      intraday={isIntraday(bars.timeframe)} position={positions.find((p) => p.symbol === current)} />
        : <Empty>{bars?.message || (bars ? "Ancora nessuna barra per questo titolo." : "Carico le barre…")}</Empty>}
    </Card>
  );
}
