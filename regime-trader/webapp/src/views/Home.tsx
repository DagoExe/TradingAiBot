import { EquityChart } from "../components/EquityChart.tsx";
import { Amount, Card, Empty, Heading, Segmented, cx } from "../components/ui.tsx";
import type { Segment } from "../components/ui.tsx";
import { allocation, byValue, marketMood, sinceStart, todayChange } from "../lib/derive.ts";
import { TONE_TEXT, money, shares, signedPct, tone } from "../lib/format.ts";
import type { HistoryPayload, Position, StatePayload } from "../lib/types.ts";

export type RangeKey = "session" | "1d" | "7d" | "30d" | "all";

const RANGE_LABEL: Record<RangeKey, string> = {
  session: "Sessione", "1d": "24 h", "7d": "7 g", "30d": "30 g", all: "Tutto",
};

export function rangeSegments(ranges: string[] | undefined): Segment<RangeKey>[] {
  const keys = (ranges?.length ? ranges : ["session"]) as RangeKey[];
  return keys.filter((k) => k in RANGE_LABEL).map((k) => ({ key: k, label: RANGE_LABEL[k] }));
}

/**
 * Tier 1: what the account is worth, what it did today, and what it holds.
 * Everything a beginner needs, nothing they would have to look up.
 */
export function Home({ state, history, range, onRange, onOpen }: {
  state: StatePayload | undefined;
  history: HistoryPayload | undefined;
  range: RangeKey;
  onRange: (r: RangeKey) => void;
  onOpen: (symbol: string) => void;
}) {
  const p = state?.portfolio;
  const rows = byValue(state?.positions ?? []);
  const today = todayChange(p);
  const start = sinceStart(p);
  const alloc = allocation(p, rows);

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,380px)] lg:items-start">
      <div className="space-y-4">
        <Card>
          <div className="text-[13px] text-dim">Valore totale</div>
          <div className="mt-1 text-[40px] font-semibold leading-none tracking-tight sm:text-5xl">
            {p?.nav ? money(p.nav) : "—"}
          </div>
          <div className="mt-3 space-y-1 text-[15px]">
            {today && (
              <div><Amount value={today.amount} pctValue={today.pct} /> <span className="text-dim">oggi</span></div>
            )}
            {start && (
              <div className="text-[13px]">
                <Amount value={start.amount} pctValue={start.pct} /> <span className="text-dim">dall'inizio</span>
              </div>
            )}
          </div>
          {state?.available && (
            <div className="mt-3 text-[13px] text-dim">
              Mercato: <span className="text-fg">{marketMood(state.regime?.name)}</span>
            </div>
          )}

          <div className="mt-5">
            <EquityChart points={history?.points ?? []} />
          </div>
          <div className="mt-3">
            <Segmented label="Periodo del grafico" items={rangeSegments(history?.ranges)} value={range} onChange={onRange} />
          </div>
        </Card>
      </div>

      <div className="space-y-4">
        <Card>
          <Heading aside={rows.length ? `${rows.length} ${rows.length === 1 ? "titolo" : "titoli"}` : undefined}>
            Posizioni
          </Heading>
          {rows.length ? (
            <ul className="-mx-2">
              {rows.map((r) => <PositionRow key={r.symbol} p={r} onOpen={onOpen} />)}
            </ul>
          ) : (
            <Empty>Nessuna posizione aperta: tutto il capitale è liquido.</Empty>
          )}
        </Card>

        <Card>
          <Heading>Come è diviso il capitale</Heading>
          <div className="flex h-2 overflow-hidden rounded-full bg-raised" aria-hidden="true">
            <div className="h-full bg-fg/85 transition-[width] duration-500" style={{ width: `${alloc.investedShare * 100}%` }} />
          </div>
          <dl className="mt-3 grid grid-cols-2 gap-3 text-[13px]">
            <div>
              <dt className="flex items-center gap-1.5 text-dim"><i className="h-2 w-2 rounded-full bg-fg/85" />Investito</dt>
              <dd className="mt-0.5 text-[15px] font-medium">{money(alloc.invested)}</dd>
            </div>
            <div>
              <dt className="flex items-center gap-1.5 text-dim"><i className="h-2 w-2 rounded-full bg-raised ring-1 ring-line" />Liquidità</dt>
              <dd className="mt-0.5 text-[15px] font-medium">{money(alloc.cash)}</dd>
            </div>
          </dl>
          {alloc.cash < 0 && (
            <p className="mt-3 text-xs text-warn">Liquidità negativa: il conto sta usando denaro in prestito (margine).</p>
          )}
        </Card>
      </div>
    </div>
  );
}

function PositionRow({ p, onOpen }: { p: Position; onOpen: (s: string) => void }) {
  const t = tone(p.unrealised_pl);
  return (
    <li>
      <button
        type="button"
        onClick={() => onOpen(p.symbol)}
        className="flex w-full items-center gap-3 rounded-xl px-2 py-2.5 text-left transition-colors hover:bg-raised active:bg-raised"
      >
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-raised text-[11px] font-semibold">
          {p.symbol.slice(0, 4)}
        </span>
        <span className="min-w-0 flex-1">
          <span className="block text-[15px] font-medium">{p.symbol}</span>
          <span className="block truncate text-xs text-dim">
            {p.closing_next ? <span className="text-warn">In chiusura</span> : `${shares(p.qty)} azioni`}
          </span>
        </span>
        <span className="text-right">
          <span className="block text-[15px] font-medium">{money(p.market_value)}</span>
          <span className={cx("block text-xs", TONE_TEXT[t])}>{signedPct(p.unrealised_pl_pct)}</span>
        </span>
      </button>
    </li>
  );
}
