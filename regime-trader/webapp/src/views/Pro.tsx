import { useState } from "react";
import type { ReactNode } from "react";
import { Amount, Card, Empty, Heading, Meter, Percent, Segmented, Stat, StatGrid, Table, cx } from "../components/ui.tsx";
import { byValue } from "../lib/derive.ts";
import { duration, money, num, pct, ratio, shares, signedMoney, when } from "../lib/format.ts";
import type {
  BotEvent, HistoryPayload, PerformancePayload, Position, StatePayload, TradeRow, TradesPayload,
} from "../lib/types.ts";
import { rangeSegments } from "./Home.tsx";
import type { RangeKey } from "./Home.tsx";
import { NewsCard } from "./pro/NewsCard.tsx";
import { PriceCard } from "./pro/PriceCard.tsx";

/**
 * Tier 3: everything the bot knows, for the operator. Nothing from the old
 * page was dropped — it was moved here, behind one tap.
 */
export function Pro({ state, history, range, onRange, performance, trades }: {
  state: StatePayload | undefined;
  history: HistoryPayload | undefined;
  range: RangeKey;
  onRange: (r: RangeKey) => void;
  performance: PerformancePayload | undefined;
  trades: TradesPayload | undefined;
}) {
  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      <RegimeCard state={state} />
      <RiskCard state={state} />
      <DrawdownCard history={history} range={range} onRange={onRange} className="lg:col-span-2" />
      <PositionsTable rows={byValue(state?.positions ?? [])} className="lg:col-span-2" />
      <PerformanceCard d={performance} className="lg:col-span-2" />
      <TradesCard d={trades} className="lg:col-span-2" />
      <PriceCard positions={state?.positions ?? []} className="lg:col-span-2" />
      <NewsCard news={state?.news} className="lg:col-span-2" />
      <EventsCard events={state?.events ?? []} />
      <SystemCard state={state} />
    </div>
  );
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1.5 text-[13px]">
      <span className="text-dim">{label}</span>
      <span className="text-right">{children}</span>
    </div>
  );
}

// ── Regime ─────────────────────────────────────────────────────────────────

function RegimeCard({ state }: { state: StatePayload | undefined }) {
  const r = state?.regime ?? {};
  const stab = num(r.stability_bars);
  const win = num(r.flicker_window) || 20, fc = num(r.flicker_count);
  const hist = (r.history ?? []).slice(-6).reverse();
  return (
    <Card>
      <Heading>Regime HMM</Heading>
      <div className="text-2xl font-semibold">{r.name || "UNKNOWN"}</div>

      <div className="mt-4 space-y-3">
        <div>
          <Row label="Probabilità">{pct(r.probability, 1)}</Row>
          <Meter fraction={num(r.probability)} label="Probabilità del regime" warnAt={Infinity} />
        </div>
        <div>
          <Row label="Stabilità">{stab} {stab === 1 ? "barra" : "barre"}</Row>
          <div className="flex gap-1" aria-hidden="true">
            {Array.from({ length: 8 }, (_, i) => (
              <i key={i} className={cx("h-1.5 flex-1 rounded-full", i < stab ? "bg-fg/80" : "bg-raised")} />
            ))}
          </div>
        </div>
        <div>
          <Row label="Flicker">{fc} / {win} barre</Row>
          <Meter fraction={win ? fc / win : 0} label="Cambi di regime recenti" warnAt={0.2} />
        </div>
      </div>

      {hist.length > 0 && (
        <div className="mt-4 border-t border-line pt-3">
          <div className="mb-1 text-[11px] text-dim">Ultimi cambi</div>
          {hist.map((h, i) => (
            <Row key={i} label={when(h.timestamp)}>
              {h.regime ?? "?"} <span className="text-faint">p={pct(h.prob, 0)}</span>
            </Row>
          ))}
        </div>
      )}
    </Card>
  );
}

// ── Risk ───────────────────────────────────────────────────────────────────

function RiskCard({ state }: { state: StatePayload | undefined }) {
  const risk = state?.risk ?? {}, port = state?.portfolio ?? {}, trading = state?.trading ?? {};
  const locked = !!state?.halt?.present;
  const lvl = String(risk.cb_level || "NONE");
  // The lock wins over cb_level, always: the level is not persisted, so after
  // a restart it says NONE while the lock still rejects every entry.
  const level = locked ? "BLOCCATO (file di lock)" : lvl === "NONE" ? "NORMALE" : lvl;
  const bars: [string, number | undefined, number | undefined][] = [
    ["Giornaliero", risk.daily_dd_pct, risk.daily_dd_limit_pct],
    ["Settimanale", risk.weekly_dd_pct, risk.weekly_dd_limit_pct],
    ["Dal picco", risk.peak_dd_pct, risk.peak_dd_limit_pct],
  ];
  const trades = num(trading.daily_trades), maxTrades = num(trading.max_daily_trades) || 1;

  return (
    <Card>
      <Heading>Rischio e circuit breaker</Heading>
      <div className={cx("text-2xl font-semibold", (locked || lvl !== "NONE") && "text-warn")}>{level}</div>
      <p className="mt-1 text-xs text-dim">
        {locked
          ? "trading_halted.lock presente: nuove entrate rifiutate finché non viene cancellato a mano. Stop e riduzioni continuano."
          : "Nessun file di lock: le entrate sono permesse."}
      </p>

      <div className="mt-4 space-y-3">
        {bars.map(([label, used, lim]) => {
          const u = Math.abs(num(used)), l = Math.abs(num(lim)) || 1;
          return (
            <div key={label}>
              <Row label={`Drawdown ${label.toLowerCase()}`}>{pct(-u)} di {pct(-l)}</Row>
              <Meter fraction={u / l} label={`Drawdown ${label.toLowerCase()} rispetto al limite`} />
            </div>
          );
        })}
        <div>
          <Row label="Operazioni oggi">{trades} / {maxTrades}</Row>
          <Meter fraction={trades / maxTrades} label="Operazioni di oggi rispetto al limite" />
        </div>
      </div>

      <div className="mt-4 border-t border-line pt-2">
        <Row label="Equity al picco">{money(port.peak_equity)}</Row>
        <Row label="Apertura giorno">{money(port.daily_open_equity)}</Row>
        <Row label="Apertura settimana">{money(port.weekly_open_equity)}</Row>
        <Row label="Esposizione lorda">{money(port.gross_exposure)} · {pct(port.exposure_pct, 1)}</Row>
        <Row label="Leva">{num(port.leverage).toFixed(2)}x</Row>
        <Row label="P&L aperto (non realizzato)"><Amount value={num(port.pnl_today)} /></Row>
      </div>
    </Card>
  );
}

// ── Drawdown ───────────────────────────────────────────────────────────────

function DrawdownCard({ history, range, onRange, className }: {
  history: HistoryPayload | undefined; range: RangeKey; onRange: (r: RangeKey) => void; className?: string;
}) {
  const dds = (history?.points ?? []).map((p) => num(p.dd_pct));
  const W = 800, H = 90, PAD = 4;
  let body: ReactNode = <Empty>Ancora nessuno storico per questo periodo.</Empty>;
  let worst = 0;

  if (dds.length >= 2) {
    worst = Math.min(...dds);
    // Floor the scale: a series that never went underwater would otherwise
    // render rounding dust as a full-height canyon.
    const scale = Math.min(worst, -0.005);
    const n = dds.length;
    const x = (i: number) => PAD + (i / (n - 1)) * (W - 2 * PAD);
    const y = (v: number) => PAD + (Math.max(Math.min(v, 0), scale) / scale) * (H - 2 * PAD);
    let line = "";
    for (let i = 0; i < n; i++) line += `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(dds[i]).toFixed(1)} `;
    const area = `${line}L${x(n - 1).toFixed(1)} ${PAD} L${x(0).toFixed(1)} ${PAD} Z`;
    body = (
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="block h-[90px] w-full" role="img"
           aria-label={`Drawdown dal picco, peggiore ${pct(worst)}`}>
        <defs>
          <linearGradient id="ddfill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--color-loss)" stopOpacity="0" />
            <stop offset="100%" stopColor="var(--color-loss)" stopOpacity=".3" />
          </linearGradient>
        </defs>
        <path d={`M${PAD} ${PAD} L${W - PAD} ${PAD}`} stroke="var(--color-line)" strokeWidth="1" vectorEffect="non-scaling-stroke" />
        <path d={area} fill="url(#ddfill)" />
        <path d={line} fill="none" stroke="var(--color-loss)" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
      </svg>
    );
  }

  return (
    <Card className={className}>
      <Heading aside={dds.length >= 2 ? <>peggiore <span className="text-loss">{pct(worst)}</span></> : undefined}>
        Drawdown dal picco
      </Heading>
      {body}
      <div className="mt-3">
        <Segmented label="Periodo del drawdown" items={rangeSegments(history?.ranges)} value={range} onChange={onRange} />
      </div>
    </Card>
  );
}

// ── Positions ──────────────────────────────────────────────────────────────

function PositionsTable({ rows, className }: { rows: Position[]; className?: string }) {
  return (
    <Card className={className}>
      <Heading>Posizioni (dettaglio)</Heading>
      <Table
        rows={rows}
        empty="Nessuna posizione aperta."
        columns={[
          { head: "Titolo", left: true, cell: (p) => <span className="font-medium">{p.symbol}</span> },
          { head: "Qtà", cell: (p) => shares(p.qty) },
          { head: "Medio", cell: (p) => money(p.avg_entry_price) },
          { head: "Ultimo", cell: (p) => money(p.current_price) },
          { head: "P&L %", cell: (p) => <Percent value={p.unrealised_pl_pct} /> },
          { head: "P&L", cell: (p) => <Amount value={p.unrealised_pl} /> },
          { head: "Stop", cell: (p) => (p.stop_price ? money(p.stop_price) : "—") },
          { head: "Riduco sopra", cell: (p) => (p.trim_above_price ? money(p.trim_above_price) : "—") },
          { head: "Peso", cell: (p) => pct(p.weight_pct, 1) },
          { head: "Regime ingresso", cell: (p) => p.regime_at_entry },
          { head: "Barre", cell: (p) => p.holding_bars },
        ]}
      />
    </Card>
  );
}

// ── Live performance ───────────────────────────────────────────────────────

function PerformanceCard({ d, className }: { d: PerformancePayload | undefined; className?: string }) {
  if (!d || !d.available) {
    return (
      <Card className={className}>
        <Heading>Performance</Heading>
        <Empty>{d?.reason || (d ? "Metriche non disponibili." : "Calcolo le metriche…")}</Empty>
      </Card>
    );
  }
  const r = d.returns ?? {}, q = d.ratios ?? {}, dd = d.drawdown ?? {}, day = d.daily ?? {};
  // Below the sample-size threshold every figure is greyed: a Sharpe from
  // five daily returns is not a small Sharpe, it is not a Sharpe.
  const muted = !d.sufficient;
  const tile = (label: string, value: ReactNode) => <Stat key={label} label={label} muted={muted}>{value}</Stat>;
  const toned = (v: number, digits = 2) => (muted ? pct(v, digits) : <Percent value={v} digits={digits} />);

  return (
    <Card className={className}>
      <Heading aside={`${d.n_days} chiusure · ${d.first_day ?? "?"} → ${d.last_day ?? "?"} · rf ${pct(d.risk_free_rate, 1)}`}>
        Performance
      </Heading>
      <StatGrid>
        {tile("Sharpe", ratio(q.sharpe))}
        {tile("Sortino", ratio(q.sortino))}
        {tile("Calmar", ratio(q.calmar))}
        {tile("CAGR", toned(num(r.cagr), 1))}
        {tile("Volatilità annua", pct(r.vol, 1))}
        {tile("Rendimento totale", toned(num(r.total)))}
        {tile("Drawdown massimo", toned(-Math.abs(num(dd.max))))}
        {tile("Durata drawdown", `${num(dd.max_duration_days)} g`)}
        {tile("Sott'acqua più lungo", `${num(dd.longest_underwater_days)} g`)}
        {tile("Giorni positivi", pct(day.win_rate, 1))}
        {tile("Profit factor (giorni)", ratio(day.profit_factor))}
        {tile("Giorno peggiore", toned(num(day.worst_day)))}
      </StatGrid>
      <p className={cx("mt-3 text-xs leading-relaxed", muted ? "text-warn" : "text-faint")}>
        {muted
          ? `Provvisorio: ${d.n_days} chiusure giornaliere, sotto le ${d.min_days} necessarie per dare un rapporto come fatto. Annualizzare da così pochi rendimenti produce un numero sicuro di sé senza informazione dentro.`
          : "Giorni positivi e profit factor qui sono calcolati sui rendimenti giornalieri, non sulle operazioni: le versioni per operazione sono sotto e non coincideranno."}
      </p>
      <div className="mt-4">
        <Table
          rows={d.by_regime ?? []}
          columns={[
            { head: "Regime (giorni)", left: true, cell: (b) => b.regime },
            { head: "Giorni", cell: (b) => b.days },
            { head: "% tempo", cell: (b) => pct(b.pct_time, 0) },
            { head: "Rendimento", cell: (b) => <Percent value={b.total_return} /> },
            { head: "Sharpe", cell: (b) => ratio(b.sharpe) },
            { head: "Giorni positivi", cell: (b) => pct(b.win_rate, 0) },
          ]}
        />
      </div>
    </Card>
  );
}

// ── Realised trades ────────────────────────────────────────────────────────

function TradesCard({ d, className }: { d: TradesPayload | undefined; className?: string }) {
  if (!d || !d.count) {
    return (
      <Card className={className}>
        <Heading>Operazioni realizzate</Heading>
        <Empty>
          {d ? "Nessuna chiusura o riduzione registrata: logs/trade_log.jsonl si riempie con le uscite." : "Carico le operazioni…"}
        </Empty>
      </Card>
    );
  }
  const st = d.stats;
  return (
    <Card className={className}>
      <Heading aside={`${d.count} uscite`}>Operazioni realizzate</Heading>
      <StatGrid>
        <Stat label="Uscite">{st.n}</Stat>
        <Stat label="Percentuale vincenti">{pct(st.win_rate, 1)}</Stat>
        <Stat label="Vinte / perse">{st.wins} / {st.losses}</Stat>
        <Stat label="Profit factor">{ratio(st.profit_factor)}</Stat>
        <Stat label="Realizzato"><Amount value={st.realised} /></Stat>
        <Stat label="Vincita media"><Amount value={st.avg_win} /></Stat>
        <Stat label="Perdita media"><Amount value={-Math.abs(st.avg_loss)} /></Stat>
        <Stat label="Migliore"><Amount value={st.best} /></Stat>
        <Stat label="Peggiore"><Amount value={st.worst} /></Stat>
        <Stat label="Perdite di fila (max)">{st.max_consecutive_losses}</Stat>
        <Stat label="Tenuta media">{num(st.avg_holding_hours).toFixed(1)} h</Stat>
      </StatGrid>
      <div className="mt-4">
        <Table
          rows={d.by_regime}
          columns={[
            { head: "Regime all'ingresso", left: true, cell: (b) => b.regime },
            { head: "Uscite", cell: (b) => b.n },
            { head: "Vincenti", cell: (b) => pct(b.win_rate, 1) },
            { head: "Realizzato", cell: (b) => <Amount value={b.realised} /> },
            { head: "Vincita media", cell: (b) => money(b.avg_win) },
            { head: "Perdita media", cell: (b) => money(b.avg_loss) },
          ]}
        />
      </div>
      <div className="mt-4">
        <Table<TradeRow>
          rows={d.trades.slice(0, 40)}
          columns={[
            { head: "Quando", left: true, cell: (t) => when(t.timestamp) },
            { head: "Titolo", cell: (t) => t.symbol ?? "?" },
            { head: "Tipo", cell: (t) => t.kind ?? "" },
            { head: "Qtà", cell: (t) => shares(t.qty) },
            { head: "Prezzo", cell: (t) => money(t.price) },
            { head: "P&L", cell: (t) => <Amount value={num(t.realised_pl)} /> },
            { head: "P&L %", cell: (t) => <Percent value={num(t.realised_pl_pct)} /> },
            { head: "Regime", cell: (t) => t.regime_at_entry || "—" },
            { head: "Tenuta", cell: (t) => (num(t.holding_seconds) > 0 ? duration(t.holding_seconds) : "—") },
          ]}
        />
      </div>
    </Card>
  );
}

// ── Events ─────────────────────────────────────────────────────────────────

type EventFilter = "all" | "position" | "order";

function EventsCard({ events }: { events: BotEvent[] }) {
  const [filter, setFilter] = useState<EventFilter>("all");
  const shown = (filter === "all" ? events : events.filter((e) => String(e.kind || "").toLowerCase().includes(filter)))
    .slice().reverse();
  return (
    <Card>
      <Heading>Eventi recenti</Heading>
      <Segmented<EventFilter>
        label="Filtro eventi"
        value={filter}
        onChange={setFilter}
        items={[{ key: "all", label: "Tutti" }, { key: "position", label: "Posizioni" }, { key: "order", label: "Ordini" }]}
      />
      {shown.length ? (
        <ul className="mt-3 max-h-80 divide-y divide-line/60 overflow-y-auto">
          {shown.map((e, i) => (
            <li key={i} className="flex gap-3 py-2 text-[13px]">
              <time className="shrink-0 text-xs text-faint">{when(e.time)}</time>
              <span className="shrink-0 self-start rounded border border-line px-1.5 text-[10px] uppercase tracking-wide text-dim">
                {e.kind || "info"}
              </span>
              <span className="min-w-0 break-words text-fg/90">{e.text}</span>
            </li>
          ))}
        </ul>
      ) : (
        <Empty>{events.length ? "Nessun evento di questo tipo fra gli ultimi 25." : "Nessun evento registrato."}</Empty>
      )}
    </Card>
  );
}

// ── System ─────────────────────────────────────────────────────────────────

function SystemCard({ state }: { state: StatePayload | undefined }) {
  const t = state?.trading ?? {};
  return (
    <Card>
      <Heading>Sistema</Heading>
      <Row label="Modalità">{state?.mode ?? "—"}</Row>
      <Row label="Stato salvato">{when(state?.saved_at)}{state?.age_seconds != null && ` · ${duration(state.age_seconds)} fa`}</Row>
      <Row label="Inizio sessione">{when(state?.session_start)}</Row>
      <Row label="Ultima barra">{when(t.last_bar_time)}</Row>
      <Row label="Barre elaborate">{num(t.bar_count)}</Row>
      <Row label="Ultimo addestramento HMM">{t.last_train_date ?? "—"}</Row>
      <Row label="Segnali">{t.signals_paused ? "in pausa" : "attivi"}</Row>
      <Row label="Cassa">{money(state?.portfolio?.cash)}</Row>
      <Row label="Incassato oggi">{signedMoney(state?.portfolio?.realised_today)}</Row>
      <p className="mt-3 text-[11px] leading-relaxed text-faint">
        Vista in sola lettura di state_snapshot.json, state_history.jsonl, trade_log.jsonl, state_bars.json e
        trading_halted.lock. Aggiornamento ogni 5 s.
      </p>
    </Card>
  );
}
