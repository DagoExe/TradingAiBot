import { useState } from "react";
import { Amount, Card, Empty, Heading, Percent } from "../components/ui.tsx";
import { duration, num, shares, when } from "../lib/format.ts";
import type { StatePayload, TradeRow, TradesPayload } from "../lib/types.ts";

const PAGE = 30;

/**
 * Tier 2: what the bot has actually sold, and what it made doing it — in
 * sentences, newest first. The statistics behind it live in Pro.
 */
export function Activity({ state, trades }: { state: StatePayload | undefined; trades: TradesPayload | undefined }) {
  const [shown, setShown] = useState(PAGE);
  const p = state?.portfolio;
  const rows = trades?.trades ?? [];

  return (
    <div className="mx-auto max-w-2xl space-y-4">
      <Card>
        <div className="grid grid-cols-2 gap-4">
          <div>
            <div className="text-[13px] text-dim">Incassato oggi</div>
            <div className="mt-1 text-2xl font-semibold"><Amount value={num(p?.realised_today)} /></div>
          </div>
          {p?.realised_total != null && (
            <div>
              <div className="text-[13px] text-dim">Incassato in totale</div>
              <div className="mt-1 text-2xl font-semibold"><Amount value={p.realised_total} /></div>
            </div>
          )}
        </div>
        <p className="mt-3 text-xs leading-relaxed text-faint">
          Il guadagno o la perdita delle vendite chiuse: soldi già realizzati, al netto di perdite e commissioni.
        </p>
      </Card>

      <Card>
        <Heading aside={trades?.count ? `${trades.count} vendite` : undefined}>Vendite</Heading>
        {!trades ? (
          <Empty>Carico le vendite…</Empty>
        ) : rows.length ? (
          <>
            <ul className="divide-y divide-line/60">
              {rows.slice(0, shown).map((t, i) => <TradeItem key={`${t.timestamp}-${t.symbol}-${i}`} t={t} />)}
            </ul>
            {rows.length > shown && (
              <button type="button" onClick={() => setShown((s) => s + PAGE)}
                      className="mt-3 w-full rounded-xl bg-raised py-2.5 text-[13px] font-medium text-fg hover:bg-line">
                Mostra altre
              </button>
            )}
          </>
        ) : (
          <Empty>Nessuna vendita ancora: qui compaiono i guadagni e le perdite incassati.</Empty>
        )}
      </Card>
    </div>
  );
}

function TradeItem({ t }: { t: TradeRow }) {
  const partial = String(t.kind || "").toUpperCase() === "REDUCE";
  const held = num(t.holding_seconds);
  return (
    <li className="flex items-center gap-3 py-3">
      <div className="min-w-0 flex-1">
        <div className="text-[15px]">
          <span className="text-dim">{partial ? "Venduta una parte di " : "Venduto "}</span>
          <span className="font-medium">{t.symbol ?? "?"}</span>
        </div>
        <div className="mt-0.5 truncate text-xs text-faint">
          {when(t.timestamp)} · {shares(t.qty)} azioni{held > 0 ? ` · tenuto ${duration(held)}` : ""}
        </div>
      </div>
      <div className="text-right">
        <div className="text-[15px] font-medium"><Amount value={num(t.realised_pl)} /></div>
        <div className="text-xs"><Percent value={num(t.realised_pl_pct)} /></div>
      </div>
    </li>
  );
}
