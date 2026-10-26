import { useEffect, useRef } from "react";
import type { ReactNode, RefObject } from "react";
import { exitPlan } from "../lib/derive.ts";
import type { ExitLine } from "../lib/derive.ts";
import { money, pct, shares } from "../lib/format.ts";
import { isIntraday, usePriceData } from "../lib/prices.ts";
import type { Position } from "../lib/types.ts";
import { PriceChart } from "./PriceChart.tsx";
import { Amount, Stat, cx } from "./ui.tsx";

// Line icons, not emoji: 🛑 renders red, and on this page red only ever means
// a loss.
const ICON: Record<ExitLine["kind"], ReactNode> = {
  closing: <><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></>,
  stop: <><path d="M8.5 3h7L21 8.5v7L15.5 21h-7L3 15.5v-7z" /><path d="M8 12h8" /></>,
  trim: <><circle cx="6" cy="6" r="3" /><circle cx="6" cy="18" r="3" /><path d="M20 4L8.1 15.9M14.5 14.5L20 20M8.1 8.1L12 12" /></>,
};

/**
 * Tier 2: one position, opened from its row. A bottom sheet on a phone —
 * it rises from where the thumb already is — and a centred dialog on a
 * wide screen.
 */
export function PositionSheet({ position, onClose }: { position: Position | undefined; onClose: () => void }) {
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!position) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    document.addEventListener("keydown", onKey);
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeRef.current?.focus();
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = overflow;
    };
  }, [position, onClose]);

  if (!position) return null;
  return <Sheet p={position} onClose={onClose} closeRef={closeRef} />;
}

function Sheet({ p, onClose, closeRef }: {
  p: Position; onClose: () => void; closeRef: RefObject<HTMLButtonElement | null>;
}) {
  // Polled only while the sheet is open: it is its own component, so closing
  // it unmounts the polls with it.
  const { bars, fills } = usePriceData(p.symbol);

  return (
    <div className="fixed inset-0 z-40 flex items-end justify-center sm:items-center" role="dialog" aria-modal="true"
         aria-labelledby="sheet-title">
      <div className="absolute inset-0 bg-black/70" onClick={onClose} />
      <div className="relative max-h-[88vh] w-full overflow-y-auto rounded-t-3xl bg-surface px-5 pb-[calc(24px+var(--safe-bottom))] pt-3
                      sm:max-w-md sm:rounded-3xl sm:pb-6">
        <div className="mx-auto mb-3 h-1 w-10 rounded-full bg-line sm:hidden" aria-hidden="true" />
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 id="sheet-title" className="text-xl font-semibold">{p.symbol}</h2>
            <div className="text-[13px] text-dim">{shares(p.qty)} azioni · {pct(p.weight_pct, 1)} del portafoglio</div>
          </div>
          <button ref={closeRef} type="button" onClick={onClose} aria-label="Chiudi"
                  className="flex h-9 w-9 items-center justify-center rounded-full bg-raised text-dim hover:text-fg">
            <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round">
              <path d="M6 6l12 12M18 6L6 18" />
            </svg>
          </button>
        </div>

        <div className="mt-5 text-[32px] font-semibold leading-none tracking-tight">{money(p.market_value)}</div>
        <div className="mt-2 text-[15px]">
          <Amount value={p.unrealised_pl} pctValue={p.unrealised_pl_pct} /> <span className="text-dim">dall'acquisto</span>
        </div>

        <div className="-mx-1 mt-5">
          {bars?.available && bars.bars.length >= 2
            ? <PriceChart symbol={p.symbol} bars={bars.bars} fills={fills} position={p} height={200}
                          intraday={isIntraday(bars.timeframe)} />
            : <div className="flex h-[200px] items-center justify-center text-sm text-dim">
                {bars ? bars.message || "Ancora nessuna barra per questo titolo." : "Carico il grafico…"}
              </div>}
        </div>

        <div className="mt-5 grid grid-cols-2 gap-2">
          <Stat label="Prezzo attuale">{money(p.current_price)}</Stat>
          <Stat label="Prezzo medio d'acquisto">{money(p.avg_entry_price)}</Stat>
        </div>

        <h3 className="mb-2 mt-6 text-[15px] font-semibold">Quando vendo</h3>
        <ul className="space-y-2">
          {exitPlan(p).map((l) => (
            <li key={l.kind} className="flex gap-3 rounded-xl bg-raised px-3 py-2.5 text-[13px] leading-relaxed">
              <svg viewBox="0 0 24 24" className={cx("mt-0.5 h-4 w-4 shrink-0", l.urgency ? "text-warn" : "text-dim")}
                   fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"
                   aria-hidden="true">
                {ICON[l.kind]}
              </svg>
              <span className={cx(l.urgency ? "text-warn" : "text-fg/90", l.urgency === "now" && "font-medium")}>{l.text}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
