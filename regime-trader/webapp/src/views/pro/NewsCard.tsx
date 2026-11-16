import { Card, Empty, Heading, cx } from "../../components/ui.tsx";
import {
  NEWS_MODE_LABEL, blockedDays, eventLabelIt, heldToday, newsMode, reasonIt, sessionDay, sourceName,
} from "../../lib/news.ts";
import type { NewsBlock, NewsSource } from "../../lib/types.ts";

/**
 * The news / event entry filter: what is coming, what it stopped today and
 * which of its sources it can use.  It only ever stops a purchase — the card
 * says so, because "blocked" next to a position reads like "cannot sell".
 */
export function NewsCard({ news, className }: { news: NewsBlock | undefined; className?: string }) {
  const mode = newsMode(news);
  if (mode === "off") {
    return (
      <Card className={className}>
        <Heading aside={NEWS_MODE_LABEL.off}>Notizie ed eventi</Heading>
        <Empty>Il filtro su notizie ed eventi è spento: il bot non guarda né il calendario né i titoli.</Empty>
      </Card>
    );
  }

  const upcoming = news?.upcoming ?? [];
  const held = heldToday(news);
  const sources = (news?.sources ?? []).filter((s) => s.needed);
  const enforced = mode === "enforced";

  return (
    <Card className={className}>
      <Heading aside={NEWS_MODE_LABEL[mode]}>Notizie ed eventi</Heading>
      <p className="text-[13px] leading-relaxed text-dim">
        {enforced
          ? "Può solo fermare un nuovo acquisto o un aumento. Non vende e non tocca stop, uscite e interruttori."
          : "Solo osservazione: annota cosa fermerebbe, ma il bot compra come sempre."}
      </p>

      <h3 className="mt-4 text-[11px] font-medium uppercase tracking-wide text-dim">Nelle prossime 5 sedute</h3>
      {upcoming.length ? (
        <ul className="mt-1 divide-y divide-line/60">
          {upcoming.map((e, i) => (
            <li key={i} className="flex items-baseline justify-between gap-3 py-2 text-[13px]">
              <span className="min-w-0">
                <span className="text-fg">{eventLabelIt(e.label)}</span>
                {!!e.blocks?.length && (
                  <span className="block text-xs text-dim">
                    {enforced ? "niente nuovi acquisti" : "fermerebbe gli acquisti"} il {blockedDays(e.blocks)}
                  </span>
                )}
              </span>
              <time className="shrink-0 text-dim">{sessionDay(e.session)}</time>
            </li>
          ))}
        </ul>
      ) : (
        <p className="mt-1 py-2 text-[13px] text-dim">Nessun evento in calendario.</p>
      )}

      <h3 className="mt-4 text-[11px] font-medium uppercase tracking-wide text-dim">
        {enforced ? "Acquisti fermati oggi" : "Acquisti che avrebbe fermato oggi"}
      </h3>
      {held.length ? (
        <ul className="mt-1 divide-y divide-line/60">
          {held.map((v, i) => (
            <li key={i} className="py-2 text-[13px]">
              <span className="font-medium text-fg">{v.symbol}</span>
              <span className="text-dim"> · {v.held ? "aumento" : "ingresso"}{v.action === "scale" ? " ridotto" : ""}</span>
              <span className="block text-xs text-dim">{reasonIt(v.reasons)}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="mt-1 py-2 text-[13px] text-dim">Nessuno.</p>
      )}

      {sources.length > 0 && (
        <>
          <h3 className="mt-4 text-[11px] font-medium uppercase tracking-wide text-dim">Fonti</h3>
          <ul className="mt-1">
            {sources.map((s) => <SourceRow key={s.name} s={s} />)}
          </ul>
        </>
      )}
    </Card>
  );
}

function SourceRow({ s }: { s: NewsSource }) {
  const ok = !!s.ok && s.configured !== false;
  const state = ok ? "ok" : s.configured === false ? "non configurata" : s.ok == null ? "in attesa" : "non disponibile";
  return (
    <li className="py-1.5 text-[13px]">
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-dim">{sourceName(s.name)}</span>
        <span className={cx(ok ? "text-fg" : "text-warn")}>{state}</span>
      </div>
      {!ok && (
        <p className="text-xs text-dim">
          La regola che la usa si fa da parte e il bot prosegue senza.{s.error ? ` (${s.error})` : ""}
        </p>
      )}
    </li>
  );
}
