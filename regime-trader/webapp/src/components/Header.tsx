import type { ReactNode } from "react";
import type { BotStatus } from "../lib/derive.ts";
import { duration, when } from "../lib/format.ts";
import type { StatePayload } from "../lib/types.ts";
import { cx } from "./ui.tsx";

export function Header({ state, status }: { state: StatePayload | undefined; status: BotStatus }) {
  const mode = state?.mode;
  return (
    <header className="sticky top-0 z-20 border-b border-line/70 bg-ink/85 backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-5xl items-center gap-3 px-4">
        <span className="text-[15px] font-semibold tracking-tight">regime-trader</span>
        {mode && (
          // LIVE is the one mode worth a second look: it is real money.
          <span className={cx("rounded-md px-1.5 py-0.5 text-[10px] font-semibold tracking-wider",
                              mode === "LIVE" ? "bg-fg text-ink" : "bg-raised text-dim")}>
            {mode}
          </span>
        )}
        <div className="flex-1" />
        <StatusPill status={status} age={state?.age_seconds} />
      </div>
    </header>
  );
}

function StatusPill({ status, age }: { status: BotStatus; age?: number | null }) {
  return (
    <span
      className={cx("inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs font-medium",
                    status.ok ? "bg-raised text-fg" : "bg-warn/15 text-warn")}
      title={age != null ? `Aggiornato ${duration(age)} fa` : undefined}
      aria-live="polite"
    >
      <span className={cx("relative inline-flex h-2 w-2")}>
        {status.ok && <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-fg opacity-40" />}
        <span className={cx("relative inline-flex h-2 w-2 rounded-full", status.ok ? "bg-fg" : "bg-warn")} />
      </span>
      {status.label}
    </span>
  );
}

/**
 * The messages that are never hidden, whatever the tab or mode: the halt
 * lock, a stopped bot, an unreachable API. Hiding a safety state behind a
 * "Pro" switch would be the one way to make this page dangerous.
 */
export function Banners({ state, apiError }: { state: StatePayload | undefined; apiError: string | null }) {
  const halt = state?.halt;
  const out = [];

  if (halt?.present) {
    out.push(
      <Banner key="halt" title="Trading bloccato">
        Il bot non apre nuove posizioni{halt.written_at ? ` dalle ${when(halt.written_at)}` : ""}. Le vendite di
        sicurezza (stop e riduzioni) continuano a funzionare. Per sbloccarlo va cancellato a mano il file{" "}
        <code className="text-fg">trading_halted.lock</code>.
        {halt.reason && (
          <pre className="mt-2 max-h-28 overflow-y-auto whitespace-pre-wrap font-sans text-xs text-dim">{halt.reason}</pre>
        )}
      </Banner>,
    );
  }
  if (apiError) {
    out.push(<Banner key="api" title="Dashboard non raggiungibile">{apiError} I numeri qui sotto sono gli ultimi ricevuti.</Banner>);
  } else if (state && !state.available) {
    out.push(<Banner key="wait" title="In attesa del bot">{state.message || "Il bot non ha ancora scritto il suo stato."}</Banner>);
  } else if (state?.stale) {
    out.push(
      <Banner key="stale" title="Dati non aggiornati">
        L'ultimo aggiornamento è di {duration(state.age_seconds)} fa: il bot potrebbe essere fermo.
      </Banner>,
    );
  }
  if (!out.length) return null;
  return <div className="space-y-2">{out}</div>;
}

function Banner({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div role="alert" className="rounded-2xl border border-warn/40 bg-warn/10 px-4 py-3 text-sm leading-relaxed text-warn">
      <div className="font-semibold">{title}</div>
      <div className="mt-0.5 text-[13px] text-fg/85">{children}</div>
    </div>
  );
}
