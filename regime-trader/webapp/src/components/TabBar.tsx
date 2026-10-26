import type { ReactNode } from "react";
import { tick } from "../lib/telegram.ts";
import { cx } from "./ui.tsx";

export type TabKey = "home" | "activity" | "pro";

const TABS: { key: TabKey; label: string; icon: ReactNode }[] = [
  {
    key: "home", label: "Portafoglio",
    icon: <path d="M3 17l5-5 4 4 8-8M15 8h5v5" />,
  },
  {
    key: "activity", label: "Attività",
    icon: <path d="M4 6h16M4 12h16M4 18h10" />,
  },
  {
    key: "pro", label: "Pro",
    icon: <path d="M4 20V10M10 20V4M16 20v-7M22 20H2" />,
  },
];

/**
 * The thumb zone. Sticky at the bottom, where a phone held in one hand can
 * reach it. The dashboard is read-only, so the footer holds navigation —
 * including the single tap into Pro Mode — rather than order buttons.
 */
export function TabBar({ value, onChange }: { value: TabKey; onChange: (t: TabKey) => void }) {
  return (
    <nav aria-label="Sezioni"
         className="fixed inset-x-0 bottom-0 z-30 border-t border-line/70 bg-ink/90 pb-[var(--safe-bottom)] backdrop-blur-md">
      <div className="mx-auto grid h-16 max-w-md grid-cols-3">
        {TABS.map((t) => {
          const on = t.key === value;
          return (
            <button
              key={t.key}
              type="button"
              aria-current={on ? "page" : undefined}
              onClick={() => { if (!on) { tick(); onChange(t.key); } }}
              className={cx("flex flex-col items-center justify-center gap-1 text-[11px] font-medium transition-colors",
                            on ? "text-fg" : "text-faint hover:text-dim")}
            >
              <svg viewBox="0 0 24 24" className="h-[22px] w-[22px]" fill="none" stroke="currentColor"
                   strokeWidth={on ? 2.2 : 1.8} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                {t.icon}
              </svg>
              {t.label}
            </button>
          );
        })}
      </div>
    </nav>
  );
}
