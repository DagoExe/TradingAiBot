// The slice of the Telegram Mini App SDK this page uses. The SDK script is
// loaded from telegram.org by index.html; in a plain browser tab it still
// defines window.Telegram.WebApp, but with no initData — so every call here
// is guarded and a missing method is never an error.

interface TgWebApp {
  initData?: string;
  ready?: () => void;
  expand?: () => void;
  setHeaderColor?: (c: string) => void;
  setBackgroundColor?: (c: string) => void;
  setBottomBarColor?: (c: string) => void;
  disableVerticalSwipes?: () => void;
  HapticFeedback?: {
    selectionChanged?: () => void;
    impactOccurred?: (style: "light" | "medium" | "heavy" | "rigid" | "soft") => void;
  };
}

declare global {
  interface Window {
    Telegram?: { WebApp?: TgWebApp };
  }
}

function app(): TgWebApp | undefined {
  const tg = window.Telegram?.WebApp;
  return tg && tg.initData ? tg : undefined;
}

export const inTelegram = (): boolean => app() !== undefined;

function attempt(fn: () => void) {
  try { fn(); } catch { /* older Telegram clients lack newer methods */ }
}

/** Full height, page-coloured chrome, and no swipe-to-close while scrolling. */
export function initTelegram(background: string) {
  const tg = app();
  if (!tg) return;
  attempt(() => tg.ready?.());
  attempt(() => tg.expand?.());
  attempt(() => tg.setHeaderColor?.(background));
  attempt(() => tg.setBackgroundColor?.(background));
  attempt(() => tg.setBottomBarColor?.(background));
  attempt(() => tg.disableVerticalSwipes?.());
}

/** The light tick a native tab bar gives; nothing outside Telegram. */
export function tick() {
  const tg = app();
  if (tg) attempt(() => tg.HapticFeedback?.selectionChanged?.());
}
