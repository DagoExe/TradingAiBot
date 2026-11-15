// Shapes of the JSON served by monitoring/web_dashboard.py. Every field the
// server fills with a default is optional here too: an old snapshot, or no
// snapshot at all, still has to render.

export interface Halt {
  present: boolean;
  written_at?: string | null;
  reason?: string;
  headline?: string;
}

export interface Regime {
  name?: string;
  probability?: number;
  stability_bars?: number;
  flicker_count?: number;
  flicker_window?: number;
  history?: { timestamp?: string; regime?: string; prob?: number; confirmed?: boolean }[];
}

export interface Portfolio {
  nav?: number;
  cash?: number;
  /** Total UNREALISED P&L, despite the name — not today's change. */
  pnl_today?: number;
  pnl_pct?: number;
  realised_today?: number;
  gross_exposure?: number;
  exposure_pct?: number;
  leverage?: number;
  daily_open_equity?: number;
  weekly_open_equity?: number;
  peak_equity?: number;
  starting_capital?: number;
  realised_total?: number;
}

export interface Position {
  symbol: string;
  qty: number;
  avg_entry_price: number;
  current_price: number;
  market_value: number;
  unrealised_pl: number;
  unrealised_pl_pct: number;
  stop_price: number | null;
  weight_pct: number;
  regime_at_entry: string;
  holding_bars: number;
  target_value: number | null;
  trim_above_price: number | null;
  closing_next: boolean;
}

export interface Risk {
  cb_level?: string;
  halted_by_lock?: boolean;
  daily_dd_pct?: number;
  daily_dd_limit_pct?: number;
  weekly_dd_pct?: number;
  weekly_dd_limit_pct?: number;
  peak_dd_pct?: number;
  peak_dd_limit_pct?: number;
}

export interface Trading {
  daily_trades?: number;
  max_daily_trades?: number;
  signals_paused?: boolean;
  bar_count?: number;
  last_bar_time?: string | null;
  last_train_date?: string | null;
}

export interface BotEvent {
  time?: string;
  kind?: string;
  text?: string;
}

/** One source the news / event filter reads (monitoring block `news.sources`). */
export interface NewsSource {
  name?: string;
  /** A rule that is switched on needs it: only then is it worth a warning. */
  needed?: boolean;
  configured?: boolean;
  ok?: boolean | null;
  last_ok?: string | null;
  error?: string;
}

/** A scheduled event ahead, with the sessions in which it would stop an entry. */
export interface NewsEvent {
  kind?: string;
  symbol?: string | null;
  label?: string;
  /** The first session that trades on it, `YYYY-MM-DD` (New York). */
  session?: string;
  timing?: string;
  time?: string;
  blocks?: string[];
}

/** What the filter said about one symbol for one session. */
export interface NewsVerdict {
  time?: string;
  decision?: string;
  exec_session?: string;
  symbol?: string;
  action?: string;
  /** false in shadow mode: logged, not acted on. */
  enforced?: boolean;
  held?: boolean;
  reasons?: string;
  unavailable?: string;
}

export interface NewsBlock {
  enabled: boolean;
  enforce?: boolean;
  action?: string;
  rules?: { calendar?: boolean; sentiment?: boolean };
  sources?: NewsSource[];
  upcoming?: NewsEvent[];
  today?: NewsVerdict[];
  recent?: NewsVerdict[];
}

export interface StatePayload {
  available: boolean;
  error?: string | null;
  message?: string;
  server_time?: string;
  halt?: Halt;
  saved_at?: string;
  age_seconds?: number | null;
  stale?: boolean;
  session_start?: string;
  mode?: string;
  dry_run?: boolean;
  regime?: Regime;
  portfolio?: Portfolio;
  positions?: Position[];
  risk?: Risk;
  trading?: Trading;
  events?: BotEvent[];
  news?: NewsBlock;
}

export interface HistoryPoint {
  timestamp: string;
  nav: number;
  regime?: string;
  cb_level?: string;
  dd_pct?: number;
}

export interface HistoryPayload {
  points: HistoryPoint[];
  ranges?: string[];
  range?: string;
}

export interface PerformancePayload {
  available: boolean;
  reason?: string;
  sufficient?: boolean;
  n_days?: number;
  min_days?: number;
  first_day?: string;
  last_day?: string;
  risk_free_rate?: number;
  returns?: { cagr?: number; vol?: number; total?: number };
  ratios?: { sharpe?: number; sortino?: number; calmar?: number };
  drawdown?: { max?: number; max_duration_days?: number; longest_underwater_days?: number };
  daily?: { win_rate?: number; profit_factor?: number; worst_day?: number };
  by_regime?: {
    regime: string; days: number; pct_time: number;
    total_return: number; sharpe: number; win_rate: number;
  }[];
}

export interface TradeStats {
  n: number;
  wins: number;
  losses: number;
  win_rate: number;
  avg_win: number;
  avg_loss: number;
  profit_factor: number;
  realised: number;
  best: number;
  worst: number;
  max_consecutive_losses: number;
  avg_holding_hours: number;
}

export interface TradeRow {
  timestamp?: string;
  symbol?: string;
  kind?: string;
  qty?: number;
  price?: number;
  realised_pl?: number;
  realised_pl_pct?: number;
  regime_at_entry?: string;
  holding_seconds?: number;
}

export interface TradesPayload {
  count: number;
  stats: TradeStats;
  by_regime: (TradeStats & { regime: string })[];
  trades: TradeRow[];
}

export interface Bar {
  timestamp: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface BarsPayload {
  available: boolean;
  message?: string;
  timeframe?: string;
  symbols: string[];
  symbol: string | null;
  bars: Bar[];
}

export interface Fill {
  timestamp: string;
  kind: "OPEN" | "ADD" | "REDUCE" | "CLOSE";
  side: "buy" | "sell";
  qty: number;
  price: number;
  /** null on a buy: only a sale realises anything. */
  realised_pl: number | null;
}

export interface FillsPayload {
  symbol: string;
  count: number;
  fills: Fill[];
}
