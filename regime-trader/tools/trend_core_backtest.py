"""
tools/trend_core_backtest.py
============================
Back-test of ``strategy.mode: trend_core`` (core/trend_core.py) on long daily
history.  The walk-forward back-tester in backtest/ simulates the HMM
pipeline and knows nothing of this mode.

    python tools/trend_core_backtest.py --config config/settings_trend_core.yaml
    python tools/trend_core_backtest.py --config config/settings_trend_core.yaml --start 2006-06-22
    python tools/trend_core_backtest.py --config config/settings_trend_core.yaml --synthetic-before 1994-01-01

Same rule as live (``band_state``): decided on the close of bar N, held from
bar N+1, so a bar's return belongs to the state of the bar before.  Data are
yfinance closes adjusted for dividends; cash earns the 3-month T-bill
(``^IRX``); each switch costs ``--cost`` of the value traded, per side.

Leveraged funds start in 2006 (SSO).  ``--synthetic-before DATE`` replaces a
holding's missing history from DATE with a daily-rebalanced synthetic of the
signal symbol, L × r − (L − 1) × (T-bill + 0.5 %) − 0.9 %/yr, which tracks the
real SSO at a 0.996 daily correlation and 14.7 % vs 14.5 % a year on 2006-2026.
Only the holdings listed in ``_LEVERAGE`` can be synthesised.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.trend_core import TrendCoreConfig, band_state  # noqa: E402

# Leverage of the funds this tool can synthesise, against the signal symbol.
_LEVERAGE = {"SSO": 2.0, "UPRO": 3.0, "SPXL": 3.0, "SPY": 1.0}


def _stats(r: pd.Series) -> dict:
    nav  = (1 + r).cumprod()
    yrs  = len(r) / 252
    dd   = nav / nav.cummax() - 1
    yearly = (1 + r).groupby(r.index.year).prod() - 1
    vol  = r.std() * np.sqrt(252)
    return {
        "total":    nav.iloc[-1] - 1,
        "cagr":     nav.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan,
        "max_dd":   dd.min(),
        "vol":      vol,
        "worst_y":  yearly.min(),
        "best_y":   yearly.max(),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="config/settings_trend_core.yaml")
    p.add_argument("--start", default="1994-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--cost", type=float, default=0.0005, help="cost per side, fraction of value traded")
    p.add_argument("--synthetic-before", dest="synthetic", default=None,
                   help="synthesise leveraged holdings before their inception, from this date")
    args = p.parse_args(argv)

    import yfinance as yf
    import main as bot

    cfg = TrendCoreConfig.from_config(bot.load_config(args.config))
    sig = cfg.signal_symbol
    tickers = sorted({sig, *cfg.holdings, "^IRX"})
    first = args.synthetic or args.start
    warm  = (pd.Timestamp(min(first, args.start)) - pd.Timedelta(days=int(cfg.sma_days * 1.6))).date()
    px = yf.download(tickers, start=str(warm), end=args.end, auto_adjust=True, progress=False)["Close"]
    if px.index.tz is not None:
        px.index = px.index.tz_localize(None)
    px = px.dropna(subset=[sig])

    cash = ((1 + px["^IRX"].ffill() / 100.0) ** (1 / 252) - 1).shift(1).fillna(0.0)
    ret  = px.drop(columns="^IRX").pct_change()

    for sym in cfg.holdings:
        if sym == sig:
            continue
        lev = _LEVERAGE.get(sym)
        if args.synthetic and lev is not None:
            syn = lev * ret[sig] - (lev - 1) * (cash + 0.005 / 252) - 0.009 / 252
            ret[sym] = ret[sym].where(ret[sym].notna(), syn)

    state = band_state(px[sig], cfg.sma_days, cfg.band)
    scale = 1.0 - cfg.cash_buffer
    w = pd.DataFrame({s: state * wt * scale for s, wt in cfg.holdings.items()})
    w_held = w.shift(1).fillna(0.0)                      # decided at N, held at N+1

    start = pd.Timestamp(args.start)
    live = ret[list(cfg.holdings)].notna().all(axis=1) & (ret.index >= start)
    live &= px[sig].rolling(cfg.sma_days).mean().notna()
    if not live.any():
        print("No bar with data for every holding in the period — try --synthetic-before.")
        return 1
    idx = ret.index[live]

    gross = (w_held * ret[list(cfg.holdings)].fillna(0)).sum(axis=1) + (1 - w_held.sum(axis=1)) * cash
    turn  = w_held.diff().abs().sum(axis=1).fillna(0)
    strat = (gross - turn * args.cost).loc[idx]
    bh    = ret[sig].loc[idx]

    rows = {"trend_core": _stats(strat), f"buy & hold {sig}": _stats(bh)}
    for sym in cfg.holdings:
        if sym != sig:
            rows[f"buy & hold {sym}"] = _stats(ret[sym].loc[idx])
    df = pd.DataFrame(rows).T
    switches = state.loc[idx].diff().abs().sum() / (len(idx) / 252)

    print(f"\ntrend_core {sig} SMA{cfg.sma_days} band {cfg.band:.0%} → {dict(cfg.holdings)}  "
          f"{idx[0].date()} → {idx[-1].date()}  cost {args.cost:.2%}/side"
          + (f"  (synthetic before inception from {args.synthetic})" if args.synthetic else ""))
    print(df.to_string(formatters={
        "total": "{:+.0%}".format, "cagr": "{:+.1%}".format, "max_dd": "{:.1%}".format,
        "vol": "{:.1%}".format, "worst_y": "{:+.1%}".format, "best_y": "{:+.1%}".format}))
    print(f"invested {state.loc[idx].mean():.0%} of the time, {switches:.1f} switches/yr; "
          f"state on {idx[-1].date()}: {'INVESTED' if state.iloc[-1] else 'CASH'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
