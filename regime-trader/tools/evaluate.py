"""
tools/evaluate.py
=================
Compare configuration variants on a FIXED set of walk-forward windows and
stress scenarios, so a change to the stops, the re-entry rules or the regime
source is judged on the same numbers every time.

    python tools/evaluate.py config/variants/baseline.yaml config/variants/a_floor_1.yaml
    python tools/evaluate.py config/variants/*.yaml --windows select --jobs 8
    python tools/evaluate.py config/variants/baseline.yaml --stress --out results_eval/base

A variant is an ordinary settings file, normally just the keys it changes on
top of ``extends: ../settings.yaml``.

Windows
-------
The five out-of-sample windows of the earlier stop-churn measurements (the
``--start`` / ``--end`` the back-tests were launched with, so the folds land
on the same dates):

    S18  10 stocks  2016-06-01 → 2020-01-01   OOS 2018-02 → 2019-08   select
    S19  10 stocks  2018-01-01 → 2024-01-01   OOS 2019-09 → 2023-09   select
    S23  10 stocks  2022-01-01 → 2026-09-30   OOS 2023-09 → 2026-09   validate
    E19  10 ETFs    2018-01-01 → 2024-01-01   OOS 2019-09 → 2023-09   validate
    E23  10 ETFs    2022-01-01 → 2026-09-30   OOS 2023-09 → 2026-09   validate

Parameters are chosen on the ``select`` windows only; ``validate`` is there to
be looked at once the choice is made, not to choose with.

For every window the variant runs twice:

* ``full``  — as configured (normally stops + circuit breaker on);
* ``alloc`` — the same config with both simulations off: the allocation
  model alone.

and is compared with "market × same beta": the universe held equal-weight
(rebalanced daily), its daily return scaled by the bot's beta to it, the
uninvested cash earning nothing (as in the simulation).  A bot that only
de-risks by holding less of the market lands on this line; beating it is
what being worth the complexity means.  (SPY × the bot's beta to SPY is
reported alongside.)

Stress (``--stress``) replays the named scenarios of ``main.py --stress-test``
over a fixed five-year span (2021-10-27 → 2026-10-23, the bars the earlier
measurements ran on), in two designs:

* ``spy10``    — as ``main.py --stress-test``: every symbol a copy of SPY.
  Reproduces the earlier numbers, but under ``backtest.sizing: per_symbol``
  ten identical series are 100 % correlated and the live correlation check
  admits only one of them, so this design says little there.
* ``universe`` — the ten stocks themselves, each scaled by the same crash
  path from the same bar.

Is the regime's timing worth anything?  (docs/reports/allocation_edge.md)

* ``--null N`` — every variant also runs N times with ``hmm.regime_source:
  shuffled`` (seeds 0…N-1): its own HMM path with the runs in a random
  order.  The report gives the percentile of the variant's α and Sharpe in
  that distribution, per window and for the mean over the windows.
* ``--refs`` — two simple timing rules on the equal-weight universe as an
  external reference: SPY above its SMA200 (in / out) and volatility
  targeting (10 % / realised 20-day vol, capped at ``risk.max_exposure``).
* ``--compare A B --report DIR…`` — paired block bootstrap (20-day blocks,
  the same days for both) of Sharpe and α of A minus B, with B scaled to
  A's beta (cash at 0, so scaling is exact).
* ``--forward DIR…`` — forward 5/10/20-day return and volatility of the
  universe and of SPY by the regime the model was in, with bootstrap
  intervals, next to the same split by trailing 20-day volatility.

α is the annualised mean daily return above β × market (both with cash at
0, so it does not depend on the risk-free rate); ``expo`` is the mean gross
exposure / NAV at the close.

A risk profile on its own universe  (docs/reports/risk_and_news.md)

* ``--universe config`` — every variant runs on ITS OWN ``broker.symbols``
  over the windows' date ranges, instead of the windows' fixed universes
  (E19 / E23 share their dates with S19 / S23 and are skipped).  The
  ``universe`` stress design then crashes those symbols, a leveraged fund
  (``broker.leverage_factors``) by its daily-reset multiple.
* ``--risk-table`` — per window: annual return, vol, beta and α to SPY (the
  one yardstick variants with different universes share), "SPY × β", max
  drawdown with the time to recover from it, stop-outs, slippage and fees
  as a share of the capital, turnover, same-day round trips.
* ``--budget X`` — with ``--report``: which variants keep the max drawdown
  within X in every window and every stress scenario, and the one among
  them with the highest beta to SPY.

Data comes from Alpaca (SIP for ranges in the past) and is cached under
``data/cache/`` (git-ignored) after the first download.  Nothing here places
an order or reads a key for anything but historical bars.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE_DIR = ROOT / "data" / "cache"

UNIVERSES = {
    "stocks": ["SPY", "QQQ", "AAPL", "MSFT", "AMZN", "GOOGL", "NVDA", "META", "TSLA", "AMD"],
    "etf":    ["SPY", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "IWM"],
}

WINDOWS = {
    "S18": {"universe": "stocks", "start": "2016-06-01", "end": "2020-01-01", "role": "select"},
    "S19": {"universe": "stocks", "start": "2018-01-01", "end": "2024-01-01", "role": "select"},
    "S23": {"universe": "stocks", "start": "2022-01-01", "end": "2026-09-30", "role": "validate"},
    "E19": {"universe": "etf",    "start": "2018-01-01", "end": "2024-01-01", "role": "validate"},
    "E23": {"universe": "etf",    "start": "2022-01-01", "end": "2026-09-30", "role": "validate"},
}

STRESS_SPAN      = ("2021-10-27", "2026-10-24")
STRESS_SCENARIOS = ["CRASH_2008", "CRASH_2020_COVID", "DOTCOM_BUBBLE", "OVERNIGHT_GAP"]


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def _cache_path(symbols: list[str], start: str, end: str) -> Path:
    digest = hashlib.sha1(",".join(symbols).encode()).hexdigest()[:8]
    tag    = "_".join(symbols) if len(symbols) <= 2 else f"{symbols[0]}x{len(symbols)}_{digest}"
    return CACHE_DIR / f"bars_{tag}_{start}_{end}.pkl"


def load_bars(symbols: list[str], start: str, end: str, config: dict) -> pd.DataFrame:
    """Multi-index (symbol, timestamp) daily bars, from the disk cache when present."""
    path = _cache_path(symbols, start, end)
    if path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    from dotenv import load_dotenv
    from data.market_data import MarketData

    load_dotenv(ROOT / ".env")
    bars = MarketData(config).get_bars(symbols=symbols, start=start, end=end, timeframe="1Day")
    if bars is None or bars.empty:
        raise RuntimeError(f"No bars for {symbols} {start} → {end}")
    missing = set(symbols) - set(bars.index.get_level_values("symbol"))
    if missing:
        raise RuntimeError(f"Bars missing for {sorted(missing)} ({start} → {end})")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(bars, fh)
    return bars


def _market_returns(bars: pd.DataFrame, index: pd.Index) -> pd.Series:
    """Daily return of the universe held equal-weight, on ``index``."""
    close = bars["close"].unstack(0) if isinstance(bars.index, pd.MultiIndex) else bars[["close"]]
    return close.reindex(index).ffill().pct_change().mean(axis=1).fillna(0.0)


def _spy_close(bars: pd.DataFrame) -> pd.Series:
    if isinstance(bars.index, pd.MultiIndex):
        return bars.xs("SPY", level="symbol")["close"].sort_index()
    return bars["close"].sort_index()


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def drawdown_times(nav: pd.Series) -> dict:
    """
    The max drawdown's clock, in bars: ``dd_bars`` from its peak to its
    trough, ``rec_bars`` from the trough back to that peak — NaN when the
    series ends still under it, in which case ``open_bars`` says for how many
    bars it had been trying.
    """
    nav = nav.dropna()
    out = {"dd_bars": 0, "rec_bars": float("nan"), "open_bars": float("nan")}
    if len(nav) < 2:
        return out
    peak   = nav.cummax()
    dd     = nav / peak - 1.0
    trough = int(np.argmin(dd.to_numpy()))
    top    = float(peak.iloc[trough])
    start  = int(np.argmax(nav.to_numpy()[: trough + 1] >= top))
    out["dd_bars"] = trough - start
    after = np.nonzero(nav.to_numpy()[trough:] >= top)[0]
    if len(after) and dd.iloc[trough] < 0:
        out["rec_bars"] = float(after[0])
    elif dd.iloc[trough] < 0:
        out["open_bars"] = float(len(nav) - 1 - trough)
    else:
        out["rec_bars"] = 0.0
    return out


def nav_metrics(nav: pd.Series, rf: float) -> dict:
    from backtest.performance import PerformanceAnalyzer

    nav = nav.dropna()
    ret = nav.pct_change().dropna()
    n   = max(len(ret), 1)
    return {
        "ret":    float(nav.iloc[-1] / nav.iloc[0] - 1.0),
        "cagr":   float((nav.iloc[-1] / nav.iloc[0]) ** (252.0 / n) - 1.0),
        "vol":    float(ret.std() * np.sqrt(252)),
        "sharpe": PerformanceAnalyzer.sharpe(ret, rf),
        "max_dd": PerformanceAnalyzer.max_drawdown(nav)[0],
        **drawdown_times(nav),
    }


def cost_metrics(fills: pd.DataFrame | None, nav: pd.Series) -> dict:
    """
    What the run paid to trade, as a share of its average capital per year:
    slippage, fees, turnover (traded notional / NAV), fills and sells per
    year — and the same-day round trips (a buy and a sell of one symbol on
    one bar), with the most of them in any five sessions, which is what the
    pattern-day-trader rule counts on a small margin account.
    """
    out = {"slip_yr": 0.0, "fee_yr": 0.0, "turnover_yr": 0.0, "fills_yr": 0.0,
           "sells_yr": 0.0, "day_trades": 0, "day_trades_5d": 0}
    nav = nav.dropna()
    if fills is not None and len(fills) and "kind" in fills:
        fills = fills[fills["kind"] != "fold"]       # the end of a fold is a bookkeeping line, not a trade
    if fills is None or len(fills) == 0 or len(nav) < 2:
        return out
    years = max(len(nav) - 1, 1) / 252.0
    cap   = float(nav.mean())
    out.update({
        "slip_yr":     float(fills["slippage"].sum() / cap / years),
        "fee_yr":      float(fills["fee"].sum() / cap / years),
        "turnover_yr": float(fills["notional"].sum() / cap / years),
        "fills_yr":    float(len(fills) / years),
        "sells_yr":    float((fills["side"] == "sell").sum() / years),
    })
    sides = fills.groupby(["timestamp", "symbol"])["side"].nunique()
    days  = sides[sides > 1].reset_index()["timestamp"]
    if len(days):
        per_day = days.value_counts().reindex(nav.index, fill_value=0)
        out["day_trades"]    = int(per_day.sum())
        out["day_trades_5d"] = int(per_day.rolling(5, min_periods=1).sum().max())
    return out


def beta_to(nav: pd.Series, m: pd.Series) -> tuple[float, pd.Series]:
    """Beta of the NAV's daily returns to the market returns ``m``, and ``m`` on the NAV's days."""
    r   = nav.pct_change()
    m   = m.reindex(nav.index)
    df  = pd.concat([r, m], axis=1, keys=["r", "m"]).dropna()
    var = float(df["m"].var())
    beta = float(df["r"].cov(df["m"]) / var) if var > 0 else 0.0
    return beta, m.fillna(0.0)


def perf_row(nav: pd.Series, bars: pd.DataFrame, rf: float,
             exposure: pd.Series | None = None) -> dict:
    """NAV metrics, beta / α to the equal-weight universe, its β-scaled line, SPY × β, mean exposure."""
    row = nav_metrics(nav, rf)
    beta, m = beta_to(nav, _market_returns(bars, nav.index))
    mb      = nav_metrics((1.0 + beta * m).cumprod() * float(nav.iloc[0]), rf)
    r       = nav.pct_change().fillna(0.0)
    spy_r   = _spy_close(bars).reindex(nav.index).ffill().pct_change().fillna(0.0)
    beta_s, ms = beta_to(nav, spy_r)
    sb      = nav_metrics((1.0 + beta_s * ms).cumprod() * float(nav.iloc[0]), rf)
    row.update({"beta": beta, "alpha": float(252.0 * (r - beta * m).mean()),
                "expo": float(exposure.mean()) if exposure is not None and len(exposure) else float("nan"),
                "mkt_beta_sharpe": mb["sharpe"], "mkt_beta_dd": mb["max_dd"],
                "mkt_beta_ret": mb["ret"], "beta_spy": beta_s,
                "alpha_spy": float(252.0 * (r - beta_s * ms).mean()),
                "spy_beta_sharpe": sb["sharpe"], "spy_beta_dd": sb["max_dd"],
                "spy_beta_cagr": sb["cagr"]})
    return row


def stop_metrics(events: pd.DataFrame | None, years: float) -> dict:
    out = {"stops": 0, "stops_per_yr": 0.0, "stop_win": float("nan"),
           "stop_flat": float("nan"), "stop_avg": float("nan"), "stops_per_day": float("nan"),
           "gap_fills": 0, "breakers": 0}
    if events is None or len(events) == 0:
        return out
    stops   = events[events["type"] == "stop"]
    breaker = events[events["type"] == "breaker"]
    out["breakers"] = int(len(breaker))
    if len(stops):
        pnl = stops["pnl_pct"].dropna()
        out.update({
            "stops":         int(len(stops)),
            "stops_per_yr":  float(len(stops) / max(years, 1e-9)),
            "stop_win":      float((pnl > 0).mean()) if len(pnl) else float("nan"),
            "stop_flat":     float((pnl.abs() <= 0.01).mean()) if len(pnl) else float("nan"),
            "stop_avg":      float(pnl.mean()) if len(pnl) else float("nan"),
            "stops_per_day": float(len(stops) / stops["timestamp"].nunique()),
            "gap_fills":     int(stops["gap"].sum()),
        })
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Tasks (run in worker processes)
# ─────────────────────────────────────────────────────────────────────────────

def _quiet() -> None:
    logging.disable(logging.WARNING)


def _variant_config(path: str, mode: str) -> dict:
    from main import load_config

    config = load_config(path)
    if mode == "alloc":
        config.setdefault("backtest", {})
        config["backtest"]["simulate_stops"] = False
        config["backtest"]["simulate_circuit_breaker"] = False
    return config


def _symbols_for(config: dict, universe: str, own: bool) -> list[str]:
    """The window's fixed universe, or (``--universe config``) the variant's own symbols."""
    if not own:
        return list(UNIVERSES[universe])
    symbols = [str(s) for s in config.get("broker", {}).get("symbols", [])]
    if not symbols or symbols[0] != "SPY":
        raise ValueError(f"--universe config needs broker.symbols starting with SPY, got {symbols}")
    return symbols


def run_window(variant: str, window: str, mode: str, own: bool = False) -> dict:
    """One walk-forward back-test of ``variant`` on ``window`` (``full`` or ``alloc``)."""
    _quiet()
    from backtest.backtester import Backtester

    spec    = WINDOWS[window]
    config  = _variant_config(variant, mode)
    symbols = _symbols_for(config, spec["universe"], own)
    config["broker"]["symbols"] = list(symbols)
    rf      = float(config.get("backtest", {}).get("risk_free_rate", 0.045))

    bars   = load_bars(symbols, spec["start"], spec["end"], config)
    t0     = time.time()
    result = Backtester(config, symbols).run(bars, verbose=False)
    nav    = result.combined_nav
    years  = max(len(nav) - 1, 1) / 252.0

    row = {"variant": Path(variant).stem, "window": window, "role": spec["role"], "mode": mode,
           "source": result.metadata.get("regime_source", "hmm"),
           "secs": round(time.time() - t0, 1), "bars": len(nav),
           "states": ",".join(str(f.n_states_selected) for f in result.folds),
           "trades": int(len(result.all_trades))}
    exposure = result.metadata.get("exposure")
    row.update(perf_row(nav, bars, rf, exposure))
    events = result.metadata.get("events")
    row.update(stop_metrics(events, years))
    fills  = result.metadata.get("fills")
    row.update(cost_metrics(fills, nav))
    row["_nav"] = nav
    row["_events"] = events
    row["_fills"] = fills
    row["_filter"] = result.metadata.get("filter_log")
    row["_expo"] = exposure
    row["_regimes"] = result.metadata.get("regimes")
    return row


def run_null(variant: str, window: str, mode: str, seeds: list[int]) -> dict:
    """
    ``variant`` on ``window`` with ``hmm.regime_source: shuffled``, once per
    seed.  One Backtester serves all seeds, so the HMM is fitted once per fold.
    """
    _quiet()
    from backtest.backtester import Backtester

    spec    = WINDOWS[window]
    symbols = UNIVERSES[spec["universe"]]
    config  = _variant_config(variant, mode)
    source  = str(config.get("hmm", {}).get("regime_source", "hmm")).lower()
    if source != "hmm":
        raise ValueError(f"--null shuffles the HMM path; {Path(variant).stem} uses regime_source={source}")
    config["hmm"]["regime_source"] = "shuffled"
    config["broker"]["symbols"] = list(symbols)
    rf      = float(config.get("backtest", {}).get("risk_free_rate", 0.045))
    bars    = load_bars(symbols, spec["start"], spec["end"], config)
    bt      = Backtester(config, symbols)
    t0, rows = time.time(), []
    for seed in seeds:
        bt.set_shuffle_seed(seed)
        result = bt.run(bars, verbose=False)
        rows.append({"variant": Path(variant).stem, "window": window, "role": spec["role"],
                     "mode": mode, "seed": int(seed),
                     **perf_row(result.combined_nav, bars, rf, result.metadata.get("exposure"))})
    return {"rows": rows, "secs": round(time.time() - t0, 1)}


REFERENCE_RULES = ("sma200", "vol_target")


def run_refs(window: str, config: dict) -> list[dict]:
    """The reference timing rules on ``window``'s universe, on the same OOS days as the back-test."""
    from backtest.regime_nulls import exposure_book_returns, reference_exposure

    spec    = WINDOWS[window]
    symbols = UNIVERSES[spec["universe"]]
    bars    = load_bars(symbols, spec["start"], spec["end"], config)
    close   = bars["close"].unstack(0)[symbols].sort_index()
    bt_cfg  = config.get("backtest", {})
    rf      = float(bt_cfg.get("risk_free_rate", 0.045))
    cap     = float(config.get("risk", {}).get("max_exposure", 0.80))
    # the OOS bars the walk-forward covers, from the back-tester's own folds
    from backtest.backtester import Backtester
    primary = bars.xs(symbols[0], level="symbol").sort_index()
    folds   = Backtester(config, symbols)._build_folds({symbols[0]: primary})
    first   = close.index.get_loc(primary.index[folds[0].test_start])
    last    = close.index.get_loc(primary.index[folds[-1].test_end - 1]) + 1
    rows = []
    for rule in REFERENCE_RULES:
        expo = reference_exposure(close, rule, cap=cap)
        ret  = exposure_book_returns(close, expo, float(bt_cfg.get("slippage_pct", 0.0005)))
        ret  = ret.iloc[first:last]
        ret.iloc[0] = 0.0                     # the first OOS bar starts the curve
        nav  = (1.0 + ret).cumprod() * float(bt_cfg.get("initial_capital", 100_000))
        held = expo.shift(1).reindex(nav.index).fillna(0.0)
        row  = {"variant": f"ref_{rule}", "window": window, "role": spec["role"], "mode": "alloc",
                "source": rule, "secs": 0.0, "bars": len(nav), "states": "", "trades": 0}
        row.update(perf_row(nav, bars, rf, held))
        row.update(stop_metrics(None, 1.0))
        row["_nav"], row["_events"], row["_expo"], row["_regimes"] = nav, None, held, None
        rows.append(row)
    return rows


def run_stress(variant: str, scenario: str, design: str = "spy10", own: bool = False) -> dict:
    """Max drawdown of ``variant`` with ``scenario`` injected (``BASE`` = no injection)."""
    _quiet()
    from backtest.stress_test import StressTester

    config  = _variant_config(variant, "full")
    symbols = _symbols_for(config, "stocks", own)
    config["broker"]["symbols"] = list(symbols)
    tester  = StressTester(config, symbols)
    sc      = tester._resolve_scenario(scenario) if scenario != "BASE" else None
    # A daily-reset leveraged fund lives the crash at its multiple (own universe only).
    factors = (config.get("broker", {}).get("leverage_factors") or {}) if own else {}

    if design == "spy10":
        bars = load_bars(["SPY"], *STRESS_SPAN, config)
        data = bars.xs("SPY", level="symbol").sort_index() if isinstance(bars.index, pd.MultiIndex) else bars
        if sc is not None:
            data = tester._inject_crash(data, sc, max(0, int(0.5 * len(data))))
    else:
        bars  = load_bars(symbols, *STRESS_SPAN, config)
        by    = {s: bars.xs(s, level="symbol").sort_index() for s in symbols}
        when  = by[symbols[0]].index[max(0, int(0.5 * len(by[symbols[0]])))]
        if sc is not None:
            by = {s: tester._inject_crash(df, sc, int(df.index.searchsorted(when)),
                                          leverage=float(factors.get(s, 1.0)))
                  for s, df in by.items()}
        data = pd.concat(by, names=["symbol", "timestamp"])
    t0     = time.time()
    result = tester._backtester.run(data, verbose=False)
    nav    = result.combined_nav
    max_dd, _ = tester._compute_max_drawdown(nav)
    events = result.metadata.get("events")
    return {"variant": Path(variant).stem, "scenario": scenario, "design": design, "max_dd": max_dd,
            "ret": float(nav.iloc[-1] / nav.iloc[0] - 1.0), "secs": round(time.time() - t0, 1),
            **drawdown_times(nav),
            **stop_metrics(events, max(len(nav) - 1, 1) / 252.0), "_nav": nav}


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_pct(x, digits=1) -> str:
    return "   n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:+.{digits}f}%"


def print_windows(df: pd.DataFrame) -> None:
    full  = df[df["mode"] == "full"].set_index(["variant", "window"])
    alloc = df[df["mode"] == "alloc"].set_index(["variant", "window"])
    print("\n── Walk-forward windows (full bot; alloc = allocation model only; mkt×β = equal-weight universe × the bot's beta, cash at 0) ──")
    hdr = (f"{'variant':<22}{'win':<5}{'ret':>8}{'vol':>7}{'Sharpe':>8}{'maxDD':>8}"
           f"{'stops':>7}{'/yr':>6}{'win%':>6}{'±1%':>6}{'brk':>5}{'beta':>6}"
           f"{'| alloc Sh':>11}{'DD':>8}{'| mkt×β Sh':>11}{'DD':>8}")
    print(hdr)
    print("─" * len(hdr))
    for (variant, window), r in full.sort_index().iterrows():
        a = alloc.loc[(variant, window)] if (variant, window) in alloc.index else None
        print(f"{variant:<22}{window:<5}{_fmt_pct(r['ret'], 0):>8}{r['vol'] * 100:>6.1f}%"
              f"{r['sharpe']:>8.2f}{_fmt_pct(r['max_dd']):>8}{int(r['stops']):>7}{r['stops_per_yr']:>6.0f}"
              f"{(r['stop_win'] * 100 if r['stops'] else float('nan')):>6.0f}"
              f"{(r['stop_flat'] * 100 if r['stops'] else float('nan')):>6.0f}{int(r['breakers']):>5}"
              f"{r['beta']:>6.2f}"
              f"{(a['sharpe'] if a is not None else float('nan')):>11.2f}"
              f"{_fmt_pct(a['max_dd']) if a is not None else '':>8}"
              f"{r['mkt_beta_sharpe']:>11.2f}{_fmt_pct(r['mkt_beta_dd']):>8}")

    print("\n── Means per role (select = 2018-2023 stocks; validate = 2023-26 stocks + ETFs) ──")
    print(f"{'variant':<22}{'role':<9}{'Sharpe':>8}{'maxDD':>8}{'stops/yr':>9}{'win%':>6}{'beta':>6}"
          f"{'alloc Sh':>9}{'mkt×β Sh':>9}{'Δ vs mkt×β':>11}")
    for (variant, role), g in full.reset_index().groupby(["variant", "role"]):
        ga = alloc.reset_index()
        ga = ga[(ga["variant"] == variant) & (ga["role"] == role)]
        print(f"{variant:<22}{role:<9}{g['sharpe'].mean():>8.2f}{_fmt_pct(g['max_dd'].mean()):>8}"
              f"{g['stops_per_yr'].mean():>9.0f}{np.nanmean(g['stop_win']) * 100:>6.0f}"
              f"{g['beta'].mean():>6.2f}"
              f"{(ga['sharpe'].mean() if len(ga) else float('nan')):>9.2f}"
              f"{g['mkt_beta_sharpe'].mean():>9.2f}"
              f"{g['sharpe'].mean() - g['mkt_beta_sharpe'].mean():>+11.2f}")

    print("\n── Exposure and α per role (α = annual return above β × market, cash at 0; expo = mean gross / NAV) ──")
    print(f"{'variant':<22}{'role':<9}{'mode':<6}{'Sharpe':>8}{'α %/yr':>8}{'beta':>6}{'expo':>6}"
          f"{'mkt×β Sh':>9}{'Δ':>7}{'maxDD':>8}")
    for (variant, role, mode), g in df.groupby(["variant", "role", "mode"]):
        alpha = g["alpha"].mean() * 100 if "alpha" in g else float("nan")
        expo  = g["expo"].mean() if "expo" in g else float("nan")
        print(f"{variant:<22}{role:<9}{mode:<6}{g['sharpe'].mean():>8.2f}{alpha:>+8.1f}"
              f"{g['beta'].mean():>6.2f}{expo:>6.2f}{g['mkt_beta_sharpe'].mean():>9.2f}"
              f"{g['sharpe'].mean() - g['mkt_beta_sharpe'].mean():>+7.2f}{_fmt_pct(g['max_dd'].mean()):>8}")


def _recovery(r) -> str:
    """Bars from the max-drawdown trough back to its peak; ``>N`` when still under after N bars."""
    rec, still = r.get("rec_bars", float("nan")), r.get("open_bars", float("nan"))
    if rec == rec:
        return f"{int(rec)}"
    return f">{int(still)}" if still == still else "n/a"


def print_risk_table(df: pd.DataFrame, mode: str = "full") -> None:
    """Per window: what a risk profile earned, what it risked and what it cost to run."""
    rows = df[df["mode"] == mode].sort_values(["variant", "window"])
    if rows.empty:
        return
    print(f"\n── Risk profile, {mode} bot (β, α and \"SPY×β\" are against SPY; DD / rec = bars from peak "
          f"to trough / trough back to peak; slip, fees as % of capital per year) ──")
    hdr = (f"{'variant':<20}{'win':<5}{'CAGR':>7}{'vol':>6}{'β':>6}{'Sharpe':>8}{'SPY×β':>7}{'Δ':>7}"
           f"{'α %':>6}{'expo':>6}{'maxDD':>8}{'DD':>5}{'rec':>6}{'stops/y':>8}{'slip%':>7}{'fees%':>7}"
           f"{'turn×':>7}{'DT':>4}{'DT5':>4}{'brk':>4}")
    print(hdr)
    print("─" * len(hdr))

    def line(name, win, r, rec, dt, dt5, brk):
        print(f"{name:<20}{win:<5}{r['cagr'] * 100:>+6.1f}%{r['vol'] * 100:>5.1f}%{r['beta_spy']:>6.2f}"
              f"{r['sharpe']:>8.2f}{r['spy_beta_sharpe']:>7.2f}{r['sharpe'] - r['spy_beta_sharpe']:>+7.2f}"
              f"{r['alpha_spy'] * 100:>+6.1f}{r['expo']:>6.2f}{_fmt_pct(r['max_dd']):>8}{r['dd_bars']:>5.0f}"
              f"{rec:>6}{r['stops_per_yr']:>8.0f}{r['slip_yr'] * 100:>7.2f}{r['fee_yr'] * 100:>7.2f}"
              f"{r['turnover_yr']:>7.1f}{dt:>4}{dt5:>4}{brk:>4}")

    for _, r in rows.iterrows():
        line(r["variant"], r["window"], r, _recovery(r), int(r["day_trades"]),
             int(r["day_trades_5d"]), int(r["breakers"]))
    cols = ["cagr", "vol", "beta_spy", "sharpe", "spy_beta_sharpe", "alpha_spy", "expo", "max_dd",
            "dd_bars", "stops_per_yr", "slip_yr", "fee_yr", "turnover_yr"]
    print("  means per role (maxDD, DD, DT5: the worst window)")
    for (variant, role), g in rows.groupby(["variant", "role"]):
        m = g[cols].mean()
        m["max_dd"], m["dd_bars"] = g["max_dd"].min(), g["dd_bars"].max()
        line(variant, role[:4], m, "", int(g["day_trades"].sum()), int(g["day_trades_5d"].max()),
             int(g["breakers"].sum()))


STRESS_FOR_BUDGET = tuple(STRESS_SCENARIOS)


def budget_table(windows: pd.DataFrame, stress: pd.DataFrame | None, budget: float,
                 role: str = "select", design: str = "universe") -> pd.DataFrame:
    """
    One row per variant: its worst max drawdown over the ``role`` windows
    (full bot) and over the stress scenarios of ``design``, whether both stay
    within ``budget`` (a fraction, e.g. 0.30), and its mean beta to SPY over
    those windows.  A variant with a window or a scenario missing is not
    admitted: the rule asks for every one of them.
    """
    full = windows[(windows["mode"] == "full") & (windows["role"] == role)]
    want = sorted(full["window"].unique())
    rows = []
    for variant, g in full.groupby("variant"):
        w = g.loc[g["max_dd"].idxmin()]
        row = {"variant": variant, "beta_spy": float(g["beta_spy"].mean()),
               "cagr": float(g["cagr"].mean()), "worst_window": w["window"],
               "window_dd": float(w["max_dd"]), "stress": "", "stress_dd": float("nan"),
               "complete": sorted(g["window"]) == want}
        if stress is not None and len(stress):
            s = stress[(stress["variant"] == variant) & (stress["design"] == design)
                       & stress["scenario"].isin(STRESS_FOR_BUDGET)]
            if len(s):
                k = s.loc[s["max_dd"].idxmin()]
                row.update({"stress": k["scenario"], "stress_dd": float(k["max_dd"])})
            row["complete"] = row["complete"] and set(s["scenario"]) == set(STRESS_FOR_BUDGET)
        else:
            row["complete"] = False
        worst = np.nanmin([row["window_dd"], row["stress_dd"]])
        row["worst_dd"] = float(worst)
        row["admitted"] = bool(row["complete"] and worst >= -abs(budget))
        rows.append(row)
    return pd.DataFrame(rows)


def choose_within_budget(table: pd.DataFrame) -> str | None:
    """The admitted variant with the highest beta to SPY (None when none is admitted)."""
    ok = table[table["admitted"]] if len(table) else table
    return None if not len(ok) else str(ok.loc[ok["beta_spy"].idxmax(), "variant"])


def print_budget(table: pd.DataFrame, budget: float) -> None:
    print(f"\n── Drawdown budget {budget:.0%}: admitted only if the max drawdown stays within it in every "
          f"selection window and every stress scenario; among those, the highest beta to SPY ──")
    print(f"{'variant':<20}{'β SPY':>7}{'CAGR':>8}{'worst window':>14}{'DD':>8}{'worst stress':>20}{'DD':>8}"
          f"{'worst':>8}{'  admitted':<11}")
    for _, r in table.sort_values("beta_spy").iterrows():
        print(f"{r['variant']:<20}{r['beta_spy']:>7.2f}{r['cagr'] * 100:>+7.1f}%{r['worst_window']:>14}"
              f"{_fmt_pct(r['window_dd']):>8}{r['stress']:>20}{_fmt_pct(r['stress_dd']):>8}"
              f"{_fmt_pct(r['worst_dd']):>8}  {'yes' if r['admitted'] else ('no' if r['complete'] else 'incomplete')}")
    pick = choose_within_budget(table)
    print(f"\n  chosen: {pick if pick else 'none — no variant stays within the budget'}")


# ─────────────────────────────────────────────────────────────────────────────
# What the news filter would have stopped
# ─────────────────────────────────────────────────────────────────────────────

FILTER_TAGS = ("FOMC", "CPI", "NFP", "earnings", "8-K", "sentiment")


def _ny_day(stamps) -> pd.Series:
    """
    Fill timestamps (as saved in fills.csv) → their New York date, as
    ``YYYY-MM-DD`` strings.  Stamps without a zone are taken as dates already.
    """
    ts = pd.to_datetime(pd.Series(list(stamps)).astype(str), format="ISO8601")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("America/New_York")
    return ts.dt.strftime("%Y-%m-%d")


def round_trips(fills: pd.DataFrame) -> pd.DataFrame:
    """
    The positions a run opened and closed, one row each, from its fills in
    the order they happened: ``symbol``, ``entry`` and ``exit`` (New York
    dates), ``exit_kind`` (the fill that closed it: stop / breaker / order,
    or ``fold`` — the walk-forward starts every fold flat, so a position held
    at a fold's last close ends there), ``pnl`` (everything received over
    everything paid, minus one; adds and partial sales included, fees taken
    off).  A position still open at the end has no exit and no P&L.
    """
    cols = ["symbol", "entry", "exit", "exit_kind", "pnl"]
    if fills is None or not len(fills):
        return pd.DataFrame(columns=cols)
    fills = fills.assign(day=_ny_day(fills["timestamp"]).to_numpy())
    rows = []
    for symbol, g in fills.groupby("symbol", sort=False):
        qty, paid, got, entry = 0.0, 0.0, 0.0, None
        for f in g.itertuples():
            if f.side == "buy":
                if qty <= 1e-9:
                    entry, paid, got, qty = f.day, 0.0, 0.0, 0.0
                qty  += f.qty
                paid += f.notional
            elif entry is not None:
                qty -= f.qty
                got += f.notional - getattr(f, "fee", 0.0)
                if qty <= 1e-9:
                    rows.append({"symbol": symbol, "entry": entry, "exit": f.day, "exit_kind": f.kind,
                                 "pnl": got / paid - 1.0 if paid > 0 else float("nan")})
                    entry, qty = None, 0.0
        if entry is not None:
            rows.append({"symbol": symbol, "entry": entry, "exit": None, "exit_kind": "open",
                         "pnl": float("nan")})
    return pd.DataFrame(rows, columns=cols)


def blocked_trades(fills: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    """
    The round trips of an UNFILTERED run (the filter in shadow mode) that
    began on an entry the filter would have refused: the trips of
    :func:`round_trips` joined to the log rows that say "block" or "scale"
    for a symbol not held, on the symbol and the session the entry was made
    in.  ``reasons`` and one boolean column per tag in :data:`FILTER_TAGS`
    say why.  Verdicts with no entry behind them — the bot was not going to
    buy anyway — are not in the result.
    """
    trips = round_trips(fills)
    if log is None or not len(log) or not len(trips):
        return trips.assign(reasons=pd.Series(dtype=str)).iloc[0:0]
    hits = log[log["action"].isin(["block", "scale"]) & ~log["held"].astype(bool)]
    hits = hits[["symbol", "exec_session", "reasons"]].drop_duplicates(["symbol", "exec_session"])
    out  = trips.merge(hits, left_on=["symbol", "entry"], right_on=["symbol", "exec_session"])
    for tag in FILTER_TAGS:
        out[tag] = out["reasons"].str.contains(tag, regex=False)
    return out.drop(columns=["exec_session"])


def _trip_stats(trips: pd.DataFrame) -> dict:
    done = trips.dropna(subset=["pnl"])
    return {"n": len(trips), "closed": len(done),
            "win": float((done["pnl"] > 0).mean()) if len(done) else float("nan"),
            "mean": float(done["pnl"].mean()) if len(done) else float("nan"),
            "median": float(done["pnl"].median()) if len(done) else float("nan"),
            "stopped": float((done["exit_kind"] == "stop").mean()) if len(done) else float("nan")}


def print_blocked(fills: pd.DataFrame, log: pd.DataFrame, shadow: str) -> None:
    """
    What would have become of the entries the filter refuses, read off the
    run in which it only watched (``shadow``): if they mostly ended well, the
    filter is throwing away good trades.
    """
    f = fills[(fills["variant"] == shadow) & (fills["mode"] == "full")]
    l = log[(log["variant"] == shadow) & (log["mode"] == "full")] if len(log) else log
    print(f"\n── Entries the filter would have refused, in the unfiltered run ({shadow}; a trade = a position "
          f"from its first buy to flat; P&L on what it paid, costs included) ──")
    print(f"{'window':<8}{'what':<26}{'entries':>8}{'closed':>8}{'in profit':>11}{'mean P&L':>10}"
          f"{'median':>9}{'stopped out':>13}")

    def line(win, what, s):
        pct = lambda x: "   n/a" if x != x else f"{x * 100:+.2f}%"
        share = lambda x: "  n/a" if x != x else f"{x * 100:.0f}%"
        print(f"{win:<8}{what:<26}{s['n']:>8}{s['closed']:>8}{share(s['win']):>11}{pct(s['mean']):>10}"
              f"{pct(s['median']):>9}{share(s['stopped']):>13}")

    pooled_all, pooled_hit = [], []
    for win in sorted(f["window"].unique()):
        fw, lw = f[f["window"] == win], (l[l["window"] == win] if len(l) else l)
        every, hit = round_trips(fw), blocked_trades(fw, lw)
        pooled_all.append(every)
        pooled_hit.append(hit)
        verdicts = lw[lw["action"].isin(["block", "scale"])] if len(lw) else lw
        line(win, "every entry", _trip_stats(every))
        line(win, "refused by the filter", _trip_stats(hit))
        for tag in FILTER_TAGS:
            if len(hit) and hit[tag].any():
                line(win, f"  … for {tag}", _trip_stats(hit[hit[tag]]))
        n_new  = int((~verdicts["held"].astype(bool)).sum()) if len(verdicts) else 0
        n_held = int(verdicts["held"].astype(bool).sum()) if len(verdicts) else 0
        print(f"{'':<8}verdicts: {len(verdicts)} ({n_new} on a symbol not held, of which {len(hit)} had an "
              f"entry behind them; {n_held} on a held symbol = adds refused)")
    if len(pooled_all) > 1:
        line("all", "every entry", _trip_stats(pd.concat(pooled_all)))
        line("all", "refused by the filter", _trip_stats(pd.concat(pooled_hit)))


def _percentile(value: float, null: np.ndarray) -> float:
    """Share of the null strictly below ``value`` (ties count half), in %."""
    null = np.asarray(null, dtype=float)
    null = null[~np.isnan(null)]
    if not len(null) or value != value:
        return float("nan")
    return float(100.0 * ((null < value).mean() + 0.5 * (null == value).mean()))


def at_beta(row, beta: float, rf: float = 0.045) -> tuple[float, float]:
    """
    α and Sharpe of a run scaled to ``beta`` (k = beta / its own beta; with
    cash at 0, k × the returns IS the book at k times the exposure).
    """
    k = beta / row["beta"] if abs(row["beta"]) > 1e-9 else float("nan")
    sd = row["vol"] / np.sqrt(252)
    mu = row["sharpe"] * sd / np.sqrt(252) + rf / 252 if sd > 0 else rf / 252
    sh = (k * mu - rf / 252) / (k * sd) * np.sqrt(252) if sd > 0 and k > 0 else float("nan")
    return k * row["alpha"], sh


def print_null(null: pd.DataFrame, windows: pd.DataFrame) -> None:
    """The model's α and Sharpe against its shuffled-regime distribution, every null run at the model's beta."""
    print("\n── Shuffled-regime null (same runs of regimes, random order, each run scaled to the model's beta; "
          "pct = share of the null below the model) ──")
    print(f"{'variant':<22}{'win':<9}{'mode':<6}{'n':>5}{'expo':>6}{'null':>6}"
          f"{'α %':>7}{'null α p5/p50/p95':>22}{'pct':>6}"
          f"{'Sh':>7}{'null Sh p5/p50/p95':>22}{'pct':>6}")
    model = windows.set_index(["variant", "window", "mode"])

    def line(name, win, mode, m_alpha, m_sh, m_expo, g_alpha, g_sh, g_expo):
        qa = np.nanpercentile(g_alpha, [5, 50, 95]) * 100
        qs = np.nanpercentile(g_sh, [5, 50, 95])
        print(f"{name:<22}{win:<9}{mode:<6}{len(g_alpha):>5}{m_expo:>6.2f}{np.nanmean(g_expo):>6.2f}"
              f"{m_alpha * 100:>+7.1f}{qa[0]:>+8.1f}{qa[1]:>+7.1f}{qa[2]:>+7.1f}"
              f"{_percentile(m_alpha, g_alpha):>6.0f}"
              f"{m_sh:>7.2f}{qs[0]:>8.2f}{qs[1]:>7.2f}{qs[2]:>7.2f}{_percentile(m_sh, g_sh):>6.0f}")

    null = null.copy()
    for (variant, window, mode), g in null.groupby(["variant", "window", "mode"]):
        if (variant, window, mode) in model.index:
            b = model.loc[(variant, window, mode)]["beta"]
            ab = np.array([at_beta(r, b) for _, r in g.iterrows()])
            null.loc[g.index, "alpha"], null.loc[g.index, "sharpe"] = ab[:, 0], ab[:, 1]
    for (variant, mode), gv in null.groupby(["variant", "mode"]):
        for window, g in gv.groupby("window"):
            if (variant, window, mode) not in model.index:
                continue
            m = model.loc[(variant, window, mode)]
            line(variant, window, mode, m["alpha"], m["sharpe"], m.get("expo", float("nan")),
                 g["alpha"].to_numpy(), g["sharpe"].to_numpy(), g["expo"].to_numpy())
        for role, gr in gv.groupby("role"):
            wins = sorted(gr["window"].unique())
            if len(wins) < 2 or not all((variant, w, mode) in model.index for w in wins):
                continue
            # the mean over the windows, seed by seed (seed s = one shuffle of every window)
            per_seed = gr.groupby("seed").filter(lambda x: len(x) == len(wins)).groupby("seed")
            ms = [model.loc[(variant, w, mode)] for w in wins]
            line(variant, f"{role}·{len(wins)}", mode,
                 np.mean([m["alpha"] for m in ms]), np.mean([m["sharpe"] for m in ms]),
                 np.mean([m.get("expo", float("nan")) for m in ms]),
                 per_seed["alpha"].mean().to_numpy(), per_seed["sharpe"].mean().to_numpy(),
                 per_seed["expo"].mean().to_numpy())


# ─────────────────────────────────────────────────────────────────────────────
# Paired bootstrap and the forward test
# ─────────────────────────────────────────────────────────────────────────────

def _block_index(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of a moving-block bootstrap resample of ``n`` days."""
    block  = max(1, min(block, n))
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]


def _sharpe(r: np.ndarray, rf: float) -> float:
    ex = r - rf / 252.0
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(252)) if sd > 1e-12 else 0.0


def _beta(r: np.ndarray, m: np.ndarray) -> float:
    var = m.var(ddof=1)
    return float(np.cov(r, m, ddof=1)[0, 1] / var) if var > 0 else 0.0


def paired_delta(ra: np.ndarray, rb: np.ndarray, m: np.ndarray, rf: float) -> tuple[float, float]:
    """
    Sharpe and α of A minus those of B scaled to A's beta (cash at 0, so
    k × B is B with k times the exposure).  ΔSharpe, Δα (annual).
    """
    ba, bb = _beta(ra, m), _beta(rb, m)
    k      = ba / bb if abs(bb) > 1e-9 else 0.0
    rb     = k * rb
    return _sharpe(ra, rf) - _sharpe(rb, rf), float(252.0 * (ra - rb).mean())


def compare(navs: pd.DataFrame, a: str, b: str, mode: str, windows: list[str], rf: float,
            n_boot: int = 2000, block: int = 20, seed: int = 0,
            universes: dict | None = None) -> dict | None:
    """
    Paired block bootstrap of :func:`paired_delta`, the mean over ``windows``, same days for A and B.

    ``universes`` maps a variant run with ``--universe config`` to its own
    symbols; the market the betas are taken against is then A's universe.
    """
    from main import load_config

    cfg, data = load_config(str(ROOT / "config" / "settings.yaml")), []
    for w in windows:
        ka, kb = f"{a}|{w}|{mode}", f"{b}|{w}|{mode}"
        if ka not in navs or kb not in navs:
            continue
        spec = WINDOWS[w]
        syms = (universes or {}).get(a) or UNIVERSES[spec["universe"]]
        bars = load_bars(list(syms), spec["start"], spec["end"], cfg)
        df   = pd.concat([navs[ka], navs[kb]], axis=1, keys=["a", "b"]).dropna()
        r    = df.pct_change().dropna()
        m    = _market_returns(bars, df.index).reindex(r.index).fillna(0.0)
        data.append((r["a"].to_numpy(), r["b"].to_numpy(), m.to_numpy()))
    if not data:
        return None
    point = np.mean([paired_delta(ra, rb, m, rf) for ra, rb, m in data], axis=0)
    rng   = np.random.default_rng(seed)
    boots = np.empty((n_boot, 2))
    for i in range(n_boot):
        ds = []
        for ra, rb, m in data:
            ix = _block_index(len(ra), block, rng)
            ds.append(paired_delta(ra[ix], rb[ix], m[ix], rf))
        boots[i] = np.mean(ds, axis=0)
    lo, hi = np.percentile(boots, [5, 95], axis=0)
    return {"a": a, "b": b, "mode": mode, "windows": ",".join(w for w in windows),
            "n": len(data), "d_sharpe": point[0], "d_sharpe_lo": lo[0], "d_sharpe_hi": hi[0],
            "p_sharpe": float((boots[:, 0] > 0).mean()),
            "d_alpha": point[1], "d_alpha_lo": lo[1], "d_alpha_hi": hi[1],
            "p_alpha": float((boots[:, 1] > 0).mean())}


def print_compare(rows: list[dict]) -> None:
    print("\n── Paired bootstrap (20-day blocks, mean over windows; B scaled to A's beta; 90 % interval, P(Δ > 0)) ──")
    print(f"{'A':<22}{'B':<22}{'mode':<6}{'win':<16}{'ΔSharpe':>9}{'[5 %; 95 %]':>16}{'P':>6}"
          f"{'Δα %/yr':>9}{'[5 %; 95 %]':>16}{'P':>6}")
    for r in rows:
        print(f"{r['a']:<22}{r['b']:<22}{r['mode']:<6}{r['windows']:<16}{r['d_sharpe']:>+9.2f}"
              f"  [{r['d_sharpe_lo']:+.2f}; {r['d_sharpe_hi']:+.2f}]{r['p_sharpe'] * 100:>5.0f}%"
              f"{r['d_alpha'] * 100:>+9.1f}  [{r['d_alpha_lo'] * 100:+.1f}; {r['d_alpha_hi'] * 100:+.1f}]"
              f"{r['p_alpha'] * 100:>5.0f}%")


HORIZONS = (5, 10, 20)


def _forward(ret: pd.Series, h: int) -> tuple[pd.Series, pd.Series]:
    """Return and annualised vol over the ``h`` bars AFTER each bar (t+1 … t+h)."""
    fwd = ret.shift(-1)
    growth = (1.0 + fwd).rolling(h).apply(np.prod, raw=True).shift(-(h - 1)) - 1.0
    vol    = fwd.rolling(h).std().shift(-(h - 1)) * np.sqrt(252)
    return growth, vol


def _trailing_vol_tier(ret: pd.Series, window: int = 20, lookback: int = 252) -> pd.Series:
    """LOW / MID / HIGH by trailing ``window``-day vol against its own past ``lookback`` terciles (causal)."""
    vol = ret.rolling(window).std()
    lo  = vol.rolling(lookback, min_periods=60).quantile(1 / 3)
    hi  = vol.rolling(lookback, min_periods=60).quantile(2 / 3)
    tier = pd.Series(np.where(vol <= lo, "LOW", np.where(vol >= hi, "HIGH", "MID")), index=ret.index)
    return tier.where(lo.notna() & vol.notna())


def forward_table(regimes: pd.DataFrame, windows: list[str], n_boot: int = 2000,
                  block: int = 20, seed: int = 0) -> pd.DataFrame:
    """
    Mean forward return / vol by tier, pooled over ``windows``, with 90 %
    block-bootstrap intervals (blocks of bars within each window), for the
    model's regime and for the trailing-vol split.  Also HIGH − LOW and the
    rank correlation of the tier (LOW < MID < HIGH) with the forward value.
    """
    from main import load_config

    cfg  = load_config(str(ROOT / "config" / "settings.yaml"))
    rng  = np.random.default_rng(seed)
    rank = {"LOW": 0, "MID": 1, "HIGH": 2}
    pieces: dict = {}
    for w in windows:
        reg = regimes[regimes["window"] == w]
        if reg.empty:
            continue
        spec  = WINDOWS[w]
        bars  = load_bars(UNIVERSES[spec["universe"]], spec["start"], spec["end"], cfg)
        close = bars["close"].unstack(0).sort_index()
        series = {"universe": close.pct_change().mean(axis=1), "SPY": close["SPY"].pct_change()}
        tiers  = {"regime": reg.drop_duplicates("timestamp").set_index("timestamp")["tier"]}
        tiers["trail_vol"] = _trailing_vol_tier(series["universe"]).reindex(tiers["regime"].index)
        for sname, ret in series.items():
            for h in HORIZONS:
                g, v = _forward(ret, h)
                for split, tier in tiers.items():
                    d = pd.DataFrame({"tier": tier, "ret": g.reindex(tier.index),
                                      "vol": v.reindex(tier.index)}).dropna()
                    pieces.setdefault((sname, h, split), []).append(d)
    rows = []
    for (sname, h, split), ds in pieces.items():
        def stats(frames):
            out = {}
            allf = pd.concat(frames)
            for t in ("LOW", "MID", "HIGH"):
                sel = allf[allf["tier"] == t]
                out[t] = (len(sel), sel["ret"].mean(), sel["vol"].mean())
            r_ok = allf["tier"].map(rank)
            out["rho_ret"] = r_ok.corr(allf["ret"], method="spearman")
            out["rho_vol"] = r_ok.corr(allf["vol"], method="spearman")
            out["d_ret"] = out["HIGH"][1] - out["LOW"][1]
            out["d_vol"] = out["HIGH"][2] - out["LOW"][2]
            return out
        point = stats(ds)
        boots = [stats([d.iloc[_block_index(len(d), block, rng)] for d in ds]) for _ in range(n_boot // 4)]
        row = {"series": sname, "h": h, "split": split}
        for t in ("LOW", "MID", "HIGH"):
            n, mr, mv = point[t]
            br = np.array([b[t][1] for b in boots], float)
            bv = np.array([b[t][2] for b in boots], float)
            row.update({f"{t}_n": n, f"{t}_ret": mr, f"{t}_ret_lo": np.nanpercentile(br, 5),
                        f"{t}_ret_hi": np.nanpercentile(br, 95), f"{t}_vol": mv,
                        f"{t}_vol_lo": np.nanpercentile(bv, 5), f"{t}_vol_hi": np.nanpercentile(bv, 95)})
        for k in ("d_ret", "d_vol", "rho_ret", "rho_vol"):
            b = np.array([x[k] for x in boots], float)
            row.update({k: point[k], f"{k}_lo": np.nanpercentile(b, 5), f"{k}_hi": np.nanpercentile(b, 95)})
        rows.append(row)
    return pd.DataFrame(rows)


def print_forward(tab: pd.DataFrame, label: str) -> None:
    print(f"\n── Forward test, {label}: return over the next h bars (%, not annualised) and vol (annualised %) by tier; "
          f"90 % block-bootstrap intervals ──")
    for _, r in tab.sort_values(["series", "split", "h"]).iterrows():
        cells = "  ".join(
            f"{t} n={int(r[f'{t}_n'])} ret {r[f'{t}_ret'] * 100:+.2f} [{r[f'{t}_ret_lo'] * 100:+.2f};{r[f'{t}_ret_hi'] * 100:+.2f}]"
            f" vol {r[f'{t}_vol'] * 100:.1f} [{r[f'{t}_vol_lo'] * 100:.1f};{r[f'{t}_vol_hi'] * 100:.1f}]"
            for t in ("LOW", "MID", "HIGH"))
        print(f"{r['series']:<9}{r['split']:<10}h={int(r['h']):<3}{cells}")
        print(f"{'':<22}HIGH−LOW ret {r['d_ret'] * 100:+.2f} [{r['d_ret_lo'] * 100:+.2f};{r['d_ret_hi'] * 100:+.2f}]"
              f"  vol {r['d_vol'] * 100:+.1f} [{r['d_vol_lo'] * 100:+.1f};{r['d_vol_hi'] * 100:+.1f}]"
              f"  ρ(tier, ret) {r['rho_ret']:+.2f} [{r['rho_ret_lo']:+.2f};{r['rho_ret_hi']:+.2f}]"
              f"  ρ(tier, vol) {r['rho_vol']:+.2f} [{r['rho_vol_lo']:+.2f};{r['rho_vol_hi']:+.2f}]")


def print_stress(df: pd.DataFrame) -> None:
    if "design" not in df.columns:
        df = df.assign(design="spy10")
    for design, g in df.groupby("design"):
        what = "SPY ×10" if design == "spy10" else "the 10 stocks, each crashed"
        print(f"\n── Stress scenarios (max drawdown, {what}, 2021-10 → 2026-10) ──")
        piv  = g.pivot(index="variant", columns="scenario", values="max_dd")
        cols = [c for c in ["BASE"] + STRESS_SCENARIOS if c in piv.columns]
        print(f"{'variant':<22}" + "".join(f"{c:>18}" for c in cols))
        for variant, r in piv[cols].iterrows():
            print(f"{variant:<22}" + "".join(f"{_fmt_pct(r[c]):>18}" for c in cols))


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _lower_priority() -> None:
    """Run below normal priority (inherited by the workers): a sweep should not starve the machine."""
    try:
        if os.name == "nt":
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p          # a HANDLE, not an int
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)   # BELOW_NORMAL_PRIORITY_CLASS
        else:
            os.nice(10)
    except Exception:
        pass


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("variants", nargs="*", help="Variant YAML files (globs allowed).")
    p.add_argument("--windows", default="all",
                   help="all | select | validate | none | comma list (e.g. S18,S19).")
    p.add_argument("--no-alloc", action="store_true", help="Skip the allocation-only runs.")
    p.add_argument("--stress", nargs="?", const="spy10", default=None,
                   choices=["spy10", "universe", "both"],
                   help="Also run the stress scenarios: spy10 (default), universe, or both.")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--out", default=None, help="Directory for windows.csv / stress.csv.")
    p.add_argument("--report", metavar="DIR", nargs="+",
                   help="Only print the tables saved by earlier --out runs (variants ignored).")
    p.add_argument("--null", type=int, default=0, metavar="N",
                   help="Also run every variant N times with its HMM path shuffled (seeds 0…N-1).")
    p.add_argument("--null-modes", default="alloc", help="Modes for --null: alloc | full | alloc,full.")
    p.add_argument("--null-chunk", type=int, default=25, help="Seeds per worker task (each fits the HMM once).")
    p.add_argument("--refs", action="store_true",
                   help="Also score the reference rules (SPY SMA200 in/out, vol targeting) per window.")
    p.add_argument("--compare", nargs="+", metavar="A:B",
                   help="With --report: paired bootstrap of variant A minus variant B (B at A's beta).")
    p.add_argument("--mode", default="alloc", help="Mode the --compare pairs are read in.")
    p.add_argument("--forward", action="store_true",
                   help="With --report: forward return / vol by regime of the first hmm variant (alloc).")
    p.add_argument("--universe", default="window", choices=["window", "config"],
                   help="window: the windows' fixed universes (default).  config: each variant's own "
                        "broker.symbols over the windows' dates.")
    p.add_argument("--risk-table", action="store_true",
                   help="Print the risk-profile table (return, beta to SPY, drawdown and recovery, costs).")
    p.add_argument("--blocked", metavar="VARIANT", default=None,
                   help="With --report: what became of the entries the news filter refuses, read off the "
                        "run of VARIANT (the filter in shadow mode, news.enforce: false).")
    p.add_argument("--budget", type=float, default=None, metavar="X",
                   help="With --report: admit the variants whose max drawdown stays within X (e.g. 0.30) "
                        "in every selection window and stress scenario; pick the highest beta to SPY.")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):        # box-drawing / Greek on a cp1252 console
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _lower_priority()

    if args.report:
        def read(name):
            fs = [pd.read_csv(Path(d) / name) for d in args.report if (Path(d) / name).exists()]
            return pd.concat(fs, ignore_index=True) if fs else None
        frames, sframes, nframes = read("windows.csv"), read("stress.csv"), read("null.csv")
        universes: dict = {}
        for d in args.report:
            if (Path(d) / "universes.json").exists():
                universes.update(json.loads((Path(d) / "universes.json").read_text()))
        if args.blocked:
            fills, flog = read("fills.csv"), read("filter_log.csv")
            if fills is None:
                p.error("--blocked needs fills.csv (a run made with this version of the evaluator)")
            print_blocked(fills, flog if flog is not None else pd.DataFrame(), args.blocked)
            return
        if args.compare or args.forward:
            roles = [w for w in WINDOWS if args.windows in ("all", WINDOWS[w]["role"])] \
                if args.windows in ("all", "select", "validate") else args.windows.split(",")
        if args.compare:
            navs = pd.concat([pd.read_csv(Path(d) / "navs.csv", index_col=0, parse_dates=True)
                              for d in args.report if (Path(d) / "navs.csv").exists()], axis=1)
            navs = navs.loc[:, ~navs.columns.duplicated()]
            rows = []
            for pair in args.compare:
                a, b = pair.split(":")
                for role in ("select", "validate"):
                    wins = [w for w in roles if WINDOWS[w]["role"] == role]
                    res = compare(navs, a, b, args.mode, wins, 0.045,
                                  universes=universes) if wins else None
                    if res:
                        rows.append(res)
            print_compare(rows)
            return
        if args.forward:
            regs = read("regimes.csv")
            on_hmm = sorted(frames.loc[frames["source"] == "hmm", "variant"].unique())
            if not on_hmm:
                p.error("--forward needs a run of a variant with regime_source: hmm")
            regs = regs[(regs["mode"] == "alloc") & regs["tier"].isin(["LOW", "MID", "HIGH"])
                        & (regs["variant"] == on_hmm[0])]
            for label, wins in (("selection windows (stocks 2018-23)", ["S18", "S19"]),
                                ("validation: stocks 2023-26", ["S23"]),
                                ("validation: ETFs 2019-26", ["E19", "E23"])):
                wins = [w for w in wins if w in roles]
                if wins:
                    print_forward(forward_table(regs, wins), f"{regs['variant'].iloc[0]}, {label}")
            return
        if frames is not None:
            print_windows(frames)
        if frames is not None and args.risk_table:
            print_risk_table(frames)
        if nframes is not None and frames is not None:
            print_null(nframes, frames)
        if sframes is not None:
            print_stress(sframes)
        if frames is not None and args.budget is not None:
            print_budget(budget_table(frames, sframes, args.budget), args.budget)
        return

    variants = sorted({f for v in args.variants for f in (glob.glob(v) or [v])})
    if not variants:
        p.error("no variant given")
    for v in variants:
        if not Path(v).exists():
            p.error(f"variant not found: {v}")

    if args.windows == "all":
        windows = list(WINDOWS)
    elif args.windows == "none":
        windows = []
    elif args.windows in ("select", "validate"):
        windows = [w for w, s in WINDOWS.items() if s["role"] == args.windows]
    else:
        windows = [w.strip() for w in args.windows.split(",") if w.strip()]

    # Download (or load) every data set once, in this process, before fanning out.
    from main import load_config
    base_cfg = load_config(variants[0])
    own      = args.universe == "config"
    own_syms = {Path(v).stem: _symbols_for(load_config(v), "stocks", True) for v in variants} if own else {}
    if own:
        # On the variant's own symbols a window is only its dates: two with
        # the same dates are one run.
        seen, kept = set(), []
        for w in windows:
            span = (WINDOWS[w]["start"], WINDOWS[w]["end"])
            if span in seen:
                print(f"  {w}: same dates as an earlier window — skipped with --universe config")
                continue
            seen.add(span)
            kept.append(w)
        windows = kept
    for w in windows:
        s = WINDOWS[w]
        for syms in (own_syms.values() if own else [UNIVERSES[s["universe"]]]):
            load_bars(list(syms), s["start"], s["end"], base_cfg)
    designs = (["spy10", "universe"] if args.stress == "both" else [args.stress]) if args.stress else []
    if "spy10" in designs:
        load_bars(["SPY"], *STRESS_SPAN, base_cfg)
    if "universe" in designs:
        for syms in (own_syms.values() if own else [UNIVERSES["stocks"]]):
            load_bars(list(syms), *STRESS_SPAN, base_cfg)

    modes = ["full"] if args.no_alloc else ["full", "alloc"]
    tasks = [("w", v, w, m) for v in variants for w in windows for m in modes]
    tasks += [("s", v, sc, d) for d in designs for v in variants for sc in ["BASE"] + STRESS_SCENARIOS]
    if args.null > 0:
        seeds  = list(range(args.null))
        chunks = [seeds[i:i + max(1, args.null_chunk)] for i in range(0, len(seeds), max(1, args.null_chunk))]
        on_hmm = [v for v in variants
                  if str(load_config(v).get("hmm", {}).get("regime_source", "hmm")).lower() == "hmm"]
        tasks += [("n", v, w, (m, c)) for v in on_hmm for w in windows
                  for m in args.null_modes.split(",") for c in chunks]

    rows, stress_rows, null_rows = [], [], []
    if args.refs:
        for w in windows:
            rows.extend(run_refs(w, base_cfg))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        def submit(kind, v, w, m):
            if kind == "w":
                return pool.submit(run_window, v, w, m, own)
            if kind == "s":
                return pool.submit(run_stress, v, w, m, own)
            return pool.submit(run_null, v, w, m[0], m[1])
        futs = {submit(*t): t for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            kind, v, w, m = futs[fut]
            tag = f"{m[0]} null {m[1][0]}-{m[1][-1]}" if kind == "n" else (m or "")
            try:
                res = fut.result()
            except Exception as exc:          # one failed run must not lose the rest
                print(f"  [{i}/{len(tasks)}] FAILED {Path(v).stem} {w} {tag}: {exc}", flush=True)
                continue
            if kind == "n":
                null_rows.extend(res["rows"])
            else:
                (rows if kind == "w" else stress_rows).append(res)
            print(f"  [{i}/{len(tasks)}] {Path(v).stem:<22} {w:<17} {tag:<5} "
                  f"{res['secs']:>6.0f}s   ({time.time() - t0:,.0f}s elapsed)", flush=True)

    key  = lambda r: f"{r['variant']}|{r['window']}|{r['mode']}"
    navs = {key(r): r.pop("_nav") for r in rows}
    expo = {key(r): x for r in rows for x in [r.pop("_expo", None)] if x is not None and len(x)}
    regs = [x.assign(variant=r["variant"], window=r["window"], mode=r["mode"])
            for r in rows for x in [r.pop("_regimes", None)] if x is not None and len(x)]
    evs  = [e.assign(variant=r["variant"], window=r["window"], mode=r["mode"])
            for r in rows for e in [r.pop("_events")] if e is not None and len(e)]
    stamp = lambda r, x: x.assign(variant=r["variant"], window=r["window"], mode=r["mode"])
    fls  = [stamp(r, x) for r in rows for x in [r.pop("_fills", None)] if x is not None and len(x)]
    flt  = [stamp(r, x) for r in rows for x in [r.pop("_filter", None)] if x is not None and len(x)]
    snav = {f"{r['variant']}|{r['scenario']}|{r['design']}": r.pop("_nav") for r in stress_rows}
    df, sdf, ndf = pd.DataFrame(rows), pd.DataFrame(stress_rows), pd.DataFrame(null_rows)
    if args.out:                       # saved first: a report that fails must not lose the runs
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        if fls:
            pd.concat(fls, ignore_index=True).to_csv(out / "fills.csv", index=False)
        if flt:
            pd.concat(flt, ignore_index=True).to_csv(out / "filter_log.csv", index=False)
        if snav:
            pd.DataFrame(snav).to_csv(out / "stress_navs.csv")
        if own_syms:
            (out / "universes.json").write_text(json.dumps(own_syms, indent=2))
        if navs:
            pd.DataFrame(navs).to_csv(out / "navs.csv")
        if expo:
            pd.DataFrame(expo).to_csv(out / "exposure.csv")
        if regs:
            pd.concat(regs, ignore_index=True).to_csv(out / "regimes.csv", index=False)
        if evs:
            pd.concat(evs, ignore_index=True).to_csv(out / "events.csv", index=False)
        if rows:
            df.to_csv(out / "windows.csv", index=False)
        if stress_rows:
            sdf.to_csv(out / "stress.csv", index=False)
        if null_rows:
            ndf.to_csv(out / "null.csv", index=False)
        (out / "variants.json").write_text(json.dumps(variants, indent=2))
        print(f"\nWritten to {out.resolve()}")
    if rows:
        print_windows(df)
    if rows and args.risk_table:
        print_risk_table(df)
    if null_rows and rows:
        print_null(ndf, df)
    if stress_rows:
        print_stress(sdf)
    if rows and args.budget is not None:
        print_budget(budget_table(df, sdf, args.budget), args.budget)


if __name__ == "__main__":
    main()
