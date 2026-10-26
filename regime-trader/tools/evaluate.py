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
    }


def beta_to(nav: pd.Series, m: pd.Series) -> tuple[float, pd.Series]:
    """Beta of the NAV's daily returns to the market returns ``m``, and ``m`` on the NAV's days."""
    r   = nav.pct_change()
    m   = m.reindex(nav.index)
    df  = pd.concat([r, m], axis=1, keys=["r", "m"]).dropna()
    var = float(df["m"].var())
    beta = float(df["r"].cov(df["m"]) / var) if var > 0 else 0.0
    return beta, m.fillna(0.0)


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


def run_window(variant: str, window: str, mode: str) -> dict:
    """One walk-forward back-test of ``variant`` on ``window`` (``full`` or ``alloc``)."""
    _quiet()
    from backtest.backtester import Backtester

    spec    = WINDOWS[window]
    symbols = UNIVERSES[spec["universe"]]
    config  = _variant_config(variant, mode)
    config["broker"]["symbols"] = list(symbols)
    rf      = float(config.get("backtest", {}).get("risk_free_rate", 0.045))

    bars   = load_bars(symbols, spec["start"], spec["end"], config)
    t0     = time.time()
    result = Backtester(config, symbols).run(bars, verbose=False)
    nav    = result.combined_nav
    years  = max(len(nav) - 1, 1) / 252.0

    row = {"variant": Path(variant).stem, "window": window, "role": spec["role"], "mode": mode,
           "secs": round(time.time() - t0, 1), "bars": len(nav),
           "states": ",".join(str(f.n_states_selected) for f in result.folds),
           "trades": int(len(result.all_trades))}
    row.update(nav_metrics(nav, rf))
    events = result.metadata.get("events")
    row.update(stop_metrics(events, years))

    beta, m = beta_to(nav, _market_returns(bars, nav.index))
    mb      = nav_metrics((1.0 + beta * m).cumprod() * float(nav.iloc[0]), rf)
    spy_r   = _spy_close(bars).reindex(nav.index).ffill().pct_change().fillna(0.0)
    beta_s, ms = beta_to(nav, spy_r)
    sb      = nav_metrics((1.0 + beta_s * ms).cumprod() * float(nav.iloc[0]), rf)
    row.update({"beta": beta, "mkt_beta_sharpe": mb["sharpe"], "mkt_beta_dd": mb["max_dd"],
                "mkt_beta_ret": mb["ret"], "beta_spy": beta_s,
                "spy_beta_sharpe": sb["sharpe"], "spy_beta_dd": sb["max_dd"]})
    row["_nav"] = nav
    row["_events"] = events
    return row


def run_stress(variant: str, scenario: str, design: str = "spy10") -> dict:
    """Max drawdown of ``variant`` with ``scenario`` injected (``BASE`` = no injection)."""
    _quiet()
    from backtest.stress_test import StressTester

    config  = _variant_config(variant, "full")
    symbols = UNIVERSES["stocks"]
    config["broker"]["symbols"] = list(symbols)
    tester  = StressTester(config, symbols)
    sc      = tester._resolve_scenario(scenario) if scenario != "BASE" else None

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
            by = {s: tester._inject_crash(df, sc, int(df.index.searchsorted(when)))
                  for s, df in by.items()}
        data = pd.concat(by, names=["symbol", "timestamp"])
    t0     = time.time()
    result = tester._backtester.run(data, verbose=False)
    nav    = result.combined_nav
    max_dd, _ = tester._compute_max_drawdown(nav)
    events = result.metadata.get("events")
    return {"variant": Path(variant).stem, "scenario": scenario, "design": design, "max_dd": max_dd,
            "ret": float(nav.iloc[-1] / nav.iloc[0] - 1.0), "secs": round(time.time() - t0, 1),
            **stop_metrics(events, max(len(nav) - 1, 1) / 252.0)}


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
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):        # box-drawing / Greek on a cp1252 console
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _lower_priority()

    if args.report:
        frames = [pd.read_csv(Path(d) / "windows.csv") for d in args.report if (Path(d) / "windows.csv").exists()]
        sframes = [pd.read_csv(Path(d) / "stress.csv") for d in args.report if (Path(d) / "stress.csv").exists()]
        if frames:
            print_windows(pd.concat(frames, ignore_index=True))
        if sframes:
            print_stress(pd.concat(sframes, ignore_index=True))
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
    for w in windows:
        s = WINDOWS[w]
        load_bars(UNIVERSES[s["universe"]], s["start"], s["end"], base_cfg)
    designs = (["spy10", "universe"] if args.stress == "both" else [args.stress]) if args.stress else []
    if "spy10" in designs:
        load_bars(["SPY"], *STRESS_SPAN, base_cfg)
    if "universe" in designs:
        load_bars(UNIVERSES["stocks"], *STRESS_SPAN, base_cfg)

    modes = ["full"] if args.no_alloc else ["full", "alloc"]
    tasks = [("w", v, w, m) for v in variants for w in windows for m in modes]
    tasks += [("s", v, sc, d) for d in designs for v in variants for sc in ["BASE"] + STRESS_SCENARIOS]

    rows, stress_rows = [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {
            (pool.submit(run_window, v, w, m) if kind == "w" else pool.submit(run_stress, v, w, m)):
            (kind, v, w, m) for kind, v, w, m in tasks
        }
        for i, fut in enumerate(as_completed(futs), 1):
            kind, v, w, m = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:          # one failed run must not lose the rest
                print(f"  [{i}/{len(tasks)}] FAILED {Path(v).stem} {w} {m or ''}: {exc}", flush=True)
                continue
            (rows if kind == "w" else stress_rows).append(res)
            print(f"  [{i}/{len(tasks)}] {Path(v).stem:<22} {w:<17} {m or '':<5} "
                  f"{res['secs']:>6.0f}s   ({time.time() - t0:,.0f}s elapsed)", flush=True)

    navs = {f"{r['variant']}|{r['window']}|{r['mode']}": r.pop("_nav") for r in rows}
    evs  = [e.assign(variant=r["variant"], window=r["window"], mode=r["mode"])
            for r in rows for e in [r.pop("_events")] if e is not None and len(e)]
    df, sdf = pd.DataFrame(rows), pd.DataFrame(stress_rows)
    if args.out:                       # saved first: a report that fails must not lose the runs
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        if navs:
            pd.DataFrame(navs).to_csv(out / "navs.csv")
        if evs:
            pd.concat(evs, ignore_index=True).to_csv(out / "events.csv", index=False)
        if rows:
            df.to_csv(out / "windows.csv", index=False)
        if stress_rows:
            sdf.to_csv(out / "stress.csv", index=False)
        (out / "variants.json").write_text(json.dumps(variants, indent=2))
        print(f"\nWritten to {out.resolve()}")
    if rows:
        print_windows(df)
    if stress_rows:
        print_stress(sdf)


if __name__ == "__main__":
    main()
