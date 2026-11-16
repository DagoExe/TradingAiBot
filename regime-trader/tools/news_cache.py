"""
tools/news_cache.py
===================
Fill and inspect the disk cache the news / event filter reads
(``data/cache/news/``, git-ignored), so that a back-test with ``news.enabled``
is repeatable and never touches the network.

    # headlines, SEC filings and FinBERT scores for the selection windows
    python tools/news_cache.py --universe stocks --start 2017-12-01 --end 2023-10-01 --news --filings --score

    # what the cache holds
    python tools/news_cache.py --universe stocks --status

    # the earnings calendar ahead (needs FINNHUB_API_KEY)
    python tools/news_cache.py --symbols AAPL MSFT --earnings

Sources and what they need (all free; credentials from ``.env``):

    --news      Alpaca news API       ALPACA_API_KEY / ALPACA_SECRET_KEY   200 requests / minute
    --filings   SEC EDGAR             SEC_EDGAR_USER_AGENT ("Name e-mail")  10 requests / second
    --earnings  Finnhub               FINNHUB_API_KEY                       60 calls / minute
    --score     FinBERT, on this CPU  torch + transformers; the model
                                      (ProsusAI/finbert, 440 MB) is
                                      downloaded from Hugging Face once

Only what is missing is fetched or scored; run it again to top the cache up.
Nothing here places an order.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _symbols(args) -> list[str]:
    if args.symbols:
        return [s.upper() for s in args.symbols]
    from tools.evaluate import UNIVERSES
    out: list[str] = []
    for name in args.universe or []:
        for sym in UNIVERSES[name]:
            if sym not in out:
                out.append(sym)
    return out


def status(feed, store, symbols: list[str], max_symbols: int) -> pd.DataFrame:
    """One row per symbol: what the cache holds for it."""
    rows = []
    for sym in symbols:
        span = feed.news_coverage(sym)
        news = feed.news(sym, "1990-01-01", "2100-01-01")
        eligible = news[news["n_symbols"] <= max_symbols] if len(news) else news
        scores = store.scores(sym)
        events = feed.company_events(sym)
        read   = feed.filings_through(sym)
        rows.append({
            "symbol": sym,
            "news_from": str(span[0].date()) if span else "-",
            "news_to":   str(span[1].date()) if span else "-",
            "headlines": len(news),
            f"tagged<={max_symbols}": len(eligible),
            "scored": int(eligible["id"].isin(scores.keys()).sum()) if len(eligible) else 0,
            "earnings": sum(1 for e in events if e.kind == "earnings"),
            "material_8k": sum(1 for e in events if e.kind == "sec_8k"),
            "sec_read": str(read.date()) if read is not None else ("fund" if feed.is_fund(sym) else "-"),
        })
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbols", nargs="+", metavar="SYM")
    p.add_argument("--universe", nargs="+", choices=["stocks", "etf"],
                   help="The fixed universes of tools/evaluate.py.")
    p.add_argument("--start", default=None, help="First day of headlines (YYYY-MM-DD).")
    p.add_argument("--end", default=None, help="Last day of headlines (default: now).")
    p.add_argument("--config", default="config/settings.yaml")
    p.add_argument("--news", action="store_true", help="Fetch headlines from Alpaca.")
    p.add_argument("--filings", action="store_true", help="Fetch 8-K filings from SEC EDGAR.")
    p.add_argument("--earnings", action="store_true", help="Fetch the earnings calendar ahead from Finnhub.")
    p.add_argument("--score", action="store_true", help="Score the unscored headlines with FinBERT.")
    p.add_argument("--status", action="store_true", help="Print what the cache holds and exit.")
    p.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                   help="CPU threads for FinBERT (default: half the cores).")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from dotenv import load_dotenv
    from main import load_config
    from core.news_filter import FilterSettings
    from data.news_feed import NewsFeed
    from data.news_sentiment import FinBertScorer, SentimentStore, score_symbol
    from tools.evaluate import _lower_priority

    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    for noisy in ("urllib3", "httpx", "transformers", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    load_dotenv(ROOT / ".env")
    _lower_priority()
    config   = load_config(args.config)
    settings = FilterSettings.from_config(config)
    feed     = NewsFeed.from_config(config)
    store    = SentimentStore(feed.cache_dir, settings.model)
    symbols  = _symbols(args)
    if not symbols:
        p.error("give --symbols or --universe")

    start = pd.Timestamp(args.start, tz="UTC") if args.start else None
    end   = pd.Timestamp(args.end, tz="UTC") if args.end else pd.Timestamp.now(tz="UTC")
    if (args.news or args.score) and start is None:
        p.error("--news and --score need --start")

    if args.news:
        t0 = time.time()
        ok = feed.refresh_news(symbols, start, end)
        print(f"headlines: {'ok' if ok else 'FAILED — ' + feed.status()['alpaca_news']['error']}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    if args.filings:
        t0 = time.time()
        ok = feed.refresh_filings(symbols)
        print(f"SEC filings: {'ok' if ok else 'FAILED — ' + feed.status()['sec_edgar']['error']}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    if args.earnings:
        today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
        ok = feed.refresh_earnings(symbols, today - pd.Timedelta(days=7), today + pd.Timedelta(days=45))
        print(f"earnings calendar: {'ok' if ok else 'FAILED — ' + feed.status()['finnhub']['error']}",
              flush=True)
    if args.score:
        scorer = FinBertScorer(threads=args.threads).load()
        for sym in symbols:
            t0 = time.time()
            n  = score_symbol(feed, store, scorer, sym, start, end, settings.max_symbols)
            if n:
                print(f"scored {sym}: {n} headline(s) in {time.time() - t0:.0f}s", flush=True)

    pd.set_option("display.width", 200)
    print(status(feed, store, symbols, settings.max_symbols).to_string(index=False))


if __name__ == "__main__":
    main()
