"""
Helpers for the news-filter tests: build a throw-away cache directory shaped
like ``data/cache/news/`` and a filter that reads it.  Nothing here touches
the network or the real cache.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from core.news_filter import EntryFilter, FilterSettings
from data.news_feed import NewsFeed, StaticCalendar

NY = "America/New_York"


def ny(when: str) -> pd.Timestamp:
    """A New York wall-clock time as a UTC timestamp."""
    return pd.Timestamp(when).tz_localize(NY).tz_convert("UTC")


def write_calendar(path: Path, *, fomc: Iterable[str] = (), cpi: Iterable[str] = (),
                   nfp: Iterable[str] = (), valid_through: str = "2030-12-31") -> Path:
    def block(kind, time, timing, dates):
        days = ", ".join(dates)
        return f"  {kind}:\n    label: {kind.upper()}\n    time: '{time}'\n    timing: {timing}\n    dates: [{days}]\n"
    text = f"valid_through: {valid_through}\nevents:\n"
    text += block("fomc", "14:00", "intraday", fomc)
    text += block("cpi", "08:30", "open", cpi)
    text += block("nfp", "08:30", "open", nfp)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_news(cache: Path, symbol: str, rows: Iterable[tuple], since: str = "2000-01-01",
               through: str = "2100-01-01", append: bool = False) -> None:
    """
    ``rows``: ``(id, available_at UTC timestamp, score or None, n_symbols)``.
    Writes the headline cache, its coverage span and — for rows with a score —
    the FinBERT score file (positive − negative = ``score``).
    """
    news_path  = cache / "alpaca" / f"{symbol}.jsonl"
    score_path = cache / "sentiment" / "finbert" / f"{symbol}.jsonl"
    news_path.parent.mkdir(parents=True, exist_ok=True)
    score_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with open(news_path, mode, encoding="utf-8") as nf, open(score_path, mode, encoding="utf-8") as sf:
        for rid, when, score, n_symbols in rows:
            ts = pd.Timestamp(when)
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            nf.write(json.dumps({"id": str(rid), "available_at": ts.isoformat(),
                                 "created_at": ts.isoformat(), "headline": f"headline {rid}",
                                 "n_symbols": int(n_symbols)}) + "\n")
            if score is not None:
                pos, neg = max(score, 0.0), max(-score, 0.0)
                sf.write(json.dumps({"id": str(rid), "pos": pos, "neg": neg,
                                     "neu": max(0.0, 1.0 - pos - neg)}) + "\n")
    (cache / "alpaca" / f"{symbol}.meta.json").write_text(json.dumps({
        "since": pd.Timestamp(since, tz="UTC").isoformat(),
        "through": pd.Timestamp(through, tz="UTC").isoformat()}), encoding="utf-8")


def write_filings(cache: Path, symbol: str, filings: Iterable[tuple],
                  fetched_at: str = "2100-01-01") -> None:
    """``filings``: ``(accepted UTC timestamp, [items])``.  ``fetched_at``: when SEC was read."""
    path = cache / "edgar" / f"{symbol}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "cik": 1, "fetched_at": pd.Timestamp(fetched_at, tz="UTC").isoformat(),
        "filings": [{"form": "8-K", "accepted": pd.Timestamp(t).tz_convert("UTC").isoformat(),
                     "items": list(items)} for t, items in filings]}), encoding="utf-8")


def write_earnings_calendar(cache: Path, symbol: str, rows: Iterable[tuple], since: str,
                            through: str, fetched_at: str) -> None:
    """``rows``: ``(date, hour)`` as Finnhub gives them."""
    path = cache / "finnhub" / f"{symbol}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "fetched_at": pd.Timestamp(fetched_at, tz="UTC").isoformat(), "since": since,
        "through": through, "earnings": [{"date": d, "hour": h} for d, h in rows]}), encoding="utf-8")


def news_config(cache: Path, calendar_file: Optional[Path] = None, **over) -> dict:
    """A ``news:`` section with every rule on at the values of the study; ``over`` replaces keys."""
    news = {
        "enabled": True, "enforce": True, "action": "block", "scale_mult": 0.5,
        "cache_dir": str(cache), "calendar_file": str(calendar_file or cache / "calendar.yaml"),
        "calendar": {"enabled": True, "funds": ["SPY", "QQQ", "IWM"],
                     "fomc": {"before": 1, "after": 0}, "cpi": {"before": 1, "after": 0},
                     "nfp": {"before": 1, "after": 0}, "earnings": {"before": 1, "after": 1},
                     "sec_8k": {"after": 2, "items": ["2.05", "4.02"]}},
        "sentiment": {"enabled": True, "model": "finbert", "lookback_hours": 24, "min_items": 3,
                      "max_symbols": 3, "threshold": -0.30},
    }
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(news.get(key), dict):
            news[key] = {**news[key], **value}
        else:
            news[key] = value
    return {"news": news}


def make_filter(cache: Path, calendar_file: Optional[Path] = None, **over) -> EntryFilter:
    cfg  = news_config(cache, calendar_file, **over)
    feed = NewsFeed.from_config(cfg, offline=True)
    return EntryFilter(FilterSettings.from_config(cfg), feed)
