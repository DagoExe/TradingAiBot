"""
data/news_sentiment.py
======================
Sentiment of news headlines, scored on this machine and kept on disk.

The model is FinBERT (``ProsusAI/finbert``, run on the CPU through
``transformers``): a small classifier trained on financial text that gives a
headline three probabilities — positive, negative, neutral.  The score the
filter uses is ``positive − negative``, in [−1, +1].  No paid API and no call
to an outside language model: the text never leaves the machine.

Scores are cached per symbol under ``data/cache/news/sentiment/<model>/`` so
that a back-test is repeatable and never scores a headline twice.  Scoring
is a separate step from deciding: ``score_symbol()`` is run by
``tools/news_cache.py`` (and by the live loop's refresh thread); the filter
only ever READS scores, and a headline without one makes the sentiment rule
stand aside rather than guess.

``torch`` and ``transformers`` are optional.  Without them, or without the
model on disk when ``local_only`` is set, :meth:`FinBertScorer.load` raises
``SourceUnavailable`` and the rest of the bot is unaffected.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd

from data.news_feed import DEFAULT_CACHE, NewsFeed, SourceUnavailable

logger = logging.getLogger(__name__)


class SentimentStore:
    """Scores per symbol on disk: one ``{"id", "pos", "neg", "neu"}`` line per headline."""

    def __init__(self, cache_dir: Optional[Path] = None, model: str = "finbert") -> None:
        self.model = str(model)
        self.dir   = Path(cache_dir or DEFAULT_CACHE) / "sentiment" / self.model
        self._lock = threading.RLock()
        self._mem: Dict[str, Dict[str, float]] = {}

    def _path(self, symbol: str) -> Path:
        return self.dir / f"{symbol.upper()}.jsonl"

    def scores(self, symbol: str) -> Dict[str, float]:
        """Headline id → score (positive − negative) for everything scored so far."""
        symbol = symbol.upper()
        with self._lock:
            if symbol in self._mem:
                return self._mem[symbol]
        out: Dict[str, float] = {}
        try:
            with open(self._path(symbol), encoding="utf-8") as fh:
                for line in fh:
                    try:
                        row = json.loads(line)
                        out[str(row["id"])] = float(row["pos"]) - float(row["neg"])
                    except (ValueError, KeyError, TypeError):
                        continue
        except OSError:
            pass
        with self._lock:
            self._mem[symbol] = out
        return out

    def add(self, symbol: str, rows: Sequence[dict]) -> None:
        """Append scored headlines (``id``, ``pos``, ``neg``, ``neu``) for ``symbol``."""
        if not rows:
            return
        symbol = symbol.upper()
        path = self._path(symbol)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with open(path, "a", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps({"id": str(row["id"]), "pos": round(float(row["pos"]), 4),
                                         "neg": round(float(row["neg"]), 4),
                                         "neu": round(float(row["neu"]), 4)}) + "\n")
            self._mem.pop(symbol, None)


class FinBertScorer:
    """
    FinBERT on the CPU.

    Parameters
    ----------
    local_only : do not download the model; fail if it is not already on disk
                 (the live loop uses this — a 440 MB download does not belong
                 in a trading process).
    threads    : torch threads; None leaves torch's default.
    """

    name  = "finbert"
    MODEL = "ProsusAI/finbert"

    def __init__(self, local_only: bool = False, threads: Optional[int] = None,
                 batch_size: int = 32, max_length: int = 64) -> None:
        self.local_only, self.threads = bool(local_only), threads
        self.batch_size, self.max_length = int(batch_size), int(max_length)
        self._model = self._tokenizer = self._torch = None
        self._labels: Dict[int, str] = {}

    def load(self) -> "FinBertScorer":
        if self._model is not None:
            return self
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except Exception as exc:
            raise SourceUnavailable(f"FinBERT needs torch and transformers: {exc}") from exc
        try:
            if self.threads:
                torch.set_num_threads(int(self.threads))
            self._tokenizer = AutoTokenizer.from_pretrained(self.MODEL, local_files_only=self.local_only)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.MODEL, local_files_only=self.local_only)
            self._model.eval()
            self._torch  = torch
            self._labels = {int(k): str(v).lower() for k, v in self._model.config.id2label.items()}
        except Exception as exc:
            self._model = None
            raise SourceUnavailable(f"FinBERT model not available: {exc}") from exc
        if set(self._labels.values()) != {"positive", "negative", "neutral"}:
            raise SourceUnavailable(f"unexpected FinBERT labels: {self._labels}")
        return self

    def score(self, texts: Sequence[str]) -> List[dict]:
        """``[{pos, neg, neu}, …]`` for ``texts``, in order."""
        self.load()
        torch, out = self._torch, []
        for i in range(0, len(texts), self.batch_size):
            batch = [str(t) for t in texts[i:i + self.batch_size]]
            enc   = self._tokenizer(batch, padding=True, truncation=True,
                                    max_length=self.max_length, return_tensors="pt")
            with torch.no_grad():
                probs = torch.softmax(self._model(**enc).logits, dim=-1).tolist()
            for row in probs:
                named = {self._labels[j]: float(p) for j, p in enumerate(row)}
                out.append({"pos": named["positive"], "neg": named["negative"], "neu": named["neutral"]})
        return out


def unscored(feed: NewsFeed, store: SentimentStore, symbol: str, start, end,
             max_symbols: int) -> pd.DataFrame:
    """Headlines of ``[start, end)`` the sentiment rule would read and that have no score yet."""
    rows = feed.news(symbol, start, end)
    if rows.empty:
        return rows
    rows = rows[rows["n_symbols"] <= max_symbols]
    have = store.scores(symbol)
    return rows[~rows["id"].isin(have.keys())]


def score_symbol(feed: NewsFeed, store: SentimentStore, scorer, symbol: str, start, end,
                 max_symbols: int, chunk: int = 512) -> int:
    """
    Score every headline of ``[start, end)`` tagged with at most
    ``max_symbols`` tickers that has no score yet.  Returns how many were scored.
    """
    todo = unscored(feed, store, symbol, start, end, max_symbols)
    done = 0
    for i in range(0, len(todo), chunk):
        part   = todo.iloc[i:i + chunk]
        scores = scorer.score(part["headline"].tolist())
        store.add(symbol, [{"id": rid, **sc} for rid, sc in zip(part["id"], scores)])
        done += len(part)
    return done
