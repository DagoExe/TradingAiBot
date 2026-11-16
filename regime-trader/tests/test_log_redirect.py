"""
tests/test_log_redirect.py
==========================
The suite must not write to the bot's real ``logs/``.

conftest's ``_bot_logs_go_to_tmp`` points every log writer at the test's own
``tmp_path``; these tests are what notice if it stops doing so.

  LR-1  the order executor's dry-run trade log
  LR-2  the dashboard's writers — history, trades, fills, news filter — called
        the way the bot calls them, with no path
  LR-3  the readers go to the same files, so a test never reads what happens to
        be in the real logs/ of the machine it runs on
  LR-4  keyword-only defaults are redirected as well (``create_app``)
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from timeutils import utcnow


def _rows(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_dry_run_trades_land_in_tmp(tmp_path):
    """LR-1: the executor's dry-run trade log, which the small-account tests fill."""
    from broker import order_executor

    executor = order_executor.OrderExecutor(
        MagicMock(), None, {"broker": {}, "strategy": {}, "risk": {}}, dry_run=True,
    )
    record = SimpleNamespace(
        submitted_at=utcnow(), trade_id="t-1", symbol="SPY", side="buy",
        quantity=0.016, filled_avg_price=760.0, stop_price=720.0, take_profit_price=None,
    )

    executor._append_dry_run_trade(record, 12.0)

    written = order_executor._DRY_RUN_TRADES_PATH
    assert tmp_path in written.parents
    assert [r["symbol"] for r in _rows(written)] == ["SPY"]


@pytest.mark.parametrize("writer, constant", [
    ("append_history",     "HISTORY_PATH"),
    ("append_trade",       "TRADES_PATH"),
    ("append_fill",        "FILLS_PATH"),
    ("append_news_filter", "NEWS_LOG_PATH"),
])
def test_dashboard_writers_default_into_tmp(tmp_path, writer, constant):
    """LR-2: called with no path, which is how the bot calls them."""
    from monitoring import web_dashboard as wd

    getattr(wd, writer)({"timestamp": utcnow().isoformat(), "symbol": "SPY"})

    target = getattr(wd, constant)
    assert tmp_path in target.parents
    assert [r["symbol"] for r in _rows(target)] == ["SPY"]


def test_readers_and_writers_share_the_redirected_files():
    """LR-3: a test that reads with the defaults sees what it wrote with them —
    and never what is in the real logs/ of the machine it runs on."""
    from monitoring import web_dashboard as wd

    stamp = utcnow().isoformat()
    wd.append_trade({"timestamp": stamp, "symbol": "SPY", "realised_pl": 5.0})
    wd.append_history({"timestamp": stamp, "nav": 100.0})

    assert [t["symbol"] for t in wd.read_trades()] == ["SPY"]
    assert [h["nav"] for h in wd.read_history()] == [100.0]


def test_create_app_defaults_are_redirected(tmp_path):
    """LR-4: keyword-only defaults are a separate attribute from positional ones."""
    from monitoring import web_dashboard as wd

    defaults = wd.create_app.__kwdefaults__
    for name in ("history_path", "trades_path", "fills_path"):
        assert tmp_path in defaults[name].parents, name
