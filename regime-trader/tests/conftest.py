"""
tests/conftest.py
=================
Suite-wide fixtures.

Dashboard environment isolation
-------------------------------
Three dashboard settings can come from the environment, each overriding
settings.yaml: ``DASHBOARD_PUBLIC_URL``, ``DASHBOARD_AUTH_TOKEN`` and
``DASHBOARD_INTERNAL_URL``.  Whoever runs the suite is likely to have them
set — they live in this project's own .env and are handed to the running
containers, so ``pytest`` executed inside one inherits all three.  A test
asserting on a resolved URL or on whether a token is required is then
describing the machine it happens to run on, not the code under test.

That is not hypothetical: moving the dashboard's public URL into .env on
2026-09-10 turned four passing tests red without touching a line of their
code.  Clearing the variables here keeps every test's starting point the
same everywhere.  A test that wants one of them set does it explicitly with
``monkeypatch``, which applies after this fixture.

The bot's real logs/ stay out of the tests
------------------------------------------
The bot appends to ``logs/fill_log.jsonl``, ``logs/trade_log.jsonl``,
``logs/state_history.jsonl``, ``logs/news_filter.jsonl`` and
``logs/dry_run_trades.jsonl``, and the dashboard reads the first four back.
Until 2026-11-16 two tests wrote into them on every run — a simulated SPY
round trip (10 shares, 500 → 550) into the fill log, and a 0.016 SPY dry-run
buy into the dry-run log — in the folder of whoever ran the suite, where the
dashboard's fills chart would read them as the bot's own.

Two layers keep that from coming back:

* ``_bot_logs_go_to_tmp`` (autouse) points those writers, and the readers that
  go with them, at a folder under the test's ``tmp_path``.  The dashboard's
  paths are default arguments, evaluated once when the module is imported, so
  patching the module constant alone changes nothing: it is each function's
  ``__defaults__`` that gets replaced.  They are found by looking for paths
  under ``<root>/logs``, so a new ``ROOT / "logs" / ...`` constant in that
  module is covered without being listed here.
* ``real_logs_guard`` (its docstring has the details) refuses any write that
  still reaches the real folder and fails the test that made it.  That is what
  finds a writer nobody has redirected yet.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import real_logs_guard

real_logs_guard.install()


#: Environment variables that override monitoring.web_dashboard settings.
_DASHBOARD_ENV_VARS = (
    "DASHBOARD_PUBLIC_URL",
    "DASHBOARD_AUTH_TOKEN",
    "DASHBOARD_INTERNAL_URL",
    "DASHBOARD_ACCESS_LOG",
)


@pytest.fixture(autouse=True)
def _isolate_dashboard_env(monkeypatch):
    """Every test starts from a clean dashboard environment."""
    for name in _DASHBOARD_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _swap_path_defaults(monkeypatch, module, moved: dict) -> None:
    """
    Make every default argument in *module* that names a key of *moved* name
    its value instead.

    A default is evaluated once, when the ``def`` runs.  Replacing
    ``web_dashboard.FILLS_PATH`` afterwards does nothing for
    ``def append_fill(record, path=FILLS_PATH)``: the call reads the function's
    own ``__defaults__`` (or ``__kwdefaults__`` for a keyword-only parameter).
    """
    def swapped(value):
        return moved.get(value, value) if isinstance(value, Path) else value

    for func in real_logs_guard.iter_functions(module):
        defaults = func.__defaults__
        if defaults and any(swapped(d) is not d for d in defaults):
            monkeypatch.setattr(func, "__defaults__", tuple(swapped(d) for d in defaults))
        keyword = func.__kwdefaults__
        if keyword and any(swapped(v) is not v for v in keyword.values()):
            monkeypatch.setattr(func, "__kwdefaults__", {k: swapped(v) for k, v in keyword.items()})


@pytest.fixture(autouse=True)
def _bot_logs_go_to_tmp(monkeypatch, tmp_path):
    """The logs the bot appends to land in this test's tmp_path, not in the real logs/."""
    logs = tmp_path / "bot-logs"        # created by the writers, when they first write

    try:
        from broker import order_executor
    except ImportError:                 # a test that needs it fails on its own import
        pass
    else:
        # Read when the trade is written, so replacing the constant is enough.
        monkeypatch.setattr(order_executor, "_DRY_RUN_TRADES_PATH", logs / "dry_run_trades.jsonl")

    try:
        from monitoring import web_dashboard
    except ImportError:
        return
    real = web_dashboard.ROOT / "logs"
    moved = {}
    for name, value in list(vars(web_dashboard).items()):
        if isinstance(value, Path) and real in value.parents:
            moved[value] = logs / value.relative_to(real)
            monkeypatch.setattr(web_dashboard, name, moved[value])
    _swap_path_defaults(monkeypatch, web_dashboard, moved)


@pytest.fixture(autouse=True)
def _real_logs_stay_untouched():
    """Fail a test that wrote to the bot's real logs/ (the write itself was refused)."""
    mark = real_logs_guard.GUARD.mark()
    yield
    problem = real_logs_guard.GUARD.report_since(mark)
    if problem:
        pytest.fail(problem, pytrace=False)


def pytest_sessionfinish(session, exitstatus):
    """A refused write that no test was failed for — made while collecting, or by
    a thread that outlived its test — still fails the run."""
    if real_logs_guard.GUARD.strays() and session.exitstatus in (
        pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED,
    ):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter):
    strays = real_logs_guard.GUARD.strays()
    if strays:
        terminalreporter.section("writes to the bot's real logs/", sep="!", red=True)
        terminalreporter.write_line(real_logs_guard.format_violations(strays, name_tests=True))
