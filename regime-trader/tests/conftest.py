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
"""

from __future__ import annotations

import pytest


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
