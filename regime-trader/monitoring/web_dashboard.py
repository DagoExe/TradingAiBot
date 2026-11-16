"""
monitoring/web_dashboard.py
===========================
Read-only web dashboard for regime-trader.

Runs in a SEPARATE process from the trading loop (``python main.py
--web-dashboard``) and never imports or touches trading state in-process:
its only inputs are files the trading process writes: the snapshot
``state_snapshot.json``, the OHLC export ``state_bars.json``, the append-only
equity log ``logs/state_history.jsonl``, the append-only realised-trade log
``logs/trade_log.jsonl``, the append-only fill log ``logs/fill_log.jsonl``,
and the presence of ``trading_halted.lock``.
If the trading loop dies the dashboard stays
up (showing a stale-data banner); if the dashboard dies the trading loop is
unaffected.

Endpoints
---------
GET /                Single self-contained HTML page (no CDN), gzip-compressed.
                     Built from the React app in ``webapp/`` by
                     ``npm run build``; the build is committed, so serving it
                     needs no Node toolchain.
GET /api/state       Enriched snapshot as JSON — also consumed by Telegram.
GET /api/history     NAV / regime / circuit-breaker series plus the drawdown
                     from the running peak, over a selectable range.
GET /api/performance Risk-adjusted metrics (Sharpe, Sortino, Calmar, CAGR,
                     max drawdown, underwater runs) computed live from the
                     equity log by the same :class:`PerformanceAnalyzer` the
                     backtester uses.
GET /api/trades      Realised round-trip / trim log with win rate, profit
                     factor and a per-regime breakdown.
GET /api/bars        OHLC candles per symbol, from the loop's bar buffers.
GET /api/fills       One symbol's buys and sells, for the price chart's
                     execution markers.
GET /healthz         200 when the snapshot is fresh (or the market is closed),
                     503 when the market is open and the snapshot is stale.

Security
--------
* Default bind is 127.0.0.1 — loopback only.
* Binding a non-loopback host REQUIRES ``monitoring.web_dashboard.auth_token``
  (or the ``DASHBOARD_AUTH_TOKEN`` env var, which takes precedence); startup is
  refused otherwise.
* When a token is configured, every endpoint except ``/healthz`` requires
  ``Authorization: Bearer <token>`` or ``?token=<token>``.
* Only snapshot-derived data is exposed — never API keys, account ids or .env.

FastAPI / uvicorn are imported lazily inside :func:`create_app` /
:func:`run_web_dashboard` so that ``main.py`` (and the Telegram notifier) can
import the history helpers without pulling in the web stack.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from timeutils import utcnow

logger = logging.getLogger(__name__)

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT           = Path(__file__).resolve().parent.parent
SNAPSHOT_PATH  = ROOT / "state_snapshot.json"
BARS_PATH      = ROOT / "state_bars.json"
HISTORY_PATH   = ROOT / "logs" / "state_history.jsonl"
TRADES_PATH    = ROOT / "logs" / "trade_log.jsonl"
FILLS_PATH     = ROOT / "logs" / "fill_log.jsonl"
NEWS_LOG_PATH  = ROOT / "logs" / "news_filter.jsonl"
INDEX_PATH     = Path(__file__).resolve().parent / "web_static" / "index.html"

# RiskManager writes this on a HALT_ALL and nothing deletes it automatically.
# It is the ONLY durable record that trading is stopped: ``cb_level`` lives in
# the snapshot, and the breaker level is not restored on start-up, so after a
# restart the snapshot says NONE while the lock still blocks every entry. The
# dashboard therefore reads the file, never the level, to answer "is it
# trading?".  Resolved against the project root rather than the process CWD —
# RiskManager uses a bare relative Path, which only agrees with this because
# the container WORKDIR is /app.
HALT_LOCK_PATH = ROOT / "trading_halted.lock"

# ─── Defaults ─────────────────────────────────────────────────────────────────
DEFAULT_HOST      = "127.0.0.1"
DEFAULT_PORT      = 8899
LOOPBACK_HOSTS    = {"127.0.0.1", "localhost", "::1"}
STALE_AFTER_SECS  = 15 * 60      # /healthz threshold at market hours
HISTORY_RETENTION_DAYS = 30
TRADES_RETENTION_DAYS  = 365     # trades are rare and small; keep a year
HISTORY_MAX_POINTS     = 5000    # cap returned by /api/history
TRADES_MAX_ROWS        = 500     # cap returned by /api/trades
FILLS_MAX_ROWS         = 1000    # cap returned by /api/fills, per symbol
BARS_MAX_POINTS        = 500     # cap returned by /api/bars
_PRUNE_INTERVAL_SECS   = 3600.0  # at most one history rewrite per hour

# Ranges offered by /api/history. "session" is what the page opens on; the
# longer ones exist because a drawdown curve over a single session cannot show
# the thing it is for — how deep the account went and how long it stayed there.
HISTORY_RANGES = {"session": None, "1d": 1, "7d": 7, "30d": 30, "all": 36500}

# Ranges served as one point per day instead of raw samples.  Not cosmetic:
# the equity log stores a point per snapshot write, including writes taken
# mid-liquidation when NAV is transiently wrong — on 2026-09-14 it recorded
# 116,106 at 13:38 and 43,872 at 13:48 while the account was really near
# 97,000 the whole time (the same bad reading that tripped the phantom
# HALT_ALL).  A running-peak drawdown over raw samples turned that pair into a
# -62% crash that never happened.  Daily closes are also what every ratio in
# :func:`build_performance_payload` is defined on, so the curve and the
# numbers under it now describe the same series.  The intraday views stay raw,
# where a transient is legible as a spike at a timestamp rather than as
# history.
DAILY_RESOLUTION_RANGES = {"7d", "30d", "all"}

# Annualising a Sharpe from a handful of daily returns produces a confident
# number that means nothing.  Below this many daily points the metrics are
# still computed and returned, but flagged ``sufficient: false`` so the page
# can show them as provisional instead of as fact.  The bot has already been
# burned once by a risk number nobody questioned (the 2026-09-14 HALT_ALL on a
# -11.16% drawdown that never happened).
MIN_DAYS_FOR_RATIOS    = 20

_ENV_TOKEN_VAR = "DASHBOARD_AUTH_TOKEN"


# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class WebDashboardConfig:
    """Resolved ``monitoring.web_dashboard`` settings."""

    enabled:    bool = False
    host:       str  = DEFAULT_HOST
    port:       int  = DEFAULT_PORT
    auth_token: str  = ""
    public_url: str  = ""

    @property
    def requires_auth(self) -> bool:
        """True when a token is configured (then every non-health route needs it)."""
        return bool(self.auth_token)

    @property
    def is_loopback(self) -> bool:
        return self.host in LOOPBACK_HOSTS

    @property
    def url(self) -> str:
        """Browsable URL — ``public_url`` wins when set (tunnel / reverse proxy)."""
        if self.public_url:
            return self.public_url.rstrip("/")
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"          # IPv6 literal
        return f"http://{host}:{self.port}"


def _env_flag(name: str) -> bool:
    """True when environment variable *name* holds an affirmative value."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def resolve_auth_token(section: Optional[dict] = None) -> str:
    """
    Return the dashboard auth token.

    ``DASHBOARD_AUTH_TOKEN`` in the environment takes precedence over the value
    in settings.yaml, so deployments can keep the secret out of the repo.
    """
    env = os.environ.get(_ENV_TOKEN_VAR, "")
    if env.strip():
        return env.strip()
    return str((section or {}).get("auth_token", "") or "").strip()


def load_web_config(
    config: Optional[dict] = None,
    *,
    host: Optional[str] = None,
    port: Optional[int] = None,
) -> WebDashboardConfig:
    """
    Build a :class:`WebDashboardConfig` from settings.yaml + CLI overrides.

    Raises
    ------
    ValueError
        When a non-loopback host is requested without an auth token — that
        would publish the dashboard to the LAN unauthenticated.
    """
    section = ((config or {}).get("monitoring", {}) or {}).get("web_dashboard", {}) or {}

    resolved_host = str(host or section.get("host", DEFAULT_HOST) or DEFAULT_HOST).strip()
    try:
        resolved_port = int(port or section.get("port", DEFAULT_PORT) or DEFAULT_PORT)
    except (TypeError, ValueError):
        resolved_port = DEFAULT_PORT

    token = resolve_auth_token(section)

    cfg = WebDashboardConfig(
        enabled    = bool(section.get("enabled", True)),
        host       = resolved_host,
        port       = resolved_port,
        auth_token = token,
        public_url = str(section.get("public_url", "") or "").strip(),
    )

    if not cfg.is_loopback and not cfg.auth_token:
        raise ValueError(
            f"Refusing to bind the web dashboard to {cfg.host!r} without an auth "
            f"token. Set monitoring.web_dashboard.auth_token in settings.yaml or "
            f"the {_ENV_TOKEN_VAR} environment variable, or bind to 127.0.0.1."
        )
    return cfg


# ═══════════════════════════════════════════════════════════════════════════════
# Snapshot reading
# ═══════════════════════════════════════════════════════════════════════════════

def load_snapshot(path: Path = SNAPSHOT_PATH) -> Tuple[Optional[dict], Optional[str]]:
    """
    Read ``state_snapshot.json``.

    Returns ``(data, error)`` where *error* is ``None``, ``"missing"``,
    ``"corrupt"`` or ``"unreadable"``.  Never raises: a dead or half-written
    snapshot must not take the dashboard down.
    """
    try:
        if not Path(path).exists():
            return None, "missing"
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, "corrupt"
    except OSError as exc:
        logger.debug("Snapshot unreadable (%s): %s", path, exc)
        return None, "unreadable"
    if not isinstance(data, dict):
        return None, "corrupt"
    return data, None


def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out and out not in (float("inf"), float("-inf")) else default


def _i(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _parse_iso(value: Any) -> Optional[datetime.datetime]:
    """Parse an ISO-8601 timestamp into a NAIVE UTC datetime (or None)."""
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        dt = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return dt


def snapshot_age_seconds(
    snap: Optional[dict],
    now: Optional[datetime.datetime] = None,
) -> Optional[float]:
    """Seconds since ``saved_at``; None when unknown."""
    if not snap:
        return None
    saved = _parse_iso(snap.get("saved_at"))
    if saved is None:
        return None
    return max(0.0, ((now or utcnow()) - saved).total_seconds())


def is_market_hours(now: Optional[datetime.datetime] = None) -> bool:
    """
    Rough US-equities regular-session check (Mon–Fri, 09:30–16:00 ET).

    Market holidays are not modelled — a holiday simply makes /healthz more
    forgiving (it reports healthy on a stale snapshot), never stricter.
    """
    now = now or utcnow()
    aware = now.replace(tzinfo=datetime.timezone.utc) if now.tzinfo is None else now
    try:
        from zoneinfo import ZoneInfo
        et = aware.astimezone(ZoneInfo("America/New_York"))
    except Exception:                                   # pragma: no cover - tzdata absent
        et = aware.astimezone(datetime.timezone(datetime.timedelta(hours=-5)))
    if et.weekday() >= 5:
        return False
    minutes = et.hour * 60 + et.minute
    return 9 * 60 + 30 <= minutes <= 16 * 60


def read_halt_lock(path: Path = HALT_LOCK_PATH) -> dict:
    """
    Report whether ``trading_halted.lock`` is present, and what it says.

    This is the dashboard's answer to "is the bot allowed to trade?".  The
    snapshot's ``cb_level`` is NOT that answer: the breaker level is rebuilt
    from scratch on start-up, so a bot that was halted, restarted and is still
    locked out reports ``cb_level: NONE`` while every entry is rejected with
    ``RejectionReason.HALT_LOCK_FILE``.  Exits are unaffected either way —
    ``is_reduction`` skips the entry gates — so "halted" here means "cannot
    open or add", never "cannot get out".

    Never raises: an unreadable lock file still counts as present, because the
    risk manager only checks ``exists()`` too.
    """
    path = Path(path)
    try:
        if not path.exists():
            return {"present": False}
    except OSError as exc:                       # pragma: no cover - env dependent
        logger.debug("Could not stat halt lock: %s", exc)
        return {"present": False}

    block: Dict[str, Any] = {"present": True, "path": str(path)}
    try:
        # Not utcfromtimestamp(): deprecated from 3.12, and this module is
        # imported by the trading process too.
        block["written_at"] = (
            datetime.datetime.fromtimestamp(path.stat().st_mtime, datetime.timezone.utc)
            .replace(tzinfo=None)
            .isoformat(timespec="seconds") + "Z"
        )
    except OSError:
        block["written_at"] = None
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        block["reason"] = text[:1000]
        block["headline"] = text.splitlines()[0] if text else "TRADING HALTED"
    except OSError:
        block["reason"] = ""
        block["headline"] = "TRADING HALTED — lock file present but unreadable"
    return block


def build_state_payload(
    snap: Optional[dict],
    error: Optional[str] = None,
    now: Optional[datetime.datetime] = None,
    halt_lock_path: Optional[Path] = HALT_LOCK_PATH,
    starting_capital: float = 0.0,
) -> dict:
    """
    Turn a raw snapshot into the enriched JSON served by ``/api/state``.

    *starting_capital* is what the account was opened with.  When given, the
    portfolio block carries ``realised_total``: everything the account has
    banked since then, net of losses, fees and dividends — NAV minus the
    starting money minus the gain still open on the shares held.  It is
    derived from the account rather than summed from ``trade_log.jsonl``
    because that log only starts on 2026-09-16 and never sees broker fees.

    Tolerates snapshots written by older builds: every field is looked up with
    a default, so a pre-web-dashboard snapshot still renders (with zeros for
    the fields it does not carry).
    """
    now  = now or utcnow()
    snap = snap if isinstance(snap, dict) else None

    # Read before the early return: "no snapshot AND locked out" is the exact
    # state a restart-after-HALT leaves behind, and the one worth shouting.
    halt = read_halt_lock(halt_lock_path) if halt_lock_path is not None else {"present": False}

    payload: Dict[str, Any] = {
        "available":   snap is not None,
        "error":       error,
        "server_time": now.isoformat(timespec="seconds") + "Z",
        "halt":        halt,
    }
    if snap is None:
        payload.update({
            "message": {
                "missing":    "Waiting for state snapshot — trading bot not running yet.",
                "corrupt":    "State snapshot is corrupt — waiting for the next write.",
                "unreadable": "State snapshot could not be read.",
            }.get(error or "", "State snapshot unavailable."),
        })
        return payload

    age = snapshot_age_seconds(snap, now)
    dd  = snap.get("drawdowns", {}) or {}

    nav = _f(snap.get("total_nav"))
    payload.update({
        "saved_at":      snap.get("saved_at"),
        "age_seconds":   age,
        "stale":         bool(age is not None and age > STALE_AFTER_SECS),
        "session_start": snap.get("session_start"),
        "trading_date":  snap.get("trading_date"),
        "mode":          str(snap.get("mode") or ("DRY-RUN" if snap.get("dry_run") else "PAPER")),
        "dry_run":       bool(snap.get("dry_run", False)),

        "regime": {
            "name":           str(snap.get("current_regime") or "UNKNOWN"),
            "probability":    _f(snap.get("regime_prob")),
            "stability_bars": _i(snap.get("regime_stability_bars")),
            "flicker_count":  _i(snap.get("regime_flicker_count")),
            "flicker_window": _i(snap.get("regime_flicker_window"), 20),
            "history":        list(snap.get("regime_history") or [])[-10:],
        },

        "portfolio": {
            "nav":                nav,
            "cash":               _f(snap.get("cash")),
            "pnl_today":          _f(snap.get("pnl_today")),
            "pnl_pct":            _f(snap.get("pnl_pct")),
            "realised_today":     _f(snap.get("realised_today")),
            "gross_exposure":     _f(snap.get("gross_exposure")),
            "exposure_pct":       _f(snap.get("gross_exposure")) / nav if nav > 1 else 0.0,
            "leverage":           _f(snap.get("leverage")),
            "daily_open_equity":  _f(snap.get("daily_open_equity")),
            "weekly_open_equity": _f(snap.get("weekly_open_equity")),
            "peak_equity":        _f(snap.get("peak_equity")),
        },

        "positions": _normalise_positions(snap, nav),

        "risk": {
            "cb_level":            str(snap.get("cb_level") or "NONE"),
            # Surfaced next to cb_level on purpose: these two disagree after a
            # restart, and the lock is the one that decides.
            "halted_by_lock":      bool(halt.get("present")),
            "daily_dd_pct":        _f(dd.get("daily_pct")),
            "daily_dd_limit_pct":  _f(dd.get("daily_limit_pct"),  0.03),
            "weekly_dd_pct":       _f(dd.get("weekly_pct")),
            "weekly_dd_limit_pct": _f(dd.get("weekly_limit_pct"), 0.07),
            "peak_dd_pct":         _f(dd.get("peak_pct")),
            "peak_dd_limit_pct":   _f(dd.get("peak_limit_pct"),   0.10),
        },

        "trading": {
            "daily_trades":     _i(snap.get("daily_trades")),
            "max_daily_trades": _i(snap.get("max_daily_trades"), 20),
            "signals_paused":   bool(snap.get("signals_paused", False)),
            "bar_count":        _i(snap.get("bar_count")),
            "last_bar_time":    snap.get("last_bar_time"),
            "last_train_date":  snap.get("last_train_date"),
        },

        "events": list(snap.get("recent_events") or [])[-25:],

        "news": _news_block(snap.get("news")),
    })

    # Open P&L summed from the rows, not read from pnl_today: that field is
    # the total unrealised figure despite its name, and only detailed rows
    # carry a per-position number — a legacy snapshot without them would
    # count the whole open gain as banked, so it gets no figure at all.
    start = _f(starting_capital)
    has_detail = isinstance(snap.get("positions_detail"), list)
    if start > 0 and nav > 0 and (has_detail or not snap.get("open_positions")):
        unrealised = sum(_f(r.get("unrealised_pl")) for r in payload["positions"])
        payload["portfolio"]["starting_capital"] = start
        payload["portfolio"]["realised_total"]   = nav - start - unrealised
    return payload


def _normalise_positions(snap: dict, nav: float) -> List[dict]:
    """
    Position rows for the UI.

    Prefers the detailed rows written by newer snapshots; falls back to the
    ``open_positions`` symbol list so older snapshots still show what is open.
    """
    detail = snap.get("positions_detail")
    if isinstance(detail, list) and detail:
        rows = []
        for pos in detail:
            if not isinstance(pos, dict):
                continue
            market_value = _f(pos.get("market_value"))
            rows.append({
                "symbol":            str(pos.get("symbol", "?")),
                "qty":               _f(pos.get("qty")),
                "avg_entry_price":   _f(pos.get("avg_entry_price")),
                "current_price":     _f(pos.get("current_price")),
                "market_value":      market_value,
                "unrealised_pl":     _f(pos.get("unrealised_pl")),
                "unrealised_pl_pct": _f(pos.get("unrealised_pl_pct")),
                "stop_price":        (
                    _f(pos.get("stop_price")) if pos.get("stop_price") is not None else None
                ),
                "weight_pct":        (
                    _f(pos.get("weight_pct")) if pos.get("weight_pct") is not None
                    else (market_value / nav if nav > 1 else 0.0)
                ),
                "regime_at_entry":   str(pos.get("regime_at_entry") or "?"),
                "holding_bars":      _i(pos.get("holding_bars")),
                # What this position is waiting for.  None where a snapshot
                # predates these keys, or the bot has not evaluated the
                # symbol yet — the UI says "not known yet" rather than
                # inventing a price.
                "target_value":      (
                    _f(pos.get("target_value"))
                    if pos.get("target_value") is not None else None
                ),
                "trim_above_price":  (
                    _f(pos.get("trim_above_price"))
                    if pos.get("trim_above_price") is not None else None
                ),
                "closing_next":      bool(pos.get("closing_next")),
            })
        return rows

    return [
        {
            "symbol": str(sym), "qty": 0.0, "avg_entry_price": 0.0,
            "current_price": 0.0, "market_value": 0.0, "unrealised_pl": 0.0,
            "unrealised_pl_pct": 0.0, "stop_price": None, "weight_pct": 0.0,
            "regime_at_entry": "?", "holding_bars": 0,
            "target_value": None, "trim_above_price": None, "closing_next": False,
        }
        for sym in (snap.get("open_positions") or [])
    ]


def health_status(
    snap: Optional[dict],
    now: Optional[datetime.datetime] = None,
) -> Tuple[int, dict]:
    """
    ``(http_status, body)`` for ``/healthz``.

    Healthy (200) when the snapshot is fresher than 15 minutes, or when the
    market is closed (no bars are expected then).  503 otherwise, including a
    missing/corrupt snapshot during market hours.
    """
    now       = now or utcnow()
    open_now  = is_market_hours(now)
    age       = snapshot_age_seconds(snap, now)
    body: Dict[str, Any] = {
        "snapshot":      snap is not None,
        "age_seconds":   age,
        "market_open":   open_now,
        "stale_after_s": STALE_AFTER_SECS,
        "server_time":   now.isoformat(timespec="seconds") + "Z",
    }

    if not open_now:
        body["status"] = "ok"
        body["detail"] = "market closed — snapshot freshness not enforced"
        return 200, body

    if snap is None:
        body["status"] = "unhealthy"
        body["detail"] = "no state snapshot during market hours"
        return 503, body

    if age is None or age > STALE_AFTER_SECS:
        body["status"] = "unhealthy"
        body["detail"] = "snapshot older than the staleness threshold"
        return 503, body

    body["status"] = "ok"
    return 200, body


# ═══════════════════════════════════════════════════════════════════════════════
# OHLC bars  (state_bars.json)
# ═══════════════════════════════════════════════════════════════════════════════

def load_bars(path: Path = BARS_PATH) -> Tuple[Optional[dict], Optional[str]]:
    """
    Read ``state_bars.json`` — the OHLC export written by the trading loop.

    Same contract as :func:`load_snapshot`: ``(data, error)``, never raises.
    A bot running an older build simply has no such file.
    """
    try:
        if not Path(path).exists():
            return None, "missing"
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, "corrupt"
    except OSError as exc:
        logger.debug("Bar export unreadable (%s): %s", path, exc)
        return None, "unreadable"
    if not isinstance(data, dict) or not isinstance(data.get("symbols"), dict):
        return None, "corrupt"
    return data, None


def build_bars_payload(
    data: Optional[dict],
    error: Optional[str] = None,
    symbol: Optional[str] = None,
    limit: int = BARS_MAX_POINTS,
) -> dict:
    """
    Candles for one symbol plus the list of symbols the UI can switch between.

    An unknown or omitted *symbol* falls back to the exporter's primary symbol,
    then to the first one available — the page never has to guess.
    """
    if data is None:
        return {
            "available": False,
            "error":     error or "missing",
            "message":   {
                "missing":    "No bar export yet — the trading bot writes it once bars arrive.",
                "corrupt":    "Bar export is corrupt — waiting for the next write.",
                "unreadable": "Bar export could not be read.",
            }.get(error or "", "Bar export unavailable."),
            "symbols":   [],
            "symbol":    None,
            "bars":      [],
        }

    all_symbols = sorted(str(s) for s in (data.get("symbols") or {}))
    chosen = symbol if symbol in all_symbols else None
    if chosen is None:
        primary = data.get("primary")
        chosen  = primary if primary in all_symbols else (all_symbols[0] if all_symbols else None)

    rows: List[dict] = []
    for bar in (data.get("symbols", {}).get(chosen) or []):
        if not isinstance(bar, dict):
            continue
        rows.append({
            "timestamp": str(bar.get("timestamp", "")),
            "open":      _f(bar.get("open")),
            "high":      _f(bar.get("high")),
            "low":       _f(bar.get("low")),
            "close":     _f(bar.get("close")),
            "volume":    _f(bar.get("volume")),
        })
    if limit and limit > 0:
        rows = rows[-limit:]

    return {
        "available":     bool(rows),
        "error":         None if rows else "empty",
        "saved_at":      data.get("saved_at"),
        "timeframe":     str(data.get("timeframe") or ""),
        "symbols":       all_symbols,
        "symbol":        chosen,
        "count":         len(rows),
        "bars":          rows,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# History log  (logs/state_history.jsonl)
# ═══════════════════════════════════════════════════════════════════════════════

_prune_lock  = threading.Lock()
# Keyed by path: the equity log and the trade log are pruned on independent
# hourly timers, so appending a trade never drags the (much larger) equity log
# through a rewrite as a side effect.
_last_prune: Dict[str, float] = {}


def append_history(
    record: dict,
    path: Path = HISTORY_PATH,
    retention_days: int = HISTORY_RETENTION_DAYS,
    force_prune: bool = False,
) -> None:
    """
    Append one JSON line to ``logs/state_history.jsonl``.

    Called from ``LiveTrader._save_snapshot_now()``.  Never raises — losing an
    equity-curve point must not disturb the trading loop.  The file is pruned
    to *retention_days* at most once an hour per process (and on the first
    append after start-up).
    """
    _append_jsonl(record, Path(path), retention_days, force_prune, "state history")


def _append_jsonl(
    record: dict,
    path: Path,
    retention_days: int,
    force_prune: bool,
    what: str,
) -> None:
    """
    Append one JSON line and prune the file at most once an hour per process.

    Shared by the equity log and the trade log.  Never raises — both are
    written from inside the trading process (the trade log from the broker's
    trade-update thread), where an OSError on a monitoring write must not take
    down the loop or a fill handler.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except OSError as exc:
        logger.debug("Could not append %s: %s", what, exc)
        return

    key = str(path)
    now = time.monotonic()
    with _prune_lock:
        last = _last_prune.get(key)
        due  = force_prune or last is None or (now - last) >= _PRUNE_INTERVAL_SECS
        if due:
            _last_prune[key] = now
    if due:
        _prune_jsonl(path, retention_days)


def prune_history(
    path: Path = HISTORY_PATH,
    retention_days: int = HISTORY_RETENTION_DAYS,
    now: Optional[datetime.datetime] = None,
) -> int:
    """Drop equity-log records older than *retention_days*; returns how many."""
    return _prune_jsonl(Path(path), retention_days, now)


def _prune_jsonl(
    path: Path,
    retention_days: int,
    now: Optional[datetime.datetime] = None,
) -> int:
    """
    Drop records older than *retention_days*; returns the number removed.

    Rewrites the file through a temp file + atomic replace so a concurrent
    reader never sees a truncated log.  Lines without a parsable timestamp are
    kept (they are cheap and may carry meaning we do not model here).
    """
    path = Path(path)
    if not path.exists():
        return 0
    cutoff = (now or utcnow()) - datetime.timedelta(days=retention_days)

    try:
        with open(path, encoding="utf-8") as fh:
            lines = fh.readlines()
    except OSError as exc:
        logger.debug("Could not read state history for pruning: %s", exc)
        return 0

    kept: List[str] = []
    dropped = 0
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            ts = _parse_iso(json.loads(stripped).get("timestamp"))
        except (json.JSONDecodeError, AttributeError):
            dropped += 1                        # unparsable line — drop it
            continue
        if ts is not None and ts < cutoff:
            dropped += 1
            continue
        kept.append(stripped + "\n")

    if dropped == 0:
        return 0

    try:
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.writelines(kept)
        os.replace(tmp_name, path)
    except OSError as exc:
        logger.debug("Could not rewrite state history: %s", exc)
        return 0
    return dropped


def read_history(
    path: Path = HISTORY_PATH,
    limit: int = HISTORY_MAX_POINTS,
    since: Optional[datetime.datetime] = None,
) -> List[dict]:
    """
    Read the equity-curve series, newest last.

    Corrupt lines (half-written by a crash, for instance) are skipped rather
    than failing the request.
    """
    path = Path(path)
    if not path.exists():
        return []
    points: List[dict] = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                if since is not None:
                    ts = _parse_iso(rec.get("timestamp"))
                    if ts is None or ts < since:
                        continue
                points.append(rec)
    except OSError as exc:
        logger.debug("Could not read state history: %s", exc)
        return []
    if limit and limit > 0:
        points = points[-limit:]
    return points


def session_history(
    snap: Optional[dict],
    path: Path = HISTORY_PATH,
    limit: int = HISTORY_MAX_POINTS,
) -> dict:
    """Equity curve for the current session (falls back to the whole log)."""
    since  = _parse_iso((snap or {}).get("session_start"))
    points = read_history(path, limit=limit, since=since)
    if not points and since is not None:
        points = read_history(path, limit=limit)
        since  = None
    return {
        "session_start": since.isoformat() if since else None,
        "count":         len(points),
        "points":        points,
    }


def attach_drawdown(points: List[dict]) -> List[dict]:
    """
    Add ``dd_pct`` — drawdown from the running peak — to every point.

    Plotting NAV alone hides the two numbers that actually describe the pain:
    how far below the peak the account went, and how long it stayed there.
    The peak runs from the START OF THE RETURNED WINDOW, not from the bot's
    all-time peak in the snapshot, so the curve answers "what happened inside
    this window" and is consistent whichever range the page asks for.  The
    snapshot's ``peak_dd_pct`` remains the all-time figure the breaker uses;
    the two are allowed to differ and the page labels them differently.

    Points with a non-positive NAV are GAPS, not a wipeout: the loop appends a
    history record on every snapshot write, including the ones between start-up
    and the broker's first equity reply, where ``total_nav`` is still 0.0 (18
    such records sit in the log from 2026-09-11 alone).  Scoring those as
    ``0/peak - 1`` reported a -100% drawdown over every multi-day range — the
    same shape of bug as the phantom -11.16% that tripped HALT_ALL.  They are
    flagged ``gap`` and carry the last real drawdown forward, so they neither
    move the peak nor dent the curve.

    Returns a new list; the input records are copied, not mutated.
    """
    out: List[dict] = []
    peak = 0.0
    last_dd = 0.0
    for rec in points:
        nav = _f(rec.get("nav"))
        row = dict(rec)
        if nav <= 0:
            row["dd_pct"] = last_dd
            row["gap"]    = True
        else:
            if nav > peak:
                peak = nav
            last_dd = (nav / peak - 1.0) if peak > 0 else 0.0
            row["dd_pct"] = last_dd
        out.append(row)
    return out


def range_history(
    snap: Optional[dict],
    path: Path = HISTORY_PATH,
    limit: int = HISTORY_MAX_POINTS,
    range_key: str = "session",
    now: Optional[datetime.datetime] = None,
) -> dict:
    """
    Equity + drawdown series over one of :data:`HISTORY_RANGES`.

    ``session`` reproduces :func:`session_history` exactly (same filter, same
    fallback) so the default view is unchanged; the dated ranges cut on wall
    clock instead.  Ranges in :data:`DAILY_RESOLUTION_RANGES` are collapsed to
    one point per day first — see the constant for why.  Every range gets
    ``dd_pct`` attached.
    """
    key = range_key if range_key in HISTORY_RANGES else "session"
    if key == "session":
        base = session_history(snap, path, limit=limit)
        since_label = base["session_start"]
        points = base["points"]
    else:
        days   = HISTORY_RANGES[key] or HISTORY_RETENTION_DAYS
        cutoff = (now or utcnow()) - datetime.timedelta(days=days)
        points = read_history(path, limit=limit, since=cutoff)
        since_label = cutoff.isoformat() if points else None

    resolution = "daily" if key in DAILY_RESOLUTION_RANGES else "raw"
    if resolution == "daily":
        points = daily_points(points)

    points = attach_drawdown(points)
    worst  = min((p["dd_pct"] for p in points if not p.get("gap")), default=0.0)
    return {
        "range":         key,
        "ranges":        list(HISTORY_RANGES),
        "resolution":    resolution,
        "session_start": since_label,
        "count":         len(points),
        "max_drawdown":  worst,
        "points":        points,
    }


def daily_points(points: List[dict]) -> List[dict]:
    """One record per UTC day — the day's last valid close — oldest first."""
    days, navs, regimes = daily_nav_and_regime(points)
    return [
        {"timestamp": day, "nav": nav, "regime": regime, "daily": True}
        for day, nav, regime in zip(days, navs, regimes)
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# Live performance metrics  (equity log → PerformanceAnalyzer)
# ═══════════════════════════════════════════════════════════════════════════════

def daily_nav_and_regime(points: List[dict]) -> Tuple[List[str], List[float], List[str]]:
    """
    Collapse the equity log to one NAV and one regime label per UTC day.

    The log is appended once per snapshot write — hundreds of points a day —
    but every ratio downstream is defined on DAILY returns.  Feeding it raw
    would annualise intraday noise by sqrt(252) and inflate every number.
    The day's LAST point wins, which is the session close for a trading day.
    """
    by_day: Dict[str, Tuple[str, float, str]] = {}
    for rec in points:
        ts = str(rec.get("timestamp") or "")
        if len(ts) < 10:
            continue
        nav = _f(rec.get("nav"))
        if nav <= 0:
            continue
        day = ts[:10]
        prev = by_day.get(day)
        if prev is None or ts >= prev[0]:
            by_day[day] = (ts, nav, str(rec.get("regime") or "UNKNOWN"))
    days = sorted(by_day)
    return days, [by_day[d][1] for d in days], [by_day[d][2] for d in days]


def build_performance_payload(
    points: List[dict],
    config: Optional[dict] = None,
    min_days: int = MIN_DAYS_FOR_RATIOS,
) -> dict:
    """
    Risk-adjusted metrics for the LIVE account, from the equity log.

    Reuses :class:`backtest.performance.PerformanceAnalyzer` rather than
    reimplementing the ratios, so the live dashboard and the ``--backtest``
    summary can never drift apart in how they define Sharpe.

    Two honesty rules are baked into the payload:

    * ``sufficient`` is false below *min_days* daily points.  Five days of
      returns produce a Sharpe with a confidence interval wider than the
      number; the page renders those as provisional.
    * the analyzer's ``win_rate`` / ``avg_win`` / ``profit_factor`` are
      computed on daily RETURNS, not on trades, so they are namespaced under
      ``daily`` here.  The per-trade versions live in :func:`build_trades_payload`
      and the two disagree on purpose.

    Degrades to ``available: false`` when pandas/numpy are unavailable — the
    web process must keep serving the rest of the page either way.
    """
    days, navs, regimes = daily_nav_and_regime(points)
    base: Dict[str, Any] = {
        "available":  False,
        "n_days":     len(days),
        "min_days":   min_days,
        "sufficient": len(days) >= min_days,
        "first_day":  days[0] if days else None,
        "last_day":   days[-1] if days else None,
    }
    if len(days) < 2:
        base["reason"] = "Not enough daily equity points yet — need at least two closes."
        return base

    try:
        import pandas as pd
        from backtest.performance import PerformanceAnalyzer
    except Exception as exc:                      # pragma: no cover - env dependent
        base["reason"] = f"Performance analytics unavailable: {exc}"
        return base

    try:
        index    = pd.to_datetime(pd.Series(days))
        nav_s    = pd.Series(navs, index=index)
        regime_s = pd.Series(regimes, index=index)
        analyzer = PerformanceAnalyzer(config or {})
        report   = analyzer.analyze(nav_series=nav_s, regime_series=regime_s)
    except Exception as exc:
        logger.debug("Live performance analysis failed: %s", exc)
        base["reason"] = f"Performance analysis failed: {exc}"
        return base

    breakdown: List[dict] = []
    try:
        rb = report.regime_breakdown
        if rb is not None and not rb.empty:
            for name, row in rb.iterrows():
                breakdown.append({
                    "regime":       str(name),
                    "days":         int(row.get("days", 0)),
                    "pct_time":     float(row.get("pct_time", 0.0)),
                    "total_return": float(row.get("total_return", 0.0)),
                    "sharpe":       float(row.get("sharpe", 0.0)),
                    "win_rate":     float(row.get("win_rate", 0.0)),
                })
    except Exception as exc:                      # pragma: no cover - defensive
        logger.debug("Regime breakdown serialisation failed: %s", exc)

    base.update({
        "available": True,
        "returns": {
            "total":  float(report.total_return),
            "cagr":   float(report.cagr),
            "vol":    float(report.annualised_vol),
        },
        "ratios": {
            "sharpe":  float(report.sharpe_ratio),
            "sortino": float(report.sortino_ratio),
            "calmar":  float(report.calmar_ratio),
        },
        "drawdown": {
            "max":              float(report.max_drawdown),
            "max_duration_days": int(report.max_drawdown_duration_days),
            "avg":              float(report.avg_drawdown),
            "longest_underwater_days": int(report.longest_underwater_days),
        },
        "daily": {
            "win_rate":      float(report.win_rate),
            "avg_win":       float(report.avg_win),
            "avg_loss":      float(report.avg_loss),
            "profit_factor": float(report.profit_factor),
            "worst_day":     float(report.worst_day),
            "worst_week":    float(report.worst_week),
            "max_consecutive_losses": int(report.max_consecutive_losses),
        },
        "risk_free_rate": float(report.risk_free_rate),
        "by_regime":      breakdown,
    })
    return base


# ═══════════════════════════════════════════════════════════════════════════════
# Realised trade log  (logs/trade_log.jsonl)
# ═══════════════════════════════════════════════════════════════════════════════

def append_trade(
    record: dict,
    path: Path = TRADES_PATH,
    retention_days: int = TRADES_RETENTION_DAYS,
    force_prune: bool = False,
) -> None:
    """
    Append one realised fill to ``logs/trade_log.jsonl``.

    Called from ``LiveTrader._on_trade_event()`` for CLOSE and REDUCE fills —
    the ones that realise P&L.  Entries are deliberately not logged here: the
    row this file is built to answer questions about is "what did this trade
    make", which only exists once something is sold.

    Never raises: this runs on the broker's trade-update thread.
    """
    _append_jsonl(record, Path(path), retention_days, force_prune, "trade log")


def read_trades(
    path: Path = TRADES_PATH,
    limit: int = TRADES_MAX_ROWS,
    since: Optional[datetime.datetime] = None,
) -> List[dict]:
    """Read realised trades, oldest first; corrupt lines are skipped."""
    path = Path(path)
    if not path.exists():
        return []
    rows: List[dict] = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                if since is not None:
                    ts = _parse_iso(rec.get("timestamp"))
                    if ts is None or ts < since:
                        continue
                rows.append(rec)
    except OSError as exc:
        logger.debug("Could not read trade log: %s", exc)
        return []
    if limit and limit > 0:
        rows = rows[-limit:]
    return rows


def append_news_filter(
    record: dict,
    path: Path = NEWS_LOG_PATH,
    retention_days: int = TRADES_RETENTION_DAYS,
    force_prune: bool = False,
) -> None:
    """
    Append one verdict of the news / event filter to ``logs/news_filter.jsonl``:
    an entry it held back (or, in shadow mode, would have), or a source it
    could not use.  This is the record a forward paper run is judged on —
    which entries the filter stopped, why, and (joined with the fill log)
    what became of the ones it only watched.

    Never raises: it is written from the trading loop's session plan.
    """
    _append_jsonl(record, Path(path), retention_days, force_prune, "news filter log")


def _news_block(raw: Any) -> dict:
    """
    The snapshot's ``news`` block, shaped for the page: always the same keys,
    lists capped, nothing but plain values.  ``{"enabled": False}`` when the
    filter is off or the snapshot predates it.
    """
    if not isinstance(raw, dict) or not raw.get("enabled"):
        return {"enabled": False, "enforce": False, "action": "block",
                "rules": {"calendar": False, "sentiment": False},
                "sources": [], "upcoming": [], "today": [], "recent": []}

    def rows(key: str, keep: tuple, cap: int) -> List[dict]:
        out = []
        for item in list(raw.get(key) or [])[-cap:]:
            if isinstance(item, dict):
                out.append({k: item.get(k) for k in keep})
        return out

    rules = raw.get("rules") if isinstance(raw.get("rules"), dict) else {}
    verdict = ("time", "decision", "exec_session", "symbol", "action", "enforced", "held",
               "reasons", "unavailable")
    return {
        "enabled":  True,
        "enforce":  bool(raw.get("enforce", False)),
        "action":   str(raw.get("action") or "block"),
        "rules":    {"calendar": bool(rules.get("calendar")), "sentiment": bool(rules.get("sentiment"))},
        "sources":  rows("sources", ("name", "needed", "configured", "ok", "last_ok", "error"), 10),
        "upcoming": rows("upcoming", ("kind", "symbol", "label", "session", "timing", "time", "blocks"), 15),
        "today":    rows("today", verdict, 30),
        "recent":   rows("recent", verdict, 20),
    }


def append_fill(
    record: dict,
    path: Path = FILLS_PATH,
    retention_days: int = TRADES_RETENTION_DAYS,
    force_prune: bool = False,
) -> None:
    """
    Append one position-changing fill — OPEN, ADD, REDUCE or CLOSE — to
    ``logs/fill_log.jsonl``.

    The trade log keeps exits only, because its job is "what did this trade
    make".  A price chart needs the other half too — where the bot BOUGHT —
    and that existed nowhere but the 50-line event ring buffer, in prose.
    This is the same fill as fields, entries included.

    Never raises: this runs on the broker's trade-update thread.
    """
    _append_jsonl(record, Path(path), retention_days, force_prune, "fill log")


_BUY_KINDS  = ("OPEN", "ADD")
_SELL_KINDS = ("REDUCE", "CLOSE")


def build_fills_payload(
    fills: List[dict],
    exits: List[dict],
    symbol: str,
    limit: int = FILLS_MAX_ROWS,
) -> dict:
    """
    One symbol's buys and sells, oldest first, for the chart markers.

    *fills* are rows of the fill log, *exits* rows of the trade log.  The
    trade log is older (2026-09-16) than the fill log, so it is read too:
    without it every sale before the fill log existed would vanish from the
    chart.  A sale written to both is kept once — the two records are made
    from the same event, so they share its timestamp and kind.
    """
    seen: set = set()
    rows: List[dict] = []
    for source in (fills, exits):
        for rec in source:
            if not isinstance(rec, dict) or str(rec.get("symbol", "")) != symbol:
                continue
            kind = str(rec.get("kind") or "").upper()
            if kind not in _BUY_KINDS + _SELL_KINDS:
                continue
            ts = _parse_iso(rec.get("timestamp"))
            if ts is None:
                continue
            key = (str(rec.get("timestamp")), kind)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "timestamp":   ts.isoformat() + "Z",
                "kind":        kind,
                "side":        "buy" if kind in _BUY_KINDS else "sell",
                "qty":         _f(rec.get("qty")),
                "price":       _f(rec.get("price")),
                "realised_pl": _f(rec.get("realised_pl")) if kind in _SELL_KINDS else None,
            })
    rows.sort(key=lambda r: r["timestamp"])
    if limit and limit > 0:
        rows = rows[-limit:]
    return {"symbol": symbol, "count": len(rows), "fills": rows}


def build_trades_payload(trades: List[dict]) -> dict:
    """
    Realised-trade statistics, plus the same cut by entry regime.

    Per-TRADE win rate, unlike the per-DAY win rate in
    :func:`build_performance_payload`.  The regime cut is the one number this
    bot cannot be run without: the whole thesis is that the three regimes
    behave differently, and until now nothing outside ``--backtest`` ever
    checked whether that held in the live account.

    ``regime_at_entry`` is the regime when the position was OPENED, not when
    it was sold — attributing the result to the regime that chose the trade.
    """
    rows = [t for t in trades if isinstance(t, dict)]
    stats = _trade_stats(rows)

    by_regime: Dict[str, List[dict]] = {}
    for t in rows:
        by_regime.setdefault(str(t.get("regime_at_entry") or "UNKNOWN"), []).append(t)

    breakdown = [
        dict(_trade_stats(group), regime=name)
        for name, group in sorted(by_regime.items())
    ]
    breakdown.sort(key=lambda r: r["realised"], reverse=True)

    return {
        "count":     len(rows),
        "stats":     stats,
        "by_regime": breakdown,
        "trades":    list(reversed(rows)),        # newest first for the table
    }


def _trade_stats(rows: List[dict]) -> dict:
    """Win rate / profit factor / streak for one set of realised fills."""
    pls   = [_f(t.get("realised_pl")) for t in rows]
    wins  = [v for v in pls if v > 0]
    losses = [v for v in pls if v < 0]
    gross_win  = sum(wins)
    gross_loss = abs(sum(losses))
    decided    = len(wins) + len(losses)          # flat fills decide nothing

    streak = worst_streak = 0
    for v in pls:
        if v < 0:
            streak += 1
            worst_streak = max(worst_streak, streak)
        elif v > 0:
            streak = 0

    holds = [_f(t.get("holding_seconds")) for t in rows if _f(t.get("holding_seconds")) > 0]

    return {
        "n":             len(rows),
        "wins":          len(wins),
        "losses":        len(losses),
        "win_rate":      (len(wins) / decided) if decided else 0.0,
        "avg_win":       (gross_win / len(wins)) if wins else 0.0,
        "avg_loss":      (gross_loss / len(losses)) if losses else 0.0,
        # Capped rather than infinite: a JSON `Infinity` is not valid JSON and
        # silently breaks JSON.parse() in the browser.
        "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0),
        "realised":      sum(pls),
        "best":          max(pls) if pls else 0.0,
        "worst":         min(pls) if pls else 0.0,
        "max_consecutive_losses": worst_streak,
        "avg_holding_hours": (sum(holds) / len(holds) / 3600.0) if holds else 0.0,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# FastAPI application
# ═══════════════════════════════════════════════════════════════════════════════

def _starting_capital(config: Optional[dict]) -> float:
    """``monitoring.web_dashboard.starting_capital``, or 0 when unset."""
    section = ((config or {}).get("monitoring", {}) or {}).get("web_dashboard", {}) or {}
    return _f(section.get("starting_capital"))


def _read_index_html() -> str:
    try:
        return INDEX_PATH.read_text(encoding="utf-8")
    except OSError as exc:                              # pragma: no cover - packaging error
        logger.error("Dashboard page missing at %s: %s", INDEX_PATH, exc)
        return (
            "<!doctype html><meta charset='utf-8'><title>regime-trader</title>"
            "<body style='font-family:monospace;background:#0d1117;color:#e6edf3;padding:2rem'>"
            "<h1>regime-trader</h1><p>Dashboard page not found — the JSON API at "
            "<code>/api/state</code> is still available.</p></body>"
        )


def create_app(
    config: Optional[dict] = None,
    *,
    web_config: Optional[WebDashboardConfig] = None,
    snapshot_path: Path = SNAPSHOT_PATH,
    history_path:  Path = HISTORY_PATH,
    bars_path:     Path = BARS_PATH,
    trades_path:   Path = TRADES_PATH,
    halt_lock_path: Path = HALT_LOCK_PATH,
    fills_path:    Path = FILLS_PATH,
):
    """
    Build the FastAPI application.

    Parameters
    ----------
    config         : full settings.yaml dict.  Still consulted when
                     *web_config* is given: ``/api/performance`` reads
                     ``backtest.risk_free_rate`` from it.
    web_config     : pre-resolved :class:`WebDashboardConfig`.
    snapshot_path  : override for tests.
    history_path   : override for tests.
    bars_path      : override for tests.
    trades_path    : override for tests.
    halt_lock_path : override for tests.
    fills_path     : override for tests.
    """
    # NOTE: parameters of the route/dependency functions below are annotated
    # with builtins only.  This module uses `from __future__ import annotations`,
    # so FastAPI resolves annotations against MODULE globals — a name imported
    # into this function's local scope (e.g. Request) would not resolve and the
    # parameter would silently degrade into a required query parameter.
    from fastapi import Depends, FastAPI, Header, HTTPException, Query
    from fastapi.middleware.gzip import GZipMiddleware
    from fastapi.responses import HTMLResponse, JSONResponse

    cfg = web_config or load_web_config(config)

    app = FastAPI(
        title       = "regime-trader dashboard",
        description = "Read-only view of the trading bot state snapshot.",
        version     = "1.0.0",
        docs_url    = None,       # no interactive docs — this is an ops surface
        redoc_url   = None,
        openapi_url = None,
    )
    # The page bundles React and every script it runs (~250 KB); compressed
    # it is a third of that, which is what a phone on mobile data feels.
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.state.web_config     = cfg
    app.state.snapshot_path  = snapshot_path
    app.state.history_path   = history_path
    app.state.bars_path      = bars_path
    app.state.trades_path    = trades_path
    app.state.halt_lock_path = halt_lock_path
    app.state.fills_path     = fills_path
    app.state.config         = config or {}

    def require_token(
        token: str = Query(default=""),
        authorization: str = Header(default=""),
    ) -> None:
        """Bearer-header or ?token= auth. No-op when no token is configured."""
        if not cfg.requires_auth:
            return
        supplied = token or ""
        if authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip() or supplied
        if not _tokens_match(supplied, cfg.auth_token):
            raise HTTPException(
                status_code = 401,
                detail      = "Missing or invalid dashboard token.",
                headers     = {"WWW-Authenticate": "Bearer"},
            )

    @app.get("/", response_class=HTMLResponse, dependencies=[Depends(require_token)])
    def index() -> HTMLResponse:
        return HTMLResponse(_read_index_html())

    @app.get("/api/state", dependencies=[Depends(require_token)])
    def api_state() -> JSONResponse:
        snap, err = load_snapshot(app.state.snapshot_path)
        return JSONResponse(
            build_state_payload(
                snap, err,
                halt_lock_path   = app.state.halt_lock_path,
                starting_capital = _starting_capital(app.state.config),
            )
        )

    @app.get("/api/history", dependencies=[Depends(require_token)])
    def api_history(
        limit: int = Query(default=HISTORY_MAX_POINTS, ge=1, le=50000),
        range: str = Query(default="session"),
    ) -> JSONResponse:
        snap, _ = load_snapshot(app.state.snapshot_path)
        return JSONResponse(
            range_history(snap, app.state.history_path, limit=limit, range_key=range)
        )

    @app.get("/api/performance", dependencies=[Depends(require_token)])
    def api_performance(
        limit: int = Query(default=HISTORY_MAX_POINTS, ge=1, le=50000),
    ) -> JSONResponse:
        # Always the WHOLE retained log, never the session: a ratio computed
        # over one morning is not a ratio.
        points = read_history(app.state.history_path, limit=limit)
        return JSONResponse(build_performance_payload(points, app.state.config))

    @app.get("/api/trades", dependencies=[Depends(require_token)])
    def api_trades(
        limit: int = Query(default=TRADES_MAX_ROWS, ge=1, le=5000),
        days:  int = Query(default=0, ge=0, le=3650),
    ) -> JSONResponse:
        since = utcnow() - datetime.timedelta(days=days) if days else None
        rows  = read_trades(app.state.trades_path, limit=limit, since=since)
        payload = build_trades_payload(rows)
        payload["days"] = days
        return JSONResponse(payload)

    @app.get("/api/bars", dependencies=[Depends(require_token)])
    def api_bars(
        symbol: str = Query(default=""),
        limit:  int = Query(default=BARS_MAX_POINTS, ge=1, le=2000),
    ) -> JSONResponse:
        data, err = load_bars(app.state.bars_path)
        return JSONResponse(build_bars_payload(data, err, symbol=symbol or None, limit=limit))

    @app.get("/api/fills", dependencies=[Depends(require_token)])
    def api_fills(
        symbol: str = Query(default=""),
        limit:  int = Query(default=FILLS_MAX_ROWS, ge=1, le=5000),
    ) -> JSONResponse:
        # read_trades is a generic JSONL reader; the row cap is applied per
        # symbol by the payload builder, not to the whole file here.
        fills = read_trades(app.state.fills_path, limit=0)
        exits = read_trades(app.state.trades_path, limit=0)
        return JSONResponse(build_fills_payload(fills, exits, symbol, limit=limit))

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        snap, _ = load_snapshot(app.state.snapshot_path)
        status, body = health_status(snap)
        return JSONResponse(body, status_code=status)

    return app


def _tokens_match(supplied: str, expected: str) -> bool:
    """Constant-time token comparison."""
    import hmac
    return hmac.compare_digest(str(supplied), str(expected))


def run_web_dashboard(
    config: Optional[dict] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
) -> None:
    """
    Blocking entry point used by ``python main.py --web-dashboard``.

    Raises ValueError on an unsafe host/token combination (see
    :func:`load_web_config`) and ImportError when FastAPI/uvicorn are missing.
    """
    try:
        import uvicorn
    except ImportError as exc:                          # pragma: no cover - env dependent
        raise ImportError(
            "The web dashboard needs FastAPI and uvicorn:  pip install -r requirements.txt"
        ) from exc

    cfg = load_web_config(config, host=host, port=port)
    app = create_app(config, web_config=cfg)

    logger.info(
        "Web dashboard on %s  (auth=%s, snapshot=%s)",
        cfg.url, "on" if cfg.requires_auth else "off", SNAPSHOT_PATH,
    )
    if not cfg.is_loopback:
        logger.warning(
            "Web dashboard bound to %s — reachable beyond this machine. "
            "Prefer a Tailscale/cloudflared tunnel over opening a port.", cfg.host,
        )

    # Access logging is off by default — a dashboard polled every 5 seconds
    # fills a log with nothing anyone wants to read.  DASHBOARD_ACCESS_LOG
    # turns it on, which is the only way to tell "the page never reached the
    # server" apart from "the page arrived and the client failed to render
    # it": without it, a blank Telegram Mini App leaves no evidence at all.
    access_log = _env_flag("DASHBOARD_ACCESS_LOG")
    uvicorn.run(
        app,
        host       = cfg.host,
        port       = cfg.port,
        log_level  = "info" if access_log else "warning",
        access_log = access_log,
    )
