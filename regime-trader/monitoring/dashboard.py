"""
monitoring/dashboard.py
=======================
Rich-powered terminal live dashboard for regime-trader.

Exact layout
------------
┌─ REGIME ────────────────────────────────────────────────────────────┐
│ BULL (72%) │ Stability: 14 bars │ Flicker: 1/20                     │
├─ PORTFOLIO ─────────────────────────────────────────────────────────┤
│ Equity: $105,230 │ Daily: +$340 (+0.32%)                            │
│ Allocation: 95%  │ Leverage: 1.25x                                  │
├─ POSITIONS ─────────────────────────────────────────────────────────┤
│ SPY │ LONG │ $520.30 │ +1.2% │ Stop: $508 │ 3h                      │
├─ RECENT SIGNALS ────────────────────────────────────────────────────┤
│ 14:30 │ SPY │ Rebalance 60%→95% │ Low vol                           │
├─ RISK STATUS ───────────────────────────────────────────────────────┤
│ Daily DD: 0.3%/3% ✅ │ From Peak: 1.2%/10% ✅                       │
├─ SYSTEM ────────────────────────────────────────────────────────────┤
│ Data: ✅ │ API: ✅ 23ms │ HMM: 2d ago │ PAPER                       │
└─────────────────────────────────────────────────────────────────────┘

Refreshes every ``dashboard_refresh_seconds`` (from ``settings.monitoring``).
Color-coded risk bars: green → yellow → red as thresholds are approached.

Usage (long-lived Live mode)
----------------------------
    with Dashboard(config) as dash:
        while True:
            state = build_state(...)   # fill DashboardState fields
            dash.render(state)
            time.sleep(5)

Usage (one-shot from main.py)
-----------------------------
    dash = Dashboard(config)
    dash.update(regime="LOW", nav=..., positions=..., cb_level=..., ...)
"""

from __future__ import annotations

import datetime
import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ─── Rich availability ─────────────────────────────────────────────────────────

_RICH_AVAILABLE: bool | None = None


def _check_rich() -> bool:
    global _RICH_AVAILABLE
    if _RICH_AVAILABLE is None:
        try:
            import rich  # noqa: F401
            _RICH_AVAILABLE = True
        except ImportError:
            _RICH_AVAILABLE = False
    return _RICH_AVAILABLE   # type: ignore[return-value]


# ─────────────────────────────────────────────────────────────────────────────
# Data structures for the dashboard state
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PositionRow:
    """One row in the POSITIONS panel."""
    symbol:        str
    side:          str            = "LONG"
    price:         float          = 0.0
    pnl_pct:       float          = 0.0
    stop:          Optional[float] = None
    hold_duration: str            = "—"   # e.g. "3h", "2d 4h"
    weight_pct:    float          = 0.0   # position weight as % of NAV


@dataclass
class SignalRow:
    """One row in the RECENT SIGNALS panel."""
    time:   str = ""
    symbol: str = ""
    action: str = ""
    detail: str = ""


@dataclass
class DashboardState:
    """Complete snapshot of all data needed to render one dashboard frame."""

    # ── Regime ────────────────────────────────────────────────────────
    regime_name:         str   = "—"
    regime_probability:  float = 0.0
    regime_stability_bars: int = 0
    regime_flicker_count: int  = 0
    regime_flicker_window: int = 20

    # ── Portfolio ──────────────────────────────────────────────────────
    equity:         float = 0.0
    daily_pnl:      float = 0.0
    daily_pnl_pct:  float = 0.0
    allocation_pct: float = 0.0    # gross long exposure / NAV
    leverage:       float = 0.0

    # ── Positions ──────────────────────────────────────────────────────
    positions: List[PositionRow] = field(default_factory=list)

    # ── Recent signals (newest last) ───────────────────────────────────
    recent_signals: List[SignalRow] = field(default_factory=list)

    # ── Risk ───────────────────────────────────────────────────────────
    daily_dd_pct:       float = 0.0
    daily_dd_limit_pct: float = 0.03
    weekly_dd_pct:      float = 0.0
    weekly_dd_limit_pct: float = 0.07
    peak_dd_pct:        float = 0.0
    peak_dd_limit_pct:  float = 0.10
    cb_level:           str   = "NONE"

    # ── System ─────────────────────────────────────────────────────────
    data_ok:         bool  = True
    api_ok:          bool  = True
    api_latency_ms:  float = 0.0
    hmm_age_days:    float = 0.0
    paper_mode:      bool  = True
    session_start:   datetime.datetime = field(
        default_factory=datetime.datetime.utcnow
    )
    last_bar_time:   Optional[str] = None

    # ── Meta ───────────────────────────────────────────────────────────
    last_updated: datetime.datetime = field(
        default_factory=datetime.datetime.utcnow
    )
    bar_count: int = 0


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard
# ─────────────────────────────────────────────────────────────────────────────

class Dashboard:
    """
    Rich live dashboard — single box with 6 sectioned panels.

    Parameters
    ----------
    config : dict   Full settings dict (uses ``monitoring`` section).
    """

    _MAX_SIGNALS  = 5
    _MAX_POSITIONS = 8

    def __init__(self, config: dict) -> None:
        self.config = config
        self._state = DashboardState()
        self._live  = None
        self._lock  = threading.Lock()

        mon = config.get("monitoring", {})
        self._refresh_secs: float = float(
            mon.get("dashboard_refresh_seconds", 5)
        )

    # ─── Context-manager protocol ────────────────────────────────────────────

    def __enter__(self) -> "Dashboard":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop()

    # ─── Lifecycle ────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the Rich Live display (call once; use as context manager)."""
        if not _check_rich():
            logger.debug("Rich not available — dashboard running in fallback mode.")
            return
        try:
            from rich.live import Live
            self._live = Live(
                self._build_panel(self._state),
                refresh_per_second = max(1, int(1.0 / self._refresh_secs)),
                screen = False,
                transient = False,
            )
            self._live.start(refresh=True)
        except Exception as exc:
            logger.warning("Could not start Rich Live dashboard: %s", exc)
            self._live = None

    def stop(self) -> None:
        """Stop the Live display and restore the terminal."""
        if self._live is not None:
            try:
                self._live.stop()
            except Exception:
                pass
            self._live = None

    # ─── Primary update / render API ──────────────────────────────────────────

    def render(self, state: DashboardState) -> None:
        """
        Render a complete dashboard frame from a pre-built ``DashboardState``.

        Thread-safe.  If a ``Live`` context is active the display is updated
        in-place; otherwise the panel is printed directly to the console.
        """
        with self._lock:
            self._state = state

        if not _check_rich():
            self._fallback_print(state)
            return

        panel = self._build_panel(state)
        if self._live is not None:
            try:
                self._live.update(panel)
                return
            except Exception:
                pass

        # One-shot print (called from _refresh_dashboard without Live context)
        try:
            from rich.console import Console
            Console().print(panel)
        except Exception as exc:
            logger.debug("Dashboard one-shot render failed: %s", exc)

    def update(
        self,
        regime:    Optional[str]           = None,
        nav:       Optional[float]         = None,
        positions: Optional[dict]          = None,
        cb_level:  Optional[str]           = None,
        bar_count: int                     = 0,
        dry_run:   bool                    = False,
        **kwargs,
    ) -> None:
        """
        Convenience update called by ``LiveTrader._refresh_dashboard()``.

        Accepts the kwargs that main.py passes and builds a ``DashboardState``
        from them.  For richer updates pass a full ``DashboardState`` to
        :meth:`render`.

        Parameters
        ----------
        regime    : str           Current HMM regime label.
        nav       : float         Current portfolio NAV.
        positions : dict[str, …]  position_tracker.Position objects keyed by symbol.
        cb_level  : str           CircuitBreakerLevel value string.
        bar_count : int           Bars processed this session.
        dry_run   : bool          Paper / dry-run mode indicator.
        """
        with self._lock:
            s = self._state

        if regime is not None:
            s.regime_name = str(regime)
        if nav is not None:
            s.equity = float(nav)
        if cb_level is not None:
            s.cb_level = str(cb_level)
        s.bar_count  = bar_count
        s.paper_mode = dry_run

        # Build PositionRow list from tracker Position objects
        if positions is not None:
            rows: list[PositionRow] = []
            for sym, pos in positions.items():
                price    = float(getattr(pos, "current_price",   0.0) or 0.0)
                entry    = float(getattr(pos, "avg_entry_price", 0.0) or 0.0)
                pnl_pct  = float(getattr(pos, "unrealised_pl_pct", 0.0) or 0.0)
                stop     = getattr(pos, "stop_price", None)
                mv       = float(getattr(pos, "market_value", 0.0) or 0.0)
                weight   = (mv / max(s.equity, 1.0)) * 100.0
                bars_held = int(getattr(pos, "holding_bars", 0) or 0)

                rows.append(PositionRow(
                    symbol        = sym,
                    side          = "LONG",
                    price         = price,
                    pnl_pct       = pnl_pct * 100.0,
                    stop          = float(stop) if stop else None,
                    hold_duration = _format_hold(bars_held),
                    weight_pct    = weight,
                ))

            # Compute allocation
            total_long = sum(r.weight_pct for r in rows)
            with self._lock:
                self._state.positions      = rows[: self._MAX_POSITIONS]
                self._state.allocation_pct = total_long

        s.last_updated = datetime.datetime.utcnow()
        self.render(s)

    def update_signal(
        self,
        time:   str,
        symbol: str,
        action: str,
        detail: str = "",
    ) -> None:
        """Append one entry to the RECENT SIGNALS panel."""
        with self._lock:
            self._state.recent_signals.append(
                SignalRow(time=time, symbol=symbol, action=action, detail=detail)
            )
            if len(self._state.recent_signals) > self._MAX_SIGNALS:
                self._state.recent_signals.pop(0)

    def update_risk(
        self,
        daily_dd_pct:        float = 0.0,
        daily_dd_limit_pct:  float = 0.03,
        weekly_dd_pct:       float = 0.0,
        weekly_dd_limit_pct: float = 0.07,
        peak_dd_pct:         float = 0.0,
        peak_dd_limit_pct:   float = 0.10,
        cb_level:            str   = "NONE",
    ) -> None:
        """Update the RISK STATUS panel fields."""
        with self._lock:
            s = self._state
            s.daily_dd_pct        = daily_dd_pct
            s.daily_dd_limit_pct  = daily_dd_limit_pct
            s.weekly_dd_pct       = weekly_dd_pct
            s.weekly_dd_limit_pct = weekly_dd_limit_pct
            s.peak_dd_pct         = peak_dd_pct
            s.peak_dd_limit_pct   = peak_dd_limit_pct
            s.cb_level            = cb_level

    def update_regime(
        self,
        name:          str,
        probability:   float = 0.0,
        stability_bars: int  = 0,
        flicker_count:  int  = 0,
        flicker_window: int  = 20,
    ) -> None:
        """Update REGIME panel fields."""
        with self._lock:
            s = self._state
            s.regime_name           = name
            s.regime_probability    = probability
            s.regime_stability_bars = stability_bars
            s.regime_flicker_count  = flicker_count
            s.regime_flicker_window = flicker_window

    def update_system(
        self,
        data_ok:        bool  = True,
        api_ok:         bool  = True,
        api_latency_ms: float = 0.0,
        hmm_age_days:   float = 0.0,
        paper_mode:     bool  = True,
        last_bar_time:  Optional[str] = None,
    ) -> None:
        """Update SYSTEM panel fields."""
        with self._lock:
            s = self._state
            s.data_ok        = data_ok
            s.api_ok         = api_ok
            s.api_latency_ms = api_latency_ms
            s.hmm_age_days   = hmm_age_days
            s.paper_mode     = paper_mode
            if last_bar_time:
                s.last_bar_time = last_bar_time

    def render_snapshot(self, snap: dict) -> None:
        """
        Build a ``DashboardState`` from a ``state_snapshot.json`` dict and
        render.  Used by ``--dashboard`` polling mode.
        """
        # paper_mode: prefer config setting; fall back to NOT being a dry-run
        # (dry_run=false means it was a live/paper session, not a test run)
        cfg_paper = bool(self.config.get("broker", {}).get("paper_trading", True))
        s = DashboardState(
            regime_name  = snap.get("current_regime", "—") or "—",
            equity       = float(snap.get("total_nav", 0.0) or 0.0),
            paper_mode   = cfg_paper,
            bar_count    = 0,
            last_updated = datetime.datetime.utcnow(),
        )
        # Reconstruct positions from list of symbols (no price data in snapshot)
        for sym in snap.get("open_positions", []):
            s.positions.append(PositionRow(symbol=sym))

        self.render(s)

    @property
    def state(self) -> DashboardState:
        """Thread-safe read of current dashboard state."""
        with self._lock:
            return self._state

    # ─── Panel builder ────────────────────────────────────────────────────────

    def _build_panel(self, s: DashboardState):  # → rich.panel.Panel
        """Assemble the complete dashboard as a single Rich Panel."""
        from rich.console import Group
        from rich.panel import Panel
        from rich.rule import Rule

        body = Group(
            self._render_regime(s),
            Rule(style="dim blue"),
            self._render_portfolio(s),
            Rule(style="dim blue"),
            self._render_positions(s),
            Rule(style="dim blue"),
            self._render_signals(s),
            Rule(style="dim blue"),
            self._render_risk(s),
            Rule(style="dim blue"),
            self._render_system(s),
        )

        # Title bar
        elapsed = datetime.datetime.utcnow() - s.session_start
        h, rem  = divmod(int(elapsed.total_seconds()), 3600)
        m, sc   = divmod(rem, 60)
        uptime  = f"{h:02d}:{m:02d}:{sc:02d}"

        mode_str = "[bold green]PAPER[/bold green]" if s.paper_mode else "[bold red]⚡ LIVE[/bold red]"
        title    = f"  [bold white]regime-trader[/bold white]  {mode_str}  [dim]up {uptime}[/dim]"

        return Panel(body, title=title, border_style="blue", padding=(0, 1))

    # ─── Section renderers ────────────────────────────────────────────────────

    def _render_regime(self, s: DashboardState):
        """REGIME section: name, probability, stability, flicker."""
        from rich.text import Text

        name = s.regime_name.upper()
        _REGIME_STYLE = {
            "LOW":  "bold bright_green",
            "MID":  "bold bright_yellow",
            "HIGH": "bold bright_red",
            "BULL": "bold bright_green",
            "BEAR": "bold bright_red",
        }
        style = _REGIME_STYLE.get(name, "bold white")

        prob_str  = f"{s.regime_probability:.0%}"
        stab_str  = f"Stability: {s.regime_stability_bars} bars"
        flick_str = f"Flicker: {s.regime_flicker_count}/{s.regime_flicker_window}"

        t = Text()
        t.append(f" {name} ({prob_str})", style=style)
        t.append("  │  ", style="dim")
        t.append(stab_str, style="cyan")
        t.append("  │  ", style="dim")

        # Flicker colour: green < 10%, yellow < 25%, red ≥ 25%
        fr = s.regime_flicker_count / max(s.regime_flicker_window, 1)
        fc = "green" if fr < 0.10 else ("yellow" if fr < 0.25 else "red")
        t.append(flick_str, style=fc)

        return t

    def _render_portfolio(self, s: DashboardState):
        """PORTFOLIO section: equity, daily P&L, allocation, leverage."""
        from rich.text import Text
        from rich.table import Table

        tbl = Table.grid(padding=(0, 3))
        tbl.add_column()
        tbl.add_column()

        eq_str = f"[bold white]Equity: [cyan]${s.equity:>12,.2f}[/cyan][/bold white]"

        pnl_style = "green" if s.daily_pnl >= 0 else "red"
        sign      = "+" if s.daily_pnl >= 0 else ""
        pnl_str   = (
            f"Daily: [{pnl_style}]{sign}${abs(s.daily_pnl):>,.0f} "
            f"({sign}{abs(s.daily_pnl_pct):.2f}%)[/{pnl_style}]"
        )

        alloc_bar = _make_bar(s.allocation_pct, 100.0, width=8)
        alloc_str = f"Allocation: {alloc_bar} {s.allocation_pct:.0f}%"

        lev_style = "red" if s.leverage > 1.2 else ("yellow" if s.leverage > 1.0 else "green")
        lev_str   = f"Leverage: [{lev_style}]{s.leverage:.2f}x[/{lev_style}]"

        tbl.add_row(f" {eq_str}", pnl_str)
        tbl.add_row(f" {alloc_str}", lev_str)
        return tbl

    def _render_positions(self, s: DashboardState):
        """POSITIONS table: symbol, side, price, P&L, stop, hold time."""
        from rich.table import Table, Column

        tbl = Table(
            Column(" Symbol",   style="bold cyan",   width=8),
            Column("Side",      style="dim",          width=5),
            Column("Price",     justify="right",       width=9),
            Column("P&L",       justify="right",       width=9),
            Column("Stop",      justify="right",       width=8),
            Column("Weight",    justify="right",       width=7),
            Column("Held",      justify="right",       width=6),
            box=None,
            padding=(0, 1),
            show_header=True,
            header_style="bold dim",
        )

        if not s.positions:
            tbl.add_row(" [dim]no open positions[/dim]", "", "", "", "", "", "")
            return tbl

        for p in s.positions:
            pnl_style = "green" if p.pnl_pct >= 0 else "red"
            sign      = "+" if p.pnl_pct >= 0 else ""
            stop_str  = f"${p.stop:,.2f}" if p.stop else "—"
            tbl.add_row(
                f" {p.symbol}",
                p.side,
                f"${p.price:,.2f}",
                f"[{pnl_style}]{sign}{p.pnl_pct:.1f}%[/{pnl_style}]",
                stop_str,
                f"{p.weight_pct:.0f}%",
                p.hold_duration,
            )

        return tbl

    def _render_signals(self, s: DashboardState):
        """RECENT SIGNALS section."""
        from rich.text import Text

        if not s.recent_signals:
            return Text.from_markup(" [dim]awaiting signals...[/dim]")

        _ACTION_STYLE = {
            "REBALANCE": "bright_cyan",
            "HOLD":      "dim",
            "REDUCE":    "yellow",
            "HALT":      "bold red",
        }

        lines: list[str] = []
        for sig in reversed(s.recent_signals[-5:]):
            action_style = _ACTION_STYLE.get(sig.action.upper(), "white")
            lines.append(
                f" [dim]{sig.time}[/dim]  [bold]{sig.symbol}[/bold]  "
                f"[{action_style}]{sig.action}[/{action_style}]"
                + (f"  [dim]{sig.detail}[/dim]" if sig.detail else "")
            )

        return Text.from_markup("\n".join(lines))

    def _render_risk(self, s: DashboardState):
        """RISK STATUS section: colour-coded drawdown bars."""
        from rich.table import Table
        from rich.text import Text

        tbl = Table.grid(padding=(0, 2))
        tbl.add_column()
        tbl.add_column()
        tbl.add_column()

        def _dd_cell(label: str, used: float, limit: float) -> str:
            pct    = abs(used) * 100.0
            lim    = limit   * 100.0
            ratio  = pct / max(lim, 1e-6)
            bar    = _make_bar(pct, lim, width=6)
            icon   = "✅" if ratio < 0.80 else ("⚠️" if ratio < 1.0 else "🚨")
            colour = "green" if ratio < 0.60 else ("yellow" if ratio < 0.90 else "red")
            return f"{label}: [{colour}]{pct:.1f}%/{lim:.0f}%[/{colour}] {bar} {icon}"

        daily_cell  = _dd_cell("Daily DD",   s.daily_dd_pct,  s.daily_dd_limit_pct)
        weekly_cell = _dd_cell("Weekly DD",  s.weekly_dd_pct, s.weekly_dd_limit_pct)
        peak_cell   = _dd_cell("From Peak",  s.peak_dd_pct,   s.peak_dd_limit_pct)

        # Circuit-breaker status
        _CB_STYLE = {
            "NONE":          ("[green]●[/green]", "green",  "NONE"),
            "REDUCE_DAILY":  ("[yellow]●[/yellow]", "yellow", "REDUCE/D"),
            "HALT_DAILY":    ("[red]●[/red]",    "red",    "HALT/D"),
            "REDUCE_WEEKLY": ("[yellow]●[/yellow]", "yellow", "REDUCE/W"),
            "HALT_WEEKLY":   ("[red]●[/red]",    "red",    "HALT/W"),
            "HALT_ALL":      ("[bold red]●[/bold red]", "bold red", "HALT ALL"),
        }
        dot, cstyle, clabel = _CB_STYLE.get(
            s.cb_level, ("[dim]●[/dim]", "dim", s.cb_level)
        )
        cb_cell = f"CB: {dot} [{cstyle}]{clabel}[/{cstyle}]"

        tbl.add_row(f" {daily_cell}", weekly_cell, peak_cell)
        tbl.add_row(f" {cb_cell}", "", "")
        return tbl

    def _render_system(self, s: DashboardState):
        """SYSTEM section: data feed, API, HMM age, mode."""
        from rich.text import Text

        data_ic  = "[green]✅[/green]" if s.data_ok  else "[red]✗ DOWN[/red]"
        api_ic   = "[green]✅[/green]" if s.api_ok   else "[red]✗ DOWN[/red]"
        lat_str  = f"[dim]{s.api_latency_ms:.0f}ms[/dim]" if s.api_ok else ""

        if s.hmm_age_days < 1:
            hmm_str = "[green]today[/green]"
        elif s.hmm_age_days < 3:
            hmm_str = f"[yellow]{s.hmm_age_days:.1f}d ago[/yellow]"
        else:
            hmm_str = f"[red]{s.hmm_age_days:.0f}d ago[/red]"

        mode_str = "[bold green]PAPER[/bold green]" if s.paper_mode else "[bold red]LIVE[/bold red]"

        parts = [
            f" Data: {data_ic}",
            f"API: {api_ic} {lat_str}",
            f"HMM: {hmm_str}",
            f"Mode: {mode_str}",
        ]
        if s.last_bar_time:
            parts.append(f"Bar: [dim]{s.last_bar_time}[/dim]")

        return Text.from_markup("  │  ".join(parts))

    # ─── Fallback (no Rich) ───────────────────────────────────────────────────

    def _fallback_print(self, s: DashboardState) -> None:
        """ASCII fallback used when Rich is not installed."""
        import shutil
        cols = shutil.get_terminal_size(fallback=(80, 24)).columns
        sep  = "─" * cols

        def row(label: str, val: str) -> None:
            print(f"  {label:<18} {val}")

        print(sep)
        mode = "PAPER" if s.paper_mode else "LIVE"
        elapsed = datetime.datetime.utcnow() - s.session_start
        print(
            f"  regime-trader  |  {mode}  |  "
            f"{datetime.datetime.utcnow().strftime('%H:%M:%S')} UTC  |  "
            f"up {int(elapsed.total_seconds()//3600):02d}:{int((elapsed.total_seconds()%3600)//60):02d}"
        )
        print(sep)
        row("Regime:",  f"{s.regime_name} ({s.regime_probability:.0%}) "
                        f"stab={s.regime_stability_bars} flicker={s.regime_flicker_count}/{s.regime_flicker_window}")
        row("Equity:",  f"${s.equity:>12,.2f}")
        sign = "+" if s.daily_pnl >= 0 else ""
        row("Daily P&L:", f"{sign}${s.daily_pnl:>+,.0f} ({sign}{s.daily_pnl_pct:.2f}%)")
        row("Allocation:", f"{s.allocation_pct:.0f}%  Leverage: {s.leverage:.2f}x")
        if s.positions:
            print("  Positions:")
            for p in s.positions:
                stop_str = f" Stop:${p.stop:,.2f}" if p.stop else ""
                sign_p = "+" if p.pnl_pct >= 0 else ""
                print(f"    {p.symbol:<6} {sign_p}{p.pnl_pct:.1f}%{stop_str} {p.hold_duration}")
        dd_pct = abs(s.daily_dd_pct) * 100
        lim_pct = s.daily_dd_limit_pct * 100
        row("Daily DD:", f"{dd_pct:.1f}%/{lim_pct:.0f}%  CB:{s.cb_level}")
        data_s = "OK" if s.data_ok else "DOWN"
        api_s  = "OK" if s.api_ok  else "DOWN"
        row("System:", f"Data:{data_s} API:{api_s} HMM:{s.hmm_age_days:.1f}d ago")
        print(sep)
        print()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_bar(used: float, total: float, width: int = 10) -> str:
    """
    Build a colour-coded Unicode progress bar.

    ``used`` and ``total`` are in the same units (e.g. both percentages).
    The bar transitions green→yellow→red as ``used/total`` grows.
    """
    ratio = min(1.0, abs(used) / max(abs(total), 1e-9))
    filled = int(round(ratio * width))
    empty  = width - filled

    if ratio < 0.60:
        colour = "green"
    elif ratio < 0.90:
        colour = "yellow"
    else:
        colour = "red"

    bar = "█" * filled + "░" * empty
    return f"[{colour}]{bar}[/{colour}]"


def _format_hold(bars: int, bar_minutes: int = 5) -> str:
    """
    Convert a holding-bars count into a human-readable duration string.

    Parameters
    ----------
    bars        : int   Number of bars held.
    bar_minutes : int   Minutes per bar (default 5 for 5-min bars).
    """
    total_minutes = bars * bar_minutes
    if total_minutes < 60:
        return f"{total_minutes}m"
    hours = total_minutes // 60
    mins  = total_minutes % 60
    if hours < 24:
        return f"{hours}h{mins:02d}m" if mins else f"{hours}h"
    days  = hours // 24
    hrs   = hours % 24
    return f"{days}d {hrs}h" if hrs else f"{days}d"
