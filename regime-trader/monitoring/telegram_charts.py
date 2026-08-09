"""
monitoring/telegram_charts.py
=============================
Chart rendering for the Telegram dashboard.

Two rendering paths, chosen at call time:

* **PNG** — matplotlib (Agg backend, imported lazily) draws the equity curve
  and the OHLC candles with the same palette as the web dashboard, so the
  Telegram panel and the browser page look like one product.
* **Text** — when matplotlib is not installed (or rendering fails) the same
  data collapses into a unicode sparkline inside a ``<pre>`` block.  Telegram
  is never left without a chart, and matplotlib stays an optional dependency.

Every public function is total: bad, empty or half-written data returns
``None`` (PNG) or a short placeholder string (text) instead of raising, because
a chart must never take down the notifier thread.
"""

from __future__ import annotations

import io
import logging
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

# ── Palette — mirrors monitoring/web_static/index.html ────────────────────────
BG      = "#0b0f14"
PANEL   = "#131a22"
LINE    = "#223040"
TEXT    = "#dfe7ef"
MUTED   = "#7f8ea3"
GREEN   = "#35d07f"
RED     = "#f2555a"
AMBER   = "#e8b23a"
BLUE    = "#4aa3ff"

_SPARK_CHARS = "▁▂▃▄▅▆▇█"

_MPL_AVAILABLE: Optional[bool] = None


# ═══════════════════════════════════════════════════════════════════════════════
# Availability
# ═══════════════════════════════════════════════════════════════════════════════

def matplotlib_available() -> bool:
    """True when PNG charts can be rendered (result cached after first probe)."""
    global _MPL_AVAILABLE
    if _MPL_AVAILABLE is None:
        try:
            import matplotlib  # noqa: F401
            _MPL_AVAILABLE = True
        except ImportError:
            _MPL_AVAILABLE = False
    return bool(_MPL_AVAILABLE)


def _pyplot():
    """Import pyplot with the headless Agg backend (no display needed)."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    return plt


def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out and out not in (float("inf"), float("-inf")) else default


def _style_axes(ax) -> None:
    """Dark panel, muted grid, no top/right spines — the web dashboard look."""
    ax.set_facecolor(PANEL)
    ax.grid(True, color=LINE, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LINE)
    ax.tick_params(colors=MUTED, labelsize=8)


def _figure_to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG, dpi=130, bbox_inches="tight")
    buf.seek(0)
    return buf.read()


# ═══════════════════════════════════════════════════════════════════════════════
# Equity curve
# ═══════════════════════════════════════════════════════════════════════════════

def equity_series(points: Sequence[dict]) -> List[float]:
    """NAV values from ``logs/state_history.jsonl`` records, zeros dropped."""
    out: List[float] = []
    for rec in points or []:
        if not isinstance(rec, dict):
            continue
        nav = _f(rec.get("nav"))
        if nav > 0:
            out.append(nav)
    return out


def render_equity_png(
    points:  Sequence[dict],
    *,
    title:   str = "Session equity",
    session_start: Optional[str] = None,
) -> Optional[bytes]:
    """
    Equity curve PNG, or ``None`` when it cannot be drawn.

    The line is green when the session is up on its first point and red when
    it is down, with the area under the curve shaded in the same colour — the
    direction has to be readable on a phone at thumbnail size.
    """
    values = equity_series(points)
    if len(values) < 2 or not matplotlib_available():
        return None

    try:
        plt = _pyplot()
        first, last = values[0], values[-1]
        colour = GREEN if last >= first else RED
        change     = last - first
        change_pct = change / first if first > 0 else 0.0

        fig, ax = plt.subplots(figsize=(7.2, 3.4), facecolor=BG)
        xs = list(range(len(values)))
        ax.plot(xs, values, color=colour, linewidth=1.8)
        ax.fill_between(xs, values, min(values), color=colour, alpha=0.12)
        ax.axhline(first, color=MUTED, linewidth=0.8, linestyle="--", alpha=0.6)

        _style_axes(ax)
        ax.set_xlim(0, len(values) - 1)
        ax.set_xticks([])
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _pos: f"${v:,.0f}")
        )
        sign = "+" if change >= 0 else ""
        ax.set_title(
            f"{title}   ${last:,.2f}   {sign}{change:,.2f} ({sign}{change_pct:.2%})",
            color=TEXT, fontsize=11, loc="left", pad=10,
        )
        footer = f"{len(values)} points" + (
            f" · since {str(session_start)[:16]}" if session_start else ""
        )
        ax.set_xlabel(footer, color=MUTED, fontsize=8)

        png = _figure_to_png(fig)
        plt.close(fig)
        return png
    except Exception as exc:                       # pragma: no cover - render env
        logger.warning("Equity chart rendering failed: %s", exc)
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# OHLC candles
# ═══════════════════════════════════════════════════════════════════════════════

def render_candles_png(
    bars:      Sequence[dict],
    symbol:    str,
    *,
    timeframe: str = "",
    limit:     int = 90,
) -> Optional[bytes]:
    """
    Candlestick PNG for one symbol, or ``None`` when it cannot be drawn.

    Only the last *limit* bars are drawn — a phone-sized image cannot resolve
    the 240 bars the exporter keeps.
    """
    rows = [b for b in (bars or []) if isinstance(b, dict)]
    rows = rows[-limit:] if limit and limit > 0 else rows
    if len(rows) < 2 or not matplotlib_available():
        return None

    try:
        plt = _pyplot()
        opens  = [_f(b.get("open"))  for b in rows]
        highs  = [_f(b.get("high"))  for b in rows]
        lows   = [_f(b.get("low"))   for b in rows]
        closes = [_f(b.get("close")) for b in rows]
        if any(c <= 0 for c in closes):
            return None

        fig, ax = plt.subplots(figsize=(7.2, 3.8), facecolor=BG)
        for i, (o, h, l, c) in enumerate(zip(opens, highs, lows, closes)):
            colour = GREEN if c >= o else RED
            ax.vlines(i, l, h, color=colour, linewidth=0.8)
            body_low    = min(o, c)
            body_height = abs(c - o) or (max(closes) - min(closes)) * 0.001 or 0.01
            ax.add_patch(
                plt.Rectangle(
                    (i - 0.32, body_low), 0.64, body_height,
                    facecolor=colour, edgecolor=colour, linewidth=0.5,
                )
            )

        _style_axes(ax)
        ax.set_xlim(-1, len(rows))
        ax.set_xticks([])
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _pos: f"${v:,.2f}"))

        last, first = closes[-1], closes[0]
        change     = last - first
        change_pct = change / first if first > 0 else 0.0
        sign       = "+" if change >= 0 else ""
        ax.set_title(
            f"{symbol}   ${last:,.2f}   {sign}{change:,.2f} ({sign}{change_pct:.2%})",
            color=TEXT, fontsize=11, loc="left", pad=10,
        )
        span = f"{len(rows)} bars" + (f" · {timeframe}" if timeframe else "")
        first_ts = str(rows[0].get("timestamp", ""))[:10]
        last_ts  = str(rows[-1].get("timestamp", ""))[:10]
        if first_ts and last_ts:
            span += f" · {first_ts} → {last_ts}"
        ax.set_xlabel(span, color=MUTED, fontsize=8)

        png = _figure_to_png(fig)
        plt.close(fig)
        return png
    except Exception as exc:                       # pragma: no cover - render env
        logger.warning("Candle chart rendering failed: %s", exc)
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# Text fallbacks
# ═══════════════════════════════════════════════════════════════════════════════

def sparkline(values: Sequence[float], width: int = 48) -> str:
    """
    Unicode block sparkline over *values*, resampled to at most *width* chars.

    A flat series renders as a single mid-level row rather than dividing by a
    zero range.
    """
    nums = [_f(v) for v in values if _f(v) > 0]
    if not nums:
        return ""
    if width and len(nums) > width:
        step = len(nums) / float(width)
        nums = [nums[min(len(nums) - 1, int(i * step))] for i in range(width)]

    lo, hi = min(nums), max(nums)
    if hi - lo <= 0:
        return _SPARK_CHARS[len(_SPARK_CHARS) // 2] * len(nums)
    scale = len(_SPARK_CHARS) - 1
    return "".join(
        _SPARK_CHARS[int(round((v - lo) / (hi - lo) * scale))] for v in nums
    )


def equity_text_block(
    points: Sequence[dict],
    *,
    title:  str = "Session equity",
) -> str:
    """HTML fallback for the equity chart: sparkline + first/last/min/max."""
    values = equity_series(points)
    if len(values) < 2:
        return (
            f"📉 <b>{title}</b>\n\n"
            "<i>Not enough history yet — the trading loop appends one point "
            "every few bars.</i>"
        )
    first, last = values[0], values[-1]
    change      = last - first
    change_pct  = change / first if first > 0 else 0.0
    delta       = f"{'+' if change >= 0 else '-'}${abs(change):,.2f}"
    pct         = f"{'+' if change >= 0 else '-'}{abs(change_pct):.2%}"
    icon        = "🟢" if change >= 0 else "🔴"
    return (
        f"📉 <b>{title}</b>\n\n"
        f"<pre>{sparkline(values)}</pre>\n"
        f"<pre>"
        f"{'Last':<8} ${last:>12,.2f}\n"
        f"{'Change':<8} {delta:>13}  ({pct})\n"
        f"{'High':<8} ${max(values):>12,.2f}\n"
        f"{'Low':<8} ${min(values):>12,.2f}\n"
        f"{'Points':<8} {len(values):>12}\n"
        f"</pre>{icon}"
    )


def candles_text_block(
    bars:      Sequence[dict],
    symbol:    str,
    *,
    timeframe: str = "",
) -> str:
    """HTML fallback for the candle chart: close sparkline + OHLC of the last bar."""
    rows = [b for b in (bars or []) if isinstance(b, dict)]
    closes = [_f(b.get("close")) for b in rows]
    closes = [c for c in closes if c > 0]
    if len(closes) < 2:
        return (
            f"🕯 <b>{symbol or '—'}</b>\n\n"
            "<i>No bars exported yet — the trading loop writes state_bars.json "
            "once bars arrive.</i>"
        )
    last_bar   = rows[-1]
    first, last = closes[0], closes[-1]
    change      = last - first
    change_pct  = change / first if first > 0 else 0.0
    delta       = f"{'+' if change >= 0 else '-'}${abs(change):,.2f}"
    pct         = f"{'+' if change >= 0 else '-'}{abs(change_pct):.2%}"
    tf          = f" · {timeframe}" if timeframe else ""
    return (
        f"🕯 <b>{symbol}</b>  <i>({len(closes)} bars{tf})</i>\n\n"
        f"<pre>{sparkline(closes)}</pre>\n"
        f"<pre>"
        f"{'Close':<7} ${last:>11,.2f}\n"
        f"{'Change':<7} {delta:>12}  ({pct})\n"
        f"{'Open':<7} ${_f(last_bar.get('open')):>11,.2f}\n"
        f"{'High':<7} ${_f(last_bar.get('high')):>11,.2f}\n"
        f"{'Low':<7} ${_f(last_bar.get('low')):>11,.2f}\n"
        f"</pre>"
    )


def progress_bar(fraction: float, width: int = 12) -> str:
    """``█████░░░░░░░`` bar for a 0–1 *fraction* (clamped, never raises)."""
    frac = _f(fraction)
    frac = 0.0 if frac < 0 else (1.0 if frac > 1 else frac)
    filled = int(round(frac * width))
    return "█" * filled + "░" * (width - filled)


def render_dashboard_png(
    state:   Dict[str, Any],
    points:  Sequence[dict],
) -> Optional[bytes]:
    """
    One-image dashboard: equity curve on top, NAV/P&L/regime tiles below.

    Returns ``None`` when matplotlib is unavailable — callers fall back to the
    text panel, which carries the same numbers.
    """
    if not matplotlib_available():
        return None
    values = equity_series(points)

    try:
        plt = _pyplot()
        fig = plt.figure(figsize=(7.2, 4.4), facecolor=BG)
        grid = fig.add_gridspec(2, 4, height_ratios=[2.6, 1.0], hspace=0.45, wspace=0.25)

        ax = fig.add_subplot(grid[0, :])
        if len(values) >= 2:
            colour = GREEN if values[-1] >= values[0] else RED
            xs = list(range(len(values)))
            ax.plot(xs, values, color=colour, linewidth=1.8)
            ax.fill_between(xs, values, min(values), color=colour, alpha=0.12)
            ax.axhline(values[0], color=MUTED, linewidth=0.8, linestyle="--", alpha=0.6)
            ax.set_xlim(0, len(values) - 1)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"${v:,.0f}"))
        else:
            ax.text(
                0.5, 0.5, "waiting for equity history",
                color=MUTED, fontsize=10, ha="center", va="center",
            )
            ax.set_yticks([])
        _style_axes(ax)
        ax.set_xticks([])

        portfolio = state.get("portfolio", {}) or {}
        regime    = state.get("regime",    {}) or {}
        risk      = state.get("risk",      {}) or {}
        pnl       = _f(portfolio.get("pnl_today"))
        tiles = [
            ("NAV",      f"${_f(portfolio.get('nav')):,.0f}",              TEXT),
            ("P&L today", f"{'+' if pnl >= 0 else ''}${pnl:,.0f}",         GREEN if pnl >= 0 else RED),
            ("Regime",   str(regime.get("name", "UNKNOWN"))[:14],          BLUE),
            ("CB level", str(risk.get("cb_level", "NONE"))[:14],           AMBER),
        ]
        for col, (label, value, colour) in enumerate(tiles):
            tile = fig.add_subplot(grid[1, col])
            tile.set_facecolor(PANEL)
            tile.set_xticks([]); tile.set_yticks([])
            for spine in tile.spines.values():
                spine.set_color(LINE)
            tile.text(0.5, 0.68, label, color=MUTED, fontsize=8, ha="center", va="center")
            tile.text(0.5, 0.30, value, color=colour, fontsize=12.5,
                      ha="center", va="center", fontweight="bold")

        mode  = str(state.get("mode", "?"))
        stale = " · STALE SNAPSHOT" if state.get("stale") else ""
        fig.suptitle(
            f"regime-trader · {mode}{stale}",
            color=TEXT, fontsize=11, x=0.125, ha="left",
        )

        png = _figure_to_png(fig)
        plt.close(fig)
        return png
    except Exception as exc:                       # pragma: no cover - render env
        logger.warning("Dashboard chart rendering failed: %s", exc)
        return None
