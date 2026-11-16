"""
tests/real_logs_guard.py
========================
Keeps the test suite out of the bot's real ``logs/`` folder.

The problem
-----------
The bot appends to files under ``logs/`` — every fill, every realised trade,
the equity curve, the dry-run trade log — and the dashboard reads them back.
Several writers pick their path when their module is imported (a default
argument, a module constant, a bare relative ``Path("logs")``), so a test that
drives one of them without redirecting it writes into the real folder of
whoever runs the suite.  On 2026-11-16 a single ``pytest`` run left
``logs/fill_log.jsonl`` holding a fill of 10 SPY bought at 500 and sold at 550,
and ``logs/dry_run_trades.jsonl`` a 0.016 SPY buy at 760; the dashboard's fills
chart reads the first of them, and both grew on every run.

``conftest.py`` points the writers it knows about at ``tmp_path``.  This module
is the net underneath: a write that still reaches a protected folder is refused
and fails the test that made it, so the next writer nobody thought of is found
by the suite rather than by the dashboard.

How it works
------------
``sys.addaudithook``.  CPython raises an audit event for every ``open``,
rename, remove and mkdir, whichever API asked for it — ``open()``,
``Path.write_text``, ``logging.FileHandler``, ``shutil`` — so nothing has to be
patched and no writer can slip past by calling a different function.

The hook watches what *this process* does.  It does not compare the folder
before and after the run, on purpose: a bot running in the same folder while
the suite runs changes ``logs/`` as well, and that must not turn the suite red.

What it cannot see: a child process, and a C library that opens files itself.
None of the bot's tests starts a subprocess that could write there.  pytest's
own output files (``--junitxml``, ``--log-file``) must not be pointed into a
protected folder.

Only operations that can create, change or remove something are refused.
Reading is never touched.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import inspect
import os
import sys
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Tuple

#: The project root — the folder that holds main.py.
ROOT = Path(__file__).resolve().parent.parent

# os.open() flags that mean "this call can create or change the file".
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

#: Audit events that can create, change or remove something on disk.
_EVENTS = frozenset({
    "open", "os.rename", "os.remove", "os.rmdir", "os.mkdir", "os.truncate",
})


# ─────────────────────────────────────────────────────────────────────────────
# Reading an audit event
# ─────────────────────────────────────────────────────────────────────────────

def _fold(path) -> Optional[str]:
    """
    Absolute, case-folded text of *path*, for comparing.

    ``None`` when it is no path at all (an open file descriptor).  A relative
    path is resolved against the folder the process is in *now*, which is what
    the operating system is about to do with it.
    """
    try:
        return os.path.normcase(os.path.abspath(os.fsdecode(os.fspath(path))))
    except (TypeError, ValueError):
        return None


def _written(event: str, args: tuple) -> Tuple[str, list]:
    """What an audited call is about to change, as ``(description, paths)``."""
    if event == "open":
        path, mode, flags = args
        if isinstance(flags, int) and flags & _WRITE_FLAGS:
            return f"open(mode={mode!r})", [path]
        return "", []                                   # a read
    if event == "os.rename":                            # also os.replace
        return event, [args[0], args[1]]
    if event in _EVENTS:
        return event, [args[0]]
    return "", []


def _call_site() -> str:
    """
    Where in the project a write came from: the two innermost project frames,
    then the innermost frame under ``tests/`` (usually the test itself).
    """
    try:
        here  = os.path.normcase(os.path.abspath(__file__))
        root  = _fold(ROOT) + os.sep
        tests = _fold(ROOT / "tests") + os.sep
        inner: List[str] = []
        test_site: Optional[str] = None
        frame = sys._getframe(1)
        while frame is not None:
            code = frame.f_code
            name = os.path.normcase(os.path.abspath(code.co_filename))
            if name.startswith(root) and name != here and not code.co_filename.startswith("<"):
                site = f"{os.path.relpath(code.co_filename, ROOT)}:{frame.f_lineno} in {code.co_name}"
                if len(inner) < 2:
                    inner.append(site)
                if test_site is None and name.startswith(tests):
                    test_site = site
            frame = frame.f_back
        if test_site and test_site not in inner:
            inner.append(test_site)
        return " <- ".join(inner)
    except Exception:
        return ""


# ─────────────────────────────────────────────────────────────────────────────
# The guard
# ─────────────────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class Violation:
    """One write the suite aimed at a protected folder, and was refused."""
    test:     Optional[str]       # PYTEST_CURRENT_TEST at the time; None outside any test
    what:     str                 # "open(mode='a')", "os.remove", …
    path:     str                 # as the caller spelled it
    root:     str                 # the protected folder it fell under
    where:    str                 # the project frames that led there
    reported: bool = False        # already shown as a test failure


def format_violations(violations: Iterable[Violation], *, name_tests: bool = False) -> str:
    """The failure text for a list of refused writes."""
    lines = ["The test suite tried to write to the bot's real logs/ folder.  "
             "Every write below was refused, so nothing there was changed:"]
    for v in violations:
        lines.append(f"  {v.what}  {v.path}")
        if name_tests and v.test:
            lines.append(f"      in {v.test}")
        if v.where:
            lines.append(f"      at {v.where}")
    lines.append("Point the writer at tmp_path (tests/conftest.py does that for the writers "
                 "it knows about) or stub it out.")
    return "\n".join(lines)


class RealLogsGuard:
    """Refuses, and records, every write the suite aims at a protected folder."""

    def __init__(self, protected: Iterable = ()) -> None:
        self._roots: Tuple[str, ...] = ()
        self.violations: List[Violation] = []
        for folder in protected:
            self.protect(folder)

    # ── which folders ────────────────────────────────────────────────────────

    def protect(self, folder) -> None:
        key = _fold(folder)
        if key and key not in self._roots:
            self._roots = self._roots + (key,)           # swapped whole: threads may be reading

    def forget(self, folder) -> None:
        key = _fold(folder)
        self._roots = tuple(r for r in self._roots if r != key)

    def root_of(self, path) -> Optional[str]:
        """The protected folder *path* is at or below, else ``None``."""
        key = _fold(path)
        if key is None:
            return None
        for root in self._roots:
            if key == root or key.startswith(root + os.sep):
                return root
        return None

    def is_protected(self, path) -> bool:
        return self.root_of(path) is not None

    # ── the audit hook's decision ────────────────────────────────────────────

    def check(self, event: str, args: tuple) -> Optional[PermissionError]:
        """
        Record the write an audited call is about to make if it falls in a
        protected folder, and return the error that refuses it.

        Creating the folder itself counts: a writer that makes ``logs/`` and
        then fails to fill it still shows that nobody redirected it.
        """
        what, paths = _written(event, args)
        for path in paths:
            root = self.root_of(path)
            if root is None:
                continue
            shown = os.fsdecode(os.fspath(path))
            self.violations.append(Violation(
                test  = os.environ.get("PYTEST_CURRENT_TEST"),
                what  = what,
                path  = shown,
                root  = root,
                where = _call_site(),
            ))
            return PermissionError(
                errno.EACCES,
                "the test suite must not touch the bot's real logs/ (tests/real_logs_guard.py)",
                shown,
            )
        return None

    # ── what the tests do with it ────────────────────────────────────────────

    def mark(self) -> int:
        """A bookmark for :meth:`report_since`, taken before a test."""
        return len(self.violations)

    def report_since(self, mark: int) -> Optional[str]:
        """The failure text for everything refused since *mark*; ``None`` if nothing."""
        fresh = self.violations[mark:]
        if not fresh:
            return None
        for violation in fresh:
            violation.reported = True
        return format_violations(fresh)

    def strays(self) -> List[Violation]:
        """Refused writes no test has been failed for: made at collection, in a
        fixture that ran outside its test, or by a thread that outlived one."""
        return [v for v in self.violations if not v.reported]

    @contextlib.contextmanager
    def watching(self, folder) -> Iterator["_Fence"]:
        """
        Protect *folder* for the length of the block.

        What the guard refuses inside it is handed back through the fence and
        then dropped from the guard's own record, so a test *of* the guard does
        not fail itself.  Meant for a folder under ``tmp_path``.
        """
        fence = _Fence(self, folder)
        self.protect(folder)
        try:
            yield fence
        finally:
            self.forget(folder)
            self.violations[:] = [v for v in self.violations if v.root != fence.root]


class _Fence:
    """A folder protected for one block of a test, and what was refused there."""

    def __init__(self, guard: RealLogsGuard, folder) -> None:
        self.path  = Path(folder)
        self.root  = _fold(folder)
        self._guard = guard

    @property
    def refused(self) -> List[Violation]:
        return [v for v in self._guard.violations if v.root == self.root]


#: The process-wide guard.  Not armed until :func:`install` is called.
GUARD = RealLogsGuard()

_installed = False


def _hook(event: str, args: tuple) -> None:
    """
    The audit hook.  It runs for EVERY audit event in the process — imports,
    compiles, frame lookups — so the first line is the cheap way out.
    """
    if event not in _EVENTS:
        return
    try:
        refusal = GUARD.check(event, args)
    except Exception:
        return          # a bug in the guard must never break an unrelated open()
    if refusal is not None:
        raise refusal


def install() -> RealLogsGuard:
    """
    Protect ``<project>/logs`` and ``./logs`` — the folder pytest was started
    from, which is where a bare relative ``Path("logs")`` lands.  Once per
    process; an audit hook cannot be removed.
    """
    global _installed
    GUARD.protect(ROOT / "logs")
    GUARD.protect(Path.cwd() / "logs")
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True
    return GUARD


# ─────────────────────────────────────────────────────────────────────────────
# Finding paths bound at import time
# ─────────────────────────────────────────────────────────────────────────────

def iter_functions(module) -> Iterator:
    """Every function defined in *module*, at the top level or as a method."""
    for obj in list(vars(module).values()):
        if getattr(obj, "__module__", None) != module.__name__:
            continue
        if inspect.isfunction(obj):
            yield obj
        elif inspect.isclass(obj):
            for member in list(vars(obj).values()):
                func = getattr(member, "__func__", member)    # static / class methods
                if inspect.isfunction(func):
                    yield func
