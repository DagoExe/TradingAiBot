"""
tests/test_real_logs_guard.py
=============================
Whatever the redirect in conftest does not cover, the suite must still not
write to the bot's real ``logs/``: ``real_logs_guard`` refuses the write and
fails the test that made it.

  RG-1  no default argument or module constant of the redirected modules still
        names the real folder (a new one added later in a form the redirect does
        not know is caught here)
  RG-2  the guard refuses every way of creating, changing or removing a file in
        a protected folder, never refuses a read, and ignores other processes
  RG-3  a refusal is recorded against the test that caused it, and one that
        belongs to no test is still reported at the end of the run

The guard is exercised on a folder under ``tmp_path``, never on the real
``logs/``: if it were broken, these tests must not be the ones that write there.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import real_logs_guard
from real_logs_guard import GUARD, RealLogsGuard, format_violations


# ---------------------------------------------------------------------------
# RG-1  Nothing still names the real folder
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("module", ["monitoring.web_dashboard", "broker.order_executor"])
def test_no_default_still_points_into_the_real_logs(module):
    """RG-1: a path constant or default argument added later, in a form the
    fixture does not know how to redirect, shows up here rather than as a
    stranger's fill in someone's dashboard."""
    mod = importlib.import_module(module)

    leaks = [
        f"{module}.{name}" for name, value in vars(mod).items()
        if isinstance(value, Path) and GUARD.is_protected(value)
    ]
    for func in real_logs_guard.iter_functions(mod):
        defaults = [*(func.__defaults__ or ()), *(func.__kwdefaults__ or {}).values()]
        if any(isinstance(d, Path) and GUARD.is_protected(d) for d in defaults):
            leaks.append(f"{module}.{func.__qualname__}")

    assert not leaks, (
        "still pointing at the real logs/ — extend _bot_logs_go_to_tmp in conftest.py: "
        + ", ".join(leaks)
    )


def test_the_real_logs_folders_are_the_ones_protected():
    """RG-1: <project>/logs, and ./logs for a bare relative Path("logs")."""
    assert GUARD.is_protected(real_logs_guard.ROOT / "logs" / "fill_log.jsonl")
    assert GUARD.is_protected(Path("logs") / "dry_run_trades.jsonl")


# ---------------------------------------------------------------------------
# RG-2  The guard refuses writes
# ---------------------------------------------------------------------------

@pytest.fixture
def fenced(tmp_path):
    """A folder the guard protects for the length of one test, holding one file."""
    folder = tmp_path / "fenced"
    folder.mkdir()
    (folder / "existing.jsonl").write_bytes(b"one\n")          # bytes: no newline translation on Windows
    (tmp_path / "source.txt").write_bytes(b"source")
    with GUARD.watching(folder) as fence:
        fence.outside = tmp_path
        yield fence


_WAYS_TO_CHANGE_A_FILE = {
    "append":            lambda d, out: open(d / "new.jsonl", "a"),
    "truncate on open":  lambda d, out: open(d / "existing.jsonl", "w"),
    "exclusive create":  lambda d, out: open(d / "new.jsonl", "x"),
    "read and write":    lambda d, out: open(d / "existing.jsonl", "r+"),
    "write_text":        lambda d, out: (d / "new.txt").write_text("x"),
    "write_bytes":       lambda d, out: (d / "new.bin").write_bytes(b"x"),
    "rename into":       lambda d, out: os.rename(out / "source.txt", d / "moved.txt"),
    "replace into":      lambda d, out: os.replace(out / "source.txt", d / "moved.txt"),
    "rename out of":     lambda d, out: os.rename(d / "existing.jsonl", out / "moved.txt"),
    "remove":            lambda d, out: os.remove(d / "existing.jsonl"),
    "unlink":            lambda d, out: (d / "existing.jsonl").unlink(),
    "mkdir":             lambda d, out: os.mkdir(d / "sub"),
    "truncate":          lambda d, out: os.truncate(d / "existing.jsonl", 0),
}


class TestGuardRefusesWrites:

    @pytest.mark.parametrize("way", sorted(_WAYS_TO_CHANGE_A_FILE))
    def test_every_way_of_changing_a_file_is_refused(self, fenced, way):
        """RG-2: refused, recorded, and the folder is exactly as it was."""
        before = sorted(p.name for p in fenced.path.iterdir())

        with pytest.raises(PermissionError):
            _WAYS_TO_CHANGE_A_FILE[way](fenced.path, fenced.outside)

        assert fenced.refused, way
        assert sorted(p.name for p in fenced.path.iterdir()) == before
        assert (fenced.path / "existing.jsonl").read_bytes() == b"one\n"
        assert (fenced.outside / "source.txt").read_bytes() == b"source"

    def test_the_folder_itself_cannot_be_created(self, tmp_path):
        """RG-2: a writer that makes logs/ and then fails to fill it still shows
        that nobody redirected it."""
        folder = tmp_path / "not-yet"
        with GUARD.watching(folder) as fence:
            with pytest.raises(PermissionError):
                folder.mkdir(parents=True, exist_ok=True)
            assert fence.refused
        assert not folder.exists()

    def test_reading_is_never_refused(self, fenced):
        """RG-2: the dashboard reads these files; only changing them is off limits."""
        existing = fenced.path / "existing.jsonl"

        assert existing.read_bytes() == b"one\n"
        with open(existing, "rb") as fh:
            assert fh.read() == b"one\n"
        assert os.listdir(fenced.path) == ["existing.jsonl"]
        assert existing.stat().st_size == 4
        assert existing.exists() and fenced.path.is_dir()

        assert not fenced.refused

    def test_a_relative_path_is_resolved_where_the_process_is(self, fenced, monkeypatch):
        """RG-2: ``Path("logs")`` means whichever folder pytest was started from."""
        monkeypatch.chdir(fenced.outside)

        with pytest.raises(PermissionError):
            open(Path("fenced") / "relative.jsonl", "a")

        assert fenced.refused

    def test_neighbours_are_not_protected(self, fenced):
        """RG-2: a folder that merely starts with the same letters is not inside it."""
        twin = fenced.outside / "fenced-too"
        twin.mkdir()
        (twin / "fine.txt").write_bytes(b"fine")
        (fenced.outside / "fine.txt").write_bytes(b"fine")

        assert not fenced.refused

    def test_another_process_is_not_the_suites_business(self, fenced):
        """RG-2: a bot running in the same folder while the suite runs writes to it
        too, and that must not turn the suite red — the guard watches this process,
        it does not compare the folder before and after.  Anyone tempted to make it
        do that should read why this test is here."""
        target = fenced.path / "from-another-process.jsonl"

        subprocess.run(
            [sys.executable, "-I", "-c", "import sys; open(sys.argv[1], 'ab').write(b'x')", str(target)],
            check=True,
        )

        assert target.read_bytes() == b"x"
        assert not fenced.refused

    def test_protection_ends_with_the_block(self, tmp_path):
        """RG-2: a folder watched for one test is writable again afterwards."""
        folder = tmp_path / "temporary"
        folder.mkdir()
        with GUARD.watching(folder):
            assert GUARD.is_protected(folder / "x")
        assert not GUARD.is_protected(folder / "x")

        (folder / "x").write_bytes(b"fine")


# ---------------------------------------------------------------------------
# RG-3  A refusal is held against its test
# ---------------------------------------------------------------------------

_APPEND = os.O_WRONLY | os.O_APPEND | os.O_CREAT


class TestRefusalsAreReported:

    @pytest.fixture
    def guard(self, tmp_path):
        """A private guard: it records, but no audit hook is feeding it."""
        folder = tmp_path / "protected"
        return RealLogsGuard([folder]), folder

    def test_the_failure_names_the_file_and_says_what_to_do(self, guard):
        """RG-3: what the failing test prints (pytest names the test itself)."""
        guard, folder = guard
        mark = guard.mark()

        refusal = guard.check("open", (str(folder / "fill_log.jsonl"), "a", _APPEND))

        assert isinstance(refusal, PermissionError)
        report = guard.report_since(mark)
        assert "fill_log.jsonl" in report
        assert "open(mode='a')" in report
        assert "tmp_path" in report                     # the advice

    def test_nothing_refused_means_nothing_to_report(self, guard):
        """RG-3."""
        guard, folder = guard
        mark = guard.mark()

        assert guard.check("open", (str(folder / "x.jsonl"), "r", os.O_RDONLY)) is None
        assert guard.check("open", (str(folder.parent / "x.jsonl"), "a", _APPEND)) is None
        assert guard.check("os.listdir", (str(folder),)) is None

        assert guard.report_since(mark) is None
        assert guard.strays() == []

    def test_only_what_came_after_the_bookmark_is_reported(self, guard):
        """RG-3: one test's failure is not charged to the next."""
        guard, folder = guard
        guard.check("open", (str(folder / "before.jsonl"), "a", _APPEND))
        mark = guard.mark()
        guard.check("open", (str(folder / "after.jsonl"), "a", _APPEND))

        report = guard.report_since(mark)

        assert "after.jsonl" in report and "before.jsonl" not in report

    def test_a_refusal_nobody_was_failed_for_stays_a_stray(self, guard):
        """RG-3: made while collecting, or by a thread that outlived its test —
        conftest turns what is left here into a failed run."""
        guard, folder = guard
        guard.check("os.remove", (str(folder / "old.jsonl"), None))
        assert [v.what for v in guard.strays()] == ["os.remove"]

        guard.report_since(0)

        assert guard.strays() == []

    def test_strays_are_formatted_with_the_test_that_made_them(self, guard):
        """RG-3: for the end-of-run section, where no test is failing to name it."""
        guard, folder = guard
        guard.check("open", (str(folder / "x.jsonl"), "a", _APPEND))

        text = format_violations(guard.strays(), name_tests=True)

        assert "test_strays_are_formatted_with_the_test_that_made_them" in text
        assert "tests/test_real_logs_guard.py" in text.replace("\\", "/")
