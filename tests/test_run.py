"""Tests for run.py — the command-line entry point."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

RUN_PY = Path(__file__).resolve().parent.parent / "run.py"


class TestHelp:
    def test_help_prints_usage_and_exits_zero(self, tmp_path: Path) -> None:
        # a lone copy: a --help that reached the query would fail on import, not call the model
        shutil.copy(RUN_PY, tmp_path)
        for args in (["--help"], ["-h"], ["query", "--help"]):
            result = subprocess.run(
                [sys.executable, str(tmp_path / "run.py"), *args], capture_output=True, text=True
            )
            assert result.returncode == 0, result.stderr
            assert result.stdout.startswith("usage: run.py")


class TestInteractive:
    def test_stops_at_the_end_of_input(self) -> None:
        # input from a file or Ctrl-D: at its end the shell exits instead of asking again forever
        result = subprocess.run(
            [sys.executable, str(RUN_PY), "interactive"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
            env={**os.environ, "OPENAI_API_KEY": "sk-dummy"},
        )
        assert result.returncode == 0, result.stderr
