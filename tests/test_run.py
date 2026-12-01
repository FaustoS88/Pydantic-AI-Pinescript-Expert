"""Tests for run.py — the command-line entry point."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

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


class TestQuery:
    def test_exits_one_when_the_agent_gives_no_response(self) -> None:
        # nothing listens on port 9, so run_agent fails and returns None
        result = subprocess.run(
            [sys.executable, str(RUN_PY), "query", "How do I plot an EMA?"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            env={
                **os.environ,
                "OPENAI_API_KEY": "sk-dummy",
                "DATABASE_URL": "postgresql://user:pw@127.0.0.1:9/db",
            },
        )
        assert result.returncode == 1
        assert "Error: no response from the agent" in result.stderr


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


class TestApiKey:
    # "YOUR_OPENAI_API_KEY" is the placeholder in .env.example
    @pytest.mark.parametrize("key", ["", "YOUR_OPENAI_API_KEY"], ids=["empty", "placeholder"])
    @pytest.mark.parametrize(
        "command",
        [["query", "How do I plot an EMA?"], ["interactive"]],
        ids=["query", "interactive"],
    )
    def test_stops_before_starting_without_a_usable_openai_key(
        self, command: list[str], key: str
    ) -> None:
        result = subprocess.run(
            [sys.executable, str(RUN_PY), *command],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "OPENAI_API_KEY": key},
        )
        assert result.returncode == 1
        assert result.stdout == ""
        assert "OPENAI_API_KEY is missing or a placeholder" in result.stderr
