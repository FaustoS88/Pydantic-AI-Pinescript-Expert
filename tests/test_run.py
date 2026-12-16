"""Tests for run.py — the command-line entry point."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from pydantic_ai.models.test import TestModel

import agent
import run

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
        assert "[ERROR] agent: Error running agent" in result.stderr
        assert "Error: no response from the agent" in result.stderr

    def test_exits_with_an_error_when_the_search_fails(
        self, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
    ) -> None:
        # TestModel calls the retrieve tool; its search fails, as with a rejected embeddings key
        with (
            patch("agent.resolve_model", return_value=TestModel()),
            patch("agent.database_connect"),
            patch("agent.hybrid_retrieve", AsyncMock(side_effect=Exception("invalid key"))),
            pytest.raises(SystemExit, match="Error: no response from the agent"),
        ):
            run.main(["query", "How do I plot an EMA?"])

        assert "Response:" not in capsys.readouterr().out
        assert "Error running agent: invalid key" in caplog.text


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


class TestValidation:
    # the repair line is printed while the agent works, the outcome after the answer
    ANSWER = '```pine\n//@version=6\nindicator("A")\n```'

    @pytest.fixture(autouse=True)
    def _agent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def run_agent(question: str, *, on_status, **kwargs) -> SimpleNamespace:
            on_status("Basic check found errors, fixing the code...")
            return SimpleNamespace(output=self.ANSWER, all_messages=list)

        monkeypatch.setattr(agent, "run_agent", run_agent)

    async def test_query_prints_the_repair_line_and_the_result(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        await run.query("Plot the close", None)
        assert capsys.readouterr().out == (
            f"Basic check found errors, fixing the code...\n\nResponse:\n{self.ANSWER}\n\n"
            "Basic check: no errors found\n"
        )

    async def test_interactive_prints_the_repair_line_and_the_result(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        questions = iter(["Plot the close", "exit"])
        monkeypatch.setattr("builtins.input", lambda prompt: next(questions))
        await run.interactive(None)
        assert capsys.readouterr().out.endswith(
            f"Basic check found errors, fixing the code...\n\n{self.ANSWER}\n\n"
            "Basic check: no errors found\n"
        )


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


class TestLogging:
    # the entry points configure logging, so importing a module leaves it alone
    @pytest.mark.parametrize("module", ["agent", "crawler"])
    def test_import_adds_no_log_handler(self, module: str) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                f"import logging, {module}; print(logging.getLogger().handlers)",
            ],
            cwd=RUN_PY.parent,
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "OPENAI_API_KEY": "sk-dummy"},
        )
        assert result.stdout.strip() == "[]", result.stderr

    def test_check_prints_no_connection_steps(self) -> None:
        # nothing listens on port 9: check reports the error itself
        result = subprocess.run(
            [sys.executable, str(RUN_PY), "check"],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "DATABASE_URL": "postgresql://user:pw@127.0.0.1:9/db"},
        )
        assert "Error checking database" in result.stdout
        assert "Connecting to database" not in result.stderr
