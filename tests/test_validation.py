"""Tests for the check of the Pine scripts in an answer — the model is a stub."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

import agent
import pinescript_expert.pine_rules as pine_rules
import validation
from validation import script_errors, status_line

FIXTURES = Path(__file__).parent / "fixtures" / "pine_check"


def answer_with(script: str) -> str:
    return f"Here it is.\n\n```pine\n{script}\n```\n\nIt plots the close."


GOOD = answer_with('//@version=6\nindicator("Good")\nplot(close)')
BAD = answer_with('//@version=6\nindicator("Bad")\nplot(close, colr=color.red)')
STILL_BAD = answer_with('//@version=6\nindicator("Still bad")\nplot(close, colr=color.blue)')
ERROR = 'line 3: "plot" has no argument named "colr"'


@pytest.fixture
def checked(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The scripts sent to the offline rules."""
    scripts: list[str] = []

    def check(source: str) -> list[pine_rules.Finding]:
        scripts.append(source)
        return pine_rules.check(source)

    monkeypatch.setattr(validation, "check", check)
    return scripts


class TestScriptErrors:
    def test_names_the_line_of_each_error(self) -> None:
        assert script_errors(GOOD) == []
        assert script_errors(BAD) == [ERROR]

    def test_a_study_declaration_is_checked(self) -> None:
        answer = answer_with('//@version=6\nstudy("A")\nplot(close)')
        assert script_errors(answer) == [
            "line 2: study() is not a Pine Script v6 function; use indicator()"
        ]

    def test_checks_every_script_of_the_answer(self, checked: list[str]) -> None:
        assert script_errors(GOOD + "\n\n" + BAD) == [ERROR]
        assert len(checked) == 2

    def test_takes_the_indent_off_a_script_in_a_list(self, checked: list[str]) -> None:
        assert (
            script_errors('1. Add it:\n\n   ```pine\n   //@version=6\n   indicator("A")\n   ```')
            == []
        )
        assert checked == ['//@version=6\nindicator("A")\n']

    def test_backticks_inside_a_string_stay_in_the_script(self) -> None:
        script = '//@version=6\nindicator("A")\nplot(close, title="```")'
        assert script_errors(answer_with(script)) == []

    def test_many_unclosed_fences_take_less_than_a_second(self) -> None:
        answer = "```pine\n" * 10_000
        started = time.perf_counter()
        assert script_errors(answer) is None
        assert time.perf_counter() - started < 1

    def test_many_blank_lines_in_snippets_take_less_than_a_second(self) -> None:
        blanks = "\n" * 56_000
        answer = answer_with(blanks) + "\n" + answer_with("//@version=6\n" + blanks)
        started = time.perf_counter()
        assert script_errors(answer) is None
        assert time.perf_counter() - started < 1

    @pytest.mark.parametrize(
        "answer",
        [
            "Use `ta.rsi()`.",
            "```pine\nplot(close, colr=color.red)\n```",
            "```pine\n//@version=6\nplot(close, colr=color.red)\n```",
            '```pine\nindicator("A", colr=1)\n```',
            '```pine\n//@version=5\nindicator("A", colr=1)\n```',
        ],
        ids=["no code", "snippet", "version only", "declaration only", "v5 script"],
    )
    def test_leaves_anything_but_a_whole_v6_script_alone(
        self, checked: list[str], answer: str
    ) -> None:
        assert script_errors(answer) is None
        assert status_line(answer) is None
        assert checked == []


class TestStatusLine:
    def test_says_whether_the_script_passes(self) -> None:
        assert status_line(GOOD) == "Basic check: no errors found"
        assert status_line(BAD) == f"Basic check still finds errors: {ERROR}"


# ---------------------------------------------------------------------------
# The repair: a second run that gets the first answer and its errors.
# ---------------------------------------------------------------------------


async def run(
    monkeypatch: pytest.MonkeyPatch,
    model: FunctionModel,
    on_status: Callable[[str], None] | None = None,
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    monkeypatch.setattr(agent, "database_connect", MagicMock())
    monkeypatch.setattr(agent, "resolve_model", lambda preset: model)
    return await agent.run_agent("Plot the close", on_status=on_status)


def stub_model(*answers: str | Exception) -> tuple[FunctionModel, list[list[ModelMessage]]]:
    """A model that gives these answers in order ("" is an empty reply), and its requests."""
    requests: list[list[ModelMessage]] = []

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests.append(list(messages))
        answer = answers[len(requests) - 1]
        if isinstance(answer, Exception):
            raise answer
        return ModelResponse(parts=[TextPart(answer)] if answer else [])

    return FunctionModel(reply), requests


class TestRepair:
    async def test_a_script_that_passes_costs_no_second_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        statuses: list[str] = []
        model, requests = stub_model(GOOD)
        result = await run(monkeypatch, model, statuses.append)
        assert (result.output, len(requests), statuses) == (GOOD, 1, [])

    async def test_a_script_that_fails_is_sent_back_with_its_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        statuses: list[tuple[str, int]] = []
        model, requests = stub_model(BAD, GOOD)
        result = await run(
            monkeypatch, model, lambda line: statuses.append((line, threading.get_ident()))
        )

        assert result.output == GOOD
        # from the caller's thread, the only one Streamlit can write to the page from
        assert statuses == [("Basic check found errors, fixing the code...", threading.get_ident())]
        [first, second] = requests
        assert second[: len(first)] == first
        assert second[-2].parts[0].content == BAD
        assert ERROR in second[-1].parts[0].content

    async def test_a_repaired_script_that_still_fails_is_shown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model, requests = stub_model(BAD, STILL_BAD)
        result = await run(monkeypatch, model)
        assert (result.output, len(requests)) == (STILL_BAD, 2)
        assert status_line(result.output) == f"Basic check still finds errors: {ERROR}"

    @pytest.mark.parametrize(
        "repair",
        [(ModelHTTPError(500, "stub", "down"),), ("", ""), ("   ",), ("Use color= instead.",)],
        ids=["error", "empty", "blank", "no script"],
    )
    async def test_the_first_answer_stays_when_the_repair_brings_no_script(
        self,
        monkeypatch: pytest.MonkeyPatch,
        repair: tuple[str | Exception, ...],
    ) -> None:
        model, _ = stub_model(BAD, *repair)
        result = await run(monkeypatch, model)
        assert result is not None
        assert result.output == BAD

    async def test_an_empty_reply_before_the_answer_does_not_use_up_the_repair(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model, requests = stub_model("", BAD, GOOD)
        result = await run(monkeypatch, model)
        assert (result.output, len(requests)) == (GOOD, 3)

    async def test_the_repair_gets_the_instructions_of_the_first_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model, requests = stub_model(BAD, GOOD)
        await run(monkeypatch, model)
        assert requests[0][-1].instructions
        assert requests[1][-1].instructions == requests[0][-1].instructions

    async def test_the_references_of_a_repaired_answer_are_those_of_its_question(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def search(**kwargs: object) -> list[SimpleNamespace]:
            return [SimpleNamespace(title="t", url="https://docs.tv/a", content="c")]

        monkeypatch.setattr(agent, "hybrid_retrieve", search)
        calls = iter([[ToolCallPart("retrieve", {"search_query": "q"})], [BAD], [GOOD]])

        def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            parts = next(calls)
            return ModelResponse(parts=[TextPart(p) if isinstance(p, str) else p for p in parts])

        result = await run(monkeypatch, FunctionModel(reply))
        assert result.output == GOOD
        assert agent.references(result) == 1


# ---------------------------------------------------------------------------
# The offline rules on 60 scripts of three models, 53 of which compile.
# ---------------------------------------------------------------------------


class TestOfflineRules:
    @pytest.fixture(autouse=True)
    def _offline(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        lookups: list[object] = []

        def getaddrinfo(host: object, *args: object, **kwargs: object) -> None:
            lookups.append(host)
            raise OSError("no network in this test")

        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
        yield
        assert lookups == []

    def test_flags_three_of_the_scripts_that_do_not_compile_and_none_that_does(self) -> None:
        errors = {
            path.stem: script_errors(answer_with(path.read_text()))
            for path in sorted(FIXTURES.glob("*.pine"))
        }
        assert len(errors) == 60
        assert None not in errors.values()
        # gpt41_33, 38, 39 and 40 do not compile either, for reasons no offline rule covers
        assert {name for name, found in errors.items() if found} == {
            "gpt41_21",
            "gpt41_26",
            "gpt41_37",
        }
