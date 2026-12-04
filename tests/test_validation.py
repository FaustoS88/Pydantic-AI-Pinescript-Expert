"""Tests for the check of the Pine scripts in an answer — the model is a stub."""

from __future__ import annotations

import socket
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

import agent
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
    """The scripts sent to a stand-in for pinelint that rejects `colr`."""
    scripts: list[str] = []

    def check_source(source: str, *, offline: bool) -> SimpleNamespace:
        assert offline is True
        scripts.append(source)
        errors = [
            SimpleNamespace(
                code="PL009", line=number, message='"plot" has no argument named "colr"'
            )
            for number, line in enumerate(source.splitlines(), start=1)
            if "colr" in line
        ]
        return SimpleNamespace(errors=errors)

    monkeypatch.setattr(validation, "check_source", check_source)
    return scripts


class TestScriptErrors:
    def test_names_the_line_of_each_error(self, checked: list[str]) -> None:
        assert script_errors(GOOD) == []
        assert script_errors(BAD) == [ERROR]

    def test_checks_every_script_of_the_answer(self, checked: list[str]) -> None:
        assert script_errors(GOOD + "\n\n" + BAD) == [ERROR]
        assert len(checked) == 2

    def test_takes_the_indent_off_a_script_in_a_list(self, checked: list[str]) -> None:
        assert (
            script_errors('1. Add it:\n\n   ```pine\n   //@version=6\n   indicator("A")\n   ```')
            == []
        )
        assert checked == ['//@version=6\nindicator("A")\n']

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

    def test_nothing_is_checked_without_pinelint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(validation, "check_source", None)
        assert script_errors(BAD) is None
        assert status_line(BAD) is None


class TestStatusLine:
    def test_says_whether_the_script_passes(self, checked: list[str]) -> None:
        assert status_line(GOOD) == "Validation OK"
        assert status_line(BAD) == f"Validation still not OK: {ERROR}"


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
        self, monkeypatch: pytest.MonkeyPatch, checked: list[str]
    ) -> None:
        statuses: list[str] = []
        model, requests = stub_model(GOOD)
        result = await run(monkeypatch, model, statuses.append)
        assert (result.output, len(requests), statuses) == (GOOD, 1, [])

    async def test_a_script_that_fails_is_sent_back_with_its_errors(
        self, monkeypatch: pytest.MonkeyPatch, checked: list[str]
    ) -> None:
        statuses: list[tuple[str, int]] = []
        model, requests = stub_model(BAD, GOOD)
        result = await run(
            monkeypatch, model, lambda line: statuses.append((line, threading.get_ident()))
        )

        assert result.output == GOOD
        # from the caller's thread, the only one Streamlit can write to the page from
        assert statuses == [("Validation not OK, fixing the code...", threading.get_ident())]
        [first, second] = requests
        assert second[: len(first)] == first
        assert second[-2].parts[0].content == BAD
        assert ERROR in second[-1].parts[0].content

    async def test_a_repaired_script_that_still_fails_is_shown(
        self, monkeypatch: pytest.MonkeyPatch, checked: list[str]
    ) -> None:
        model, requests = stub_model(BAD, STILL_BAD)
        result = await run(monkeypatch, model)
        assert (result.output, len(requests)) == (STILL_BAD, 2)
        assert status_line(result.output) == f"Validation still not OK: {ERROR}"

    @pytest.mark.parametrize(
        "repair",
        [(ModelHTTPError(500, "stub", "down"),), ("", "")],
        ids=["error", "empty"],
    )
    async def test_the_first_answer_stays_when_the_repair_brings_none(
        self,
        monkeypatch: pytest.MonkeyPatch,
        checked: list[str],
        repair: tuple[str | Exception, ...],
    ) -> None:
        model, _ = stub_model(BAD, *repair)
        result = await run(monkeypatch, model)
        assert result is not None
        assert result.output == BAD

    async def test_an_empty_reply_before_the_answer_leaves_the_repair_its_turn(
        self, monkeypatch: pytest.MonkeyPatch, checked: list[str]
    ) -> None:
        model, requests = stub_model("", BAD, GOOD)
        result = await run(monkeypatch, model)
        assert (result.output, len(requests)) == (GOOD, 3)

    async def test_the_repair_gets_the_instructions_of_the_first_request(
        self, monkeypatch: pytest.MonkeyPatch, checked: list[str]
    ) -> None:
        model, requests = stub_model(BAD, GOOD)
        await run(monkeypatch, model)
        assert requests[1][-1].instructions == requests[0][-1].instructions

    async def test_the_references_of_a_repaired_answer_are_those_of_its_question(
        self, monkeypatch: pytest.MonkeyPatch, checked: list[str]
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

    async def test_nothing_changes_without_pinelint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(validation, "check_source", None)
        model, requests = stub_model(BAD)
        result = await run(monkeypatch, model)
        assert (result.output, len(requests)) == (BAD, 1)


# ---------------------------------------------------------------------------
# The real pinelint on 60 scripts of three models, 53 of which compile.
# ---------------------------------------------------------------------------


class TestPinelint:
    @pytest.fixture(autouse=True)
    def _offline(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
        pytest.importorskip("pinelint")
        lookups: list[object] = []

        def getaddrinfo(host: object, *args: object, **kwargs: object) -> None:
            lookups.append(host)
            raise OSError("no network in this test")

        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
        monkeypatch.setenv("PINELINT_CACHE_DIR", str(tmp_path))
        yield
        assert lookups == []

    def test_flags_three_of_the_scripts_that_do_not_compile_and_none_that_does(self) -> None:
        errors = {
            path.stem: script_errors(answer_with(path.read_text()))
            for path in sorted(FIXTURES.glob("*.pine"))
        }
        assert len(errors) == 60
        assert None not in errors.values()
        # gpt41_33, 38, 39 and 40 do not compile either, for reasons pinelint has no rule for
        assert {name for name, found in errors.items() if found} == {
            "gpt41_21",
            "gpt41_26",
            "gpt41_37",
        }

    def test_accepts_a_constant_before_the_declaration(self) -> None:
        script = '//@version=6\nconst string TITLE = "A"\nindicator(TITLE)\nplot(close)'
        assert script_errors(answer_with(script)) == []

    async def test_a_wrong_argument_is_repaired(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model, requests = stub_model(BAD, GOOD)
        result = await run(monkeypatch, model)
        assert (result.output, len(requests)) == (GOOD, 2)
