"""Tests for the Streamlit UI — the agent and the database are mocked."""

from __future__ import annotations

import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock

import pytest
from pydantic_ai.messages import ModelRequest, ToolReturnPart
from pydantic_ai.models.test import TestModel
from streamlit.testing.v1 import AppTest

import agent
import db
import validation


@asynccontextmanager
async def database_connect():
    yield MagicMock(fetchval=AsyncMock(return_value=1))


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    # A copy keeps chat_history.pkl out of the repo
    shutil.copy(Path(__file__).resolve().parent.parent / "streamlit_ui.py", tmp_path)
    monkeypatch.setattr(db, "database_connect", database_connect)
    monkeypatch.setattr(db, "validate_schema", AsyncMock(return_value=True))
    return AppTest.from_file(str(tmp_path / "streamlit_ui.py"))


def test_example_button_gets_an_answer(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    # the reference count comes from the URLs the retrieve tool returned, not from the model
    answer = MagicMock(output="Use ta.rsi().")
    tool_return = ToolReturnPart(
        tool_name="retrieve",
        content="docs",
        tool_call_id="1",
        metadata=["https://docs.tv/a", "https://docs.tv/b"],
    )
    answer.all_messages.return_value = [ModelRequest(parts=[tool_return])]
    run_agent = AsyncMock(return_value=answer)
    monkeypatch.setattr(agent, "run_agent", run_agent)

    app.run()
    next(b for b in app.sidebar.button if "RSI" in b.label).click().run()

    run_agent.assert_awaited_once_with(
        "How to calculate RSI in Pine Script?", message_history=None, on_status=ANY
    )
    assert app.session_state["messages"] == [
        {"role": "user", "content": "How to calculate RSI in Pine Script?"},
        {"role": "assistant", "content": "Use ta.rsi().", "snippets": 2, "validation": None},
    ]
    assert [caption.value for caption in app.caption] == ["Retrieved 2 document references"]


def test_a_failed_search_shows_an_error(
    app: AppTest, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(agent, "database_connect", database_connect)
    # TestModel calls the retrieve tool, whose search fails
    monkeypatch.setattr(agent, "resolve_model", lambda preset: TestModel())
    monkeypatch.setattr(agent, "hybrid_retrieve", AsyncMock(side_effect=Exception("invalid key")))

    app.run()
    next(b for b in app.sidebar.button if "RSI" in b.label).click().run()

    assert app.session_state["messages"][-1]["content"] == (
        "Error: no response from the agent (details in the terminal log)"
    )
    assert "Error running agent: invalid key" in caplog.text


def test_shows_whether_the_script_passes(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    script = '```pine\n//@version=6\nindicator("A")\n```'
    captions = ["Retrieved 0 document references", "Validation OK"]

    async def run_agent(question: str, *, message_history, on_status) -> MagicMock:
        on_status("Validation not OK, fixing the code...")
        return MagicMock(output=script)

    monkeypatch.setattr(agent, "run_agent", run_agent)
    monkeypatch.setattr(
        validation, "check_source", lambda source, offline: SimpleNamespace(errors=[])
    )

    app.run().chat_input[0].set_value("Plot the close").run()
    assert not app.exception
    assert [message.value for message in app.chat_message[1].markdown] == [script]
    assert [caption.value for caption in app.caption] == captions
    # the line stays under the answer when the page is drawn again
    assert [caption.value for caption in app.run().caption] == captions
