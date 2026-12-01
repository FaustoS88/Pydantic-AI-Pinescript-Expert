"""Tests for the Streamlit UI — the agent and the database are mocked."""

from __future__ import annotations

import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic_ai.messages import ModelRequest, ToolReturnPart
from streamlit.testing.v1 import AppTest

import agent
import db


def test_example_button_gets_an_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A copy keeps chat_history.pkl out of the repo
    shutil.copy(Path(__file__).resolve().parent.parent / "streamlit_ui.py", tmp_path)

    @asynccontextmanager
    async def database_connect():
        yield MagicMock(fetchval=AsyncMock(return_value=1))

    # the reference count comes from the URLs the retrieve tool returned, not from the model
    answer = MagicMock(output="Use ta.rsi().")
    tool_return = ToolReturnPart(
        tool_name="retrieve",
        content="docs",
        tool_call_id="1",
        metadata=["https://docs.tv/a", "https://docs.tv/b"],
    )
    answer.new_messages.return_value = [ModelRequest(parts=[tool_return])]
    run_agent = AsyncMock(return_value=answer)
    monkeypatch.setattr(db, "database_connect", database_connect)
    monkeypatch.setattr(agent, "run_agent", run_agent)
    monkeypatch.setattr(db, "validate_schema", AsyncMock(return_value=True))

    app = AppTest.from_file(str(tmp_path / "streamlit_ui.py")).run()
    next(b for b in app.sidebar.button if "RSI" in b.label).click().run()

    run_agent.assert_awaited_once_with("How to calculate RSI in Pine Script?", message_history=None)
    assert app.session_state["messages"] == [
        {"role": "user", "content": "How to calculate RSI in Pine Script?"},
        {"role": "assistant", "content": "Use ta.rsi().", "snippets": 2},
    ]
