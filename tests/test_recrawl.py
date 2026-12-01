"""Tests for the light re-crawl — no network calls and no database."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

import pinescript_recrawl_light as recrawl

PAGE = "## Moving averages\n\n" + "ta.ema returns the exponential moving average. " * 5


class TestContextualMode:
    async def test_stops_without_openrouter_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(recrawl, "_CONTEXTUAL_MODE", True)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        clients: list[dict] = []
        monkeypatch.setattr(recrawl, "AsyncOpenAI", lambda **kw: clients.append(kw) or MagicMock())
        monkeypatch.setattr(recrawl, "fetch_doc_urls", AsyncMock(return_value=[]))

        with pytest.raises(SystemExit) as exit_info:
            await recrawl.run_recrawl()
        assert exit_info.value.code == 1
        assert all("base_url" not in c for c in clients)

    async def test_failed_prefix_stores_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(recrawl, "_CONTEXTUAL_MODE", True)
        llm = MagicMock()
        llm.chat.completions.create = AsyncMock(side_effect=RuntimeError("401 User not found"))
        embedder = MagicMock()
        embedder.embeddings.create = AsyncMock(
            return_value=MagicMock(data=[MagicMock(embedding=[0.1, 0.2])])
        )
        pool = MagicMock(execute=AsyncMock())

        await recrawl.process_and_store(
            pool, embedder, asyncio.Semaphore(5), "https://x/a/", "Page", PAGE, llm
        )
        pool.execute.assert_not_awaited()
