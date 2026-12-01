"""Tests for the light re-crawl — no network calls and no database."""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest

import pinescript_recrawl_light as recrawl

URLS = [
    "https://www.tradingview.com/pine-script-docs/concepts/a/",
    "https://www.tradingview.com/pine-script-docs/concepts/b/",
]
PAGE = "## Moving averages\n\n" + "ta.ema returns the exponential moving average. " * 5
EMBEDDING = MagicMock(data=[MagicMock(embedding=[0.1, 0.2])])


def _setup_clear_crawl(monkeypatch: pytest.MonkeyPatch, fetch: AsyncMock, embed: AsyncMock):
    """Patch a two-page run of the script with --clear; returns the pool's execute mock."""
    execute = AsyncMock()

    @asynccontextmanager
    async def database_connect(create_db: bool = False):
        yield MagicMock(execute=execute, fetchval=AsyncMock(return_value=0))

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setattr(sys, "argv", ["pinescript_recrawl_light.py", "--clear"])
    monkeypatch.setattr(
        recrawl, "AsyncOpenAI", lambda **kw: MagicMock(embeddings=MagicMock(create=embed))
    )
    monkeypatch.setattr(recrawl, "database_connect", database_connect)
    monkeypatch.setattr(recrawl, "create_schema", AsyncMock())
    monkeypatch.setattr(recrawl, "run_migration", AsyncMock())
    monkeypatch.setattr(recrawl, "fetch_doc_urls", AsyncMock(return_value=URLS))
    monkeypatch.setattr(recrawl, "fetch_page_markdown", fetch)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    return execute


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


class TestClear:
    @pytest.mark.parametrize(
        ("fetch", "embed"),
        [
            pytest.param(
                AsyncMock(side_effect=[("Page", PAGE), RuntimeError("403 Forbidden")]),
                AsyncMock(return_value=EMBEDDING),
                id="page fails",
            ),
            pytest.param(
                AsyncMock(side_effect=[("Page", PAGE), ("Page", "Too many requests")]),
                AsyncMock(return_value=EMBEDDING),
                id="page too short",
            ),
            pytest.param(
                AsyncMock(side_effect=[("Page", PAGE), ("Page", "# Title\n" + " " * 60)]),
                AsyncMock(return_value=EMBEDDING),
                id="page without chunks",
            ),
            pytest.param(
                AsyncMock(return_value=("Page", PAGE)),
                AsyncMock(side_effect=RuntimeError("429 no credits")),
                id="embeddings fail",
            ),
        ],
    )
    async def test_failed_crawl_deletes_nothing_and_exits_1(
        self, monkeypatch: pytest.MonkeyPatch, fetch: AsyncMock, embed: AsyncMock
    ) -> None:
        execute = _setup_clear_crawl(monkeypatch, fetch, embed)

        with pytest.raises(SystemExit) as exit_info:
            await recrawl.main()
        assert exit_info.value.code == 1
        assert all("DELETE" not in c.args[0] for c in execute.await_args_list)

    async def test_complete_crawl_deletes_the_rows_it_did_not_write(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        execute = _setup_clear_crawl(
            monkeypatch, AsyncMock(return_value=("Page", PAGE)), AsyncMock(return_value=EMBEDDING)
        )

        await recrawl.main()
        last = execute.await_args.args
        assert "DELETE" in last[0]
        assert last[1:] == ([f"{url}#moving-averages-0" for url in URLS],)
