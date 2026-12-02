"""Tests for the crawler — no network calls and no database."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import pinescript_crawler as crawler

URLS = [
    "https://www.tradingview.com/pine-script-docs/concepts/a/",
    "https://www.tradingview.com/pine-script-docs/concepts/b/",
]
PAGE = "## Moving averages\n\n" + "ta.ema returns the exponential moving average. " * 5
EMBEDDING = MagicMock(data=[MagicMock(embedding=[0.1, 0.2])])


def _setup_clear_crawl(monkeypatch: pytest.MonkeyPatch, fetch: AsyncMock, embed: AsyncMock):
    """Patch a two-page crawl; returns the pool's execute mock."""
    execute = AsyncMock()

    @asynccontextmanager
    async def database_connect():
        yield MagicMock(execute=execute, fetchval=AsyncMock(return_value=0))

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setattr(
        crawler, "AsyncOpenAI", lambda **kw: MagicMock(embeddings=MagicMock(create=embed))
    )
    monkeypatch.setattr(crawler, "database_connect", database_connect)
    monkeypatch.setattr(crawler, "create_schema", AsyncMock())
    monkeypatch.setattr(crawler, "run_migration", AsyncMock())
    monkeypatch.setattr(crawler, "fetch_doc_urls", AsyncMock(return_value=URLS))
    monkeypatch.setattr(crawler, "fetch_page_markdown", fetch)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    return execute


def _page(chunks: int) -> str:
    """A page whose sections each give one chunk, numbered from 0."""
    return "\n".join(f"## Part {i}\n\nText of part {i}.\n" for i in range(chunks))


def _part(text: str) -> int:
    return int(re.search(r"Part (\d+)", text).group(1))


class FakeEmbeddings:
    """Embeds each text as its part number, in reverse order; `short` leaves one out."""

    def __init__(self, fail_on: int | None = None, short: bool = False) -> None:
        self.fail_on = fail_on
        self.short = short
        self.inputs: list[list[str]] = []

    async def create(self, input: list[str], model: str) -> SimpleNamespace:
        self.inputs.append(input)
        if len(self.inputs) == self.fail_on:
            raise RuntimeError("429 rate limit")
        data = [
            SimpleNamespace(index=i, embedding=[float(_part(text))]) for i, text in enumerate(input)
        ]
        return SimpleNamespace(data=data[:0:-1] if self.short else data[::-1])


async def _store(page: str, embeddings: FakeEmbeddings, llm: MagicMock | None = None):
    """Run process_and_store; returns its result and the embedding stored for each part."""
    pool = MagicMock(execute=AsyncMock())
    stored, failed = await crawler.process_and_store(
        pool,
        SimpleNamespace(embeddings=embeddings),
        asyncio.Semaphore(5),
        "https://x/a/",
        "Page",
        page,
        llm,
    )
    rows = {_part(c.args[2]): json.loads(c.args[4]) for c in pool.execute.await_args_list}
    return stored, failed, rows


def _prompt(kwargs: dict) -> str:
    return kwargs["messages"][0]["content"]


def _reply(text: str) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class TestCodeExamples:
    @pytest.mark.parametrize("html", ["example_static.html", "example_rendered.html"])
    async def test_an_example_keeps_its_lines_in_a_fenced_block(self, html: str) -> None:
        example = (Path(__file__).parent / "fixtures" / html).read_text(encoding="utf-8")
        page = f"<main><h1>Page</h1><p>Before:</p>{example}<p>After.</p></main>"
        _, markdown = await crawler.fetch_page_markdown(AsyncMock(return_value=page), URLS[0])

        assert markdown.strip() == (
            "# Page\n\nBefore:\n\n"
            "```pine\n"
            "//@function Returns a tuple containing the sum and difference between the `val1` and "
            "`val2` values, respectively.\n"
            "sumDiff(float val1, float val2) =>\n"
            "    [val1 + val2, val1 - val2]\n"
            "```\n\nAfter."
        )

    async def test_each_example_keeps_its_place_and_its_backslashes(self) -> None:
        page = r"""<main>
            <p>First:</p><div class="pine-colorizer">a = "\1\n"</div>
            <p>Second:</p><div class="pine-colorizer">b = "\\"</div>
        </main>"""
        _, markdown = await crawler.fetch_page_markdown(AsyncMock(return_value=page), URLS[0])

        assert markdown.strip() == (
            'First:\n\n```pine\na = "\\1\\n"\n```\n\nSecond:\n\n```pine\nb = "\\\\"\n```'
        )


class TestEmbeddingBatches:
    async def test_a_page_goes_in_batches_and_each_chunk_keeps_its_embedding(self) -> None:
        embeddings = FakeEmbeddings()
        stored, failed, rows = await _store(_page(250), embeddings)

        assert [len(texts) for texts in embeddings.inputs] == [100, 100, 50]
        assert rows == {i: [float(i)] for i in range(250)}
        assert (len(stored), failed) == (250, 0)

    async def test_a_failed_batch_stores_none_of_its_chunks(self) -> None:
        stored, failed, rows = await _store(_page(250), FakeEmbeddings(fail_on=2))

        assert sorted(rows) == [*range(100), *range(200, 250)]
        assert (len(stored), failed) == (150, 100)

    async def test_a_short_response_fails_the_batch(self) -> None:
        stored, failed, rows = await _store(_page(3), FakeEmbeddings(short=True))

        assert (stored, failed, rows) == ([], 3, {})


class TestContextualMode:
    async def test_stops_without_openrouter_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        clients: list[dict] = []
        monkeypatch.setattr(crawler, "AsyncOpenAI", lambda **kw: clients.append(kw) or MagicMock())
        fetch_doc_urls = AsyncMock(return_value=[])
        monkeypatch.setattr(crawler, "fetch_doc_urls", fetch_doc_urls)

        with pytest.raises(SystemExit) as exit_info:
            await crawler.main(["--contextual"])
        assert exit_info.value.code == 1
        assert all("base_url" not in c for c in clients)
        fetch_doc_urls.assert_not_awaited()

    async def test_failed_prefix_stores_nothing(self) -> None:
        llm = MagicMock()
        llm.chat.completions.create = AsyncMock(side_effect=RuntimeError("401 User not found"))
        embedder = MagicMock()
        embedder.embeddings.create = AsyncMock(
            return_value=MagicMock(data=[MagicMock(embedding=[0.1, 0.2])])
        )
        pool = MagicMock(execute=AsyncMock())

        await crawler.process_and_store(
            pool, embedder, asyncio.Semaphore(5), "https://x/a/", "Page", PAGE, llm
        )
        pool.execute.assert_not_awaited()

    async def test_prefixes_run_five_at_a_time_and_stay_with_their_chunk(self) -> None:
        running = peak = 0

        async def create(**kwargs) -> SimpleNamespace:
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            part = int(re.search(r"chunk from this page:\nText of part (\d+)", _prompt(kwargs))[1])
            await asyncio.sleep((20 - part) / 1000)  # the first chunks answer last
            running -= 1
            return _reply(f"Prefix {part}")

        llm = MagicMock()
        llm.chat.completions.create = create
        embeddings = FakeEmbeddings()
        stored, failed, _ = await _store(_page(20), embeddings, llm)

        assert peak == 5
        assert (len(stored), failed) == (20, 0)
        [texts] = embeddings.inputs
        for i, text in enumerate(texts):
            assert f"[Context: Prefix {i}]\n\nText of part {i}." in text

    async def test_a_failed_prefix_skips_only_its_chunk(self) -> None:
        async def create(**kwargs) -> SimpleNamespace:
            if "chunk from this page:\nText of part 7." in _prompt(kwargs):
                raise RuntimeError("429 rate limit")
            return _reply("Prefix")

        llm = MagicMock()
        llm.chat.completions.create = create
        stored, failed, rows = await _store(_page(20), FakeEmbeddings(), llm)

        assert sorted(rows) == [i for i in range(20) if i != 7]
        assert (len(stored), failed) == (19, 1)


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
            await crawler.main(["--clear"])
        assert exit_info.value.code == 1
        assert all("DELETE" not in c.args[0] for c in execute.await_args_list)

    async def test_complete_crawl_deletes_the_rows_it_did_not_write(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        execute = _setup_clear_crawl(
            monkeypatch, AsyncMock(return_value=("Page", PAGE)), AsyncMock(return_value=EMBEDDING)
        )

        await crawler.main(["--clear"])
        last = execute.await_args.args
        assert "DELETE" in last[0]
        assert last[1:] == ([f"{url}#moving-averages-0" for url in URLS],)


class TestBrowser:
    def test_module_imports_without_crawl4ai(self) -> None:
        code = "import sys; sys.modules['crawl4ai'] = None; import pinescript_crawler"
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    async def test_stops_with_install_hint_without_crawl4ai(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
        monkeypatch.setitem(sys.modules, "crawl4ai", None)
        fetch_doc_urls = AsyncMock(return_value=[])
        monkeypatch.setattr(crawler, "fetch_doc_urls", fetch_doc_urls)

        with pytest.raises(SystemExit) as exit_info:
            await crawler.main(["--browser"])
        assert exit_info.value.code == 1
        assert 'pip install ".[browser]"' in caplog.text
        fetch_doc_urls.assert_not_awaited()

    @pytest.mark.parametrize(
        ("success", "status_code", "error"),
        [
            pytest.param(True, 200, None, id="page renders"),
            pytest.param(True, 403, "status 403", id="page refused"),
            pytest.param(False, None, "browser closed", id="browser error"),
        ],
    )
    async def test_fetch_returns_the_rendered_html_of_good_pages_only(
        self,
        monkeypatch: pytest.MonkeyPatch,
        success: bool,
        status_code: int | None,
        error: str | None,
    ) -> None:
        crawl4ai = pytest.importorskip("crawl4ai")

        class FakeCrawler:
            def __init__(self, config) -> None:
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc) -> None:
                pass

            async def arun(self, url: str, config) -> SimpleNamespace:
                return SimpleNamespace(
                    success=success,
                    status_code=status_code,
                    html=f"<main>{url}</main>",
                    error_message="browser closed",
                )

        monkeypatch.setattr(crawl4ai, "AsyncWebCrawler", FakeCrawler)

        async with crawler.open_fetcher(browser=True) as fetch:
            if status_code == 200:
                assert await fetch("https://x/a/") == "<main>https://x/a/</main>"
            else:
                with pytest.raises(RuntimeError, match=error):
                    await fetch("https://x/a/")
