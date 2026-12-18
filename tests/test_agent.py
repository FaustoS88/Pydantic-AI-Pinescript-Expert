"""Tests for the RAG retrieve tool — mocked retrieval pipeline, no container needed."""

from __future__ import annotations

import inspect
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.models.test import TestModel

from agent import (
    EXPERT_INSTRUCTIONS,
    Dependencies,
    pinescript_agent,
    pinescript_rag,
    references,
    resolve_model,
    retrieve,
    run_agent,
)
from pinescript_expert.config import DEFAULT_MODEL, MODEL_PRESETS, OPENROUTER_DEFAULT_MODEL
from pinescript_expert.rag_utils import RetrievedDoc, hybrid_retrieve
from tests.ragas_eval import generate_answer

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_deps():
    """Build a Dependencies object with mocked OpenAI client and asyncpg pool."""
    return Dependencies(openai=AsyncMock(), pool=AsyncMock())


def _make_ctx(deps):
    """Build a minimal RunContext-like object for the retrieve tool."""
    ctx = MagicMock()
    ctx.deps = deps
    return ctx


def _doc(url: str, title: str, content: str) -> RetrievedDoc:
    return RetrievedDoc(url=url, title=title, content=content)


# ---------------------------------------------------------------------------
# retrieve() tool tests
#
# retrieve() delegates the whole vector + full-text (cosine > threshold) → RRF → MMR
# pipeline to rag_utils.hybrid_retrieve (covered in test_rag_improvements), so these tests
# patch it and assert the tool's own contract: the arguments it passes, formatting,
# the empty case, and a search that fails.
# ---------------------------------------------------------------------------


class TestRetrieveTool:
    @pytest.mark.asyncio
    async def test_returns_formatted_docs(self) -> None:
        docs = [
            _doc("https://docs.tv/plot", "plot()", "Plots a line on the chart."),
            _doc("https://docs.tv/hline", "hline()", "Draws a horizontal line."),
        ]
        ctx = _make_ctx(_make_deps())

        with patch("agent.hybrid_retrieve", AsyncMock(return_value=docs)):
            tool_return = await retrieve(ctx, "how to plot a line")
        result = tool_return.return_value

        assert "plot()" in result
        assert "hline()" in result
        assert "Plots a line" in result
        assert "https://docs.tv/hline" in result
        assert tool_return.metadata == ["https://docs.tv/plot", "https://docs.tv/hline"]

    @pytest.mark.asyncio
    async def test_returns_message_when_no_docs(self) -> None:
        ctx = _make_ctx(_make_deps())

        with patch("agent.hybrid_retrieve", AsyncMock(return_value=[])):
            result = (await retrieve(ctx, "nonexistent topic")).return_value

        assert "No relevant documentation found" in result

    @pytest.mark.asyncio
    async def test_passes_deps_and_query_to_pipeline(self) -> None:
        deps = _make_deps()
        ctx = _make_ctx(deps)
        fake_retrieve = AsyncMock(return_value=[])

        with patch("agent.hybrid_retrieve", fake_retrieve):
            await retrieve(ctx, "indicator question")

        # the settings are the defaults of hybrid_retrieve, so the tool passes none
        fake_retrieve.assert_called_once_with(
            pool=deps.pool, openai_client=deps.openai, query="indicator question"
        )
        # The patch accepts any keyword, so check them against the real signature.
        inspect.signature(hybrid_retrieve).bind(**fake_retrieve.call_args.kwargs)

    @pytest.mark.asyncio
    async def test_a_failed_search_raises(self) -> None:
        ctx = _make_ctx(_make_deps())

        with (
            patch("agent.hybrid_retrieve", AsyncMock(side_effect=Exception("connection refused"))),
            pytest.raises(Exception, match="connection refused"),
        ):
            await retrieve(ctx, "test")

    @pytest.mark.asyncio
    async def test_single_doc_formatting(self) -> None:
        docs = [_doc("https://docs.tv/var", "Variables", "Use var to declare.")]
        ctx = _make_ctx(_make_deps())

        with patch("agent.hybrid_retrieve", AsyncMock(return_value=docs)):
            result = (await retrieve(ctx, "variables")).return_value

        assert "# Variables" in result
        assert "https://docs.tv/var" in result
        assert "Use var to declare." in result


# ---------------------------------------------------------------------------
# references() — counts the chunks the retrieve tool returned for the last question.
# ---------------------------------------------------------------------------


class TestReferences:
    @pytest.mark.asyncio
    async def test_counts_the_chunks_the_retrieve_tool_returned(self) -> None:
        docs = [
            _doc("https://docs.tv/plot", "plot()", "Plots a line on the chart."),
            _doc("https://docs.tv/hline", "hline()", "Draws a horizontal line."),
        ]

        # TestModel calls the retrieve tool once, then answers in text
        with patch("agent.hybrid_retrieve", AsyncMock(return_value=docs)):
            result = await pinescript_agent.run(
                "How do I plot a line?", deps=_make_deps(), model=TestModel()
            )

        assert references(result) == 2

    def test_counts_a_chunk_returned_twice_once(self) -> None:
        def tool_return(*urls: str) -> ToolReturnPart:
            return ToolReturnPart(tool_name="retrieve", content="docs", metadata=list(urls))

        result = MagicMock()
        result.all_messages.return_value = [
            ModelRequest(parts=[tool_return("https://docs.tv/a", "https://docs.tv/b")]),
            ModelRequest(parts=[tool_return("https://docs.tv/b")]),
        ]

        assert references(result) == 2

    def test_leaves_out_the_chunks_of_an_earlier_question(self) -> None:
        def tool_return(url: str) -> ToolReturnPart:
            return ToolReturnPart(tool_name="retrieve", content="docs", metadata=[url])

        result = MagicMock()
        result.all_messages.return_value = [
            ModelRequest(parts=[UserPromptPart(content="How do I plot a line?")]),
            ModelRequest(parts=[tool_return("https://docs.tv/a")]),
            ModelRequest(parts=[UserPromptPart(content="And an area?")]),
            ModelRequest(parts=[tool_return("https://docs.tv/b")]),
        ]

        assert references(result) == 1


# ---------------------------------------------------------------------------
# run_agent() — a whole run, with TestModel and a fake search.
# ---------------------------------------------------------------------------


class TestRunAgent:
    async def test_answers_from_the_retrieved_docs(self) -> None:
        doc = _doc("https://docs.tv/plot", "plot()", "Plots a line on the chart.")

        # TestModel calls the retrieve tool once, then answers with what the tool returned
        with (
            patch("agent.resolve_model", return_value=TestModel()),
            patch("agent.database_connect"),
            patch("agent.hybrid_retrieve", AsyncMock(return_value=[doc])) as search,
        ):
            result = await run_agent("How do I plot a line?")

        search.assert_awaited_once()
        assert "Plots a line on the chart." in result.output
        assert references(result) == 1


# ---------------------------------------------------------------------------
# Agent wiring — the tool is registered on the Capability, and the output is text.
# ---------------------------------------------------------------------------


class TestAgentWiring:
    def test_capability_registers_retrieve_tool(self) -> None:
        assert "retrieve" in pinescript_rag.get_toolset().tools

    def test_agent_output_type(self) -> None:
        assert pinescript_agent.output_type is str

    async def test_agent_is_told_to_retrieve(self) -> None:
        result = await pinescript_agent.run("Hi", deps=_make_deps(), model=TestModel(call_tools=[]))

        assert result.all_messages()[0].instructions == (
            f"{EXPERT_INSTRUCTIONS}\n\n"
            "ALWAYS call the retrieve tool before answering any Pine Script question."
        )


# ---------------------------------------------------------------------------
# Model routing — resolve_model() reads OPENROUTER_API_KEY at call time.
# ---------------------------------------------------------------------------


class TestResolveModel:
    def test_returns_none_without_openrouter_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        assert resolve_model() is None

    def test_placeholder_key_counts_as_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "your_openrouter_api_key_here")
        assert resolve_model() is None

    def test_uses_openrouter_default_with_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        model = resolve_model()
        assert model is not None
        assert model.model_name == OPENROUTER_DEFAULT_MODEL

    def test_known_preset_resolves_to_preset_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        model = resolve_model("flash")
        assert model is not None
        assert model.model_name == MODEL_PRESETS["flash"]

    def test_raw_model_id_passes_through(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        model = resolve_model("vendor/some-raw-model")
        assert model is not None
        assert model.model_name == "vendor/some-raw-model"

    def test_preset_without_key_falls_back_to_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        assert resolve_model("flash") is None


# ---------------------------------------------------------------------------
# Requests — the model, the effort and the token limit reach the provider.
# ---------------------------------------------------------------------------


@pytest.fixture
def sent_bodies(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict]]:
    """The bodies sent to a local server that stands in for the providers and answers 400."""
    bodies: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            bodies.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            self.send_response(400)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    monkeypatch.setattr("agent.OPENROUTER_BASE_URL", url)
    yield bodies
    server.shutdown()
    server.server_close()


class TestRequests:
    @pytest.mark.parametrize(
        ("preset", "model"),
        [
            (None, "openai/gpt-6-luna"),
            ("astra", "openai/gpt-6.3-astra"),
            ("opus", "anthropic/claude-opus-5.5"),
            ("flash", "google/gemini-3.8-flash"),
        ],
    )
    async def test_openrouter_gets_low_effort_and_4000_tokens(
        self,
        monkeypatch: pytest.MonkeyPatch,
        sent_bodies: list[dict],
        preset: str | None,
        model: str,
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        with patch("agent.database_connect"):
            await run_agent("How do I plot an SMA?", preset=preset)

        [body] = sent_bodies
        assert body["model"] == model
        assert body["reasoning"]["effort"] == "low"
        assert body.get("max_tokens", body.get("max_completion_tokens")) == 4000
        assert "temperature" not in body

    async def test_openai_gets_low_effort_and_4000_tokens(self, sent_bodies: list[dict]) -> None:
        with pytest.raises(ModelHTTPError):
            await pinescript_agent.run(
                "How do I plot an SMA?", deps=_make_deps(), model=DEFAULT_MODEL
            )

        [body] = sent_bodies
        assert body["model"] == "gpt-6-luna"
        assert body["reasoning"]["effort"] == "low"
        assert body["max_output_tokens"] == 4000
        assert "temperature" not in body


# ---------------------------------------------------------------------------
# RAGAS evaluation — the answers come from the agent's instructions and settings.
# ---------------------------------------------------------------------------


class TestRagasAnswers:
    async def test_answers_use_the_agents_instructions_and_settings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bodies: list[dict] = []

        def reply(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]})

        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            answer = await generate_answer("How do I plot an SMA?", ["chunk"], client)

        assert answer == "answer"
        [body] = bodies
        assert body["model"] == OPENROUTER_DEFAULT_MODEL
        assert body["messages"][0] == {"role": "system", "content": EXPERT_INSTRUCTIONS}
        assert "retrieve tool" not in EXPERT_INSTRUCTIONS
        assert body["reasoning"] == {"effort": "low"}
        assert body["max_tokens"] == 4000
        assert "temperature" not in body
