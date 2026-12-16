"""Tracing is off without OTEL_EXPORTER_OTLP_ENDPOINT and exports a traced answer with it."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from unittest.mock import AsyncMock, patch

import pytest
from opentelemetry.exporter.otlp.proto.http import trace_exporter
from opentelemetry.sdk.metrics import export as metrics_export
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic_ai import Agent, InstrumentationSettings
from pydantic_ai.models.test import TestModel

from agent import Dependencies, pinescript_agent
from observability import setup_observability
from rag_utils import RetrievedDoc

EXTRA_MODULES = (
    "opentelemetry.exporter.otlp.proto.http.metric_exporter",
    "opentelemetry.exporter.otlp.proto.http.trace_exporter",
    "opentelemetry.sdk.metrics",
    "opentelemetry.sdk.metrics.export",
    "opentelemetry.sdk.resources",
    "opentelemetry.sdk.trace",
    "opentelemetry.sdk.trace.export",
)


@pytest.fixture(autouse=True)
def instrumentation_off() -> Iterator[None]:
    """Each test starts with no agent instrumented and puts it back that way."""
    with patch.object(Agent, "_instrument_default", False):
        yield


async def _answer() -> None:
    doc = RetrievedDoc(url="https://docs.tv/plot", title="plot()", content="Plots a line.")
    # TestModel calls the retrieve tool once, then answers in text
    with patch("agent.hybrid_retrieve", AsyncMock(return_value=[doc])):
        await pinescript_agent.run(
            "How do I plot a line?",
            deps=Dependencies(openai=AsyncMock(), pool=AsyncMock()),
            model=TestModel(),
        )


@pytest.mark.asyncio
async def test_off_without_the_endpoint_and_without_the_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    # each module setup_observability imports from the extra now fails to import
    for module in EXTRA_MODULES:
        monkeypatch.setitem(sys.modules, module, None)

    assert setup_observability() is None
    assert Agent._instrument_default is False
    await _answer()


@pytest.mark.asyncio
async def test_on_with_the_endpoint_exports_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    spans = InMemorySpanExporter()
    metrics = InMemoryMetricReader()
    monkeypatch.setattr(trace_exporter, "OTLPSpanExporter", lambda: spans)
    monkeypatch.setattr(metrics_export, "PeriodicExportingMetricReader", lambda _: metrics)

    provider = setup_observability()
    assert isinstance(Agent._instrument_default, InstrumentationSettings)
    await _answer()
    provider.force_flush()

    names = [span.name for span in spans.get_finished_spans()]
    assert "invoke_agent pinescript_agent" in names
    assert "chat test" in names
    assert "execute_tool retrieve" in names
    token_types = {
        point.attributes["gen_ai.token.type"]
        for resource in metrics.get_metrics_data().resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == "gen_ai.client.token.usage"
        for point in metric.data.data_points
    }
    assert token_types == {"input", "output"}
