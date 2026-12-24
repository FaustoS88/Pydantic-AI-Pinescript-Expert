"""Tracing is off without an OTLP endpoint and can target one or two destinations."""

from __future__ import annotations

import os
import socket
import sys
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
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
from pinescript_expert.rag_utils import RetrievedDoc

EXTRA_MODULES = (
    "opentelemetry.exporter.otlp.proto.http._common",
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


def _span_payloads(exporter: InMemorySpanExporter) -> list[str]:
    return sorted(span.to_json(indent=None) for span in exporter.get_finished_spans())


def _span_names(exporter: InMemorySpanExporter) -> set[str]:
    return {span.name for span in exporter.get_finished_spans()}


def _token_types(metrics: InMemoryMetricReader) -> set[str]:
    return {
        point.attributes["gen_ai.token.type"]
        for resource in metrics.get_metrics_data().resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == "gen_ai.client.token.usage"
        for point in metric.data.data_points
    }


@pytest.fixture
def local_trace_destination() -> Iterator[tuple[str, list[dict[str, str]]]]:
    received: list[dict[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            received.append({key.lower(): value for key, value in self.headers.items()})
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/traces", received
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def unreachable_trace_endpoint() -> Iterator[str]:
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        yield f"http://127.0.0.1:{reserved.getsockname()[1]}/v1/traces"


@pytest.mark.asyncio
async def test_off_without_the_endpoint_and_without_the_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("OBSERVABILITY_OTLP_TRACES_ENDPOINT", raising=False)
    monkeypatch.delenv("OBSERVABILITY_OTLP_TRACES_HEADERS", raising=False)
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
    exporter_calls: list[object] = []

    def make_span_exporter() -> InMemorySpanExporter:
        exporter_calls.append(None)
        return spans

    monkeypatch.setattr(trace_exporter, "OTLPSpanExporter", make_span_exporter)
    monkeypatch.setattr(metrics_export, "PeriodicExportingMetricReader", lambda _: metrics)

    provider = setup_observability()
    assert isinstance(Agent._instrument_default, InstrumentationSettings)
    await _answer()
    provider.force_flush()

    assert exporter_calls == [None]
    names = [span.name for span in spans.get_finished_spans()]
    assert "invoke_agent pinescript_agent" in names
    assert "chat test" in names
    assert "execute_tool retrieve" in names
    assert _token_types(metrics) == {"input", "output"}


@pytest.mark.asyncio
async def test_only_the_trace_endpoint_exports_the_answer_without_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "OBSERVABILITY_OTLP_TRACES_ENDPOINT", "https://traces.example.test/v1/traces"
    )
    spans = InMemorySpanExporter()
    calls: list[dict[str, object]] = []

    def make_span_exporter(**kwargs: object) -> InMemorySpanExporter:
        calls.append(kwargs)
        return spans

    metric_readers: list[object] = []

    def make_metric_reader(exporter: object) -> InMemoryMetricReader:
        metric_readers.append(exporter)
        return InMemoryMetricReader()

    monkeypatch.setattr(trace_exporter, "OTLPSpanExporter", make_span_exporter)
    monkeypatch.setattr(metrics_export, "PeriodicExportingMetricReader", make_metric_reader)

    provider = setup_observability()
    assert provider is not None
    await _answer()
    provider.force_flush()

    names = _span_names(spans)
    assert "invoke_agent pinescript_agent" in names
    assert "chat test" in names
    assert "execute_tool retrieve" in names
    assert calls == [
        {
            "endpoint": "https://traces.example.test/v1/traces",
            "headers": {},
        }
    ]
    assert metric_readers == []
    provider.shutdown()


@pytest.mark.asyncio
async def test_both_endpoints_receive_the_same_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    standard_endpoint = "http://localhost:4318"
    extra_endpoint = "https://traces.example.test/v1/traces"
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", standard_endpoint)
    monkeypatch.setenv("OBSERVABILITY_OTLP_TRACES_ENDPOINT", extra_endpoint)
    monkeypatch.setenv(
        "OBSERVABILITY_OTLP_TRACES_HEADERS",
        "Authorization=Bearer trace-token,langfuse-project-id=project-id",
    )
    created: list[tuple[InMemorySpanExporter, dict[str, object]]] = []

    def make_span_exporter(**kwargs: object) -> InMemorySpanExporter:
        exporter = InMemorySpanExporter()
        created.append((exporter, kwargs))
        return exporter

    monkeypatch.setattr(trace_exporter, "OTLPSpanExporter", make_span_exporter)
    metrics = InMemoryMetricReader()
    monkeypatch.setattr(metrics_export, "PeriodicExportingMetricReader", lambda _: metrics)

    provider = setup_observability()
    assert provider is not None
    await _answer()
    provider.force_flush()

    assert len(created) == 2
    standard, standard_kwargs = created[0]
    extra, extra_kwargs = created[1]
    assert standard_kwargs == {}
    assert extra_kwargs == {
        "endpoint": extra_endpoint,
        "headers": {
            "authorization": "Bearer trace-token",
            "langfuse-project-id": "project-id",
        },
    }
    assert _span_payloads(standard) == _span_payloads(extra)
    names = _span_names(standard)
    assert "invoke_agent pinescript_agent" in names
    assert "chat test" in names
    assert "execute_tool retrieve" in names
    assert len({span.context.trace_id for span in standard.get_finished_spans()}) == 1
    assert _token_types(metrics) == {"input", "output"}
    provider.shutdown()


@pytest.mark.asyncio
async def test_extra_headers_are_not_mixed_with_the_standard_otlp_headers(
    monkeypatch: pytest.MonkeyPatch,
    local_trace_destination: tuple[str, list[dict[str, str]]],
) -> None:
    endpoint, received = local_trace_destination
    monkeypatch.setenv("OBSERVABILITY_OTLP_TRACES_ENDPOINT", endpoint)
    monkeypatch.setenv(
        "OBSERVABILITY_OTLP_TRACES_HEADERS",
        "Authorization=Bearer trace-token,langfuse-project-id=project-id",
    )
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Bearer standard-token")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "x-standard=yes")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    provider = setup_observability()
    assert provider is not None
    assert os.environ["OTEL_EXPORTER_OTLP_HEADERS"] == "Authorization=Bearer standard-token"
    assert os.environ["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] == "x-standard=yes"
    await _answer()
    provider.force_flush()

    assert len(received) == 1
    assert received[0]["authorization"] == "Bearer trace-token"
    assert received[0]["langfuse-project-id"] == "project-id"
    assert "x-standard" not in received[0]
    provider.shutdown()


@pytest.mark.asyncio
async def test_extra_headers_are_optional_and_do_not_fall_back_to_standard_headers(
    monkeypatch: pytest.MonkeyPatch,
    local_trace_destination: tuple[str, list[dict[str, str]]],
) -> None:
    endpoint, received = local_trace_destination
    monkeypatch.setenv("OBSERVABILITY_OTLP_TRACES_ENDPOINT", endpoint)
    monkeypatch.delenv("OBSERVABILITY_OTLP_TRACES_HEADERS", raising=False)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Bearer standard-token")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "x-standard=yes")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    provider = setup_observability()
    assert provider is not None
    await _answer()
    provider.force_flush()

    assert len(received) == 1
    assert "authorization" not in received[0]
    assert "x-standard" not in received[0]
    provider.shutdown()


@pytest.mark.asyncio
async def test_standard_headers_still_reach_the_first_exporter_with_both_endpoints(
    monkeypatch: pytest.MonkeyPatch,
    local_trace_destination: tuple[str, list[dict[str, str]]],
) -> None:
    endpoint, received = local_trace_destination
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", endpoint.removesuffix("/v1/traces"))
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Bearer standard-token")
    monkeypatch.setenv("OBSERVABILITY_OTLP_TRACES_ENDPOINT", endpoint)
    monkeypatch.setenv(
        "OBSERVABILITY_OTLP_TRACES_HEADERS",
        "Authorization=Bearer trace-token,langfuse-project-id=project-id",
    )
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setattr(
        metrics_export, "PeriodicExportingMetricReader", lambda _: InMemoryMetricReader()
    )

    provider = setup_observability()
    assert provider is not None
    await _answer()
    provider.force_flush()

    assert len(received) == 2
    by_authorization = {headers["authorization"]: headers for headers in received}
    assert set(by_authorization) == {"Bearer standard-token", "Bearer trace-token"}
    assert "langfuse-project-id" not in by_authorization["Bearer standard-token"]
    assert by_authorization["Bearer trace-token"]["langfuse-project-id"] == "project-id"
    provider.shutdown()


@pytest.mark.asyncio
async def test_an_invalid_trace_endpoint_does_not_stop_the_answer_or_the_standard_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    monkeypatch.setenv("OBSERVABILITY_OTLP_TRACES_ENDPOINT", "not-a-url")
    real_span_exporter = trace_exporter.OTLPSpanExporter
    standard = InMemorySpanExporter()
    export_attempts: list[int] = []

    class RecordingSpanExporter(real_span_exporter):
        def export(self, spans: list[object]) -> object:
            export_attempts.append(len(spans))
            return super().export(spans)

    def make_span_exporter(**kwargs: object) -> object:
        if kwargs.get("endpoint") == "not-a-url":
            return RecordingSpanExporter(**kwargs)
        return standard

    monkeypatch.setattr(trace_exporter, "OTLPSpanExporter", make_span_exporter)
    monkeypatch.setattr(
        metrics_export, "PeriodicExportingMetricReader", lambda _: InMemoryMetricReader()
    )

    provider = setup_observability()
    assert provider is not None
    await _answer()
    provider.force_flush()

    names = _span_names(standard)
    assert "invoke_agent pinescript_agent" in names
    assert "chat test" in names
    assert "execute_tool retrieve" in names
    assert export_attempts
    provider.shutdown()


@pytest.mark.asyncio
async def test_an_unreachable_trace_endpoint_does_not_stop_the_answer_or_the_standard_export(
    monkeypatch: pytest.MonkeyPatch,
    unreachable_trace_endpoint: str,
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    monkeypatch.setenv("OBSERVABILITY_OTLP_TRACES_ENDPOINT", unreachable_trace_endpoint)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_TIMEOUT", "1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    real_span_exporter = trace_exporter.OTLPSpanExporter
    standard = InMemorySpanExporter()
    export_attempts: list[int] = []

    class RecordingSpanExporter(real_span_exporter):
        def export(self, spans: list[object]) -> object:
            export_attempts.append(len(spans))
            return super().export(spans)

    def make_span_exporter(**kwargs: object) -> object:
        if kwargs.get("endpoint") == unreachable_trace_endpoint:
            return RecordingSpanExporter(**kwargs)
        return standard

    monkeypatch.setattr(trace_exporter, "OTLPSpanExporter", make_span_exporter)
    monkeypatch.setattr(
        metrics_export, "PeriodicExportingMetricReader", lambda _: InMemoryMetricReader()
    )

    provider = setup_observability()
    assert provider is not None
    await _answer()
    provider.force_flush()

    names = _span_names(standard)
    assert "invoke_agent pinescript_agent" in names
    assert "chat test" in names
    assert "execute_tool retrieve" in names
    assert export_attempts
    provider.shutdown()
