"""OpenTelemetry traces and metrics of the agent, sent over OTLP when an endpoint is set."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from pydantic_ai import Agent, InstrumentationSettings

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider


def setup_observability() -> TracerProvider | None:
    """Instrument every agent run when at least one OTLP endpoint is set.

    OTEL_EXPORTER_OTLP_ENDPOINT keeps its traces and metrics destination.
    OBSERVABILITY_OTLP_TRACES_ENDPOINT adds a second traces-only destination, with
    OBSERVABILITY_OTLP_TRACES_HEADERS for its headers. Without either endpoint this
    returns None: then nothing is imported from the optional `observability` extra
    and nothing is exported.
    """
    standard_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    extra_endpoint = os.getenv("OBSERVABILITY_OTLP_TRACES_ENDPOINT")
    if not standard_endpoint and not extra_endpoint:
        return None

    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    # parse_env_headers moved from trace_exporter to _common in newer exporter versions
    try:
        from opentelemetry.exporter.otlp.proto.http._common import parse_env_headers
    except ImportError:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import parse_env_headers
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create(
        {"service.name": os.getenv("OTEL_SERVICE_NAME", "pinescript-expert")}
    )
    # The tracer provider flushes at exit, so a single question from run.py still gets exported
    tracer_provider = TracerProvider(resource=resource)
    if standard_endpoint:
        tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    if extra_endpoint:
        headers = parse_env_headers(
            os.getenv("OBSERVABILITY_OTLP_TRACES_HEADERS", ""), liberal=True
        )
        # The standard OTLP headers belong to OTEL_EXPORTER_OTLP_ENDPOINT, but
        # some exporter versions merge them into any explicit headers.
        standard_headers = {
            name: os.environ.pop(name)
            for name in (
                "OTEL_EXPORTER_OTLP_HEADERS",
                "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
            )
            if name in os.environ
        }
        try:
            extra_exporter = OTLPSpanExporter(endpoint=extra_endpoint, headers=headers)
        finally:
            os.environ.update(standard_headers)
        tracer_provider.add_span_processor(BatchSpanProcessor(extra_exporter))

    if standard_endpoint:
        meter_provider = MeterProvider(
            resource=resource,
            metric_readers=[PeriodicExportingMetricReader(OTLPMetricExporter())],
        )
        Agent.instrument_all(
            InstrumentationSettings(tracer_provider=tracer_provider, meter_provider=meter_provider)
        )
    else:
        Agent.instrument_all(InstrumentationSettings(tracer_provider=tracer_provider))
    return tracer_provider
