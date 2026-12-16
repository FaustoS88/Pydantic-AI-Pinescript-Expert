"""OpenTelemetry traces and metrics of the agent, sent over OTLP when an endpoint is set."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from pydantic_ai import Agent, InstrumentationSettings

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider


def setup_observability() -> TracerProvider | None:
    """Instrument every agent run when OTEL_EXPORTER_OTLP_ENDPOINT is set.

    Returns the tracer provider, or None when the variable is unset: then nothing is
    imported from the optional `observability` extra and nothing is exported.
    """
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return None

    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create(
        {"service.name": os.getenv("OTEL_SERVICE_NAME", "pinescript-expert")}
    )
    # Both providers flush at exit, so a single question from run.py still gets exported
    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    meter_provider = MeterProvider(
        resource=resource,
        metric_readers=[PeriodicExportingMetricReader(OTLPMetricExporter())],
    )
    Agent.instrument_all(
        InstrumentationSettings(tracer_provider=tracer_provider, meter_provider=meter_provider)
    )
    return tracer_provider
