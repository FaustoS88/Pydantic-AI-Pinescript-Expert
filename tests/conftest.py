"""Shared test setup: dotenv is off in the test process, and the OpenAI key is a dummy."""

import os

import dotenv

dotenv.load_dotenv = lambda *args, **kwargs: False
os.environ["OPENAI_API_KEY"] = "sk-dummy"
# no test sends traces to an endpoint the shell sets
for variable in (
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "OTEL_EXPORTER_OTLP_HEADERS",
    "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
    "OBSERVABILITY_OTLP_TRACES_ENDPOINT",
    "OBSERVABILITY_OTLP_TRACES_HEADERS",
):
    os.environ.pop(variable, None)
