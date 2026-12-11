"""
telemetry.py: OpenTelemetry for this service: traces and metrics, sent over OTLP/HTTP.

Switched on ONLY when OTEL_EXPORTER_OTLP_ENDPOINT is set (compose sets it to the collector).
Without it, the OpenTelemetry API stays a no-op: no spans, no exporter thread, no cost.

What produces spans (part 3 measured all of them in ONE trace):
    FastAPI (built in)       "POST /v1/ask"                     server span, reads an incoming traceparent
    agent.py (ours)          "invoke_agent shopeasy-support"     the whole agent loop
                             "chat qwen2.5:3b"                   one per model call, with token counts
    MCP SDK (built in)       "MCP send tools/call get_order_status"   client; puts the trace context
                                                                       into the MCP message (_meta)
                             "tools/call get_order_status"       server span inside mcp-server

Sampling uses the standard variables, e.g. OTEL_TRACES_SAMPLER=parentbased_traceidratio and
OTEL_TRACES_SAMPLER_ARG=0.1 (10% of requests). "parentbased" keeps a trace whole: mcp-server
follows agent-api's decision instead of deciding again.
(This file is the same in both services.)
"""
import os

from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

VERSION = "25.3.0"
_providers: list = []


def setup_telemetry(service: str) -> bool:
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").rstrip("/")
    if not endpoint:
        return False
    resource = Resource.create({"service.name": service, "service.version": VERSION,
                                "deployment.environment.name": os.environ.get("DEPLOY_ENV", "dev")})
    tracer_provider = TracerProvider(resource=resource)                     # sampler from OTEL_TRACES_SAMPLER
    tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces",
                                                                           timeout=5)))
    trace.set_tracer_provider(tracer_provider)
    reader = PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=f"{endpoint}/v1/metrics", timeout=5),
                                           export_interval_millis=int(os.environ.get("OTEL_METRIC_EXPORT_INTERVAL",
                                                                                     "10000")))
    meter_provider = MeterProvider(resource=resource, metric_readers=[reader])
    metrics.set_meter_provider(meter_provider)
    _providers.extend([tracer_provider, meter_provider])
    return True


def shutdown_telemetry() -> None:
    """Send what is still buffered (called on graceful shutdown)."""
    for provider in _providers:
        provider.shutdown()
    _providers.clear()


def trace_id() -> str:
    """The current trace id as 32 hex digits, or '-' (for the JSON logs)."""
    context = trace.get_current_span().get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else "-"
