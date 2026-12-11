"""Example 25 part 3: OpenTelemetry traces and metrics, in-process, with in-memory exporters."""
import logging

import pytest
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from tests.conftest import ask

EXPORTER = InMemorySpanExporter()
READER = InMemoryMetricReader()


@pytest.fixture(scope="module", autouse=True)
def providers():
    """OpenTelemetry providers are global and can be set once per process: set them here."""
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
    trace.set_tracer_provider(tracer_provider)
    metrics.set_meter_provider(MeterProvider(metric_readers=[READER]))
    yield


@pytest.fixture
def spans(client):
    EXPORTER.clear()
    return EXPORTER


def request_spans() -> list:
    finished = EXPORTER.get_finished_spans()
    root = next(s for s in finished if s.name == "POST /v1/sessions/{session_id}/messages")
    return [s for s in finished if s.context.trace_id == root.context.trace_id]


def chain(span, by_id) -> list[str]:
    names = [span.name]
    while span.parent and span.parent.span_id in by_id:
        span = by_id[span.parent.span_id]
        names.append(span.name)
    return names


def test_one_trace_through_both_services(spans, client):
    assert ask(client, "Where is ORD-100003?").status_code == 200
    mine = request_spans()
    by_id = {s.context.span_id: s for s in mine}
    tool_server = next(s for s in mine if s.name == "tools/call get_order_status")
    assert chain(tool_server, by_id) == ["tools/call get_order_status", "MCP send tools/call get_order_status",
                                         "invoke_agent shopeasy-support", "fastapi.endpoint", "POST /v1/sessions/{session_id}/messages"]
    assert tool_server.attributes["gen_ai.tool.name"] == "get_order_status"        # the server side, from the SDK
    others = [s for s in EXPORTER.get_finished_spans() if s not in mine]
    assert {s.name for s in others if s.parent is None} == {"POST /v1/sessions"}    # only the session's own trace


def test_chat_spans_carry_model_and_tokens(spans, client):
    ask(client, "Where is ORD-100003?")
    chats = [s for s in request_spans() if s.name == "chat qwen2.5:3b"]
    assert len(chats) == 2                                                          # choose the tool, then answer
    for chat in chats:
        attributes = chat.attributes
        assert attributes["gen_ai.operation.name"] == "chat" and attributes["gen_ai.provider.name"] == "ollama"
        assert attributes["gen_ai.usage.input_tokens"] > 0 and attributes["gen_ai.usage.output_tokens"] > 0
        assert chat.kind == trace.SpanKind.CLIENT


def every_value(span_list) -> str:
    return " ".join(str(v) for s in span_list for v in [*s.attributes.values(), *(e.name for e in s.events)])


def test_customer_text_stays_out_of_traces(spans, client):
    ask(client, "Where is ORD-100003? Mail asha.k@example.in or call 9829012345, I am upset")
    values = every_value(request_spans())
    for private in ("asha.k@example.in", "9829012345", "upset", "Mail"):
        assert private not in values


def test_content_capture_is_opt_in_and_redacted(spans, client):
    client.app.state.agent.trace_content = True
    try:
        ask(client, "Where is ORD-100003? call 9829012345")
    finally:
        client.app.state.agent.trace_content = False
    previews = [s.attributes["shopeasy.prompt.preview"] for s in request_spans()
                if "shopeasy.prompt.preview" in s.attributes]
    assert previews and all("9829012345" not in p for p in previews) and any("[phone]" in p for p in previews)


def test_an_incoming_traceparent_is_continued(spans, client):
    parent_trace, parent_span = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
    ask(client, "Where is ORD-100003?", traceparent=f"00-{parent_trace}-{parent_span}-01")
    root = next(s for s in EXPORTER.get_finished_spans() if s.name == "POST /v1/sessions/{session_id}/messages")
    assert format(root.context.trace_id, "032x") == parent_trace
    assert format(root.parent.span_id, "016x") == parent_span


def test_a_failed_model_call_is_an_error_span(spans, client):
    client.app.state.agent.model = __import__("openai").AsyncOpenAI(
        base_url="http://127.0.0.1:9/v1", api_key="x", max_retries=0, timeout=2)
    assert ask(client, "Where is ORD-100003?").status_code == 503
    chat = next(s for s in request_spans() if s.name == "chat qwen2.5:3b")
    assert chat.status.status_code == StatusCode.ERROR and chat.attributes["error.type"] == "APIConnectionError"


def test_log_lines_carry_the_trace_id_in_both_services(spans, client):
    from agent_api.telemetry import trace_id as agent_trace_id
    from mcp_server.telemetry import trace_id as mcp_trace_id
    seen: list[tuple[str, str]] = []

    class Capture(logging.Handler):
        def emit(self, record):
            if record.name.startswith(("agent_api", "mcp_server")):
                seen.append((record.name.split(".")[0], (agent_trace_id if record.name.startswith("agent")
                                                          else mcp_trace_id)()))
    handler = Capture(level=logging.DEBUG)
    logging.getLogger().addHandler(handler)
    old = logging.getLogger().level
    logging.getLogger().setLevel(logging.DEBUG)
    try:
        ask(client, "Where is ORD-100003?")
    finally:
        logging.getLogger().removeHandler(handler)
        logging.getLogger().setLevel(old)
    root = format(next(s for s in EXPORTER.get_finished_spans() if s.name == "POST /v1/sessions/{session_id}/messages").context.trace_id, "032x")
    tool_lines = [t for service, t in seen if service == "mcp_server" and t != "-"]
    assert tool_lines and set(tool_lines) == {root}                     # the mcp-server's tool log line
    assert root in {t for service, t in seen if service == "agent_api"}


def metric_points(name: str) -> list:
    data = READER.get_metrics_data()
    return [point for rm in data.resource_metrics for sm in rm.scope_metrics for m in sm.metrics
            if m.name == name for point in m.data.data_points]


def test_metrics_tokens_tool_calls_and_http(spans, client):
    ask(client, "Where is ORD-100003?")
    token_types = {p.attributes["gen_ai.token.type"] for p in metric_points("gen_ai.client.token.usage")}
    assert token_types == {"input", "output"}
    calls = {(p.attributes["gen_ai.tool.name"], p.attributes["outcome"]): p.value
             for p in metric_points("shopeasy.agent.tool_calls")}
    assert calls[("get_order_status", "ok")] >= 1
    assert metric_points("http.server.request.duration")                     # FastAPI's own metric
