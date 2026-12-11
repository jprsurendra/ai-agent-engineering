"""
Example 25 part 3: traces and metrics from the REAL containers, received by the OTLP sink
(the test stand-in for the collector) and decoded with opentelemetry-proto.
"""
import base64
import json
import time

import pytest

from tests.composekit import docker_ok, running_stack, wait_until
from tests.conftest import free_port

pytestmark = pytest.mark.docker
pb_trace = pytest.importorskip("opentelemetry.proto.collector.trace.v1.trace_service_pb2")
pb_metrics = pytest.importorskip("opentelemetry.proto.collector.metrics.v1.metrics_service_pb2")


@pytest.fixture(scope="module")
def stack():
    if not docker_ok():
        pytest.skip("Docker is not available")
    with running_stack("e25otel", free_port()) as running:
        yield running


def received(stack) -> list[dict]:
    code = "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:4318/dump').read().decode())"
    return json.loads(stack.run("exec", "-T", "otel-collector", "python", "-c", code).stdout)


def spans(stack) -> list[dict]:
    """[{service, name, trace_id, span_id, parent_id, attributes}] from every trace export so far."""
    found = []
    for item in received(stack):
        if item["path"] != "/v1/traces":
            continue
        request = pb_trace.ExportTraceServiceRequest.FromString(base64.b64decode(item["body"]))
        for resource_spans in request.resource_spans:
            service = next(a.value.string_value for a in resource_spans.resource.attributes if a.key == "service.name")
            for scope_spans in resource_spans.scope_spans:
                for span in scope_spans.spans:
                    found.append({"service": service, "name": span.name, "trace_id": span.trace_id.hex(),
                                  "span_id": span.span_id.hex(), "parent_id": span.parent_span_id.hex(),
                                  "attributes": {a.key: str(a.value) for a in span.attributes}})
    return found


def metric_names(stack) -> set[tuple[str, str]]:
    names = set()
    for item in received(stack):
        if item["path"] == "/v1/metrics":
            request = pb_metrics.ExportMetricsServiceRequest.FromString(base64.b64decode(item["body"]))
            for rm in request.resource_metrics:
                service = next(a.value.string_value for a in rm.resource.attributes if a.key == "service.name")
                names |= {(service, m.name) for sm in rm.scope_metrics for m in sm.metrics}
    return names


def trace_of(stack, request_id: str, timeout: float = 20) -> list[dict]:
    """The spans of the trace whose agent-api log line has this request id."""
    def find():
        for line in stack.run("logs", "--no-log-prefix", "agent-api").stdout.splitlines():
            if line.startswith("{") and json.loads(line).get("request_id") == request_id \
                    and json.loads(line).get("msg") == "answered":
                trace_id = json.loads(line)["trace_id"]
                mine = [s for s in spans(stack) if s["trace_id"] == trace_id]
                if {s["service"] for s in mine} == {"agent-api", "mcp-server"} and \
                        any(s["name"] == "POST /v1/ask" for s in mine):
                    found.extend(mine)
                    return True
        return False
    found: list[dict] = []
    wait_until(find, timeout=timeout, every=1)
    return found


def test_one_trace_across_two_containers(stack):
    status, body = stack.ask("Where is my order ORD-100003?")
    assert status == 200
    mine = trace_of(stack, body["request_id"])
    by_id = {s["span_id"]: s for s in mine}
    tool = next(s for s in mine if s["name"] == "tools/call get_order_status")
    assert tool["service"] == "mcp-server"
    assert by_id[tool["parent_id"]]["name"] == "MCP send tools/call get_order_status"
    assert by_id[tool["parent_id"]]["service"] == "agent-api"                 # the parent lives in the OTHER container
    chats = [s for s in mine if s["name"] == "chat qwen2.5:3b"]
    assert len(chats) == 2 and all("gen_ai.usage.input_tokens" in c["attributes"] for c in chats)


def test_log_line_trace_id_matches_the_trace(stack):
    status, body = stack.ask("Do you deliver on Sundays?")
    mine = trace_of(stack, body["request_id"])
    tool_lines = [json.loads(line) for line in stack.run("logs", "--no-log-prefix", "mcp-server").stdout.splitlines()
                  if line.startswith("{") and json.loads(line).get("tool") == "search_policies"]
    assert tool_lines[-1]["trace_id"] == mine[0]["trace_id"]


def test_metrics_arrive_from_both_services(stack):
    stack.ask("Where is my order ORD-100003?")
    wait_until(lambda: {("agent-api", "gen_ai.client.token.usage"), ("agent-api", "shopeasy.agent.tool_calls"),
                        ("agent-api", "http.server.request.duration")} <= metric_names(stack), timeout=30, every=1)


def test_graceful_stop_flushes_buffered_spans(stack):
    """Spans wait up to 5 s in the batch processor. A graceful stop must send them, not drop them."""
    status, body = stack.ask("Where is my order ORD-100004?")
    stack.run("stop", "agent-api")                       # at once: before the batch would be sent
    try:
        mine = trace_of(stack, body["request_id"], timeout=15)
        assert any(s["name"] == "POST /v1/ask" and s["service"] == "agent-api" for s in mine)
    finally:
        stack.run("start", "agent-api")
        wait_until(lambda: stack.ready()[0] == 200, timeout=60)


def test_customer_text_is_not_in_any_exported_span(stack):
    stack.ask("Where is ORD-100003? Mail asha.k@example.in or call 9829012345")
    time.sleep(7)                                         # one batch interval
    exported = json.dumps(spans(stack))
    assert "asha.k@example.in" not in exported and "9829012345" not in exported


def test_hard_kill_loses_the_buffered_spans(stack):
    """SIGKILL gives no chance to flush: agent-api's spans of the last seconds are gone, while
    mcp-server (not killed) still sends its part. A trace with a missing root is the result."""
    status, body = stack.ask("Where is my order ORD-100001?")
    lines = [json.loads(line) for line in stack.run("logs", "--no-log-prefix", "agent-api").stdout.splitlines()
             if line.startswith("{")]
    trace_id = next(l["trace_id"] for l in lines if l.get("request_id") == body["request_id"] and l["msg"] == "answered")
    stack.run("kill", "agent-api")
    try:
        time.sleep(8)                                    # longer than one batch interval of mcp-server
        services = {s["service"] for s in spans(stack) if s["trace_id"] == trace_id}
        assert services == {"mcp-server"}
    finally:
        stack.run("start", "agent-api")
        wait_until(lambda: stack.ready()[0] == 200, timeout=60)
