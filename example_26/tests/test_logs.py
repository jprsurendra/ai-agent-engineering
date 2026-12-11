"""Example 25 part 2: JSON log lines, redaction, and one request id across both services."""
import json
import logging

import pytest

from tests.conftest import API_KEY, ask


class Capture(logging.Handler):
    """Records every line with the request id each SERVICE sees at that moment."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.lines: list[dict] = []

    def emit(self, record):
        from agent_api.logs import REQUEST_ID as AGENT_ID
        from mcp_server.logs import REQUEST_ID as MCP_ID
        self.lines.append({"logger": record.name, "msg": record.getMessage(), "agent_id": AGENT_ID.get(),
                           "mcp_id": MCP_ID.get(), **{k: v for k, v in vars(record).items()
                                                      if k in ("status", "path", "tool", "duration_ms")}})


@pytest.fixture
def captured(client):
    handler = Capture()
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    yield handler.lines
    root.removeHandler(handler)
    root.setLevel(old_level)


def test_one_request_id_across_both_services(client, captured):
    session = client.post("/v1/sessions", headers={"X-API-Key": API_KEY}).json()["session_id"]
    captured.clear()
    response = client.post(f"/v1/sessions/{session}/messages", json={"message": "Where is ORD-100003?"},
                           headers={"X-API-Key": API_KEY, "X-Request-ID": "ticket-4711-abcdef"})
    assert response.headers["X-Request-ID"] == "ticket-4711-abcdef"
    agent_lines = [l for l in captured if l["logger"].startswith("agent_api")]
    mcp_lines = [l for l in captured if l["logger"].startswith("mcp_server")]
    assert agent_lines and all(l["agent_id"] == "ticket-4711-abcdef" for l in agent_lines)
    assert mcp_lines and all(l["mcp_id"] == "ticket-4711-abcdef" for l in mcp_lines)   # it travelled in the header
    assert {"tool": "get_order_status"}.items() <= next(l for l in mcp_lines if l["msg"] == "tool").items()


def test_one_access_line_per_request(client, captured):
    ask(client, "Where is ORD-100003?")
    access = [l for l in captured if l["logger"] == "agent_api" and l["msg"] == "request"]
    assert [a["status"] for a in access] == [201, 200] and access[1]["path"].endswith("/messages")
    assert access[0]["duration_ms"] > 0


@pytest.mark.parametrize("given", ["short", "has space in it", 'x"},"level":"ERROR', "a\nb-12345678", "x" * 65])
def test_an_unsafe_request_id_is_replaced(client, given):
    response = client.get("/health/live", headers={"X-Request-ID": given})
    returned = response.headers["X-Request-ID"]
    assert returned != given and len(returned) == 16


def test_failed_requests_are_logged_with_their_status(client, captured):
    client.post("/v1/sessions", headers={"X-API-Key": "wrong"})
    assert [l["status"] for l in captured if l["msg"] == "request" and l["logger"] == "agent_api"] == [401]


# ---- the formatter ------------------------------------------------------------------------
def line(message: str, **extra) -> dict:
    from agent_api.logs import JsonFormatter
    record = logging.LogRecord("agent_api", logging.INFO, __file__, 1, message, None, None)
    record.__dict__.update(extra)
    return json.loads(JsonFormatter("agent-api").format(record))


def test_line_shape():
    data = line("answered", steps=1)
    assert set(data) == {"ts", "level", "service", "logger", "msg", "request_id", "trace_id", "steps"}
    assert data["service"] == "agent-api" and data["ts"].endswith("Z") and data["steps"] == 1


@pytest.mark.parametrize("text, hidden, shown", [
    ("customer asha.k@example.in wrote", "asha.k@example.in", "[email]"),
    ("call me on 9829012345 please", "9829012345", "[phone]"),
    ("call +91 9829012345", "9829012345", "[phone]"),
    ("header Bearer abcdefgh12345678", "abcdefgh12345678", "Bearer [redacted]"),
    ("key se-AbCdEfGhIjKlMnOp", "se-AbCdEfGhIjKlMnOp", "[key]"),
])
def test_redaction(text, hidden, shown):
    data = line(text, note=text)
    assert hidden not in json.dumps(data) and shown in data["msg"] and shown in data["note"]


def test_order_ids_and_amounts_are_not_mistaken_for_phones():
    assert line("ORD-100003 paid Rs 1899 on 2026-12-02")["msg"] == "ORD-100003 paid Rs 1899 on 2026-12-02"
