"""
Shared test setup: the fake model and the REAL mcp-server run in threads on free ports;
agent-api runs through FastAPI's TestClient. No Docker needed for these tests.
"""
import hashlib
import secrets
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
for folder in ("services/mcp_server", "services/agent_api", "services/analytics", "testing/fake_llm"):
    sys.path.insert(0, str(ROOT / folder))

API_KEY = "test-key-" + secrets.token_hex(8)              # customer C1042
OTHER_KEY = "test-key-" + secrets.token_hex(8)            # customer C2077
STAFF_KEY = "staff-key-" + secrets.token_hex(8)           # staff S01
STAFF2_KEY = "staff-key-" + secrets.token_hex(8)          # staff S02


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class ThreadServer:
    """uvicorn in a thread, stoppable (to test 'mcp-server down')."""

    def __init__(self, app, port: int):
        self.port = port
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> "ThreadServer":
        self.thread.start()
        deadline = time.time() + 10
        while not self.server.started and time.time() < deadline:
            time.sleep(0.05)
        return self

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)


@pytest.fixture(scope="session")
def mcp_token() -> str:
    return secrets.token_hex(32)


@pytest.fixture(scope="session")
def fake_llm():
    import server as fake
    port = free_port()
    httpd = fake.serve(port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}/v1"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def mcp_server(mcp_token, monkeypatch, tmp_path):
    from mcp_server.app import create_app
    from mcp_server.settings import Settings
    port = free_port()
    monkeypatch.setenv("MCP_TOKEN", mcp_token)
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", f"127.0.0.1:{port}")
    monkeypatch.setenv("MCP_DATA_DIR", str(tmp_path / "mcp_data"))
    monkeypatch.setenv("MCP_TODAY", "2026-12-08")
    running = ThreadServer(create_app(Settings()), port).start()
    yield running
    running.stop()


@pytest.fixture
def agent_env(monkeypatch, fake_llm, mcp_server, mcp_token, tmp_path):
    import server as fake
    fake.STATE.update({"delay": 0, "model": "qwen2.5:3b", "healthy": True, "text_tool_calls": False, "invent": False,
                       "analyst_code": ""})
    monkeypatch.setenv("AGENT_MODEL_BASE_URL", fake_llm)
    monkeypatch.setenv("AGENT_MCP_URL", f"http://127.0.0.1:{mcp_server.port}/mcp")
    monkeypatch.setenv("AGENT_MCP_TOKEN", mcp_token)
    monkeypatch.setenv("AGENT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AGENT_CUSTOMER_KEYS", f"C1042={hashlib.sha256(API_KEY.encode()).hexdigest()},"
                                              f"C2077={hashlib.sha256(OTHER_KEY.encode()).hexdigest()}")
    monkeypatch.setenv("AGENT_STAFF_KEYS", f"S01={hashlib.sha256(STAFF_KEY.encode()).hexdigest()},"
                                           f"S02={hashlib.sha256(STAFF2_KEY.encode()).hexdigest()}")
    return mcp_server


@pytest.fixture
def client(agent_env):
    from fastapi.testclient import TestClient

    from agent_api.app import create_app
    from agent_api.settings import Settings
    with TestClient(create_app(Settings())) as test_client:
        yield test_client


def ask(client, message: str, key: str = API_KEY, **headers):
    """A new session and one message in it (the response of the message)."""
    session = client.post("/v1/sessions", headers={"X-API-Key": key}).json()["session_id"]
    return client.post(f"/v1/sessions/{session}/messages", json={"message": message},
                       headers={"X-API-Key": key, **headers})
