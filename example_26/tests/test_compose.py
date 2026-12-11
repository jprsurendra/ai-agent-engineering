"""
Example 25 part 1: the REAL compose stack (fake model instead of Ollama), built and started.

Skipped where Docker is not available. Uses its own project name and a free port, and
removes everything afterwards (docker compose down -v).
"""
import json
import subprocess
from datetime import datetime

import pytest

from tests.composekit import ROOT, docker_ok, http, running_stack
from tests.conftest import free_port

pytestmark = pytest.mark.docker


@pytest.fixture(scope="module")
def stack():
    if not docker_ok():
        pytest.skip("Docker is not available")
    with running_stack("e25test", free_port()) as running:
        yield running


def run(stack, *args) -> subprocess.CompletedProcess:
    return stack.run(*args)


def test_every_service_is_healthy_and_model_pull_finished(stack):
    states = {line.split()[0]: line.split()[1:] for line in
              run(stack, "ps", "-a", "--format", "{{.Service}} {{.State}} {{.ExitCode}}").stdout.splitlines()}
    assert states["model-pull"] == ["exited", "0"]
    assert all(states[s][0] == "running" for s in ("ollama", "mcp-server", "agent-api"))


def test_ready_and_an_answer_through_all_three_services(stack):
    assert stack.ready() == (200, {"status": "ok", "model": "ok", "mcp": "ok"})
    status, body = stack.ask("Where is my order ORD-100003?")
    assert status == 200 and "laptop backpack" in body["reply"]
    status, body = stack.ask("Where is my order ORD-100003?", key=stack.other_key)
    assert status == 200 and "not found for this customer" in body["reply"]
    assert http("POST", stack.url + "/v1/sessions")[0] == 401


def test_agent_api_started_only_after_the_model_was_pulled(stack):
    def times(service: str) -> dict:
        state = stack.container(service)["State"]
        return {k: datetime.fromisoformat(state[k][:26].rstrip("Z")) for k in ("StartedAt", "FinishedAt")}
    assert times("model-pull")["FinishedAt"] <= times("agent-api")["StartedAt"]


def test_hardening(stack):
    for service, secret in (("agent-api", "agent_mcp_token"), ("mcp-server", "mcp_token")):
        probe = run(stack, "exec", "-T", service, "python", "-c",
                    "import os\ntry:\n    open('/app/x', 'w'); w = 'writable'\nexcept OSError:\n    w = 'read-only'\n"
                    "print(os.getuid(), w, sorted(os.listdir('/run/secrets')))")
        assert probe.stdout.strip().split(maxsplit=2) == ["10001", "read-only", f"['{secret}']"], probe.stderr


def test_sessions_survive_a_restart(stack):
    """The SQLite file lives in the agent_data volume, not in the container."""
    from tests.composekit import wait_until
    _, session = http("POST", stack.url + "/v1/sessions", None, stack.key)
    http("POST", f"{stack.url}/v1/sessions/{session['session_id']}/messages", {"message": "Where is ORD-100003?"},
         stack.key)
    stack.run("restart", "agent-api")
    wait_until(lambda: stack.ready()[0] == 200, timeout=60)
    status, body = http("GET", f"{stack.url}/v1/sessions/{session['session_id']}", None, stack.key)
    assert status == 200 and len(body["turns"]) == 2


def test_secret_is_only_a_file(stack):
    containers = run(stack, "ps", "-q").stdout.split()
    inspected = subprocess.run(["docker", "inspect", *containers], capture_output=True, text=True).stdout
    assert stack.token not in inspected                       # not in env, labels or command lines
    assert stack.token not in run(stack, "logs").stdout


def test_logs_are_json_and_follow_one_request_across_services(stack):
    status, body = stack.ask("Where is my order ORD-100003?")
    lines = [json.loads(line) for line in run(stack, "logs", "--no-log-prefix", "agent-api", "mcp-server").stdout.splitlines()
             if line.startswith("{")]
    mine = [line for line in lines if line["request_id"] == body["request_id"]]
    assert {line["service"] for line in mine} == {"agent-api", "mcp-server"}
    assert any(line.get("tool") == "get_order_status" for line in mine)


def test_only_agent_api_is_published(stack):
    assert run(stack, "port", "mcp-server", "8001").stdout.strip() in ("", ":0")
    assert run(stack, "port", "agent-api", "8000").stdout.strip().startswith("127.0.0.1:")
