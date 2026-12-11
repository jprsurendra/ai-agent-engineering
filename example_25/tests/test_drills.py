"""
Example 25 part 2: failure drills on the REAL compose stack (fake model), MEASURED.

Each drill breaks one thing on purpose and records what the caller saw and how long recovery
took. Run with -s to see the numbers:  python3 -m pytest -q -s tests/test_drills.py

    graceful stop     a request is running while agent-api gets SIGTERM
    hard kill         the same with SIGKILL (what a missing grace period looks like)
    mcp-server exits  the process ends; the restart policy brings it back
    slow model        the model answers after 10 s; our timeout is 3 s
    model server down / back
    model missing     the server runs, but our model was never pulled
    unhealthy         a container fails its healthcheck: does Docker restart it?
"""
import threading
import time

import pytest

from tests.composekit import docker_ok, running_stack, wait_until
from tests.conftest import free_port

pytestmark = pytest.mark.docker
RESULTS: dict[str, str] = {}


@pytest.fixture(scope="module")
def stack():
    if not docker_ok():
        pytest.skip("Docker is not available")
    with running_stack("e25drill", free_port()) as running:
        yield running
    print("\n\nMEASURED DRILLS")
    for name, result in RESULTS.items():
        print(f"  {name:<22} {result}")


def in_flight(stack, seconds: float) -> tuple[list, threading.Thread]:
    stack.control_model(delay=seconds)
    outcome: list = []

    def call():
        start = time.perf_counter()
        status, _ = stack.ask("Where is my order ORD-100003?")
        outcome.append((status, time.perf_counter() - start))
    thread = threading.Thread(target=call)
    thread.start()
    time.sleep(0.8)                                        # the request is now waiting for the model
    return outcome, thread


def back_to_normal(stack) -> float:
    stack.run("start", "agent-api")
    seconds = wait_until(lambda: stack.ready()[0] == 200, timeout=60)
    stack.control_model(delay=0)
    return seconds


def test_graceful_stop_finishes_the_running_request(stack):
    outcome, thread = in_flight(stack, 3)
    start = time.perf_counter()
    stack.run("stop", "agent-api")                          # SIGTERM, stop_grace_period 30 s
    stopped = time.perf_counter() - start
    thread.join(timeout=30)
    status, seconds = outcome[0]
    RESULTS["graceful stop"] = f"running request -> {status} after {seconds:.1f}s; stop took {stopped:.1f}s"
    assert status == 200 and 2 <= stopped < 10
    assert stack.ready()[0] == 0                            # nothing listens any more: no half-dead service
    RESULTS["graceful stop"] += f"; ready again {back_to_normal(stack):.1f}s after start"


def test_hard_kill_drops_the_running_request(stack):
    outcome, thread = in_flight(stack, 3)
    stack.run("kill", "agent-api")                          # SIGKILL: what no grace period means
    thread.join(timeout=30)
    status, seconds = outcome[0]
    RESULTS["hard kill"] = f"running request -> {'no answer' if status == 0 else status} after {seconds:.1f}s"
    assert status == 0
    back_to_normal(stack)


def test_mcp_server_exits_and_comes_back(stack):
    before = stack.container("mcp-server")["RestartCount"]
    stack.run("exec", "-T", "mcp-server", "python", "-c", "import os, signal; os.kill(1, signal.SIGTERM)")
    down = wait_until(lambda: stack.ready()[1].get("mcp") == "down", timeout=20, every=0.05)
    start = time.perf_counter()
    status, body = stack.ask("Where is my order ORD-100003?", timeout=20)
    answered = time.perf_counter() - start
    back = wait_until(lambda: stack.ready()[0] == 200, timeout=60)
    restarts = stack.container("mcp-server")["RestartCount"] - before
    RESULTS["mcp-server exits"] = (f"ready=503 after {down:.1f}s; a request during the outage -> {status} in "
                                   f"{answered:.2f}s; ready again after {back:.1f}s; restarts {restarts}")
    if status == 503:
        assert "MCP server" in body["detail"]
    assert status in (200, 503) and answered < 5 and restarts == 1   # 200 if it was already back


def test_slow_model_hits_our_timeout(stack):
    stack.control_model(delay=10)
    start = time.perf_counter()
    status, body = stack.ask("Where is my order ORD-100003?")
    seconds = time.perf_counter() - start
    stack.control_model(delay=0)
    RESULTS["slow model (10 s)"] = f"-> {status} after {seconds:.1f}s (timeout 3 s)"
    assert status == 503 and body["detail"] == "the model server is not available" and 2.5 < seconds < 6


def test_model_server_down_and_back(stack):
    stack.run("stop", "ollama")
    ready = stack.ready()
    start = time.perf_counter()
    status, _ = stack.ask("Where is my order ORD-100003?")
    answered = time.perf_counter() - start
    stack.run("start", "ollama")
    back = wait_until(lambda: stack.ready()[0] == 200, timeout=60)
    RESULTS["model server down"] = (f"ready -> {ready[0]} {ready[1].get('model')}; request -> {status} in "
                                    f"{answered:.2f}s; ready again {back:.1f}s after start")
    assert ready == (503, {"status": "not_ready", "model": "down", "mcp": "ok"}) and status == 503 and answered < 5


def test_model_not_pulled_means_not_ready(stack):
    stack.control_model(model="some-other-model")
    ready = stack.ready()
    stack.control_model(model="qwen2.5:3b")
    RESULTS["model missing"] = f"ready -> {ready[0]} model={ready[1].get('model')}"
    assert ready[0] == 503 and ready[1]["model"] == "model_missing"


def test_docker_does_not_restart_an_unhealthy_container(stack):
    """Compose healthchecks decide START ORDER and show status; plain Docker does not restart an
    unhealthy container (Swarm and Kubernetes do). Something else must act on 'unhealthy'."""
    before = stack.container("ollama")["RestartCount"]
    stack.control_model(healthy=False)
    seconds = wait_until(lambda: stack.container("ollama")["State"]["Health"]["Status"] == "unhealthy",
                         timeout=90, every=1)
    time.sleep(5)
    state = stack.container("ollama")["State"]
    restarts = stack.container("ollama")["RestartCount"] - before
    stack.control_model(healthy=True)
    RESULTS["unhealthy container"] = (f"unhealthy after {seconds:.0f}s; 5 s later still {state['Status']}, "
                                      f"restarts {restarts}")
    assert state["Status"] == "running" and restarts == 0
