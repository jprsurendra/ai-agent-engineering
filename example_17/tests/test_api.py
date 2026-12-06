"""
Tests for example 16 (the web API), kept in example 17. They run WITHOUT Ollama: the app gets a fake LLM.
Long-term memory is switched OFF here (memory_db=""); tests/test_memory_api.py tests it.

Run from inside the example_17 folder:
    python3 -m pytest -q
"""
import json
import re
import time

import anyio
import pytest
from fastapi.testclient import TestClient

from api import Settings, create_app
from api.limits import ConcurrencyLimiter, RateLimiter, ServerBusy, TooManyRequests
from api.sessions import SessionStore
from resilience import OPEN, ResilientLLMClient, RetryPolicy, make_openai_error


class ShopFake:
    """
    A tiny fake model: for "where is ORD-x" it calls get_order_status, then answers from the result.
    A follow-up without an order id takes the id from the EARLIER turns of the session.
    """

    model_name = "fake"

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.last_usage = {}
        self.histories = []

    def send_prompt(self, system_prompt, user_message, temperature=0.0, conversation_history=None):
        if self.fail:
            raise make_openai_error("503")
        history = conversation_history or []
        self.histories.append(history)
        self.last_usage = {"prompt_tokens": 50, "completion_tokens": 10}
        if user_message.startswith("Tool result of get_order_status: "):
            return json.dumps({"answer": user_message.split(": ", 1)[1]})
        everything = " ".join(message["content"] for message in history) + " " + user_message
        order_ids = re.findall(r"ORD-\d{6}", everything)
        if order_ids:
            return json.dumps({"tool": "get_order_status", "arguments": {"order_id": order_ids[-1]}})
        return json.dumps({"answer": "I can help with orders, sales and shop policies."})


def resilient(model) -> ResilientLLMClient:
    return ResilientLLMClient(model, retry_policy=RetryPolicy(max_attempts=1), sleep=lambda s: None)


@pytest.fixture
def make_client():
    clients = []

    def factory(model=None, **settings):
        settings.setdefault("memory_db", "")       # example 17: memory has its own tests
        client = TestClient(create_app(Settings(**settings), llm_client=resilient(model or ShopFake())))
        clients.append(client.__enter__())          # runs the lifespan: opens the MCP connection
        return clients[-1]
    yield factory
    for client in clients:
        client.__exit__(None, None, None)


# ---------------- Chat and sessions ----------------

def test_chat_creates_a_session_and_remembers_the_turn(make_client):
    client = make_client()
    reply = client.post("/chat", json={"message": "Where is my order ORD-100001?"}).json()
    assert reply["ok"] and "ORD-100001 (Bluetooth headphones): shipped" in reply["reply"]
    turns = client.get(f"/sessions/{reply['session_id']}").json()["turns"]
    assert [turn["role"] for turn in turns] == ["user", "assistant"]


def test_follow_up_question_sees_earlier_turns(make_client):
    model = ShopFake()
    client = make_client(model)
    session_id = client.post("/chat", json={"message": "Where is ORD-100002?"}).json()["session_id"]
    follow_up = client.post("/chat", json={"message": "And has it been delivered?", "session_id": session_id}).json()
    assert "ORD-100002" in follow_up["reply"] and "delivered" in follow_up["reply"]
    assert model.histories[-2][0] == {"role": "user", "content": "Where is ORD-100002?"}


def test_sessions_are_separate(make_client):
    client = make_client()
    client.post("/chat", json={"message": "Where is ORD-100002?"})
    other = client.post("/chat", json={"message": "And has it been delivered?"}).json()      # new session
    assert other["reply"] == "I can help with orders, sales and shop policies."


def test_unknown_session_is_404_not_a_new_session(make_client):
    response = make_client().post("/chat", json={"message": "hi", "session_id": "x" * 32})
    assert response.status_code == 404 and response.json()["error"]["code"] == "session_not_found"


def test_bad_input_is_rejected_before_the_agent_runs(make_client):
    client = make_client()
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.post("/chat", json={"message": "hi", "session_id": "bad id!"}).status_code == 422
    assert client.post("/chat", json={"message": "hi", "admin": True}).status_code == 422
    assert client.post("/chat", json={"message": "x" * 2001}).status_code == 422


def test_delete_session(make_client):
    client = make_client()
    session_id = client.post("/sessions").json()["session_id"]
    assert client.delete(f"/sessions/{session_id}").status_code == 204
    assert client.get(f"/sessions/{session_id}").status_code == 404


# ---------------- Streaming ----------------

def parse_events(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        name = re.search(r"^event: (.*)$", block, re.M).group(1)
        events.append((name, json.loads(re.search(r"^data: (.*)$", block, re.M).group(1))))
    return events


def test_stream_shows_progress_then_the_answer(make_client):
    with make_client().stream("POST", "/chat/stream", json={"message": "Where is ORD-100001?"}) as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        events = parse_events(response.read().decode())
    names = [name for name, _ in events]
    assert names == ["session", "thinking", "tool_call", "tool_result", "thinking", "answer", "done"]
    assert events[2][1] == {"tool": "get_order_status", "arguments": {"order_id": "ORD-100001"}}
    assert events[5][1]["ok"] and "shipped" in events[5][1]["reply"]


def test_stream_errors_before_start_are_normal_http_errors(make_client):
    response = make_client().post("/chat/stream", json={"message": "hi", "session_id": "y" * 32})
    assert response.status_code == 404


# ---------------- Protection ----------------

def test_rate_limit_answers_429_with_retry_after(make_client):
    client = make_client(requests_per_minute=2)
    for _ in range(2):
        assert client.post("/chat", json={"message": "hello"}).status_code == 200
    blocked = client.post("/chat", json={"message": "hello"})
    assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) >= 1


def test_api_token_is_required_when_configured(make_client):
    client = make_client(api_token="secret-token-123")
    assert client.post("/chat", json={"message": "hi"}).status_code == 401
    ok = client.post("/chat", json={"message": "hi"}, headers={"Authorization": "Bearer secret-token-123"})
    assert ok.status_code == 200
    assert client.get("/health").status_code == 200                  # health stays open for monitoring


def test_degraded_reply_is_friendly_and_not_remembered(make_client):
    client = make_client(ShopFake(fail=True))
    reply = client.post("/chat", json={"message": "Where is ORD-100001?"}).json()
    assert not reply["ok"] and reply["problem"] == "all_models_failed"
    assert client.get(f"/sessions/{reply['session_id']}").json()["turns"] == []
    assert client.get("/metrics").json()["degraded_replies"] == {"all_models_failed": 1}


def test_concurrency_limiter_queues_then_refuses():
    async def scenario():
        limiter = ConcurrencyLimiter(max_running=1, queue_timeout_seconds=0.2)
        results = []

        async def run(name, seconds):
            try:
                async with limiter.slot():
                    await anyio.sleep(seconds)
                    results.append(name)
            except ServerBusy:
                results.append(f"{name}: busy")

        async with anyio.create_task_group() as group:
            group.start_soon(run, "first", 0.5)
            await anyio.sleep(0.05)
            group.start_soon(run, "second", 0)
        return results
    assert anyio.run(scenario) == ["second: busy", "first"]


def test_rate_limiter_refills_over_time():
    now = [0.0]
    limiter = RateLimiter(per_minute=60, clock=lambda: now[0])
    for _ in range(60):
        limiter.check("ip")
    with pytest.raises(TooManyRequests):
        limiter.check("ip")
    now[0] += 1.0                                       # 1 token per second comes back
    limiter.check("ip")


# ---------------- Health and metrics ----------------

def test_health_reports_down_when_every_model_circuit_is_open(make_client):
    client = make_client()
    assert client.get("/health").json()["status"] == "ok"
    for breaker in client.app.state.llm.breakers.values():
        breaker.state, breaker.opened_at = OPEN, time.monotonic()
    response = client.get("/health")
    assert response.status_code == 503 and response.json()["status"] == "down"


def test_metrics_use_route_templates_not_raw_ids(make_client):
    client = make_client()
    session_id = client.post("/chat", json={"message": "Where is ORD-100001?"}).json()["session_id"]
    client.get(f"/sessions/{session_id}")
    metrics = client.get("/metrics").json()
    assert metrics["requests"]["GET /sessions/{session_id} 200"] == 1
    assert metrics["llm"]["calls"] == 2 and metrics["chat_latency_seconds"]["p50"] >= 0


# ---------------- Session store ----------------

def test_session_store_expires_trims_and_stays_bounded():
    now = [0.0]
    store = SessionStore(max_sessions=2, ttl_seconds=10, max_turns_kept=1, clock=lambda: now[0])
    first = store.create()
    store.add_turn(first, "q1", "a1")
    store.add_turn(first, "q2", "a2")
    assert [turn["content"] for turn in first.turns] == ["q2", "a2"]
    now[0] = 1
    second = store.create()
    now[0] = 2
    store.get(first.session_id)                         # first is now the most recently used
    store.create()                                      # full: second (least recent) is dropped
    assert store.get(second.session_id) is None and store.get(first.session_id) is not None
    now[0] = 100
    assert store.get(first.session_id) is None          # expired
