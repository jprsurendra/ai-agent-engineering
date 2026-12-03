"""
Tests for example 15 (production protections). They run WITHOUT Ollama and without real waiting.

Run from inside the example_15 folder:
    python3 -m pytest -q
"""
import json
import random
import time
from decimal import Decimal

import anyio
import openai
import pytest

from mcp_client import McpToolbox
from resilience import (CLOSED, HALF_OPEN, OPEN, PRICES_PER_1K_TOKENS, AllModelsFailed, BadRequestError,
                        BudgetExceeded, ChaosLLMClient, CircuitBreaker, CircuitOpenError, ModelUnavailable,
                        RequestBudget, ResilientLLMClient, ResponseCache, RetryPolicy, TransientLLMError,
                        call_with_retry, classify, make_openai_error, use_budget)
from resilience.chaos import _http_library
from service import FRIENDLY_REPLIES, RequestLimits, SupportService
from shop_server import server


def http_error(status: int) -> Exception:
    http = _http_library()
    response = http.Response(status, request=http.Request("POST", "http://test.local"))
    error_class = {400: openai.BadRequestError, 404: openai.NotFoundError}[status]
    return error_class(f"HTTP {status}", response=response, body=None)


class FakeModel:
    """send_prompt() plays a script: a string is returned, an exception is raised. Counts calls."""

    def __init__(self, name: str, *script):
        self.model_name = name
        self.script = list(script)
        self.calls = 0
        self.last_usage = {}

    def send_prompt(self, system_prompt, user_message, temperature=0.0, conversation_history=None):
        self.calls += 1
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]   # the last step repeats
        if isinstance(step, Exception):
            raise step
        self.last_usage = {"prompt_tokens": 100, "completion_tokens": 20}
        return step


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


no_sleep = {"sleep": lambda seconds: None}


# ---------------- Error kinds ----------------

def test_errors_are_sorted_into_kinds():
    assert isinstance(classify(make_openai_error("timeout")), TransientLLMError)
    assert isinstance(classify(make_openai_error("503")), TransientLLMError)
    assert classify(make_openai_error("429")).retry_after_seconds == 1.0
    assert isinstance(classify(http_error(404)), ModelUnavailable)
    assert isinstance(classify(http_error(400)), BadRequestError)


# ---------------- Retry ----------------

def test_retry_succeeds_after_transient_errors_with_growing_waits():
    model = FakeModel("m", make_openai_error("timeout"), make_openai_error("503"), "ok")
    waits = []
    result = call_with_retry(lambda: model.send_prompt("s", "u"), RetryPolicy(max_attempts=3, base_delay_seconds=1),
                             sleep=waits.append, rng=random.Random(1))
    assert result == "ok" and model.calls == 3
    assert 0 <= waits[0] <= 1 and 0 <= waits[1] <= 2            # full jitter below 1 s, then below 2 s


def test_no_retry_for_a_bad_request_and_give_up_after_max_attempts():
    bad = FakeModel("m", http_error(400))
    with pytest.raises(BadRequestError):
        call_with_retry(lambda: bad.send_prompt("s", "u"), RetryPolicy(), **no_sleep)
    assert bad.calls == 1
    down = FakeModel("m", make_openai_error("503"))
    with pytest.raises(TransientLLMError):
        call_with_retry(lambda: down.send_prompt("s", "u"), RetryPolicy(max_attempts=3), **no_sleep)
    assert down.calls == 3


def test_retry_after_header_is_respected():
    waits = []
    model = FakeModel("m", make_openai_error("429"), "ok")
    call_with_retry(lambda: model.send_prompt("s", "u"), RetryPolicy(base_delay_seconds=0.01), sleep=waits.append)
    assert waits == [1.0]


# ---------------- Circuit breaker ----------------

def test_breaker_opens_fails_fast_and_recovers():
    clock = Clock()
    breaker = CircuitBreaker("m", failure_threshold=2, reset_after_seconds=30, clock=clock)
    failing = lambda: (_ for _ in ()).throw(TransientLLMError("down"))     # noqa: E731
    for _ in range(2):
        with pytest.raises(TransientLLMError):
            breaker.call(failing)
    assert breaker.state == OPEN
    calls = []
    with pytest.raises(CircuitOpenError):
        breaker.call(lambda: calls.append(1))
    assert calls == []                                         # not even tried

    clock.now += 31                                            # wait time over: one trial
    with pytest.raises(TransientLLMError):
        breaker.call(failing)
    assert breaker.state == OPEN                               # trial failed: open again
    clock.now += 31
    assert breaker.call(lambda: "fine") == "fine" and breaker.state == CLOSED


def test_breaker_ignores_errors_that_are_not_about_model_health():
    breaker = CircuitBreaker("m", failure_threshold=1)
    with pytest.raises(BadRequestError):
        breaker.call(lambda: (_ for _ in ()).throw(BadRequestError("our bug")))
    assert breaker.state == CLOSED and HALF_OPEN == "half_open"


# ---------------- Cache ----------------

def test_cache_expires_and_drops_the_least_recently_used():
    clock = Clock()
    cache = ResponseCache(max_entries=2, ttl_seconds=60, clock=clock)
    cache.put("a", "A", {})
    cache.put("b", "B", {})
    assert cache.get("a")[0] == "A"                            # a is now the most recent
    cache.put("c", "C", {})                                    # b is dropped
    assert cache.get("b") is None and cache.get("c")[0] == "C"
    clock.now += 61
    assert cache.get("a") is None and len(cache) == 1


def test_cache_key_changes_with_anything_that_changes_the_reply():
    key = ResponseCache.make_key
    base = key("m", "system", "question", 0.0, None)
    assert base == key("m", "system", "question", 0.0, [])
    assert base != key("m2", "system", "question", 0.0, None)
    assert base != key("m", "system", "question", 0.0, [{"role": "user", "content": "earlier"}])


# ---------------- Budget ----------------

def test_budget_stops_before_the_limit_and_estimates_cost(monkeypatch):
    monkeypatch.setitem(PRICES_PER_1K_TOKENS, "paid-model", (Decimal("0.5"), Decimal("1.5")))
    budget = RequestBudget(max_llm_calls=2)
    budget.charge("paid-model", {"prompt_tokens": 1000, "completion_tokens": 1000})
    budget.check_before_call()
    budget.charge("paid-model", {"prompt_tokens": 1000, "completion_tokens": 1000})
    with pytest.raises(BudgetExceeded):
        budget.check_before_call()
    assert budget.estimated_cost == Decimal("4.0") and budget.models_used == {"paid-model": 2}


# ---------------- ResilientLLMClient ----------------

def resilient(*models, **options):
    return ResilientLLMClient(models[0], list(models[1:]), retry_policy=RetryPolicy(max_attempts=2),
                              **no_sleep, **options)


def test_fallback_after_retries_and_circuit_skips_the_dead_model():
    primary, backup = FakeModel("big", make_openai_error("503")), FakeModel("small", "from backup")
    client = resilient(primary, backup, failure_threshold=2)
    for _ in range(3):
        assert client.send_prompt("s", "u") == "from backup"
    assert primary.calls == 4                                  # 2 requests x 2 attempts, then the circuit opened
    assert client.health() == {"big": OPEN, "small": CLOSED}
    assert client.stats.counts["circuit_open_skips"] == 1 and client.model_name == "small"


def test_unavailable_model_is_not_retried_and_bad_request_has_no_fallback():
    primary, backup = FakeModel("big", http_error(404)), FakeModel("small", "ok")
    assert resilient(primary, backup).send_prompt("s", "u") == "ok" and primary.calls == 1

    primary, backup = FakeModel("big", http_error(400)), FakeModel("small", "ok")
    with pytest.raises(BadRequestError):
        resilient(primary, backup).send_prompt("s", "u")
    assert backup.calls == 0


def test_all_models_failed_names_every_problem():
    client = resilient(FakeModel("big", make_openai_error("503")), FakeModel("small", make_openai_error("timeout")))
    with pytest.raises(AllModelsFailed, match="big.*small"):
        client.send_prompt("s", "u")


def test_cache_hit_needs_no_model_and_only_safe_replies_are_cached():
    primary = FakeModel("big", "answer")
    client = resilient(primary, cache=ResponseCache())
    with use_budget(RequestBudget()) as budget:
        client.send_prompt("s", "u")
        client.send_prompt("s", "u")
        client.send_prompt("s", "u", temperature=0.7)              # never cached
        client.send_prompt("s", "u", temperature=0.7)
    assert primary.calls == 3 and budget.cache_hits == 1 and budget.llm_calls == 3

    primary, backup = FakeModel("big", make_openai_error("503")), FakeModel("small", "backup answer")
    client = resilient(primary, backup, cache=ResponseCache())
    client.send_prompt("s", "u")
    assert len(client.cache) == 0                              # fallback replies are not cached


# ---------------- Chaos ----------------

def test_chaos_is_repeatable():
    def pattern():
        chaos = ChaosLLMClient(FakeModel("m", "ok"), failure_rate=0.5, seed=42)
        results = []
        for _ in range(10):
            try:
                results.append(chaos.send_prompt("s", "u"))
            except Exception as error:                         # noqa: BLE001
                results.append(type(error).__name__)
        return results
    assert pattern() == pattern() and "ok" in pattern() and len(set(pattern())) > 1
    with pytest.raises(ValueError):
        ChaosLLMClient(FakeModel("m", "ok"), failure_rate=2)


# ---------------- SupportService: the user always gets a reply ----------------

def ask(llm, question="Where is ORD-100001?", limits=RequestLimits()):
    async def body():
        async with McpToolbox(server) as toolbox:
            return await SupportService(llm, toolbox, limits=limits).answer(question)
    return anyio.run(body)


TOOL_STEP = json.dumps({"tool": "get_order_status", "arguments": {"order_id": "ORD-100001"}})
ANSWER = json.dumps({"answer": "It is shipped."})


def test_normal_reply_reports_what_it_used():
    model = FakeModel("big", TOOL_STEP, ANSWER)
    reply = ask(resilient(model))
    assert reply.ok and reply.text == "It is shipped." and reply.models_used == {"big": 2} and reply.tokens == 240


def test_degraded_replies_are_friendly():
    down = resilient(FakeModel("big", make_openai_error("503")))
    reply = ask(down)
    assert not reply.ok and reply.problem == "all_models_failed" and reply.text == FRIENDLY_REPLIES["all_models_failed"]

    one_call_only = ask(resilient(FakeModel("big", TOOL_STEP, ANSWER)), limits=RequestLimits(max_llm_calls=1))
    assert one_call_only.problem == "budget_exceeded" and one_call_only.llm_calls == 1

    class Broken(FakeModel):
        def send_prompt(self, *args, **kwargs):
            raise KeyError("a bug in our code")
    assert ask(Broken("big")).problem == "bug"


def test_overall_deadline_covers_a_hanging_model():
    class Slow(FakeModel):
        def send_prompt(self, *args, **kwargs):
            time.sleep(1.0)
            return ANSWER
    reply = ask(Slow("big"), limits=RequestLimits(max_seconds=0.3))
    assert reply.problem == "deadline" and reply.seconds < 0.9
