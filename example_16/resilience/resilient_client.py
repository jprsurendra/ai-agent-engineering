"""
resilient_client.py: one LLM client that puts all the protections together.

It has the SAME send_prompt() as LLMClient, so the agent does not change at all.

    send_prompt()
      │
      ├─ 1. CACHE       same request seen recently (temperature 0)?  -> return it, no call
      ├─ 2. BUDGET      too many calls / tokens / seconds for this request?  -> BudgetExceeded
      │
      ├─ 3. for each model: primary, then fallbacks
      │        CIRCUIT BREAKER open?          -> skip this model at once
      │        RETRY transient errors          (backoff + jitter)
      │        success                         -> charge budget, store in cache, return
      │        transient failures used up / model unavailable  -> next model
      │        bad request (400)               -> raise: another model will not fix our bug
      │
      └─ 4. nothing worked  -> AllModelsFailed

Order matters: the breaker is OUTSIDE the retries. One "failure" for the breaker
is one request that failed after all its retries, not every single attempt.
"""
import logging
import threading
from collections import Counter
from dataclasses import dataclass, field

from .budget import current_budget
from .cache import ResponseCache
from .circuit_breaker import CircuitBreaker
from .errors import AllModelsFailed, BadRequestError, BudgetExceeded, CircuitOpenError, LLMError, classify
from .retry import RetryPolicy, call_with_retry

log = logging.getLogger("shopeasy.resilience")


@dataclass
class ResilienceStats:
    """Counters for the whole process (what a /metrics endpoint would show)."""

    counts: Counter = field(default_factory=Counter)   # calls, retries, fallbacks, cache_hits, ...
    calls_per_model: Counter = field(default_factory=Counter)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, name: str, model: str | None = None) -> None:
        with self.lock:
            self.counts[name] += 1
            if model:
                self.calls_per_model[model] += 1


class ResilientLLMClient:
    def __init__(self, primary, fallbacks: list | None = None, retry_policy: RetryPolicy = RetryPolicy(),
                 cache: ResponseCache | None = None, failure_threshold: int = 3, reset_after_seconds: float = 30.0,
                 sleep=None, clock=None):
        """
        primary, fallbacks  objects with send_prompt(), model_name and last_usage (LLMClient)
        cache               None = no caching
        sleep, clock        replaceable in tests (no real waiting)
        """
        self.models = [primary, *(fallbacks or [])]
        names = [model.model_name for model in self.models]
        if len(set(names)) != len(names):
            raise ValueError(f"every model must be different, got {names}")
        self.retry_policy = retry_policy
        self.cache = cache
        clock_options = {"clock": clock} if clock else {}
        self.breakers = {name: CircuitBreaker(name, failure_threshold, reset_after_seconds, **clock_options)
                         for name in names}
        self._sleep_options = {"sleep": sleep} if sleep else {}
        self.stats = ResilienceStats()
        self._local = threading.local()        # per-thread: last_usage / last_model of THIS caller

    # The agent and the tracer read these after a call, like on LLMClient.
    @property
    def model_name(self) -> str:
        return getattr(self._local, "model_name", self.models[0].model_name)

    @property
    def last_usage(self) -> dict:
        return getattr(self._local, "usage", {})

    def send_prompt(self, system_prompt: str, user_message: str, temperature: float = 0.0,
                    conversation_history: list[dict] | None = None) -> str:
        budget = current_budget()

        # 1. cache
        cache_key = None
        if self.cache is not None and temperature == 0:
            cache_key = ResponseCache.make_key(self.models[0].model_name, system_prompt, user_message,
                                               temperature, conversation_history)
            cached = self.cache.get(cache_key)
            if cached:
                self.stats.add("cache_hits")
                if budget:
                    budget.cache_hits += 1
                self._local.usage, self._local.model_name = {}, self.models[0].model_name
                return cached[0]

        # 2. budget
        if budget:
            try:
                budget.check_before_call()
            except BudgetExceeded:
                self.stats.add("budget_exceeded")
                raise

        # 3. models in order
        problems = []
        for position, model in enumerate(self.models):
            if position > 0:
                self.stats.add("fallbacks")
                log.warning("falling back to %s", model.model_name)
            try:
                reply = self.breakers[model.model_name].call(
                    lambda: call_with_retry(
                        lambda: model.send_prompt(system_prompt, user_message, temperature=temperature,
                                                  conversation_history=conversation_history),
                        self.retry_policy, on_retry=lambda *info: self._count_retry(model.model_name, *info),
                        **self._sleep_options))
            except CircuitOpenError as error:
                self.stats.add("circuit_open_skips")
                log.warning("skipped %s: circuit open", model.model_name)
                problems.append(str(error))
                continue
            except BadRequestError:
                self.stats.add("bad_requests")
                raise
            except LLMError as error:
                problems.append(f"{model.model_name}: {error}")
                log.warning("model %s failed: %s", model.model_name, error)
                continue
            except Exception as raw_error:                      # noqa: BLE001
                problems.append(f"{model.model_name}: {classify(raw_error)}")
                continue

            usage = dict(getattr(model, "last_usage", {}) or {})
            self._local.usage, self._local.model_name = usage, model.model_name
            self.stats.add("calls", model.model_name)
            if budget:
                budget.charge(model.model_name, usage)
            if cache_key and position == 0:      # only cache the primary model's replies
                self.cache.put(cache_key, reply, usage)
            return reply

        self.stats.add("all_models_failed")
        raise AllModelsFailed("; ".join(problems))

    def _count_retry(self, model_name: str, attempt: int, error: Exception, wait: float) -> None:
        self.stats.add("retries")
        log.warning("%s attempt %d failed (%s); retrying in %.1f s", model_name, attempt, error, wait)

    def health(self) -> dict:
        """What a /health endpoint would return."""
        return {name: breaker.state for name, breaker in self.breakers.items()}
