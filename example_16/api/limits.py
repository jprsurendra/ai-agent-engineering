"""
limits.py: protect the agent (and the model behind it) from too much traffic.

Two different limits, two different questions:

    RateLimiter        is THIS client asking too often?        -> 429 Too Many Requests
                       (token bucket: N requests per minute per session / IP)
    ConcurrencyLimiter are too many agent runs going at once?  -> wait in line; 503 if the wait is too long
                       (a local Ollama on a CPU answers one or two prompts at a time;
                        50 parallel runs would make ALL of them slow and time out)

Both answer with a Retry-After header, so well-behaved clients know when to come back.
"""
import time
from collections.abc import Callable
from contextlib import asynccontextmanager

import anyio


class TooManyRequests(Exception):
    def __init__(self, retry_after_seconds: int):
        super().__init__(f"too many requests; retry after {retry_after_seconds} s")
        self.retry_after_seconds = retry_after_seconds


class ServerBusy(Exception):
    def __init__(self, retry_after_seconds: int):
        super().__init__("all agent slots are busy")
        self.retry_after_seconds = retry_after_seconds


class RateLimiter:
    """
    Token bucket: each key has a bucket of `per_minute` tokens that refills steadily.
    A request takes one token; an empty bucket means 429. Short bursts are fine,
    a constant flood is not.
    """

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic):
        self.capacity = float(per_minute)
        self.refill_per_second = per_minute / 60.0
        self.clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}       # key -> (tokens, last update)

    def check(self, key: str) -> None:
        now = self.clock()
        tokens, updated = self._buckets.get(key, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - updated) * self.refill_per_second)
        if tokens < 1:
            self._buckets[key] = (tokens, now)
            raise TooManyRequests(max(1, round((1 - tokens) / self.refill_per_second)))
        self._buckets[key] = (tokens - 1, now)
        if len(self._buckets) > 10_000:                          # forget idle clients, keep memory bounded
            self._buckets = {k: v for k, v in self._buckets.items() if now - v[1] < 120}


class ConcurrencyLimiter:
    def __init__(self, max_running: int, queue_timeout_seconds: float):
        self._slots = anyio.CapacityLimiter(max_running)
        self.queue_timeout_seconds = queue_timeout_seconds
        self.waiting = 0

    @property
    def running(self) -> int:
        return self._slots.borrowed_tokens

    @asynccontextmanager
    async def slot(self):
        self.waiting += 1
        try:
            with anyio.fail_after(self.queue_timeout_seconds):
                await self._slots.acquire()
        except TimeoutError:
            raise ServerBusy(retry_after_seconds=int(self.queue_timeout_seconds)) from None
        finally:
            self.waiting -= 1
        try:
            yield
        finally:
            self._slots.release()
