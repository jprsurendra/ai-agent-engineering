"""
circuit_breaker.py: stop calling a model that keeps failing, and try it again later.

Without a breaker, every request waits for the full timeout x retries of a dead
model before using the fallback: 3 x 60 s = 3 minutes per request. With it,
after a few failures we skip the dead model at once (fail fast).

    CLOSED ──(failure_threshold failures in a row)──► OPEN ──(reset_after_seconds)──► HALF_OPEN
      ▲                                                 ▲                                  │
      └──────────────────── success ────────────────────┼──────────────── 1 trial call ────┘
                                                        └──────────────── trial fails ─────┘
    CLOSED     normal: calls go through
    OPEN       calls are refused immediately with CircuitOpenError
    HALF_OPEN  ONE trial call is allowed; success closes the circuit, failure opens it again

Only TRANSIENT failures count. A 400 (our own bug) says nothing about the model's health.
"""
import threading
import time
from collections.abc import Callable
from typing import TypeVar

from .errors import CircuitOpenError, TransientLLMError

T = TypeVar("T")

CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"


class CircuitBreaker:
    def __init__(self, name: str, failure_threshold: int = 3, reset_after_seconds: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_after_seconds = reset_after_seconds
        self.clock = clock                    # replaceable in tests
        self.state = CLOSED
        self.consecutive_failures = 0
        self.opened_at = 0.0
        self._lock = threading.Lock()         # several requests may share one breaker

    def call(self, function: Callable[[], T]) -> T:
        with self._lock:
            if self.state == OPEN:
                if self.clock() - self.opened_at < self.reset_after_seconds:
                    raise CircuitOpenError(f"circuit for '{self.name}' is open (recent failures); skipped")
                self.state = HALF_OPEN                       # time is up: allow one trial
        try:
            result = function()
        except TransientLLMError:
            self._record_failure()
            raise
        self._record_success()
        return result

    def _record_failure(self) -> None:
        with self._lock:
            self.consecutive_failures += 1
            if self.state == HALF_OPEN or self.consecutive_failures >= self.failure_threshold:
                self.state, self.opened_at = OPEN, self.clock()

    def _record_success(self) -> None:
        with self._lock:
            self.state, self.consecutive_failures = CLOSED, 0
