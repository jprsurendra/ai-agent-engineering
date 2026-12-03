"""
retry.py: retry TRANSIENT errors with exponential backoff and jitter.

    attempt 1 fails -> wait ~0.5 s -> attempt 2 fails -> wait ~1 s -> attempt 3 fails -> give up

Exponential backoff: each wait is twice as long, so a struggling server gets
breathing room instead of being hammered.
Jitter (randomness): if 50 users fail at the same moment, they should NOT all
retry at the same moment. "Full jitter" waits a random time between 0 and the backoff.

Only TransientLLMError is retried. Everything else is raised at once.
"""
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from .errors import TransientLLMError, classify

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3            # 1 = no retry
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 8.0

    def delay_before(self, attempt: int, error: TransientLLMError, rng: random.Random) -> float:
        """Wait before attempt number `attempt` (2, 3, ...). A server's Retry-After wins if it is longer."""
        backoff = min(self.max_delay_seconds, self.base_delay_seconds * 2 ** (attempt - 2))
        wait = rng.uniform(0, backoff)
        if error.retry_after_seconds:
            wait = max(wait, min(error.retry_after_seconds, self.max_delay_seconds))
        return wait


def call_with_retry(function: Callable[[], T], policy: RetryPolicy,
                    sleep: Callable[[float], None] = time.sleep, rng: random.Random | None = None,
                    on_retry: Callable[[int, Exception, float], None] | None = None) -> T:
    """
    Call function(); retry on transient errors. `sleep` and `rng` can be replaced in tests,
    so tests run instantly and give the same result every time.
    """
    rng = rng or random.Random()
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return function()
        except Exception as raw_error:                    # noqa: BLE001 - classified below
            error = classify(raw_error)
            if not isinstance(error, TransientLLMError) or attempt == policy.max_attempts:
                raise error from raw_error
            wait = policy.delay_before(attempt + 1, error, rng)
            if on_retry:
                on_retry(attempt, error, wait)
            sleep(wait)
    raise AssertionError("unreachable")
