"""
budget.py: limits for ONE user request, so one bad request cannot run away.

An agent loop that goes wrong (a model that never answers in the right format,
a tool that keeps failing) can make many LLM calls. Each call costs time, and on
a paid API money. A budget stops it:

    max_llm_calls   e.g. 8      calls for one question
    max_tokens      e.g. 12000  prompt + completion tokens for one question
    max_seconds     e.g. 90     wall-clock time for one question

The budget is checked BEFORE every LLM call (not after), so the limit is never passed.

    with use_budget(RequestBudget(max_llm_calls=8)) as budget:
        answer = agent.ask(question)          # every LLM call inside is counted
    print(budget.llm_calls, budget.tokens, budget.estimated_cost)

use_budget() puts the budget in a ContextVar, so the LLM client finds it without
it being passed through every function (same trick as the tracer in example 13).
"""
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal

from .errors import BudgetExceeded

_current_budget: ContextVar["RequestBudget | None"] = ContextVar("current_budget", default=None)

# Price per 1000 tokens (input, output) in Rs. Local Ollama models cost 0 per call;
# fill in your provider's prices to see what a request WOULD cost on a paid API.
PRICES_PER_1K_TOKENS: dict[str, tuple[Decimal, Decimal]] = {}


@dataclass
class RequestBudget:
    max_llm_calls: int = 8
    max_tokens: int = 12000
    max_seconds: float = 90.0
    started_at: float = field(default_factory=time.monotonic)
    llm_calls: int = 0
    tokens: int = 0
    estimated_cost: Decimal = Decimal("0")
    cache_hits: int = 0
    models_used: dict[str, int] = field(default_factory=dict)       # {"qwen2.5:3b": 3, "qwen2.5:1.5b": 1}

    def check_before_call(self) -> None:
        if self.llm_calls >= self.max_llm_calls:
            raise BudgetExceeded(f"limit of {self.max_llm_calls} LLM calls reached")
        if self.tokens >= self.max_tokens:
            raise BudgetExceeded(f"limit of {self.max_tokens} tokens reached")
        if time.monotonic() - self.started_at >= self.max_seconds:
            raise BudgetExceeded(f"time limit of {self.max_seconds:.0f} s reached")

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.started_at

    def charge(self, model: str, usage: dict) -> None:
        """Record one finished (not cached) call."""
        prompt_tokens, completion_tokens = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
        self.llm_calls += 1
        self.models_used[model] = self.models_used.get(model, 0) + 1
        self.tokens += prompt_tokens + completion_tokens
        input_price, output_price = PRICES_PER_1K_TOKENS.get(model, (Decimal("0"), Decimal("0")))
        self.estimated_cost += (input_price * prompt_tokens + output_price * completion_tokens) / 1000


@contextmanager
def use_budget(budget: RequestBudget):
    token = _current_budget.set(budget)
    try:
        yield budget
    finally:
        _current_budget.reset(token)


def current_budget() -> RequestBudget | None:
    return _current_budget.get()
