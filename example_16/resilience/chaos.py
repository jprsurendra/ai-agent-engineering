"""
chaos.py: make a model FAIL on purpose, to see the protections work. (chaos testing)

You cannot trust retries, fallbacks and circuit breakers that have never been
triggered. ChaosLLMClient wraps a real client and turns some calls into the
errors real servers produce: timeouts, 503 Service Unavailable, 429 Too Many Requests.

    python3 main.py --chaos 0.5      # the primary model fails half of its calls

Seeded random: the same --chaos value gives the same pattern of failures every run.
NEVER use this outside a demo or a test.
"""
import importlib
import random

import openai


def _http_library():
    """The HTTP library openai is built on: normally httpx (some builds ship a fork named httpx2)."""
    for name in ("httpx", "httpx2"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise ImportError("openai's HTTP library (httpx) is not installed")


FAILURES = ("timeout", "503", "429")


def make_openai_error(kind: str) -> Exception:
    httpx = _http_library()
    request = httpx.Request("POST", "http://chaos.local/v1/chat/completions")
    if kind == "timeout":
        return openai.APITimeoutError(request=request)
    status = int(kind)
    response = httpx.Response(status, request=request, headers={"retry-after": "1"} if status == 429 else {})
    error_class = openai.RateLimitError if status == 429 else openai.InternalServerError
    return error_class(f"chaos: simulated HTTP {status}", response=response, body=None)


class ChaosLLMClient:
    def __init__(self, llm_client, failure_rate: float, seed: int = 42):
        if not 0 <= failure_rate <= 1:
            raise ValueError("failure_rate must be between 0 and 1")
        self.llm_client = llm_client
        self.failure_rate = failure_rate
        self.rng = random.Random(seed)
        self.model_name = llm_client.model_name
        self.injected = 0

    @property
    def last_usage(self) -> dict:
        return getattr(self.llm_client, "last_usage", {})

    def send_prompt(self, *args, **kwargs) -> str:
        if self.rng.random() < self.failure_rate:
            self.injected += 1
            raise make_openai_error(self.rng.choice(FAILURES))
        return self.llm_client.send_prompt(*args, **kwargs)
