"""
errors.py: sort LLM errors into the few kinds that need DIFFERENT handling.

    kind               examples                                   what we do
    -----------------  -----------------------------------------  ----------------------------------
    TransientLLMError  timeout, connection refused, 429, 5xx      retry (with backoff), then fallback
    ModelUnavailable   401/403/404: bad key, model not pulled     do not retry; try the fallback model
    BadRequestError    400/422: request itself is wrong           do not retry, no fallback: fix the code
    BudgetExceeded     this request used too many calls/tokens    stop this request, answer politely
    CircuitOpenError   this model failed many times recently      skip it without calling (fail fast)
    AllModelsFailed    primary and every fallback failed          answer politely ("try again later")

Retrying a 400 is pointless (it fails the same way every time), and retrying
a timeout once or twice often works. That is why the KIND matters.
"""
import openai


class LLMError(Exception):
    """Base class: every error from the resilience layer is one of these."""


class TransientLLMError(LLMError):
    def __init__(self, message: str, retry_after_seconds: float | None = None):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds      # from a Retry-After header, if the server sent one


class ModelUnavailable(LLMError):
    pass


class BadRequestError(LLMError):
    pass


class BudgetExceeded(LLMError):
    pass


class CircuitOpenError(LLMError):
    pass


class AllModelsFailed(LLMError):
    pass


def _retry_after(error: openai.APIStatusError) -> float | None:
    try:
        value = error.response.headers.get("retry-after")
        return min(float(value), 60.0) if value else None
    except (AttributeError, TypeError, ValueError):
        return None


def classify(error: Exception) -> LLMError:
    """Turn any exception from the openai library into one of our kinds."""
    if isinstance(error, LLMError):
        return error
    if isinstance(error, (openai.APITimeoutError, openai.APIConnectionError)):   # timeout is a connection error
        return TransientLLMError(f"{type(error).__name__}: {error}")
    if isinstance(error, openai.APIStatusError):
        status = error.status_code
        if status == 429 or status >= 500:
            return TransientLLMError(f"HTTP {status}: {error.message}", _retry_after(error))
        if status in (401, 403, 404):
            return ModelUnavailable(f"HTTP {status}: {error.message}")
        return BadRequestError(f"HTTP {status}: {error.message}")
    return TransientLLMError(f"{type(error).__name__}: {error}")   # unknown: treat as temporary, but count it
