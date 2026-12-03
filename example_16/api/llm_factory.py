"""llm_factory.py: build the resilient LLM client from .env (the same setup as example 15's main.py)."""
import os

from llm import LLMClient
from resilience import ChaosLLMClient, ResilientLLMClient, ResponseCache, RetryPolicy


def build_llm_from_env() -> ResilientLLMClient:
    """
    MODEL, FALLBACK_MODELS (comma separated), LLM_TIMEOUT_SECONDS,
    CHAOS_RATE (0-1, demo only: the primary model fails this share of calls).
    """
    timeout = float(os.environ.get("LLM_TIMEOUT_SECONDS", "60"))

    def client(model_name: str) -> LLMClient:
        return LLMClient(base_url=os.environ["BASE_URL"], api_key=os.environ["API_KEY"], model_name=model_name,
                         timeout_seconds=timeout)

    primary = client(os.environ["MODEL"])
    chaos_rate = float(os.environ.get("CHAOS_RATE", "0") or 0)
    if chaos_rate:
        primary = ChaosLLMClient(primary, chaos_rate)
    fallbacks = [client(name.strip()) for name in os.environ.get("FALLBACK_MODELS", "").split(",") if name.strip()]
    return ResilientLLMClient(primary, fallbacks, retry_policy=RetryPolicy(max_attempts=3),
                              cache=ResponseCache(max_entries=500, ttl_seconds=600))
