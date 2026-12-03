"""
main.py: the ShopEasy agent with production protections:
retries, timeouts, fallback models, circuit breakers, a response cache and per-request budgets.

How to run (from inside this folder):
    cd example_15
    python3 main.py                    # sample questions, asked twice (2nd round: cache hits), then stats
    python3 main.py --chaos 0.4        # the primary model fails 40% of its calls: watch retries and fallbacks
    python3 main.py --primary-down     # the primary model fails every call: watch the circuit breaker
    python3 main.py --chat
    python3 -m pytest -q               # tests, no Ollama needed

.env:
    BASE_URL, API_KEY, MODEL                 primary model, e.g. qwen2.5:3b
    FALLBACK_MODELS=qwen2.5:1.5b             optional, comma separated, tried in this order
    LLM_TIMEOUT_SECONDS=60                   optional

The agent and the MCP server are the ones from examples 11 and 14 (with example 14's winning prompt).
"""
import argparse
import logging
import os
import sys

import anyio
from dotenv import load_dotenv

from llm import LLMClient
from mcp_client import McpToolbox
from resilience import ChaosLLMClient, ResilientLLMClient, ResponseCache, RetryPolicy
from service import ServiceReply, SupportService
from shop_server import server

SAMPLE_QUESTIONS = [
    "Where is my order ORD-100001?",
    "Can I get a refund for ORD-100002?",
    "What was our revenue in the last 30 days?",
    "Is furniture covered by warranty?",
]


def build_llm(options) -> ResilientLLMClient:
    timeout = float(os.environ.get("LLM_TIMEOUT_SECONDS", "60"))

    def client(model_name: str) -> LLMClient:
        return LLMClient(base_url=os.environ["BASE_URL"], api_key=os.environ["API_KEY"], model_name=model_name,
                         timeout_seconds=timeout)

    primary = client(os.environ["MODEL"])
    if options.primary_down:
        primary = ChaosLLMClient(primary, failure_rate=1.0)
    elif options.chaos:
        primary = ChaosLLMClient(primary, failure_rate=options.chaos)
    fallbacks = [client(name.strip()) for name in os.environ.get("FALLBACK_MODELS", "").split(",") if name.strip()]
    if (options.chaos or options.primary_down) and not fallbacks:
        print("Tip: set FALLBACK_MODELS=qwen2.5:1.5b in .env to see fallbacks work.\n")
    return ResilientLLMClient(primary, fallbacks, retry_policy=RetryPolicy(max_attempts=3),
                              cache=ResponseCache(max_entries=500, ttl_seconds=600),
                              failure_threshold=3, reset_after_seconds=30)


def describe(reply: ServiceReply) -> str:
    models = ", ".join(f"{name} x{count}" for name, count in reply.models_used.items()) or "no model call"
    status = "ok" if reply.ok else f"DEGRADED: {reply.problem}"
    return (f"   [{status} | {models} | {reply.llm_calls} LLM calls, {reply.cache_hits} from cache | "
            f"{reply.tokens:,} tokens | {reply.seconds:.1f} s]")


def print_stats(llm: ResilientLLMClient) -> None:
    counts = llm.stats.counts
    print("\n" + "=" * 90 + "\nRESILIENCE STATS (what a /metrics endpoint would show)")
    print("   " + ", ".join(f"{name} {counts[name]}" for name in
                            ("calls", "cache_hits", "retries", "fallbacks", "circuit_open_skips",
                             "all_models_failed", "budget_exceeded")))
    print(f"   calls per model: {dict(llm.stats.calls_per_model) or '-'}")
    print(f"   circuit breakers (/health): {llm.health()}")


async def run(options) -> None:
    llm = build_llm(options)
    async with McpToolbox(server) as toolbox:
        service = SupportService(llm, toolbox)
        if options.chat:
            print("Ask about orders, sales or policies. Type 'quit' to stop.")
            while (question := (await anyio.to_thread.run_sync(input, "\nYou   : ")).strip()).lower() \
                    not in {"quit", "exit"}:
                if question:
                    reply = await service.answer(question)
                    print(f"\nAgent : {reply.text}\n{describe(reply)}")
        else:
            for round_number in (1, 2):
                print(f"\n----- round {round_number}" + (" (same questions: watch the cache)" if round_number == 2 else ""))
                for question in SAMPLE_QUESTIONS:
                    reply = await service.answer(question)
                    print(f"\nYou   : {question}\nAgent : {reply.text}\n{describe(reply)}")
    print_stats(llm)


def main() -> None:
    parser = argparse.ArgumentParser(description="Production-ready ShopEasy agent")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--chaos", type=float, default=0.0, metavar="RATE", help="primary fails this share of calls")
    parser.add_argument("--primary-down", action="store_true", help="primary fails every call")
    options = parser.parse_args()
    load_dotenv()
    logging.basicConfig(level=logging.WARNING, format="   (log) %(name)s: %(message)s", stream=sys.stderr, force=True)
    anyio.run(run, options)


if __name__ == "__main__":
    main()
