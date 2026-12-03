"""
example_15: Production-Ready Agent.

    resilience/   errors (kinds of failure), retry (backoff + jitter), circuit_breaker,
                  cache (LRU + TTL), budget (per request), resilient_client (all together),
                  chaos (inject failures on purpose)
    service.py    SupportService: always a reply, friendly messages when degraded
    llm/          LLMClient with an explicit timeout and the library's own retries OFF
    agent/, mcp_client/, shop_server/   from examples 11 and 14 (winning prompt adopted)

How to run (from inside this folder):
    cd example_15
    python3 main.py --chaos 0.4
    python3 -m pytest -q
"""
