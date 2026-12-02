"""
example_13: Agent Evaluation and Observability.

    observability/  Tracer (spans -> traces/*.jsonl), TracedLLMClient, TracedToolbox, trace viewer
    evaluation/     golden_set.jsonl, EvalCase, deterministic checks, optional LLM judge,
                    EvalRunner, report (pass rates, flaky cases, latency, tokens, baseline comparison)
    agent/, mcp_client/, shop_server/   the agent and server from example 11 (the thing we evaluate)

How to run (from inside this folder):
    cd example_13
    python3 main.py
    python3 main.py --repeat 3 --compare
    python3 -m pytest -q
"""
