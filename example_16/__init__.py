"""
example_16: the agent as a web API (FastAPI) with sessions, streaming and protection.

    api/          app.py (routes), sessions.py, limits.py (rate + concurrency), metrics.py,
                  schemas.py, settings.py, llm_factory.py
    static/       index.html: a small chat page that streams from /chat/stream
    run_api.py    starts the server (uvicorn, one worker)
    service.py, resilience/, agent/, mcp_client/, shop_server/   from example 15

How to run (from inside this folder):
    cd example_16
    python3 run_api.py          # then open http://127.0.0.1:8000
    python3 -m pytest -q
"""
