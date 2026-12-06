"""
example_17: long-term memory. The web API of example 16 now remembers each customer across
conversations (preferences, city, language), summarises long chats, never stores PII,
and lets the customer see and delete what is remembered ("forget me").

    memory/       store.py (SQLite), embedder.py, pii.py, extractor.py, summarizer.py,
                  long_term.py (LongTermMemory: recall / remember / forget)

    api/          app.py (routes), sessions.py, limits.py (rate + concurrency), metrics.py,
                  schemas.py, settings.py, llm_factory.py
    static/       index.html: a small chat page that streams from /chat/stream
    run_api.py    starts the server (uvicorn, one worker)
    service.py, resilience/, agent/, mcp_client/, shop_server/   from example 15

How to run (from inside this folder):
    cd example_17
    python3 run_api.py          # then open http://127.0.0.1:8000
    python3 -m pytest -q
"""
