"""
run_api.py: start the ShopEasy agent web API.

    cd example_17
    python3 run_api.py                    # http://127.0.0.1:8000  (chat page), /docs (API docs)
    python3 run_api.py --port 9000

ONE worker process on purpose: sessions and the cache live in this process's memory.
(Long-term memory is in memory.db, SQLite, which several processes on ONE machine could share.)
More processes need a shared store (Redis) first; see the README.
"""
import argparse
import logging

import uvicorn
from dotenv import load_dotenv

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ShopEasy agent web API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    options = parser.parse_args()
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    uvicorn.run("api:create_app", factory=True, host=options.host, port=options.port, log_level="info")
