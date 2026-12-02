"""
run_server.py: start the ShopEasy MCP server as an HTTP service.

    cd example_12
    python3 run_server.py                 # http://127.0.0.1:8765/mcp
    python3 run_server.py --port 9000

Needs SHOP_SUPPORT_TOKEN and SHOP_ANALYST_TOKEN in .env (see README).
Leave it running in its own terminal; start main.py in another one.
The server prints an audit line for every WRITE (to stderr).
"""
import argparse
import logging
import sys

import uvicorn
from dotenv import load_dotenv

from shop_server import MCP_PATH, AccessConfigError, build_app, load_tokens

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ShopEasy MCP server (streamable-http)")
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this computer only (safest)")
    parser.add_argument("--port", type=int, default=8765)
    options = parser.parse_args()

    load_dotenv()
    try:
        tokens = load_tokens()
    except AccessConfigError as error:
        sys.exit(f"Cannot start: {error}")

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s", stream=sys.stderr)
    logging.getLogger("shopeasy.audit").setLevel(logging.INFO)
    print(f"ShopEasy MCP server on http://{options.host}:{options.port}{MCP_PATH}  (Ctrl+C to stop)",
          file=sys.stderr)
    uvicorn.run(build_app(tokens, host=options.host), host=options.host, port=options.port, log_level="warning")
