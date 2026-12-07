"""
main.py: the agent, connected to the REMOTE ShopEasy MCP server over HTTP.

How to run (from inside this folder), two terminals:
    cd example_12
    python3 run_server.py                  # terminal 1: the server (keep it running)
    python3 main.py                        # terminal 2: sample requests as the 'support' role
    python3 main.py --as analyst           #             the same requests as the 'analyst' role
    python3 main.py --chat                 #             your own requests
    python3 main.py --list                 #             what the server offers (no LLM needed)
    python3 -m pytest -q                   # tests (they start their own server), no Ollama needed

Needs .env with BASE_URL, API_KEY, MODEL, SHOP_SUPPORT_TOKEN, SHOP_ANALYST_TOKEN
(optional SHOP_MCP_URL, default http://127.0.0.1:8765/mcp).
The tokens come from: python3 -m shop_server.make_token --client support_bot --preset support
(and --client analyst_bot --preset analyst). The server stores only their hashes.
"""
import argparse
import os
import sys

import anyio
from dotenv import load_dotenv

from agent import McpToolAgent
from llm import LLMClient
from mcp_client import McpToolbox, ServerConnectionError

DEFAULT_URL = "http://127.0.0.1:8765/mcp"

SAMPLE_REQUESTS = [
    "Where is my order ORD-100005?",
    "Please cancel my order ORD-100005, I don't need it any more.",
    "Cancel ORD-100001 please.",                                       # shipped: the server refuses
    "I want to return ORD-100002, the bedsheet colour is not what I ordered.",
    "What were our total sales in the last 30 days?",                  # support token has no sales:read scope
]


async def ask_human_in_terminal(question: str) -> bool:
    """The server's confirmation question, answered by the PERSON at the keyboard. Only 'yes'/'y' means yes."""
    print(f"\n   >>> The server asks: {question}")
    reply = await anyio.to_thread.run_sync(input, "   >>> Type yes to confirm, anything else to cancel: ")
    return reply.strip().lower() in {"yes", "y"}


async def show_server(url: str, token: str) -> None:
    async with McpToolbox(url, token) as toolbox:
        print(f"Connected to '{toolbox.server_name}' at {url}\n")
        print(toolbox.build_tool_menu_for_llm())


async def run_agent(url: str, token: str, role: str, chat: bool) -> None:
    llm_client = LLMClient(base_url=os.environ["BASE_URL"], api_key=os.environ["API_KEY"],
                           model_name=os.environ["MODEL"])
    async with McpToolbox(url, token, confirm=ask_human_in_terminal) as toolbox:
        print(f"Connected to '{toolbox.server_name}' at {url} as role '{role}'")
        agent = McpToolAgent(llm_client, toolbox)
        if chat:
            print("Orders: ORD-100001 to ORD-100005. Type 'quit' to stop.")
            while (request := (await anyio.to_thread.run_sync(input, "\nYou   : ")).strip()).lower() \
                    not in {"quit", "exit"}:
                if request:
                    print(f"\nAgent : {(await agent.ask(request)).answer}")
        else:
            for request in SAMPLE_REQUESTS:
                print("\n" + "=" * 90 + f"\nYou   : {request}")
                print(f"\nAgent : {(await agent.ask(request)).answer}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent using the ShopEasy MCP server over HTTP")
    parser.add_argument("--as", dest="role", choices=["support", "analyst"], default="support")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--list", action="store_true")
    options = parser.parse_args()

    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    url = os.environ.get("SHOP_MCP_URL", DEFAULT_URL)
    token = os.environ.get(f"SHOP_{options.role.upper()}_TOKEN", "")
    try:
        if options.list:
            anyio.run(show_server, url, token)
        else:
            anyio.run(run_agent, url, token, options.role, options.chat)
    except ServerConnectionError as error:
        sys.exit(f"Cannot connect: {error}")


if __name__ == "__main__":
    main()
