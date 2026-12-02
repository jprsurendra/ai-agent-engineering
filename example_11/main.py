"""
main.py: an agent that gets ALL its tools from the ShopEasy MCP server.

How to run (from inside this folder):
    cd example_11
    python3 main.py            # starts the server, answers the sample questions
    python3 main.py --chat     # your own questions (type 'quit' to stop)
    python3 main.py --list     # only show what the server offers (no LLM needed)
    python3 -m pytest -q       # tests, no Ollama needed

Needs .env with BASE_URL, API_KEY and MODEL (not for --list).
"""
import os
import sys
from pathlib import Path

import anyio
from dotenv import load_dotenv
from mcp import StdioServerParameters

from agent import McpToolAgent
from llm import LLMClient
from mcp_client import McpToolbox

THIS_FOLDER = Path(__file__).resolve().parent

# How to start the server: the same Python, our run_server.py, in this folder.
SHOP_SERVER = StdioServerParameters(command=sys.executable, args=[str(THIS_FOLDER / "run_server.py")],
                                    cwd=str(THIS_FOLDER))

SAMPLE_QUESTIONS = [
    "Where is my order ORD-100001?",
    "Can I still return ORD-100003? It is an office chair.",
    "How much revenue did we make in the last 30 days, and what were the top 3 products?",
    "Is there a warranty on furniture?",
    "Where is order ORD-999999?",
]


async def list_server() -> None:
    async with McpToolbox(SHOP_SERVER) as toolbox:
        print(f"Connected to MCP server '{toolbox.server_name}'\n\nTOOLS (the model may call these):")
        print(toolbox.build_tool_menu_for_llm())
        print("\nRESOURCES (the app may read these):")
        for uri in await toolbox.list_resources():
            print(f"- {uri}")
        print("\npolicy://index ->\n" + await toolbox.read_resource("policy://index"))


async def run_agent(chat: bool) -> None:
    load_dotenv()
    llm_client = LLMClient(base_url=os.environ["BASE_URL"], api_key=os.environ["API_KEY"],
                           model_name=os.environ["MODEL"])
    # The server process lives exactly as long as this 'async with' block.
    async with McpToolbox(SHOP_SERVER) as toolbox:
        print(f"Connected to MCP server '{toolbox.server_name}', tools: {', '.join(toolbox.tool_names)}")
        agent = McpToolAgent(llm_client, toolbox)
        if chat:
            print("Ask about orders (ORD-100001 to ORD-100004), sales or shop policies. Type 'quit' to stop.")
            while (question := (await anyio.to_thread.run_sync(input, "\nYou   : ")).strip()).lower() \
                    not in {"quit", "exit"}:
                if question:
                    print(f"\nAgent : {(await agent.ask(question)).answer}")
        else:
            for question in SAMPLE_QUESTIONS:
                print("\n" + "=" * 90 + f"\nYou   : {question}")
                print(f"\nAgent : {(await agent.ask(question)).answer}")


if __name__ == "__main__":
    if "--list" in sys.argv:
        anyio.run(list_server)
    else:
        anyio.run(run_agent, "--chat" in sys.argv)
