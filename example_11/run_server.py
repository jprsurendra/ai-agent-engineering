"""
run_server.py: start the ShopEasy MCP server on stdio.

You normally do not run this yourself: the MCP client (main.py) starts it as a
child process. You use it directly when connecting ANOTHER client, e.g. the MCP Inspector:

    npx @modelcontextprotocol/inspector python3 run_server.py

Do not print() anything here: stdout belongs to the protocol.
"""
from shop_server import server

if __name__ == "__main__":
    server.run("stdio")
