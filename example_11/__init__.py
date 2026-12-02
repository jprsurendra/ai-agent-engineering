"""
example_11: MCP Server + Client.

    shop_server/  the MCP SERVER: shop_data.py (plain logic) + server.py (tools and resources)
    run_server.py starts the server on stdio (main.py does this for you)
    mcp_client/   McpToolbox: connect, discover tools, build the LLM menu, call tools
    agent/        McpToolAgent: the tool loop, with tools discovered from the server
    policies/     the shop's policy documents

How to run (from inside this folder):
    cd example_11
    python3 main.py --list
    python3 main.py
    python3 -m pytest -q
"""
