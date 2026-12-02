"""
example_12: Remote MCP server with tokens, roles, WRITE tools and human confirmation.

    shop_server/  access.py   tokens -> roles -> permissions
                  server.py   tools; WRITE tools ask the human to confirm (MCP elicitation)
                  http_app.py token check in front of the streamable-http app
                  shop_data.py business logic, incl. cancel_order and request_return
    run_server.py starts the HTTP server (keep it running)
    mcp_client/   McpToolbox over HTTP: token, confirm() for the human, tool calls
    agent/        McpToolAgent (same loop as example 11)

How to run (from inside this folder):
    cd example_12
    python3 run_server.py      # terminal 1
    python3 main.py            # terminal 2
    python3 -m pytest -q
"""
