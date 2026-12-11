"""
tools.py: the MCP client side: one MCP session per request, against the STATELESS server.

A session per request costs one extra HTTP round trip (initialise + list_tools) and makes
every request independent: a restarted or scaled mcp-server needs no reconnect logic here.
"""
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError

from opentelemetry import metrics

from .logs import REQUEST_ID

TOOL_CALLS = metrics.get_meter("shopeasy.agent_api").create_counter(
    "shopeasy.agent.tool_calls", unit="{call}", description="tool calls by gen_ai.tool.name and outcome")


class ToolsUnavailable(RuntimeError):
    """The MCP server could not be reached or refused us."""


class McpSession:
    def __init__(self, client: Client, tools: dict):
        self.client = client
        self.tools = tools

    def menu(self) -> str:
        lines = []
        for name, tool in sorted(self.tools.items()):
            arguments = ", ".join(f'"{a}": {d.get("type", "any")}'
                                  for a, d in (tool.input_schema or {}).get("properties", {}).items())
            lines.append(f"- {name}: {' '.join((tool.description or '').split())} | args: {{{arguments}}}")
        return "\n".join(lines)

    async def call(self, name: str, args: dict) -> tuple[bool, str]:
        if name not in self.tools:
            TOOL_CALLS.add(1, {"gen_ai.tool.name": "unknown", "outcome": "unknown_tool"})
            return False, f"unknown tool {name!r}; available: {', '.join(sorted(self.tools))}"
        try:
            result = await self.client.call_tool(name, args)        # the MCP SDK makes the span and
        except MCPError as error:                                   # carries the trace context in _meta
            TOOL_CALLS.add(1, {"gen_ai.tool.name": name, "outcome": "protocol_error"})
            return False, f"the server could not run the tool: {error}"
        text = "\n".join(b.text for b in result.content if getattr(b, "type", "") == "text").strip()
        if result.is_error and text.startswith("Error executing tool ") and ": " in text:
            text = text.split(": ", 1)[1]
        TOOL_CALLS.add(1, {"gen_ai.tool.name": name, "outcome": "error" if result.is_error else "ok"})
        return not result.is_error, text or ("the tool failed" if result.is_error else "")


class McpTools:
    def __init__(self, url: str, token: str, timeout_seconds: float = 15.0):
        self.url = url
        self.token = token
        self.timeout_seconds = timeout_seconds

    @asynccontextmanager
    async def session(self) -> AsyncIterator[McpSession]:
        async with AsyncExitStack() as stack:
            try:
                http = await stack.enter_async_context(
                    httpx2.AsyncClient(headers={"Authorization": f"Bearer {self.token}",
                                                "X-Request-ID": REQUEST_ID.get()},       # follow it across services
                                       timeout=self.timeout_seconds))
                client = await stack.enter_async_context(
                    Client(streamable_http_client(self.url, http_client=http), read_timeout_seconds=self.timeout_seconds))
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            except Exception as error:                  # noqa: BLE001 - connection, auth, protocol: one clear error
                raise ToolsUnavailable(f"MCP server at {self.url} is not available ({type(error).__name__})") from None
            yield McpSession(client, tools)             # errors inside the request are NOT turned into this one
