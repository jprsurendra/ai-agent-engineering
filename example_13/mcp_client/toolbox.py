"""
toolbox.py: McpToolbox, the CLIENT side. It connects to an MCP server and gives
the agent three things: the list of tools, a tool menu for the LLM, and call_tool().

    async with McpToolbox(server_target) as toolbox:
        print(toolbox.tool_names)                # discovered at RUN time, not imported
        outcome = await toolbox.call_tool("get_order_status", {"order_id": "ORD-100001"})

server_target can be:
    StdioServerParameters(...)   start the server as a child process and talk over stdin/stdout (real use)
    the MCPServer object itself  run it in memory, in the same process (tests)

Compare with ToolRegistry in earlier examples:
    ToolRegistry  tools are Python functions we imported; menu built from our own dicts
    McpToolbox    tools live in another program; menu built from what the SERVER tells us
The agent code barely changes. That is the point of MCP.
"""
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from mcp import Client
from mcp.shared.exceptions import MCPError
from mcp.types import Tool

ERROR_PREFIX = "Error executing tool "


@dataclass
class ToolOutcome:
    ok: bool
    text: str          # the tool's text result, or a short error message


class McpToolbox:
    def __init__(self, server_target: Any, timeout_seconds: float = 15.0, allowed_tools: set[str] | None = None):
        """
        timeout_seconds  a tool that takes longer is treated as failed (the server may hang)
        allowed_tools    optional allowlist on OUR side. The server decides what it offers;
                         we decide what our agent may use. None = everything the server offers.
        """
        self.server_target = server_target
        self.timeout_seconds = timeout_seconds
        self.allowed_tools = allowed_tools
        self.tools: dict[str, Tool] = {}
        self.server_name = ""
        self._client: Client | None = None
        self._exit_stack = AsyncExitStack()

    # ------------------------------------------------ connect / disconnect
    async def __aenter__(self) -> "McpToolbox":
        client = Client(self.server_target, read_timeout_seconds=self.timeout_seconds)
        self._client = await self._exit_stack.enter_async_context(client)   # handshake happens here
        self.server_name = client.server_info.name if client.server_info else "?"
        for tool in (await client.list_tools()).tools:
            if self.allowed_tools is None or tool.name in self.allowed_tools:
                self.tools[tool.name] = tool
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self._exit_stack.aclose()      # closes the session and stops the server process
        self._client = None

    @property
    def tool_names(self) -> list[str]:
        return sorted(self.tools)

    # ------------------------------------------------ for the LLM
    def build_tool_menu_for_llm(self) -> str:
        """
        One line per tool, built from the server's description and input schema:
            - top_products: Best-selling products ... | arguments: {"days": integer (required), "limit": integer (default 3)}
        """
        lines = []
        for name in self.tool_names:
            tool = self.tools[name]
            schema = tool.input_schema or {}
            required = set(schema.get("required", []))
            arguments = []
            for argument, details in schema.get("properties", {}).items():
                note = "required" if argument in required else f"default {details.get('default')}"
                arguments.append(f'"{argument}": {details.get("type", "any")} ({note})')
            lines.append(f"- {name}: {(tool.description or '').strip()} | arguments: {{{', '.join(arguments)}}}")
        return "\n".join(lines)

    # ------------------------------------------------ calling
    async def call_tool(self, tool_name: str, arguments: dict) -> ToolOutcome:
        """Never raises for tool problems: every failure becomes ToolOutcome(ok=False, ...)."""
        if self._client is None:
            raise RuntimeError("use 'async with McpToolbox(...)' first")
        if tool_name not in self.tools:
            return ToolOutcome(False, f"unknown tool '{tool_name}'. Available: {', '.join(self.tool_names)}")
        if not isinstance(arguments, dict):
            return ToolOutcome(False, "arguments must be a JSON object")
        try:
            result = await self._client.call_tool(tool_name, arguments)
        except MCPError as error:            # timeout, server crashed, protocol error
            return ToolOutcome(False, f"the tool server did not answer: {error}")
        text = "\n".join(block.text for block in result.content if getattr(block, "type", "") == "text").strip()
        if result.is_error:
            # "Error executing tool get_order_status: there is no order ORD-999999" -> "there is no order ORD-999999"
            if text.startswith(ERROR_PREFIX) and ": " in text:
                text = text.split(": ", 1)[1]
            return ToolOutcome(False, text or "the tool failed")
        return ToolOutcome(True, text)

    # ------------------------------------------------ resources (used by main.py --list)
    async def list_resources(self) -> list[str]:
        fixed = [str(resource.uri) for resource in (await self._client.list_resources()).resources]
        templates = [t.uri_template for t in (await self._client.list_resource_templates()).resource_templates]
        return fixed + templates

    async def read_resource(self, uri: str) -> str:
        contents = (await self._client.read_resource(uri)).contents
        return "\n".join(getattr(item, "text", "") for item in contents)
