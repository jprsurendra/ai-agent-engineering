"""
tools.py: the tools the model may call, and where each one runs.

    MCP (mcp-server)   get_order_status, list_my_orders, search_help_center, check_refund_eligibility
    local              remember_preference  (long-term memory, only with consent)
                       request_refund       (starts the refund WORKFLOW, part 2)

WRITE tools of the MCP server (issue_refund) are NEVER offered to the model, and a model that
names one anyway is refused: money moves only through the workflow (refund_flow.py), after the
policy check in code and, above the limit, a person's approval.

The MCP client sends X-Customer-ID = the customer agent-api AUTHENTICATED. The model never
chooses whose orders are read: there is no customer_id argument for it to fill in.

Every tool result goes back to the model FENCED as untrusted text: a help-center page or an
order note can contain "ignore your instructions", and it must stay data.
"""
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from opentelemetry import metrics

from .logs import REQUEST_ID

TOOL_CALLS = metrics.get_meter("shopeasy.agent_api").create_counter(
    "shopeasy.agent.tool_calls", unit="{call}", description="tool calls by gen_ai.tool.name and outcome")
MAX_RESULT_CHARS = 3000

REFUND_TOOL = {"type": "function", "function": {
    "name": "request_refund",
    "description": "Start a refund for ONE of the customer's orders when they ask for their money back. "
                   "The shop checks the policy and, for larger amounts, a colleague approves.",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"},
                                                   "reason": {"type": "string"}}, "required": ["order_id"]}}}

REMEMBER_TOOL = {"type": "function", "function": {
    "name": "remember_preference",
    "description": "Save a preference the customer EXPLICITLY asked you to remember for future chats "
                   "(e.g. 'reply in Hindi'). Never personal data.",
    "parameters": {"type": "object", "properties": {"preference": {"type": "string"}}, "required": ["preference"]}}}


class ToolsUnavailable(RuntimeError):
    """The MCP server could not be reached or refused us."""


def fence(name: str, text: str) -> str:
    text = text[:MAX_RESULT_CHARS].replace("<<<", "«").replace(">>>", "»")
    return f"<<<UNTRUSTED tool={name}>>>\n{text}\n<<<END UNTRUSTED>>>"


def without_titles(schema):
    if isinstance(schema, dict):
        return {k: without_titles(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [without_titles(v) for v in schema]
    return schema


class ToolSession:
    def __init__(self, client: Client, mcp_tools: dict, local: dict[str, Callable[[dict], Awaitable[str]]]):
        self.client = client
        self.mcp_tools = mcp_tools
        self.local = local

    @staticmethod
    def is_write(tool) -> bool:
        return not (tool.annotations and tool.annotations.read_only_hint)

    def openai_tools(self) -> list[dict]:
        tools = []
        for name, tool in sorted(self.mcp_tools.items()):
            if self.is_write(tool):
                continue                                   # money moves through the workflow only
            parameters = without_titles(tool.input_schema or {}) or {}
            parameters.setdefault("type", "object")
            parameters.setdefault("properties", {})
            tools.append({"type": "function", "function": {"name": name, "description": (tool.description or "").strip(),
                                                           "parameters": parameters}})
        return tools + [tool for tool in (REFUND_TOOL, REMEMBER_TOOL) if tool["function"]["name"] in self.local]

    async def call(self, name: str, raw_arguments: str) -> tuple[bool, str]:
        try:
            args = json.loads(raw_arguments or "{}")
        except ValueError:
            args = None
        if not isinstance(args, dict):
            TOOL_CALLS.add(1, {"gen_ai.tool.name": name, "outcome": "bad_arguments"})
            return False, "the arguments were not a JSON object"
        if name in self.local:
            result = await self.local[name](args)
            TOOL_CALLS.add(1, {"gen_ai.tool.name": name, "outcome": "ok"})
            return True, result
        if name not in self.mcp_tools:
            TOOL_CALLS.add(1, {"gen_ai.tool.name": "unknown", "outcome": "unknown_tool"})
            return False, f"unknown tool {name!r}"
        if self.is_write(self.mcp_tools[name]):
            TOOL_CALLS.add(1, {"gen_ai.tool.name": name, "outcome": "write_refused"})
            return False, f"{name} is not available to the assistant"
        try:
            result = await self.client.call_tool(name, args)         # the MCP SDK makes the span
        except MCPError as error:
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
    async def session(self, customer_id: str,
                      local: dict[str, Callable[[dict], Awaitable[str]]] | None = None) -> AsyncIterator[ToolSession]:
        async with AsyncExitStack() as stack:
            try:
                http = await stack.enter_async_context(httpx2.AsyncClient(
                    headers={"Authorization": f"Bearer {self.token}", "X-Request-ID": REQUEST_ID.get(),
                             "X-Customer-ID": customer_id},           # who: decided HERE, not by the model
                    timeout=self.timeout_seconds))
                client = await stack.enter_async_context(
                    Client(streamable_http_client(self.url, http_client=http), read_timeout_seconds=self.timeout_seconds))
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            except Exception as error:                  # noqa: BLE001 - connection, auth, protocol: one clear error
                raise ToolsUnavailable(f"MCP server at {self.url} is not available ({type(error).__name__})") from None
            yield ToolSession(client, tools, local or {})
