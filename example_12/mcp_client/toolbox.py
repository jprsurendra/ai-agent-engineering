"""
toolbox.py: McpToolbox for a REMOTE MCP server (streamable-http) with a token.

Same job as in example 11 (discover tools, build the LLM menu, call tools), plus:

    token        sent as "Authorization: Bearer <token>" on every HTTP request
    confirm      an async function that asks the HUMAN a yes/no question.
                 The server uses it (MCP elicitation) before every WRITE.

    async with McpToolbox("http://127.0.0.1:8765/mcp", token, confirm=ask_in_terminal) as toolbox:
        outcome = await toolbox.call_tool("cancel_order", {"order_id": "ORD-100005"})
        # the server asks "Cancel order ORD-100005 ...?" -> confirm() -> the human answers

Who answers the question matters. confirm() must ask a PERSON. Never let the LLM
answer it: then the confirmation would protect nothing.
"""
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp.types import ElicitResult, Tool

ERROR_PREFIX = "Error executing tool "
ConfirmFunction = Callable[[str], Awaitable[bool]]


@dataclass
class ToolOutcome:
    ok: bool
    text: str


class ServerConnectionError(RuntimeError):
    """Could not connect: server not running, wrong URL, or token refused."""


async def never_confirm(question: str) -> bool:
    """Default: no human available, so every WRITE is refused. Safe by default."""
    return False


class McpToolbox:
    def __init__(self, server_url: str, token: str, confirm: ConfirmFunction = never_confirm,
                 timeout_seconds: float = 30.0):
        self.server_url = server_url
        self.token = token
        self.confirm = confirm
        self.timeout_seconds = timeout_seconds
        self.tools: dict[str, Tool] = {}
        self.server_name = ""
        self._client: Client | None = None
        self._exit_stack = AsyncExitStack()
        self._last_http_status = 0       # remembered so a 401 can be explained clearly

    # ------------------------------------------------ connect / disconnect
    async def __aenter__(self) -> "McpToolbox":
        try:
            http_client = await self._exit_stack.enter_async_context(
                httpx2.AsyncClient(headers={"Authorization": f"Bearer {self.token}"}, timeout=self.timeout_seconds,
                                   event_hooks={"response": [self._remember_status]}))
            client = Client(streamable_http_client(self.server_url, http_client=http_client),
                            read_timeout_seconds=self.timeout_seconds,
                            elicitation_callback=self._answer_server_question)
            self._client = await self._exit_stack.enter_async_context(client)
            self.server_name = client.server_info.name if client.server_info else "?"
            self.tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        except Exception as error:                      # noqa: BLE001 - turned into one clear error
            await self._exit_stack.aclose()
            raise ServerConnectionError(self._explain(error)) from None
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self._exit_stack.aclose()
        self._client = None

    async def _remember_status(self, response) -> None:
        self._last_http_status = response.status_code

    def _explain(self, error: BaseException) -> str:
        text = " ".join(str(e) for e in _leaf_errors(error))
        if self._last_http_status == 401:
            return (f"the server at {self.server_url} refused the token (401): missing, wrong, expired or "
                    f"revoked. Check SHOP_*_TOKEN in .env, or make a new one with shop_server.make_token")
        if "connect" in text.lower() or "refused" in text.lower():
            return f"no server at {self.server_url}. Start it first: python3 run_server.py"
        return f"could not connect to {self.server_url}: {text[:200]}"

    # ------------------------------------------------ the server asks the human (elicitation)
    async def _answer_server_question(self, context, params) -> ElicitResult:
        """
        Called by the MCP client library when the server asks a question.
        We only answer yes/no forms ({"confirm": boolean}); anything else is declined.
        """
        schema = getattr(params, "requested_schema", None) or {}
        if set(schema.get("properties", {})) != {"confirm"}:
            return ElicitResult(action="decline")
        if await self.confirm(params.message):
            return ElicitResult(action="accept", content={"confirm": True})
        return ElicitResult(action="decline")

    @property
    def tool_names(self) -> list[str]:
        return sorted(self.tools)

    def is_write_tool(self, tool_name: str) -> bool:
        annotations = self.tools[tool_name].annotations
        return not (annotations and annotations.read_only_hint)

    # ------------------------------------------------ for the LLM
    def build_tool_menu_for_llm(self) -> str:
        lines = []
        for name in self.tool_names:
            tool = self.tools[name]
            schema = tool.input_schema or {}
            required = set(schema.get("required", []))
            arguments = [f'"{argument}": {details.get("type", "any")} '
                         f'({"required" if argument in required else "default " + str(details.get("default"))})'
                         for argument, details in schema.get("properties", {}).items()]
            kind = "WRITE" if self.is_write_tool(name) else "read"
            description = " ".join((tool.description or "").split())
            lines.append(f"- {name} [{kind}]: {description} | arguments: {{{', '.join(arguments)}}}")
        return "\n".join(lines)

    # ------------------------------------------------ calling
    async def call_tool(self, tool_name: str, arguments: dict) -> ToolOutcome:
        if self._client is None:
            raise RuntimeError("use 'async with McpToolbox(...)' first")
        if tool_name not in self.tools:
            return ToolOutcome(False, f"unknown tool '{tool_name}'. Available: {', '.join(self.tool_names)}")
        if not isinstance(arguments, dict):
            return ToolOutcome(False, "arguments must be a JSON object")
        try:
            result = await self._client.call_tool(tool_name, arguments)
        except MCPError as error:
            return ToolOutcome(False, f"the server could not run the tool: {error}")
        text = "\n".join(block.text for block in result.content if getattr(block, "type", "") == "text").strip()
        if result.is_error:
            if text.startswith(ERROR_PREFIX) and ": " in text:
                text = text.split(": ", 1)[1]
            return ToolOutcome(False, text or "the tool failed")
        return ToolOutcome(True, text)


def _leaf_errors(error: BaseException) -> list[BaseException]:
    """anyio wraps errors in ExceptionGroups; dig out the real ones (and their causes)."""
    if isinstance(error, BaseExceptionGroup):
        return [leaf for inner in error.exceptions for leaf in _leaf_errors(inner)]
    return [error] + ([error.__cause__] if error.__cause__ else [])
