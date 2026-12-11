"""
traced_wrappers.py: add tracing WITHOUT changing the agent. (Decorator / proxy pattern)

    agent = McpToolAgent(TracedLLMClient(llm, tracer), TracedToolbox(toolbox, tracer))

The agent still calls send_prompt() and call_tool() as before. The wrappers pass
each call on to the real object, inside a span. The agent never knows.

This is why separation of concerns pays off: tracing, like caching or retries,
can be added around a component instead of inside it.
"""
from typing import Any

from .tracer import Tracer, preview


class TracedLLMClient:
    """Same send_prompt() as LLMClient; every call becomes an 'llm' span with tokens and a reply preview."""

    def __init__(self, llm_client, tracer: Tracer):
        self.llm_client = llm_client
        self.tracer = tracer
        self.model_name = getattr(llm_client, "model_name", "unknown")

    def send_prompt(self, system_prompt: str, user_message: str, temperature: float = 0.0,
                    conversation_history: list[dict] | None = None) -> str:
        with self.tracer.span("llm", "send_prompt", model=self.model_name,
                              messages=2 + len(conversation_history or []),
                              user_message=preview(user_message)) as span:
            reply = self.llm_client.send_prompt(system_prompt, user_message, temperature=temperature,
                                                conversation_history=conversation_history)
            usage = getattr(self.llm_client, "last_usage", None) or {}
            span.attributes.update(reply=preview(reply), prompt_tokens=usage.get("prompt_tokens"),
                                   completion_tokens=usage.get("completion_tokens"))
            return reply


    def chat(self, messages: list[dict], tools: list[dict] | None = None, response_format: dict | None = None,
             temperature: float = 0.0):
        """NEW IN EXAMPLE 19: the chat API (native tools, structured output) as an 'llm' span too."""
        with self.tracer.span("llm", "chat", model=self.model_name, messages=len(messages),
                              tools=len(tools or []), structured=bool(response_format)) as span:
            reply = self.llm_client.chat(messages, tools=tools, response_format=response_format,
                                         temperature=temperature)
            usage = getattr(self.llm_client, "last_usage", None) or {}
            calls = [f"{c.name}({c.arguments})" for c in reply.tool_calls]
            span.attributes.update(reply=preview(reply.content), tool_calls=preview("; ".join(calls)),
                                   prompt_tokens=usage.get("prompt_tokens"),
                                   completion_tokens=usage.get("completion_tokens"))
            return reply


class TracedToolbox:
    """Wraps McpToolbox: call_tool() becomes a 'tool' span; everything else is passed through."""

    def __init__(self, toolbox, tracer: Tracer):
        self._toolbox = toolbox
        self.tracer = tracer

    def __getattr__(self, attribute: str) -> Any:
        # Called only for attributes this wrapper does NOT have: tool_names, server_name, build_tool_menu_for_llm, ...
        return getattr(self._toolbox, attribute)

    async def call_tool(self, tool_name: str, arguments: dict):
        with self.tracer.span("tool", tool_name, arguments=arguments) as span:
            outcome = await self._toolbox.call_tool(tool_name, arguments)
            span.attributes["result"] = preview(outcome.text, 500)
            if not outcome.ok:
                span.status, span.error = "error", preview(outcome.text)
            return outcome
