"""
llm_client.py: sends prompts to the LLM and returns its reply.

Two ways to talk to the model:

    send_prompt()   (examples 05-18)  text in, text out. Tools are described in the prompt as
                    text, and the model is asked to WRITE a JSON decision: {"tool": ..., "arguments": ...}.
    chat()          (NEW in example 19) the full chat API: messages in, a ChatReply out. Tools go in
                    the request's `tools` field as JSON schemas, and the model's tool calls come back
                    in a separate `tool_calls` field, each with an id. Optional `response_format`
                    asks for structured output that follows a JSON schema (part 2).

Ollama supports both through its OpenAI-compatible API (http://localhost:11434/v1).
This class still knows NOTHING about agents: it only moves messages.
"""
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI


@dataclass(frozen=True)
class ToolCallRequest:
    """One tool call as the model wrote it. `arguments` is the RAW string: the model writes it,
    so it can be invalid JSON. The agent parses it and decides what to do with a bad one."""
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ChatReply:
    content: str                                        # "" when the model only called tools
    tool_calls: tuple[ToolCallRequest, ...] = ()
    finish_reason: str = ""
    usage: dict = field(default_factory=dict)           # {"prompt_tokens": ..., "completion_tokens": ...}

    def assistant_message(self) -> dict:
        """The reply as the assistant message that must go back into the history (OpenAI format)."""
        message: dict[str, Any] = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            message["tool_calls"] = [{"id": c.id, "type": "function",
                                      "function": {"name": c.name, "arguments": c.arguments}}
                                     for c in self.tool_calls]
        return message


class LLMClient:
    """
    Sends prompts to the LLM and returns its reply.

    This class knows NOTHING about tools or agents. Keeping it separate means
    we can switch to another LLM provider by changing only this class.
    """

    def __init__(self, base_url: str, api_key: str, model_name: str, timeout_seconds: float = 120.0):
        # OpenAI's Python library can talk to Ollama too, because Ollama
        # offers an OpenAI-compatible API at http://localhost:11434/v1
        self.openai_client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_seconds)
        self.model_name = model_name
        # Token counts of the most recent call, e.g. {"prompt_tokens": 812, "completion_tokens": 25}.
        # Read by TracedLLMClient (example 13). Empty if the server does not report usage.
        self.last_usage: dict = {}

    def send_prompt(self, system_prompt: str, user_message: str, temperature: float = 0.0,
                    conversation_history: list[dict] | None = None) -> str:
        """Text in, text out (unchanged since example 13). Used by the JSON-prompting agent."""
        messages = [{"role": "system", "content": system_prompt}]
        messages += conversation_history or []
        messages.append({"role": "user", "content": user_message})
        return self.chat(messages, temperature=temperature).content.strip()

    def chat(self, messages: list[dict], tools: list[dict] | None = None, response_format: dict | None = None,
             temperature: float = 0.0) -> ChatReply:
        """
        messages         the whole conversation, OpenAI format: system, user, assistant (with tool_calls),
                         tool (with tool_call_id) ...
        tools            [{"type": "function", "function": {"name", "description", "parameters"}}] or None
        response_format  {"type": "json_schema", "json_schema": {...}} or None (part 2)
        """
        options: dict[str, Any] = {}
        if tools:
            options["tools"] = tools
        if response_format:
            options["response_format"] = response_format
        response = self.openai_client.chat.completions.create(
            model=self.model_name, temperature=temperature, messages=messages, **options)
        usage = getattr(response, "usage", None)
        self.last_usage = ({"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens}
                           if usage else {})
        choice = response.choices[0]
        calls = tuple(ToolCallRequest(call.id or f"call_{index}", call.function.name or "",
                                      call.function.arguments or "")
                      for index, call in enumerate(choice.message.tool_calls or []))
        return ChatReply(content=choice.message.content or "", tool_calls=calls,
                         finish_reason=choice.finish_reason or "", usage=dict(self.last_usage))
