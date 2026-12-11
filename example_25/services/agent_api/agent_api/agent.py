"""
agent.py: the support agent: the model chooses a tool, the MCP server runs it, the model answers.

The tools are DISCOVERED from the MCP server on every request (list_tools), so a new tool on
the server needs no change here. The loop is the JSON-prompting loop of the earlier examples,
with a step limit and the model's mistakes reported back to it.
"""
import json
import logging
import re
import time
from dataclasses import dataclass, field

from openai import AsyncOpenAI, OpenAIError
from opentelemetry import metrics, trace
from opentelemetry.trace import SpanKind, StatusCode

from .logs import redact
from .tools import McpTools, ToolsUnavailable

tracer = trace.get_tracer("shopeasy.agent_api")
meter = metrics.get_meter("shopeasy.agent_api")
TOKENS = meter.create_histogram("gen_ai.client.token.usage", unit="{token}",
                                description="tokens per model call, by gen_ai.token.type (input/output)")
DURATION = meter.create_histogram("gen_ai.client.operation.duration", unit="s", description="model call time")

log = logging.getLogger("agent_api.agent")

SYSTEM = """\
You are ShopEasy's customer support assistant. You may use these tools:
{tools}

Reply with ONE JSON object and nothing else:
  {{"tool": "<name>", "args": {{...}}}}   to use a tool
  {{"answer": "<text for the customer>"}} when you can answer
Use only facts from tool results. Never invent order details."""


class ModelUnavailable(RuntimeError):
    """The model server did not answer (down, timeout)."""


@dataclass
class AgentReply:
    answer: str
    steps: list[dict] = field(default_factory=list)       # [{"tool": ..., "ok": ...}], no customer text


def json_object(text: str) -> dict | None:
    text = re.sub(r"(?s)<think>.*?(?:</think>|\Z)", "", text or "")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


class SupportAgent:
    def __init__(self, model: AsyncOpenAI, model_name: str, tools: McpTools, max_steps: int = 4,
                 provider: str = "ollama", trace_content: bool = False):
        self.model = model
        self.model_name = model_name
        self.tools = tools
        self.max_steps = max_steps
        self.provider = provider
        self.trace_content = trace_content           # off by default: customer text stays out of traces

    async def ask(self, message: str) -> AgentReply:
        with tracer.start_as_current_span("invoke_agent shopeasy-support", attributes={
                "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "shopeasy-support",
                "gen_ai.provider.name": self.provider, "gen_ai.request.model": self.model_name}) as span:
            reply = await self._ask(message)
            span.set_attributes({"shopeasy.agent.steps": len(reply.steps),
                                 "shopeasy.agent.tools": [str(s["tool"]) for s in reply.steps]})
            return reply

    async def _ask(self, message: str) -> AgentReply:
        async with self.tools.session() as session:                  # ToolsUnavailable if the server is down
            system = SYSTEM.format(tools=session.menu())
            history: list[str] = []
            steps: list[dict] = []
            for _ in range(self.max_steps):
                text = await self._complete(system, message + ("\n\nSTEPS SO FAR:\n" + "\n".join(history)
                                                               if history else ""))
                decision = json_object(text)
                if decision and isinstance(decision.get("answer"), str) and decision["answer"].strip():
                    return AgentReply(decision["answer"].strip(), steps)
                if not decision or not isinstance(decision.get("tool"), str):
                    history.append("YOUR REPLY WAS NOT VALID JSON WITH 'tool' OR 'answer'. Try again.")
                    steps.append({"tool": None, "ok": False})
                    continue
                name, args = decision["tool"], decision.get("args") or {}
                ok, result = await session.call(name, args if isinstance(args, dict) else {})
                steps.append({"tool": name, "ok": ok})
                history.append(f"TOOL {name} {'RESULT' if ok else 'FAILED'}: {result}")
            return AgentReply("Sorry, I could not finish this request. A colleague will follow up.", steps)

    async def _complete(self, system: str, user: str) -> str:
        base = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": self.provider,
                "gen_ai.request.model": self.model_name}
        with tracer.start_as_current_span(f"chat {self.model_name}", kind=SpanKind.CLIENT,
                                          attributes={**base, "gen_ai.request.temperature": 0.0}) as span:
            if self.trace_content:
                span.set_attribute("shopeasy.prompt.preview", redact(user[:200]))
            start = time.perf_counter()
            try:
                response = await self.model.chat.completions.create(
                    model=self.model_name, temperature=0.0,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            except OpenAIError as error:
                span.set_status(StatusCode.ERROR, type(error).__name__)
                span.set_attribute("error.type", type(error).__name__)
                DURATION.record(time.perf_counter() - start, {**base, "error.type": type(error).__name__})
                raise ModelUnavailable(type(error).__name__) from None
            DURATION.record(time.perf_counter() - start, base)
            span.set_attributes({"gen_ai.response.model": response.model or self.model_name,
                                 "gen_ai.response.finish_reasons": [c.finish_reason or "" for c in response.choices]})
            if response.usage:
                span.set_attributes({"gen_ai.usage.input_tokens": response.usage.prompt_tokens,
                                     "gen_ai.usage.output_tokens": response.usage.completion_tokens})
                TOKENS.record(response.usage.prompt_tokens, {**base, "gen_ai.token.type": "input"})
                TOKENS.record(response.usage.completion_tokens, {**base, "gen_ai.token.type": "output"})
            return response.choices[0].message.content or ""


__all__ = ["AgentReply", "ModelUnavailable", "SupportAgent", "ToolsUnavailable"]
