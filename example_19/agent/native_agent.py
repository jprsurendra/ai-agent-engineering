"""
native_agent.py: NativeToolAgent, the same ShopEasy agent with NATIVE function calling.

    McpToolAgent (JSON prompting, examples 11-14)        NativeToolAgent (example 19)
    ------------------------------------------------     ------------------------------------------------
    tool menu = text in the system prompt                tools = JSON schemas in the request's `tools`
    model WRITES {"tool": ..., "arguments": ...}         model returns `tool_calls` [{id, name, arguments}]
    we cut the JSON out of the text                      we read a field (arguments are still a string)
    one tool per reply                                   one OR MORE tool calls per reply
    result goes back as a USER message                   result goes back as a TOOL message with the
      "Tool result of X: ..."                              same tool_call_id
    final answer = {"answer": "..."}                     final answer = plain text (no tool calls)

What native tools do NOT do for us (so the code still checks it):
    a tool the server does not offer            McpToolbox.call_tool refuses it (allowlist)
    `arguments` that is not a JSON object       not sent to the server; an ERROR tool message instead
    values the schema does not allow            the server validates; its error goes back to the model
    a tool call written as TEXT in `content`    some models do this when their chat template has no
                                                tool format; we do not run it, we ask again
    the same call again and again               stop (repeated_call), like example 03

Safety limits (unchanged): max_steps tool calls per question, repeat detection, allowlist, timeouts.
"""
import json
from dataclasses import dataclass

import anyio

from mcp_client import McpToolbox
from mcp_client.openai_tools import openai_tools
from .mcp_agent import AgentRun
from .prompts import NATIVE_AGENT_PROMPT

RETRY_TEXT = ("Please either call one of the provided tools through the tools API, or answer the "
              "customer in plain text. Do not write tool calls as text.")


@dataclass
class NativeAgentRun(AgentRun):
    """AgentRun; `malformed` holds "empty_reply", "tool_call_as_text" or "bad_arguments:<tool>"."""


def looks_like_a_tool_call(text: str) -> bool:
    """A tool call the model wrote into `content` instead of `tool_calls`:
    {"name": "get_order_status", "arguments": {...}}  or  {"tool": ..., "arguments": ...}."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return False
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return False
    return isinstance(data, dict) and ("arguments" in data or "parameters" in data) and \
        ("name" in data or "tool" in data or "function" in data)


def parse_arguments(raw: str) -> tuple[dict | None, str]:
    """('{"order_id": "ORD-1"}') -> ({...}, ""). Empty means no arguments. Anything else -> (None, reason)."""
    if not raw.strip():
        return {}, ""
    try:
        value = json.loads(raw)
    except ValueError:
        return None, "the arguments were not valid JSON"
    if not isinstance(value, dict):
        return None, "the arguments must be a JSON object"
    return value, ""


class NativeToolAgent:
    def __init__(self, llm_client, toolbox: McpToolbox, max_steps: int = 5, verbose: bool = True,
                 system_prompt_template: str = NATIVE_AGENT_PROMPT, max_retries: int = 2,
                 tool_descriptions: dict[str, str] | None = None):
        """system_prompt_template: a str.format template with {server_name} (no tool menu: tools go in `tools`).
        max_retries: how many malformed replies (empty, tool call as text) we answer with a reminder."""
        self.llm_client = llm_client
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.verbose = verbose
        self.system_prompt_template = system_prompt_template
        self.max_retries = max_retries
        self.tools = openai_tools(toolbox, tool_descriptions)

    async def ask(self, question: str) -> NativeAgentRun:
        run = NativeAgentRun(question)
        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt_template.format(server_name=self.toolbox.server_name)},
            {"role": "user", "content": question}]
        previous_call = None

        for _ in range(self.max_steps + self.max_retries + 1):
            reply = await anyio.to_thread.run_sync(lambda: self.llm_client.chat(messages, tools=self.tools))
            messages.append(reply.assistant_message())

            if not reply.tool_calls:
                text = reply.content.strip()
                problem = "empty_reply" if not text else "tool_call_as_text" if looks_like_a_tool_call(text) else ""
                if not problem:
                    run.answer, run.stopped_reason = text, "answered"
                    return run
                run.malformed.append(problem)
                if len(run.malformed) > self.max_retries:
                    run.stopped_reason = "no_valid_reply"
                    break
                messages.append({"role": "user", "content": RETRY_TEXT})
                continue

            for call in reply.tool_calls:               # every call gets a tool message, in order
                if len(run.tool_calls) >= self.max_steps:
                    run.stopped_reason = "max_steps"
                    break
                arguments, problem = parse_arguments(call.arguments)
                this_call = (call.name, call.arguments if arguments is None else json.dumps(arguments, sort_keys=True))
                if this_call == previous_call:
                    run.stopped_reason = "repeated_call"
                    break
                previous_call = this_call
                if arguments is None:
                    run.malformed.append(f"bad_arguments:{call.name}")
                    run.tool_calls.append(f"{call.name}(<invalid arguments>) -> NOT RUN")
                    content = f"ERROR: {problem}. Send the arguments again as a JSON object."
                else:
                    outcome = await self.toolbox.call_tool(call.name, arguments)
                    run.tool_calls.append(f"{call.name}({arguments}) -> {'OK' if outcome.ok else 'ERROR'}")
                    content = outcome.text if outcome.ok else f"ERROR: {outcome.text}"
                if self.verbose:
                    print(f"   [native] {run.tool_calls[-1]}: {content[:100]}")
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
            if run.stopped_reason:
                break
        else:
            run.stopped_reason = "no_valid_reply"

        run.answer = ("Sorry, I could not finish this request. "
                      "Please rephrase it, or ask one thing at a time.")
        return run
