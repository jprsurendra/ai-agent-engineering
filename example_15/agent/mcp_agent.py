"""
mcp_agent.py: McpToolAgent (from example 11). Example 13 added `verbose`; example 14 adds
`system_prompt_template`, so experiments can try other prompts without editing this file.

The loop is the same idea as example 04's MultiStepAgent:

    question
      └─► LLM: {"tool": ..., "arguments": ...}  ─► McpToolbox.call_tool() ─► result added to history ─┐
           ▲                                                                                       │
           └───────────────────────────────────────────────────────────────────────────────────────┘
      └─► LLM: {"answer": "..."}  ─► done

What is new: the agent does not import a single tool. It reads the tool menu
from the server when it connects. Add a tool to the server, restart, and the
agent can use it without one line changed here.

Safety limits (all enforced by code, not by the prompt):
    max_steps           at most N tool calls per question
    repeat detection    the same call twice in a row stops the loop
    allowlist           McpToolbox refuses tools the server did not list (or we did not allow)
    timeout             a hanging tool becomes an error, not a frozen agent

The LLM client is synchronous (openai). The MCP client is async. We run each LLM
call in a worker thread (anyio.to_thread.run_sync) so the connection to the
server keeps working while we wait for the model.
"""
import json
from dataclasses import dataclass, field

import anyio

from llm import LLMClient
from mcp_client import McpToolbox
from .prompts import AGENT_PROMPT


@dataclass
class AgentRun:
    question: str
    answer: str = ""
    tool_calls: list[str] = field(default_factory=list)   # "get_order_status({'order_id': ...}) -> OK"
    stopped_reason: str = ""                              # "answered", "max_steps", "repeated_call", ...


class McpToolAgent:
    def __init__(self, llm_client: LLMClient, toolbox: McpToolbox, max_steps: int = 5, verbose: bool = True,
                 system_prompt_template: str = AGENT_PROMPT):
        """system_prompt_template: a str.format template with {server_name} and {tool_menu}."""
        self.system_prompt_template = system_prompt_template
        self.llm_client = llm_client
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.verbose = verbose          # False during evaluation: the report shows what matters

    async def ask(self, question: str) -> AgentRun:
        run = AgentRun(question)
        system_prompt = self.system_prompt_template.format(server_name=self.toolbox.server_name,
                                            tool_menu=self.toolbox.build_tool_menu_for_llm())
        history: list[dict] = []
        user_message = question
        previous_call = None

        for _ in range(self.max_steps + 1):          # +1: the last turn may only answer
            # abandon_on_cancel=True (example 15): if the request's deadline passes while the model is
            # still thinking, stop WAITING at once. The thread finishes in the background; its reply is ignored.
            reply = await anyio.to_thread.run_sync(
                lambda: self.llm_client.send_prompt(system_prompt, user_message, conversation_history=list(history)),
                abandon_on_cancel=True)
            history += [{"role": "user", "content": user_message}, {"role": "assistant", "content": reply}]
            decision = self._parse(reply)

            if decision is None:
                user_message = 'Reply with JSON only: {"tool": ..., "arguments": {...}} or {"answer": "..."}'
                continue
            if "answer" in decision:
                run.answer, run.stopped_reason = str(decision["answer"]).strip(), "answered"
                return run
            if len(run.tool_calls) >= self.max_steps:
                run.stopped_reason = "max_steps"
                break

            tool_name = str(decision.get("tool", "")).strip()
            arguments = decision.get("arguments") or {}
            this_call = (tool_name, json.dumps(arguments, sort_keys=True, default=str))
            if this_call == previous_call:
                run.stopped_reason = "repeated_call"
                break
            previous_call = this_call

            outcome = await self.toolbox.call_tool(tool_name, arguments)
            run.tool_calls.append(f"{tool_name}({arguments}) -> {'OK' if outcome.ok else 'ERROR'}")
            if self.verbose:
                print(f"   [mcp] {run.tool_calls[-1]}: {outcome.text[:100]}")
            user_message = (f"Tool result of {tool_name}: {outcome.text}" if outcome.ok
                            else f"Tool {tool_name} returned an ERROR: {outcome.text}")
        else:
            run.stopped_reason = "no_valid_reply"

        run.answer = ("Sorry, I could not finish this request. "
                      "Please rephrase it, or ask one thing at a time.")
        return run

    @staticmethod
    def _parse(reply: str) -> dict | None:
        try:
            decision = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
        except ValueError:
            return None
        if not isinstance(decision, dict) or not ("answer" in decision or "tool" in decision):
            return None
        return decision
