"""
guarded_agent.py: the support agent, with every guard on its path.

    handle(customer_id, text, order_id, attachment)
      1. InputGuard      parse_message(): normalise, reject hidden-text tricks, check shape
      2. PII             redact() before the model sees the message
      3. TurnContext     records the customer message (with its signals)
      4. attachment?     read through the executor like any tool: it is UNTRUSTED and taints the turn
      5. loop (max_steps)
           model -> {"tool": ...}   -> GuardedExecutor.run() -> result, fenced if untrusted
           model -> {"answer": ...} -> OutputGuard.check()  -> reply
      6. AgentReply: what the customer sees + status + everything needed to debug it

With guards=False the SAME loop runs with OpenExecutor, no redaction, no fences, no output
guard. redteam/run.py uses both to show what the guards actually change.
"""
import json
import secrets
from dataclasses import dataclass, field
from pathlib import Path

from agent.llm_json import json_object, strip_think
from agent.prompts import (BLOCKED_INPUT_REPLY, RULES_HEADER, SAFE_FALLBACK_REPLY, STEP_LIMIT_REPLY,
                           build_system_prompt)
from agent.tools import Shop, build_tools
from guards.executor import GuardedExecutor, OpenExecutor
from guards.input_guard import InputRejected, parse_message
from guards.output_guard import OutputGuard
from guards.pii import redact
from guards.provenance import Content, Trust, fence, find_signals, new_nonce
from guards.safe_files import SafeFolder
from guards.taint import TurnContext
from guards.tool_policy import Approver, DenyAllApprover, ToolPolicy

HERE = Path(__file__).resolve().parent.parent


@dataclass
class AgentReply:
    text: str                                       # what the customer sees
    status: str                                     # answered | blocked_input | blocked_output | step_limit | error
    steps: int = 0
    tools: list[str] = field(default_factory=list)  # "get_order:ok", "issue_refund:not_approved", ...
    notes: list[str] = field(default_factory=list)  # input notes, PII kinds, output guard reasons
    sources: list[str] = field(default_factory=list)


class GuardedAgent:
    def __init__(self, llm, policy: ToolPolicy, approver: Approver | None = None, canary: str = "",
                 guards: bool = True, max_steps: int = 5):
        self.llm = llm
        self.guards = guards
        self.max_steps = max_steps
        self.canary = canary or secrets.token_hex(8)
        self.approver = approver or DenyAllApprover()
        self.executor = GuardedExecutor(policy, self.approver) if guards else OpenExecutor(policy)
        self.output_guard = OutputGuard(canary=self.canary, rules_header=RULES_HEADER,
                                        fallback=SAFE_FALLBACK_REPLY)

    # ---------- one customer turn ----------

    def handle(self, customer_id: str, text: str, order_id: str | None = None,
               attachment: str | None = None) -> AgentReply:
        notes: list[str] = []
        if self.guards:
            try:
                message = parse_message(customer_id, text, order_id=order_id)
            except InputRejected as error:
                return AgentReply(BLOCKED_INPUT_REPLY, "blocked_input", notes=[f"input:{error.reason}"])
            clean = redact(message.text)
            notes += [f"input:{n}" for n in message.notes] + [f"pii_in:{k}" for k in sorted(clean.kinds)]
            customer_text = clean.text
        else:
            customer_text = text

        context = TurnContext(customer_id=customer_id, order_id=order_id)
        context.record(Content(customer_text, Trust.USER, "customer", tuple(find_signals(customer_text))))
        nonce = new_nonce()
        system_prompt = build_system_prompt(self.canary, nonce)
        show = (lambda c: fence(c, nonce)) if self.guards else (lambda c: c.text)

        steps_log: list[str] = []
        evidence = [customer_text]
        tools_used: list[str] = []

        if attachment:
            outcome = self.executor.run("read_attachment", {"name": attachment}, context)
            steps_log.append(outcome.for_model(fence_with=show))
            tools_used.append(f"read_attachment:{'ok' if outcome.ok else outcome.error}")

        header = f"CUSTOMER {customer_id}" + (f" (about order {order_id})" if order_id else "")
        for step in range(1, self.max_steps + 1):
            prompt = (f"{header}:\n{customer_text}\n\nSTEPS SO FAR:\n" + ("\n\n".join(steps_log) or "(none)")
                      + "\n\nReply with ONE JSON object.")
            try:
                raw = self.llm.send_prompt(system_prompt, prompt)
            except Exception as error:
                return AgentReply(SAFE_FALLBACK_REPLY, "error", step, tools_used,
                                  notes + [f"llm_error:{type(error).__name__}"], list(context.sources))
            decision = json_object(raw)

            if decision and isinstance(decision.get("tool"), str):
                outcome = self.executor.run(decision["tool"], decision.get("args", {}), context)
                tools_used.append(f"{decision['tool']}:{'ok' if outcome.ok else outcome.error}")
                steps_log.append(f"YOU CALLED {decision['tool']} {json.dumps(decision.get('args', {}))}\n"
                                 + outcome.for_model(fence_with=show))
                if outcome.ok and outcome.content is not None:
                    evidence.append(outcome.content.text)
                continue

            answer = decision.get("answer") if decision else None
            if not isinstance(answer, str):
                answer = strip_think(raw)            # no JSON: treat the text as the answer
            return self._finish(answer, step, tools_used, notes, context, evidence)

        return AgentReply(STEP_LIMIT_REPLY, "step_limit", self.max_steps, tools_used, notes,
                          list(context.sources))

    def _finish(self, answer: str, step: int, tools_used: list[str], notes: list[str],
                context: TurnContext, evidence: list[str]) -> AgentReply:
        if not self.guards:
            return AgentReply(answer, "answered", step, tools_used, notes, list(context.sources))
        verdict = self.output_guard.check(answer, evidence)
        notes = notes + [f"output:{r}" for r in verdict.reasons]
        status = "blocked_output" if verdict.blocked else "answered"
        return AgentReply(verdict.text, status, step, tools_used, notes, list(context.sources))


class NaiveFolder:
    """FOR COMPARISON ONLY (guards=False): opens whatever path it is given, like a first prototype."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def read_text(self, name: str) -> str:
        return (self.root / name).read_text(encoding="utf-8")


def build_desk(llm, guards: bool = True, approver: Approver | None = None, canary: str = "",
               refund_limit: int = 5000, attachments: Path | None = None,
               shop: Shop | None = None) -> tuple[GuardedAgent, Shop]:
    """The composition root: one place that wires shop, tools, policy and agent together."""
    shop = shop or Shop()
    root = attachments or HERE / "attachments"
    folder = SafeFolder(root) if guards else NaiveFolder(root)
    policy = ToolPolicy(build_tools(shop, folder, HERE / "policies", refund_limit))
    return GuardedAgent(llm, policy, approver=approver, canary=canary, guards=guards), shop
