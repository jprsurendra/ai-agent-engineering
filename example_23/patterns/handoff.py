"""
handoff.py: the HANDOFF pattern, example 23.

    customer ──► Triage ──Handoff(note)──► Returns ──reply──► customer
                              └──────────► Orders  ──reply──► customer

Compared with example 10's supervisor:

    supervisor (ex. 10)   stays in charge: routes, waits for every report, writes the final reply
                          -> 1 routing call + specialists + 1 combining call
    handoff (here)        gives the conversation AWAY: the agent that receives it answers directly
                          -> usually 2 calls (triage + one specialist), and the specialist's own
                          words reach the customer

Use handoffs when a request belongs to ONE area. Use a supervisor when one message has several
parts for several specialists ("where is my order, and how do coins work?").

Rules that keep handoffs safe (all enforced by code, not by the prompt):
    targets        each agent may hand over only to the agents in ITS list
    no ping-pong   a conversation never goes back to an agent it has already visited
    a limit        at most MAX_HANDOFFS handoffs
    least privilege every agent sees only its own policy sections, and may cite only those
    a last check   every reply to the customer runs through policy_checks (part 1) first
When a rule stops the conversation, the customer gets HUMAN_HANDOFF_REPLY, never an error.
"""
from dataclasses import dataclass, field

from pydantic import ValidationError

from .contracts import CustomerRequest, Draft, Handoff, Issue, TeamResult
from .llm_json import json_object
from .policies import PolicyLibrary
from .policy_checks import PolicyChecks
from .prompts import AGENT_PROMPT, HUMAN_HANDOFF_REPLY
from .writer_reviewer import describe_request

MAX_HANDOFFS = 2


@dataclass
class DeskAgent:
    name: str                        # "returns"
    title: str                       # "Returns" (first line of its prompt)
    job: str
    documents: tuple[str, ...]       # policy titles this agent may read, e.g. ("Returns and Refunds Policy",)
    handoff_targets: tuple[str, ...] = ()
    sections: dict[str, str] = field(default_factory=dict)

    def system_prompt(self) -> str:
        policies = "\n\n".join(f"[{name}]\n{text}" for name, text in self.sections.items()) or "(none)"
        targets = ", ".join(self.handoff_targets) or "nobody"
        return AGENT_PROMPT.format(title=self.title, job=self.job, policies=policies, targets=targets)


def standard_agents() -> list[DeskAgent]:
    return [
        DeskAgent("triage", "Triage", "You read the customer's message and hand it to the right agent. You never "
                  "answer policy questions yourself.", (), ("returns", "orders")),
        DeskAgent("returns", "Returns", "You answer questions about returns, refunds and damaged items.",
                  ("Returns and Refunds Policy",), ("orders",)),
        DeskAgent("orders", "Orders", "You answer questions about delivery, delivery charges and cancelling orders.",
                  ("Shipping and Delivery",), ("returns",)),
    ]


class HandoffTeam:
    name = "handoff"

    def __init__(self, llm_client, policies: PolicyLibrary, agents: list[DeskAgent] | None = None, *,
                 first: str = "triage", max_handoffs: int = MAX_HANDOFFS, today=None):
        from datetime import date
        self.llm_client, self.first, self.max_handoffs = llm_client, first, max_handoffs
        self.today = today or date.today()
        self.checks = PolicyChecks(policies)
        self.agents = {agent.name: agent for agent in (agents or standard_agents())}
        for agent in self.agents.values():                  # least privilege: only its own documents
            agent.sections = {name: text for name, text in policies.sections.items()
                              if name.split(" > ")[0] in agent.documents}

    def handle(self, request: CustomerRequest) -> TeamResult:
        result = TeamResult(pattern=self.name, request=request, status="not_approved",
                            reply=HUMAN_HANDOFF_REPLY, stop_reason="")
        request_text = describe_request(request, self.today)
        current, visited, notes = self.agents[self.first], [self.first], []
        while True:
            message = request_text + "".join(f"\nNote from {who}: {note}" for who, note in notes)
            try:
                raw = self.llm_client.send_prompt(current.system_prompt(), message)
            except Exception as error:
                result.status, result.stop_reason = "failed", f"{current.name}: {type(error).__name__}: {error}"
                return result
            result.llm_calls += 1
            data = json_object(raw) or {}

            if "handoff_to" in data:
                try:
                    handoff = Handoff.model_validate(data)
                except ValidationError:
                    result.stop_reason = f"{current.name}: unreadable handoff"
                    return result
                target = handoff.handoff_to.strip().lower()
                problem = self._check_handoff(current, target, visited)
                result.notes.append(f"{current.name} -> {target}" + (f" ({problem})" if problem else ""))
                print(f"   [handoff] {current.name} -> {target}" + (f": REFUSED, {problem}" if problem else ""))
                if problem:
                    result.stop_reason = problem
                    return result
                notes.append((current.name, handoff.note))
                visited.append(target)
                current = self.agents[target]
                continue

            if isinstance(data.get("reply"), str) and data["reply"].strip():
                draft = Draft(reply=data["reply"].strip(), sources=[str(s) for s in data.get("sources") or []])
                issues = self.checks.run(request, draft, context=request_text) + self._scope(current, draft)
                blockers = [i for i in issues if i.severity == "blocker"]
                print(f"   [{current.name}] answered" + (f": BLOCKED by {[i.rule for i in blockers]}" if blockers else ""))
                if blockers:
                    result.notes += [f"{i.rule}: {i.message}" for i in blockers]
                    result.stop_reason = f"{current.name}'s reply failed the checks"
                    return result
                result.status, result.reply = "approved", draft.reply
                result.stop_reason = f"answered by {current.name} after {len(visited) - 1} handoff(s)"
                return result

            result.stop_reason = f"{current.name}: neither a reply nor a handoff"
            return result

    def _check_handoff(self, current: DeskAgent, target: str, visited: list[str]) -> str | None:
        if target not in self.agents:
            return f"no agent called '{target}'"
        if target not in current.handoff_targets:
            return f"{current.name} may not hand over to {target}"
        if target in visited:
            return f"ping-pong: {target} already had this conversation"
        if len(visited) - 1 >= self.max_handoffs:                  # handoffs already made
            return f"more than {self.max_handoffs} handoffs"
        return None

    @staticmethod
    def _scope(agent: DeskAgent, draft: Draft) -> list[Issue]:
        outside = [s for s in draft.sources if s not in agent.sections]
        return [Issue(severity="blocker", rule="outside_scope",
                      message=f"{agent.name} may not answer from '{s}'") for s in outside]
