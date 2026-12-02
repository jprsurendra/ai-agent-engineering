"""
supervisor.py: the SUPERVISOR splits the work, delegates it, and combines the answers.

    customer message
          │
          ▼
    1. ROUTE      LLM: which specialist does which part?       -> RoutingPlan (Pydantic)
          │            (unknown agent names are dropped by code)
          ▼
    2. DELEGATE   each task -> its specialist -> AgentReport
          │            (one specialist failing does not stop the others)
          ▼
    3. COMBINE    LLM: one reply from ALL reports, saying which part failed

The supervisor has NO tools of its own. It cannot look up an order or sales data;
it can only ask the right specialist. That keeps every capability in exactly one
place, with exactly one set of permissions.

The specialists do not see each other's tasks or reports, so they could run at
the same time. Here they run one after another, which is simpler to follow and
gives the same result with a single local LLM.
"""
import json

from pydantic import ValidationError

from llm import LLMClient
from .contracts import AgentReport, AgentTask, RoutingPlan
from .prompts import NO_SPECIALIST_REPLY, ROUTING_PROMPT, SYNTHESIS_PROMPT
from .specialist_agent import SpecialistAgent


class SupervisorResult:
    def __init__(self, user_request: str):
        self.user_request = user_request
        self.tasks: list[AgentTask] = []
        self.reports: list[AgentReport] = []
        self.dropped_tasks: list[str] = []   # tasks for agents that do not exist
        self.answer = ""


class SupervisorAgent:
    def __init__(self, llm_client: LLMClient, specialists: list[SpecialistAgent]):
        self.llm_client = llm_client
        self.specialists = {specialist.name: specialist for specialist in specialists}
        if len(self.specialists) != len(specialists):
            raise ValueError("two specialists have the same name")

    def handle(self, user_request: str) -> SupervisorResult:
        result = SupervisorResult(user_request)

        # 1. ROUTE
        plan = self.route(user_request)
        for routed in plan.tasks:
            if routed.agent in self.specialists:
                result.tasks.append(AgentTask(routed.agent, routed.instruction, user_request))
                print(f"   [route]    {routed.agent:<16} <- {routed.instruction}")
            else:
                result.dropped_tasks.append(f"{routed.agent}: {routed.instruction}")
                print(f"   [route]    dropped: no specialist called '{routed.agent}'")

        if not result.tasks:
            print("   [route]    no specialist can help")
            result.answer = NO_SPECIALIST_REPLY
            return result

        # 2. DELEGATE
        for task in result.tasks:
            report = self.specialists[task.agent].handle(task)
            result.reports.append(report)
            calls = ", ".join(report.tool_calls) or "no tool"
            print(f"   [{task.agent}] {'OK' if report.succeeded else 'FAILED'}: {calls}")
            print(f"   {'':<16} -> {report.answer}")

        # 3. COMBINE
        reports_text = "\n\n".join(report.as_note() for report in result.reports)
        result.answer = self.llm_client.send_prompt(SYNTHESIS_PROMPT.format(reports=reports_text),
                                                    user_request, temperature=0.3)
        return result

    def route(self, user_request: str) -> RoutingPlan:
        """Ask the LLM for a RoutingPlan. If the reply is unusable, try once more, then give up (no tasks)."""
        system_prompt = ROUTING_PROMPT.format(
            agent_menu="\n".join(s.describe_for_supervisor() for s in self.specialists.values()))
        reply = self.llm_client.send_prompt(system_prompt, user_request)
        for attempt in (1, 2):
            try:
                return RoutingPlan.model_validate(json.loads(reply[reply.index("{"): reply.rindex("}") + 1]))
            except (ValueError, ValidationError) as error:
                if attempt == 2:
                    print("   [route]    routing reply still not usable")
                    return RoutingPlan()
                reply = self.llm_client.send_prompt(
                    system_prompt, f"Your reply could not be used ({error.__class__.__name__}). "
                                   'Reply ONLY with JSON like {"tasks": [{"agent": "...", "instruction": "..."}]}.',
                    conversation_history=[{"role": "user", "content": user_request},
                                          {"role": "assistant", "content": reply}])
        return RoutingPlan()
