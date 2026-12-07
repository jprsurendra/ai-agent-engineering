"""
supervisor.py: example 10's SUPERVISOR design, rebuilt on this desk's agents for the comparison.

    request ──► Supervisor (LLM: route) ──► returns / orders agents answer their parts
                                                 │
                                                 ▼
                                   Combiner (LLM: one reply) ──► checks ──► customer

Same agents, same policies and same checks as the other patterns, so the comparison in
evaluation/compare.py measures the PATTERN, not a different set of prompts. The specialists
may not hand over here: the supervisor stays in charge (that is the difference to handoffs).
"""
from .contracts import CustomerRequest, Draft, TeamResult
from .handoff import DeskAgent, standard_agents
from .llm_json import json_object
from .policies import PolicyLibrary
from .policy_checks import PolicyChecks
from .prompts import COMBINE_PROMPT, HUMAN_HANDOFF_REPLY, SUPERVISOR_PROMPT
from .writer_reviewer import describe_request

MAX_TASKS = 3


class SupervisorTeam:
    name = "supervisor"

    def __init__(self, llm_client, policies: PolicyLibrary, *, today=None):
        from datetime import date
        self.llm_client, self.today = llm_client, today or date.today()
        self.checks = PolicyChecks(policies)
        self.specialists: dict[str, DeskAgent] = {}
        for agent in standard_agents():
            if agent.name == "triage":
                continue
            agent.handoff_targets = ()                         # the supervisor stays in charge
            agent.sections = {n: t for n, t in policies.sections.items() if n.split(" > ")[0] in agent.documents}
            self.specialists[agent.name] = agent
        self.route_prompt = SUPERVISOR_PROMPT.format(agents=", ".join(self.specialists))

    def handle(self, request: CustomerRequest) -> TeamResult:
        result = TeamResult(pattern=self.name, request=request, status="not_approved",
                            reply=HUMAN_HANDOFF_REPLY, stop_reason="")
        request_text = describe_request(request, self.today)
        try:
            plan = json_object(self.llm_client.send_prompt(self.route_prompt, request_text)) or {}
            result.llm_calls += 1
            tasks = [t for t in plan.get("tasks") or [] if isinstance(t, dict)
                     and t.get("agent") in self.specialists][:MAX_TASKS]   # unknown agents are dropped
            if not tasks:
                result.stop_reason = "no specialist was chosen"
                return result
            answers = []
            for task in tasks:
                agent = self.specialists[task["agent"]]
                result.notes.append(f"supervisor -> {agent.name}")
                print(f"   [route]   {agent.name:<8} <- {task.get('instruction', '')}")
                data = json_object(self.llm_client.send_prompt(
                    agent.system_prompt(), f"{request_text}\nInstruction from the supervisor: "
                                           f"{task.get('instruction', '')}")) or {}
                result.llm_calls += 1
                if isinstance(data.get("reply"), str):
                    sources = [s for s in data.get("sources") or [] if s in agent.sections]
                    answers.append(f"[{agent.name}] {data['reply']} (sources: {', '.join(sources)})")
                else:
                    answers.append(f"[{agent.name}] could not answer this part")
            combined = json_object(self.llm_client.send_prompt(COMBINE_PROMPT,
                                                               request_text + "\n\nAnswers:\n" + "\n".join(answers)))
            result.llm_calls += 1
        except Exception as error:
            result.status, result.stop_reason = "failed", f"{type(error).__name__}: {error}"
            return result

        if not combined or not isinstance(combined.get("reply"), str):
            result.stop_reason = "the combined reply could not be read"
            return result
        draft = Draft(reply=combined["reply"].strip(), sources=[str(s) for s in combined.get("sources") or []])
        blockers = [i for i in self.checks.run(request, draft, context=request_text) if i.severity == "blocker"]
        if blockers:
            result.notes += [f"{i.rule}: {i.message}" for i in blockers]
            result.stop_reason = "the combined reply failed the checks"
            return result
        result.status, result.reply = "approved", draft.reply
        result.stop_reason = f"combined {len(tasks)} answer(s)"
        return result
