"""
debate.py: the DEBATE pattern, example 23.

    request ──► Customer advocate ──Argument──┐
            ──► Policy advocate   ──Argument──┤  x DEBATE_ROUNDS (each sees the other's last points)
                                               ▼
                                             Judge ──Verdict──► follow_policy:      reply (after checks)
                                                                recommend_exception: a PERSON decides

When to use it: for JUDGMENT calls, where two reasonable answers exist ("my order was 2 days
late for a return because I was in hospital; can you make an exception?"). One agent tends to
pick one side and stop thinking. Two advocates make both sides explicit, and the judge must say
which side its decision is based on.

What the agents may NOT do: grant an exception. Exceptions are not policy, so the judge can only
RECOMMEND one; the customer gets a holding reply and a person gets a memo with both sides.
That is the same rule as example 05 and Chapter 15.7: the LLM may ask, the application decides.

It is the most expensive pattern here: 2 x rounds + 1 calls. Use it only for real decisions.
"""
from pydantic import ValidationError

from .contracts import Argument, CustomerRequest, Draft, TeamResult, Verdict
from .llm_json import json_object
from .policies import PolicyLibrary
from .policy_checks import PolicyChecks
from .prompts import ADVOCATE_PROMPT, EXCEPTION_HOLDING_REPLY, HUMAN_HANDOFF_REPLY, JUDGE_PROMPT
from .writer_reviewer import describe_request

DEBATE_ROUNDS = 2
SIDES = {
    "customer": ("Customer", "You argue for the BEST outcome the customer could fairly get, including whether an "
                             "exception would be reasonable."),
    "policy": ("Policy", "You argue for applying the shop's policy as written, and explain why it exists."),
}


class DebateTeam:
    name = "debate"

    def __init__(self, llm_client, policies: PolicyLibrary, *, rounds: int = DEBATE_ROUNDS, today=None):
        from datetime import date
        self.llm_client, self.rounds, self.policies = llm_client, rounds, policies
        self.today = today or date.today()
        self.checks = PolicyChecks(policies)
        self.advocate_prompts = {side: ADVOCATE_PROMPT.format(title=title, job=job, policies=policies.as_prompt())
                                 for side, (title, job) in SIDES.items()}
        self.judge_prompt = JUDGE_PROMPT.format(policies=policies.as_prompt())

    def handle(self, request: CustomerRequest) -> TeamResult:
        result = TeamResult(pattern=self.name, request=request, status="not_approved",
                            reply=HUMAN_HANDOFF_REPLY, stop_reason="")
        request_text = describe_request(request, self.today)
        last: dict[str, Argument] = {}
        try:
            for number in range(1, self.rounds + 1):
                for side in ("customer", "policy"):
                    other = last.get("policy" if side == "customer" else "customer")
                    message = request_text + (f"\n\nThe other side's last points:\n- " + "\n- ".join(other.points)
                                              if other else "")
                    raw = self.llm_client.send_prompt(self.advocate_prompts[side], message)
                    result.llm_calls += 1
                    argument = self._argument(side, raw)
                    if argument is None:
                        result.stop_reason = f"round {number}: the {side} advocate's reply could not be read"
                        return result
                    last[side] = argument
                    print(f"   [round {number}] {side:<8} " + " | ".join(argument.points)[:110])
            raw = self.llm_client.send_prompt(self.judge_prompt, self._judge_message(request_text, last))
            result.llm_calls += 1
        except Exception as error:
            result.status, result.stop_reason = "failed", f"{type(error).__name__}: {error}"
            return result

        try:
            verdict = Verdict.model_validate(json_object(raw) or {})
        except ValidationError:
            result.stop_reason = "the judge's verdict could not be read"
            return result
        result.notes.append(f"judge: {verdict.decision} ({', '.join(verdict.based_on)}): {verdict.reason}")
        print(f"   [judge]   {verdict.decision}, based on {', '.join(verdict.based_on)}")

        if verdict.decision == "recommend_exception":
            result.status, result.reply = "needs_human", EXCEPTION_HOLDING_REPLY
            result.stop_reason = "the judge recommends an exception: a person decides"
            result.notes += [f"customer side: {p}" for p in last["customer"].points]
            result.notes += [f"policy side: {p}" for p in last["policy"].points]
            return result

        draft = Draft(reply=verdict.reply.strip(), sources=verdict.sources)
        blockers = [i for i in self.checks.run(request, draft, context=request_text) if i.severity == "blocker"]
        if blockers:
            result.notes += [f"{i.rule}: {i.message}" for i in blockers]
            result.stop_reason = "the judge's reply failed the checks"
            return result
        result.status, result.reply = "approved", draft.reply
        result.stop_reason = f"decided after {self.rounds} round(s): follow the policy"
        return result

    def _argument(self, side: str, raw: str) -> Argument | None:
        data = json_object(raw) or {}
        try:
            argument = Argument(side=side, points=[str(p)[:300] for p in data.get("points") or []],
                                sources=[str(s) for s in data.get("sources") or []])
        except ValidationError:
            return None
        known = [s for s in argument.sources if s in self.policies.sections]   # invented sections are dropped
        return argument.model_copy(update={"sources": known})

    @staticmethod
    def _judge_message(request_text: str, last: dict[str, Argument]) -> str:
        parts = [request_text]
        for side, argument in last.items():
            parts.append(f"\n{side.upper()} SIDE (sources: {', '.join(argument.sources) or 'none'}):\n- "
                         + "\n- ".join(argument.points))
        return "\n".join(parts)
