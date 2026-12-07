"""
writer_reviewer.py: the WRITER-REVIEWER pattern (a critic loop), example 23.

    request ──► Writer ──Draft──► Critic ──Critique──► approve? ──yes──► reply to the customer
                  ▲                                       │
                  └──────── issues (feedback) ◄───── revise (round < MAX_ROUNDS, and progress)

Compared with example 10's supervisor: there, each specialist answers ONCE and the supervisor
combines. Here, two agents work on the SAME piece of work in turns, one writing and one
checking, until the checker is satisfied. Use it when a wrong answer is expensive.

Three ideas from Chapter 14 make the loop safe:

1. CODE FIRST (14.5). The critic runs policy_checks before asking its LLM. If code already
   found a blocker, the LLM is not called: the writer has concrete work, and a model cannot
   overrule a failed check ("approve" + a blocker = "revise").
2. LIMITS (14.6). At most MAX_ROUNDS drafts, and "no progress" (the same blockers twice in a
   row) stops early.
3. AN HONEST END. If no draft is approved, the customer does NOT get the last draft: they get
   HUMAN_HANDOFF_REPLY, and the result says why (status "not_approved").
"""
from .contracts import CustomerRequest, Critique, Draft, Issue, Round, TeamResult
from .llm_json import json_object, strip_think
from .policies import PolicyLibrary
from .policy_checks import PolicyChecks
from .prompts import CRITIC_PROMPT, HUMAN_HANDOFF_REPLY, WRITER_PROMPT

MAX_ROUNDS = 3


def describe_request(request: CustomerRequest, today) -> str:
    """The request as the agents see it: the order facts come from our systems, not from the customer."""
    lines = [f"Request id: {request.request_id}", f"Customer message: {request.message}"]
    if request.order:
        order = request.order
        lines.append(f"Order facts (from our systems): order {order.order_id}, item '{order.item}', "
                     f"category {order.category}, payment {order.payment}, "
                     f"delivered {order.delivered_on or 'not yet'}"
                     + (f" ({order.days_since_delivery(today)} days ago)" if order.delivered_on else ""))
    return "\n".join(lines)


class WriterAgent:
    def __init__(self, llm_client, policies: PolicyLibrary):
        self.llm_client = llm_client
        self.system_prompt = WRITER_PROMPT.format(policies=policies.as_prompt())

    def write(self, request_text: str, previous: Round | None) -> Draft:
        message = request_text
        if previous is not None:
            message += (f"\n\nYour previous reply:\n{previous.draft.reply}\n\n"
                        f"Reviewer feedback (fix ALL of it):\n{previous.critique.feedback()}")
        raw = self.llm_client.send_prompt(self.system_prompt, message, temperature=0.3)
        data = json_object(raw)
        if data is None or not isinstance(data.get("reply"), str):
            # No JSON: keep the text as the reply WITHOUT sources. The checks will then say "no_source",
            # and the writer gets a concrete instruction next round.
            return Draft(reply=strip_think(raw), sources=[])
        sources = [str(s) for s in data.get("sources") or [] if isinstance(s, (str, int))]
        return Draft(reply=data["reply"].strip(), sources=sources)


class CriticAgent:
    def __init__(self, llm_client, policies: PolicyLibrary):
        self.llm_client = llm_client
        self.checks = PolicyChecks(policies)
        self.system_prompt = CRITIC_PROMPT.format(policies=policies.as_prompt())

    def review(self, request: CustomerRequest, request_text: str, draft: Draft) -> tuple[Critique, bool]:
        """Returns (critique, used_llm)."""
        issues = self.checks.run(request, draft, context=request_text)
        if any(issue.severity == "blocker" for issue in issues):
            return Critique(verdict="revise", issues=issues), False          # code decided: no LLM call

        sources = ", ".join(draft.sources)
        raw = self.llm_client.send_prompt(self.system_prompt,
                                          f"{request_text}\n\nDraft reply:\n{draft.reply}\n\nCited sections: {sources}")
        data = json_object(raw)
        if data is None or data.get("verdict") not in ("approve", "revise"):
            issues.append(Issue(severity="blocker", rule="critic_unreadable", found_by="llm",
                                message="The critic's reply could not be read; the draft was not approved."))
            return Critique(verdict="revise", issues=issues), True
        for item in data.get("issues") or []:
            if isinstance(item, dict) and item.get("message"):
                severity = "minor" if item.get("severity") == "minor" else "blocker"
                issues.append(Issue(severity=severity, rule="critic", message=str(item["message"])[:300],
                                    found_by="llm"))
        verdict = "approve" if data["verdict"] == "approve" and not any(i.severity == "blocker" for i in issues) \
            else "revise"                                                    # "approve" + a blocker = revise
        return Critique(verdict=verdict, issues=issues), True


class WriterReviewerTeam:
    name = "writer_reviewer"

    def __init__(self, llm_client, policies: PolicyLibrary, *, max_rounds: int = MAX_ROUNDS, today=None):
        from datetime import date
        self.writer = WriterAgent(llm_client, policies)
        self.critic = CriticAgent(llm_client, policies)
        self.max_rounds, self.today = max_rounds, today or date.today()

    def handle(self, request: CustomerRequest) -> TeamResult:
        request_text = describe_request(request, self.today)
        result = TeamResult(pattern=self.name, request=request, status="not_approved",
                            reply=HUMAN_HANDOFF_REPLY, stop_reason="")
        previous: Round | None = None
        for number in range(1, self.max_rounds + 1):
            try:
                draft = self.writer.write(request_text, previous)
                result.llm_calls += 1
                critique, used_llm = self.critic.review(request, request_text, draft)
                result.llm_calls += int(used_llm)
            except Exception as error:                                       # the model is down or broke
                result.status, result.stop_reason = "failed", f"round {number}: {type(error).__name__}: {error}"
                return result
            current = Round(number, draft, critique, used_llm)
            result.rounds.append(current)
            print(f"   [round {number}] {critique.verdict}"
                  + (f": {len(critique.blockers)} blocker(s)" if critique.blockers else "")
                  + ("" if used_llm else " (code checks only, no LLM)"))

            if critique.verdict == "approve":
                result.status, result.reply = "approved", draft.reply
                result.stop_reason = f"approved in round {number}"
                return result
            if previous is not None and _same_blockers(previous.critique, critique):
                result.stop_reason = f"no progress: the same blocker(s) in rounds {number - 1} and {number}"
                return result
            previous = current
        result.stop_reason = f"not approved after {self.max_rounds} round(s)"
        return result


def _same_blockers(a: Critique, b: Critique) -> bool:
    key = lambda c: sorted((i.rule, " ".join(i.message.lower().split())) for i in c.blockers)  # noqa: E731
    return bool(b.blockers) and key(a) == key(b)
