"""
service.py: the layer between the user and the agent. Its promise: the user ALWAYS gets
a reply, even when models are down, slow or a request runs away.

    question ──► SupportService.answer()
                   with a fresh RequestBudget        (calls, tokens, seconds for THIS question)
                   with an overall deadline          (anyio.fail_after: covers LLM AND tool time)
                   agent.ask(question)
                 ◄── ServiceReply(text, ok, problem, models_used, llm_calls, tokens, seconds)

    what went wrong            what the user sees                                   logged as
    -------------------------  ---------------------------------------------------  --------------------
    every model failed         "Our assistant is having trouble right now ..."       all_models_failed
    budget used up             "This question needs more steps than I can take..."  budget_exceeded
    overall deadline passed    "This is taking too long ..."                        deadline
    a bug (400, exception)     "Something went wrong on our side ..."               bug + stack trace

The user never sees a stack trace, a model name or an internal error text;
the log gets all of it. This is "graceful degradation".
"""
import logging
from dataclasses import dataclass, field

import anyio

from agent import McpToolAgent
from resilience import AllModelsFailed, BadRequestError, BudgetExceeded, RequestBudget, use_budget

log = logging.getLogger("shopeasy.service")

FRIENDLY_REPLIES = {
    "all_models_failed": "Our assistant is having trouble right now. Please try again in a few minutes.",
    "budget_exceeded": "This question needs more steps than I can take at once. "
                       "Please ask one thing at a time, for example only about one order.",
    "deadline": "This is taking too long, sorry. Please try again in a moment.",
    "bug": "Something went wrong on our side. Please try again; if it happens again, contact support.",
}


@dataclass
class ServiceReply:
    text: str
    ok: bool
    problem: str = ""                      # "" or a key of FRIENDLY_REPLIES
    models_used: dict = field(default_factory=dict)
    llm_calls: int = 0
    cache_hits: int = 0
    tokens: int = 0
    seconds: float = 0.0


@dataclass(frozen=True)
class RequestLimits:
    max_llm_calls: int = 8
    max_tokens: int = 12000
    max_seconds: float = 90.0


class SupportService:
    def __init__(self, llm_client, toolbox, limits: RequestLimits = RequestLimits(), max_steps: int = 5):
        self.agent = McpToolAgent(llm_client, toolbox, max_steps=max_steps, verbose=False)
        self.limits = limits

    async def answer(self, question: str, conversation: list[dict] | None = None,
                     on_event=None, memories: list[str] | None = None, summary: str = "") -> ServiceReply:
        """conversation, on_event (example 16), memories and summary (example 17) are passed to the agent."""
        budget = RequestBudget(self.limits.max_llm_calls, self.limits.max_tokens, self.limits.max_seconds)
        problem, text = "", ""
        with use_budget(budget):
            try:
                with anyio.fail_after(self.limits.max_seconds):
                    text = (await self.agent.ask(question, conversation=conversation, on_event=on_event,
                                                 memories=memories, summary=summary)).answer
            except AllModelsFailed as error:
                problem = "all_models_failed"
                log.error("all models failed: %s", error)
            except BudgetExceeded as error:
                problem = "budget_exceeded"
                log.warning("budget exceeded: %s", error)
            except TimeoutError:
                problem = "deadline"
                log.warning("deadline of %.0f s passed", self.limits.max_seconds)
            except BadRequestError:
                problem = "bug"
                log.exception("bad request sent to the LLM")
            except Exception:                              # noqa: BLE001 - the user must always get a reply
                problem = "bug"
                log.exception("unexpected error while answering")

        return ServiceReply(text=FRIENDLY_REPLIES[problem] if problem else text, ok=not problem, problem=problem,
                            models_used=dict(budget.models_used), llm_calls=budget.llm_calls,
                            cache_hits=budget.cache_hits, tokens=budget.tokens,
                            seconds=round(budget.elapsed_seconds, 2))
