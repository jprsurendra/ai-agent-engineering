"""
contracts.py: the messages agents send to each other.

When agents work together, the most important design decision is the CONTRACT:
what exactly does the supervisor send to a specialist, and what comes back?
A clear contract means each agent can be built, tested and replaced on its own.

    Supervisor ──AgentTask──► Specialist ──AgentReport──► Supervisor

RoutingPlan is what the supervisor's LLM must return. It is checked by Pydantic,
and the agent names are checked against the real list of specialists, so the
LLM cannot send work to an agent that does not exist.
"""
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field


class RoutedTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent: str = Field(min_length=1)          # e.g. "order_support"
    instruction: str = Field(min_length=5)    # what this agent should find out


class RoutingPlan(BaseModel):
    """{"tasks": [{"agent": "...", "instruction": "..."}]}  -- 0 tasks = no specialist can help."""

    model_config = ConfigDict(extra="forbid")

    tasks: list[RoutedTask] = Field(default_factory=list, max_length=4)


@dataclass
class AgentTask:
    """Supervisor -> specialist."""

    agent: str                # which specialist must do it
    instruction: str          # the part of the work for this agent
    user_request: str         # the customer's full message, for context


@dataclass
class AgentReport:
    """Specialist -> supervisor."""

    agent: str
    instruction: str
    answer: str = ""                      # the specialist's short answer, built from its tool result
    succeeded: bool = False
    tool_calls: list[str] = field(default_factory=list)   # e.g. ["get_order_status({'order_id': ...})"]

    def as_note(self) -> str:
        status = "OK" if self.succeeded else "COULD NOT COMPLETE"
        return f"[{self.agent}] ({status}) task: {self.instruction}\n    answer: {self.answer}"
