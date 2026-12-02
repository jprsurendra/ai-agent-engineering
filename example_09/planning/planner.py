"""
planner.py: the PLANNER writes the whole plan first; the REPLANNER writes a new one after a failure.

    Planner                 question -> Plan (1-6 steps)
    └── Replanner           question + what happened so far -> a NEW Plan for the remaining work

Replanner is a CHILD of Planner: asking the LLM, reading the JSON and checking it
with Pydantic are exactly the same. Only the prompt is different, so the child
overrides one method (build_system_prompt) and inherits everything else.
"""
import json

from pydantic import ValidationError

from llm import LLMClient
from tools import ToolRegistry
from .models import Plan, StepRecord
from .prompts import PLANNER_PROMPT, REPLANNER_PROMPT


class PlanningFailed(Exception):
    """The LLM did not produce a usable plan, even after one correction."""


class Planner:
    def __init__(self, llm_client: LLMClient, tool_registry: ToolRegistry):
        self.llm_client = llm_client
        self.tool_registry = tool_registry

    def build_system_prompt(self, records: list[StepRecord]) -> str:
        return PLANNER_PROMPT.format(tool_menu=self.tool_registry.build_tool_menu_for_llm())

    def make_plan(self, question: str, records: list[StepRecord] | None = None) -> Plan:
        """Ask for a plan; if it is not valid, show the LLM the error once and ask again."""
        system_prompt = self.build_system_prompt(records or [])
        reply = self.llm_client.send_prompt(system_prompt, question)
        try:
            return self.parse_plan(reply)
        except (ValueError, ValidationError) as error:
            print(f"      plan not valid ({error.__class__.__name__}) -> asking once more")
            reply = self.llm_client.send_prompt(
                system_prompt,
                f'Your plan could not be used: {error}. Reply ONLY with JSON like {{"steps": ["..."]}}.',
                conversation_history=[{"role": "user", "content": question},
                                      {"role": "assistant", "content": reply}],
            )
            try:
                return self.parse_plan(reply)
            except (ValueError, ValidationError) as second_error:
                raise PlanningFailed(str(second_error)) from second_error

    @staticmethod
    def parse_plan(llm_reply: str) -> Plan:
        """Cut out the JSON object and validate it with Pydantic. Raises ValueError / ValidationError."""
        data = json.loads(llm_reply[llm_reply.index("{"): llm_reply.rindex("}") + 1])
        return Plan.model_validate(data)


class Replanner(Planner):
    """Same as Planner, but the prompt also contains every step done so far, including the failure."""

    def build_system_prompt(self, records: list[StepRecord]) -> str:
        notes = "\n".join(record.as_note(number) for number, record in enumerate(records, start=1))
        return REPLANNER_PROMPT.format(tool_menu=self.tool_registry.build_tool_menu_for_llm(), notes=notes)
