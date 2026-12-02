"""
models.py: the data the planner-executor works with.

Plan        : what the planner LLM must return (checked by Pydantic, like the invoice in example 06)
StepRecord  : what happened when one step was executed
"""
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Plan(BaseModel):
    """A list of 1-6 short steps, in order. Example:
        {"steps": ["Find travel options from Delhi to Jaipur",
                   "Find hotels in Jaipur under Rs. 2500 per night",
                   "List attractions in Jaipur",
                   "Add up travel, hotel and entry costs for 2 people"]}
    """

    model_config = ConfigDict(extra="forbid")

    steps: list[str] = Field(min_length=1, max_length=6)

    @field_validator("steps")
    @classmethod
    def steps_must_be_real_sentences(cls, steps: list[str]) -> list[str]:
        cleaned = [" ".join(str(step).split()) for step in steps]
        if any(len(step) < 5 for step in cleaned):
            raise ValueError("every step must be a short sentence")
        return cleaned


@dataclass
class StepRecord:
    """The result of executing one step of the plan."""

    step: str                 # the step text from the plan
    tool: str = ""            # the tool the executor chose
    arguments: dict = field(default_factory=dict)
    result: str = ""          # the tool's output, or the reason it failed
    succeeded: bool = False

    def as_note(self, number: int) -> str:
        """One line for the LLM's notes, e.g. '2. Find hotels ... -> find_hotels({...}) -> OK: Umaid Haveli ...'"""
        outcome = "OK" if self.succeeded else "FAILED"
        call = f"{self.tool}({self.arguments})" if self.tool else "no tool"
        return f"{number}. {self.step} -> {call} -> {outcome}: {self.result}"
