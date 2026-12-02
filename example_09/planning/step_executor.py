"""
step_executor.py: carries out ONE step of the plan.

The plan says WHAT to do ("Add up travel, hotel and entry costs for 2 people").
The executor decides HOW, at the moment the step runs: it asks the LLM for a tool
and arguments, showing it the results of the earlier steps. That is why the
planner does not need to know prices in advance: by the time the "add up" step
runs, the fares and hotel prices are already in the notes.

A step FAILS when:
    - the LLM picks no tool, an unknown tool, or invalid JSON
    - the tool raises NoResultsFound ("no hotel under Rs. 1000 ...")
    - the tool rejects its arguments (TypeError / ValueError)
A failed step is not a crash: the agent re-plans.
"""
import json

from llm import LLMClient
from tools import NoResultsFound, ToolRegistry
from .models import StepRecord
from .prompts import STEP_EXECUTOR_PROMPT


class StepExecutor:
    def __init__(self, llm_client: LLMClient, tool_registry: ToolRegistry):
        self.llm_client = llm_client
        self.tool_registry = tool_registry

    def execute(self, step: str, records: list[StepRecord]) -> StepRecord:
        notes = "\n".join(r.as_note(n) for n, r in enumerate(records, start=1)) or "(none yet)"
        reply = self.llm_client.send_prompt(
            STEP_EXECUTOR_PROMPT.format(tool_menu=self.tool_registry.build_tool_menu_for_llm(),
                                        notes=notes, step=step),
            step,
        )
        record = StepRecord(step=step)

        try:
            plan = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
            record.tool = str(plan.get("tool", "none")).strip().lower()
            record.arguments = plan.get("arguments") or {}
        except (ValueError, AttributeError):
            record.result = "the executor's reply was not valid JSON"
            return record

        if record.tool == "none" or not self.tool_registry.is_registered(record.tool):
            record.result = f"no suitable tool for this step (LLM chose '{record.tool}')"
            return record
        if not isinstance(record.arguments, dict):
            record.result = "arguments must be a JSON object"
            return record

        try:
            record.result = str(self.tool_registry.execute_tool(record.tool, record.arguments))
            record.succeeded = True
        except NoResultsFound as error:
            record.result = str(error)            # useful information for the re-planner
        except (TypeError, ValueError) as error:
            record.result = f"bad arguments: {error}"
        return record
