"""
specialist_agent.py: the PARENT class of every specialist agent.

A specialist is a small agent with:
    name         how the supervisor refers to it, e.g. "order_support"
    description  one sentence the supervisor reads to decide WHO gets a task
    its OWN tools (and only those: the order agent cannot see sales data)

Every specialist works the same way, so the parent does all of it:
    1. LLM chooses one of the specialist's tools, with arguments    (JSON)
    2. Python runs the tool                                         (errors -> failed report)
    3. LLM writes a short answer from the tool result               (grounded)
    4. return an AgentReport

A child class only sets `name`, `description` and which tools it gets.
"""
import json

from llm import LLMClient
from tools import NoResultsFound, ToolRegistry
from .contracts import AgentReport, AgentTask
from .prompts import SPECIALIST_ANSWER_PROMPT, SPECIALIST_TOOL_PROMPT


class SpecialistAgent:
    name = "specialist"
    description = ""

    def __init__(self, llm_client: LLMClient, tool_registry: ToolRegistry):
        if not self.description:
            raise ValueError(f"{type(self).__name__} must set a description for the supervisor")
        self.llm_client = llm_client
        self.tool_registry = tool_registry

    def describe_for_supervisor(self) -> str:
        return f"- {self.name}: {self.description}"

    def handle(self, task: AgentTask) -> AgentReport:
        """Do one task and report back. Never raises: problems become a failed report."""
        report = AgentReport(agent=self.name, instruction=task.instruction)

        # 1. choose a tool
        reply = self.llm_client.send_prompt(
            SPECIALIST_TOOL_PROMPT.format(agent_name=self.name, tool_menu=self.tool_registry.build_tool_menu_for_llm()),
            f"Task: {task.instruction}\n(Customer's full message, for context: {task.user_request})",
        )
        try:
            choice = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
            tool_name = str(choice.get("tool", "none")).strip().lower()
            arguments = choice.get("arguments") or {}
        except (ValueError, AttributeError):
            report.answer = "could not decide how to do this task"
            return report
        if tool_name == "none" or not self.tool_registry.is_registered(tool_name) or not isinstance(arguments, dict):
            report.answer = "this task is outside what I can do with my tools"
            return report

        # 2. run it
        report.tool_calls.append(f"{tool_name}({arguments})")
        try:
            tool_result = str(self.tool_registry.execute_tool(tool_name, arguments))
        except NoResultsFound as error:
            report.answer = str(error)   # a real answer: "there is no order ORD-999999"
            report.succeeded = True
            return report
        except (TypeError, ValueError) as error:
            report.answer = f"could not complete: {error}"
            return report

        # 3. short grounded answer
        report.answer = self.llm_client.send_prompt(
            SPECIALIST_ANSWER_PROMPT.format(agent_name=self.name),
            f"Task: {task.instruction}\nTool result: {tool_result}",
            temperature=0.2,
        )
        report.succeeded = True
        return report
