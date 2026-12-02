"""
base_agent.py: the PARENT class of every agent (same as example 04, plus one hook).

Every agent answers a question with the same recipe:
    1. DECIDE  which tool to use (and its arguments)   <- different in every child
    2. RUN     the tool in Python                      <- same for all
    3. ANSWER  with the LLM, using the tool result     <- same for all

NEW IN EXAMPLE 05: a "hook" between step 1 and step 2.
    before_running_tool() is called just before a tool runs. Here in the parent
    it does nothing. A child can override it to stop the tool, for example to
    ask the customer "Shall I go ahead?" first (SupportAgent does exactly that).
    A hook lets a child change ONE moment of the recipe without rewriting it.
"""
from abc import ABC, abstractmethod

from llm import LLMClient
from tools import ToolRegistry
from .prompts import ANSWER_WITH_TOOL_RESULT_PROMPT, ANSWER_WITHOUT_TOOL_PROMPT, NO_TOOL_NEEDED


class BaseAgent(ABC):
    """Shared helpers and the 3-step recipe. Cannot be used on its own (it is abstract)."""

    log_prefix = "   "  # indentation for this agent's log lines

    def __init__(self, llm_client: LLMClient, tool_registry: ToolRegistry):
        # The agent receives its helpers instead of creating them itself, so any object
        # with a send_prompt() method works: the real LLMClient, or a fake one in tests.
        self.llm_client = llm_client
        self.tool_registry = tool_registry

    # ------------------------------------------------------------------
    # STEP 1: every child MUST implement this
    # ------------------------------------------------------------------
    @abstractmethod
    def decide_tool(self, user_question: str) -> tuple[str, dict]:
        """Return (tool_name, arguments), or (NO_TOOL_NEEDED, {}) if no tool should run."""

    # ------------------------------------------------------------------
    # The recipe: written once, used by every child
    # ------------------------------------------------------------------
    def answer_question(self, user_question: str) -> str:
        """Run the 3 steps and return the final answer for the user."""
        tool_name, arguments = self.decide_tool(user_question)            # step 1 (child)

        if tool_name == NO_TOOL_NEEDED:
            self.log(f"{self.step_label(2)}skipped (no tool to run)")
            return self.answer_without_tool(user_question)

        early_reply = self.before_running_tool(user_question, tool_name, arguments)  # hook
        if early_reply is not None:
            return early_reply

        tool_result = self.run_tool_safely(tool_name, arguments)          # step 2 (shared)
        self.log(f"{self.step_label(3)}LLM writes the final answer from the tool result")
        return self.answer_from_tool_result(user_question, tool_result)   # step 3 (shared)

    # ------------------------------------------------------------------
    # Hook: children may override
    # ------------------------------------------------------------------
    def before_running_tool(self, user_question: str, tool_name: str, arguments: dict) -> str | None:
        """
        Called just before a tool runs.
        Return None to let the tool run, or a text to send to the user INSTEAD.
        """
        return None

    # ------------------------------------------------------------------
    # Shared helpers (children inherit these for free)
    # ------------------------------------------------------------------
    def log(self, message: str):
        """Print one trace line, indented with this agent's prefix."""
        print(f"{self.log_prefix}{message}")

    def step_label(self, step_number: int) -> str:
        """Label for trace lines, e.g. 'Step 2 | '."""
        return f"Step {step_number} | "

    def run_tool_safely(self, tool_name: str, arguments: dict) -> str:
        """
        STEP 2: Python runs the tool. The LLM never runs code itself.
        Wrong arguments from the LLM become an error TEXT instead of a crash.
        """
        try:
            result = str(self.tool_registry.execute_tool(tool_name, arguments))
        except (TypeError, ValueError) as error:
            # TypeError  -> wrong or missing argument NAMES
            # ValueError -> right name, bad VALUE (e.g. order id "12345")
            result = f"Error: {error}"
        self.log(f"{self.step_label(2)}Python ran {tool_name}(**{arguments})  ->  {result!r}")
        return result

    def answer_without_tool(self, user_question: str) -> str:
        """No tool needed: the LLM answers from its own knowledge."""
        return self.llm_client.send_prompt(ANSWER_WITHOUT_TOOL_PROMPT, user_question, temperature=0.3)

    def answer_from_tool_result(self, user_question: str, tool_result: str) -> str:
        """STEP 3: give the LLM the question AND the real result, so it does not guess."""
        message = f"{user_question}\n\n(Tool result: {tool_result})"
        return self.llm_client.send_prompt(ANSWER_WITH_TOOL_RESULT_PROMPT, message, temperature=0.3)
