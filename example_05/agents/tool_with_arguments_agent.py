"""
tool_with_arguments_agent.py: EXAMPLE 2, tools that need INPUT.

New compared to example 1:
    The LLM replies with JSON, so it can also fill in the tool's arguments:
        {"tool": "generate_otp", "arguments": {"number_of_digits": 8}}

Steps 2 and 3 are inherited from BaseAgent unchanged.
parse_plan() is written so that MultiStepAgent (example 3) can reuse it.
"""
import json

from .base_agent import BaseAgent
from .prompts import NO_TOOL_NEEDED, TOOL_AND_ARGUMENTS_SELECTION_PROMPT


class ToolWithArgumentsAgent(BaseAgent):
    """At most ONE tool per question; the LLM also supplies the arguments."""

    def decide_tool(self, user_question: str) -> tuple[str, dict]:
        """STEP 1 for example 2: ask for a JSON plan and check it."""
        system_prompt = TOOL_AND_ARGUMENTS_SELECTION_PROMPT.format(
            tool_menu=self.tool_registry.build_tool_menu_for_llm()
        )
        llm_reply = self.llm_client.send_prompt(system_prompt, user_question)
        self.log(f"{self.step_label(1)}LLM replied {llm_reply!r}")
        return self.parse_plan(llm_reply, stop_word=NO_TOOL_NEEDED)

    # ------------------------------------------------------------------
    # Helpers, inherited by MultiStepAgent
    # ------------------------------------------------------------------
    @staticmethod
    def extract_json_from_reply(llm_reply: str) -> dict | None:
        """
        LLMs often wrap JSON in extra text: 'Sure! {"tool": ...}'.
        Cut out the part from the first "{" to the last "}" and parse it.

        @staticmethod: this method does not use `self`; it is a plain helper
        that lives in the class because it belongs to this topic.
        """
        try:
            parsed = json.loads(llm_reply[llm_reply.index("{"): llm_reply.rindex("}") + 1])
        except ValueError:  # no "{" found, or broken JSON
            return None
        return parsed if isinstance(parsed, dict) else None

    def parse_plan(self, llm_reply: str, stop_word: str) -> tuple[str, dict]:
        """
        Turn the LLM's JSON reply into a SAFE (tool_name, arguments).
        Anything unexpected becomes (stop_word, {}), so a confused LLM runs nothing.

        stop_word is "none" in example 2 and "finish" in example 3,
        so both agents can share this one method.
        """
        plan = self.extract_json_from_reply(llm_reply)
        if plan is None:
            self.log(f"{self.step_label(1)}reply is not valid JSON -> no tool will run")
            return stop_word, {}

        tool_name = str(plan.get("tool", stop_word)).strip().lower()
        arguments = plan.get("arguments") or {}

        if tool_name == stop_word:
            self.log(f"{self.step_label(1)}LLM decided: {stop_word}")
            return stop_word, {}

        # SAFETY RULE 1: only tools that WE registered may run.
        if not self.tool_registry.is_registered(tool_name):
            self.log(f"{self.step_label(1)}'{tool_name}' is not a registered tool -> ignoring it")
            return stop_word, {}

        # SAFETY RULE 2: arguments must be a dictionary like {"name": value}.
        if not isinstance(arguments, dict):
            self.log(f"{self.step_label(1)}'arguments' is not a dictionary -> ignoring the plan")
            return stop_word, {}

        self.log(f"{self.step_label(1)}LLM decided: use tool '{tool_name}' with arguments {arguments}")
        return tool_name, arguments
