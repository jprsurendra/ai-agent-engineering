"""
single_tool_agent.py: EXAMPLE 1, the smallest agent.

Inherits the whole 3-step recipe from BaseAgent and fills in only step 1:
the LLM replies with ONLY a tool name (or "none").

This agent receives the SAME registry as the other agents (all tools of the
application), but it cannot fill in arguments. So it shows the LLM only the
tools that need no input, and refuses any other tool the LLM might still name.
"""
from .base_agent import BaseAgent
from .prompts import NO_TOOL_NEEDED, TOOL_SELECTION_PROMPT


class SingleToolAgent(BaseAgent):
    """At most ONE tool per question; tools take no input."""

    def decide_tool(self, user_question: str) -> tuple[str, dict]:
        """STEP 1 for example 1: ask for a tool NAME and clean it up."""
        system_prompt = TOOL_SELECTION_PROMPT.format(
            tool_menu=self.tool_registry.build_tool_menu_for_llm(
                include_arguments=False, only_tools_without_arguments=True
            )
        )
        llm_reply = self.llm_client.send_prompt(system_prompt, user_question)

        # LLMs do not always follow instructions exactly: "`Flip_A_Coin`." instead
        # of "flip_a_coin". Remove the extra symbols and make it lowercase.
        tool_name = llm_reply.strip("`'\". ").lower()
        self.log(f"{self.step_label(1)}LLM replied {llm_reply!r}  ->  cleaned to {tool_name!r}")

        if tool_name == NO_TOOL_NEEDED:
            self.log(f"{self.step_label(1)}LLM decided: no tool is needed")
            return NO_TOOL_NEEDED, {}

        # SAFETY RULE: never run something just because the LLM wrote its name.
        if not self.tool_registry.is_registered(tool_name):
            self.log(f"{self.step_label(1)}'{tool_name}' is not a registered tool -> ignoring it")
            return NO_TOOL_NEEDED, {}

        # SAFETY RULE 2: this agent cannot supply arguments, so tools that need
        # input are not allowed, even though they exist in the registry.
        if self.tool_registry.needs_arguments(tool_name):
            self.log(f"{self.step_label(1)}'{tool_name}' needs arguments, which this agent cannot give -> ignoring it")
            return NO_TOOL_NEEDED, {}

        self.log(f"{self.step_label(1)}LLM decided: use tool '{tool_name}'")
        return tool_name, {}  # example 1 tools need no arguments
