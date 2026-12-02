"""
agent.py: the agent itself (decide -> execute -> answer).
"""
from .llm_client import LLMClient
from .tool_registry import ToolRegistry

# The special word the LLM uses when it thinks no tool is needed.
NO_TOOL_NEEDED = "none"

# Prompt for LLM call #1 (choosing a tool).
# {tool_menu} is filled in later with the list of available tools.
TOOL_SELECTION_PROMPT = """ You choose a tool for the user's request.
                            Available tools:
                            {tool_menu}
                            - none: no tool is needed

                            Reply with ONLY the tool name. No other words."""

# Prompt for LLM call #2 when a tool was used.
# It tells the LLM to rely on the tool result, not on its own guess.
ANSWER_WITH_TOOL_RESULT_PROMPT = (
    "Answer the user using ONLY the tool result. Be brief. Never mention tools."
)

# Prompt for LLM call #2 when no tool was needed.
ANSWER_WITHOUT_TOOL_PROMPT = "You are a helpful assistant. Answer briefly."




# ---------------------------------------------------------------------------
# PART 3: The agent (decide -> execute -> answer)
# ---------------------------------------------------------------------------
class ToolUsingAgent:
    """
    Answers a question in 3 steps:
        1. LLM decides which tool is needed   (LLM call #1)
        2. Python executes that tool          (no LLM here)
        3. LLM writes the final answer        (LLM call #2)
    """

    def __init__(self, llm_client: LLMClient, tool_registry: ToolRegistry):
        # The agent receives its helpers instead of creating them itself.
        # This makes it easy to swap the LLM, or use a fake LLM in tests.
        self.llm_client = llm_client
        self.tool_registry = tool_registry

    def decide_which_tool_to_use(self, user_question: str) -> str:
        """
        STEP 1: Ask the LLM which tool to use.
        Returns a registered tool name, or NO_TOOL_NEEDED.
        """
        system_prompt = TOOL_SELECTION_PROMPT.format(
            tool_menu=self.tool_registry.build_tool_menu_for_llm()
        )
        llm_reply = self.llm_client.send_prompt(system_prompt, user_question)

        # LLMs do not always follow instructions exactly. They may reply
        # "`Get_Current_Date_Time`." instead of "get_current_date_time".
        # So we remove extra symbols and make it lowercase.
        cleaned_tool_name = llm_reply.strip("`'\". ").lower()
        # print(f"   Step 1 | LLM replied the name of TOOL: {llm_reply!r}  ->  cleaned to {cleaned_tool_name!r}")

        if cleaned_tool_name == NO_TOOL_NEEDED:
            print("   Step 1 | LLM decided: no tool is needed/found")
            return NO_TOOL_NEEDED

        if self.tool_registry.is_registered(cleaned_tool_name):
            print(f"   Step 1 | LLM decided: use tool '{cleaned_tool_name}'")
            return cleaned_tool_name

        # SAFETY RULE: never run something just because the LLM wrote its name.
        # Only tools that WE registered are allowed to run.
        print(f"   Step 1 | '{cleaned_tool_name}' is not a registered tool -> ignoring it")
        return NO_TOOL_NEEDED

    def answer_question(self, user_question: str) -> str:
        """Run all 3 steps and return the final answer for the user."""
        chosen_tool_name = self.decide_which_tool_to_use(user_question)

        # No tool needed: the LLM answers from its own knowledge.
        if chosen_tool_name == NO_TOOL_NEEDED:
            print("   Step 2 | skipped (no tool to run)")
            return self.llm_client.send_prompt(
                ANSWER_WITHOUT_TOOL_PROMPT, user_question, temperature=0.3
            )

        # STEP 2: Python runs the tool. The LLM never runs code itself.
        tool_result = self.tool_registry.execute_tool(chosen_tool_name)
        print(f"   Step 2 | Python run the TOOL: {chosen_tool_name}()  ->  {tool_result!r}")

        # STEP 3: Give the LLM the question AND the real tool result,
        # so the answer is based on facts, not on the LLM's guess.
        question_with_tool_result = f"{user_question}\n\n(Tool result: {tool_result})"
        print("   Step 3 | LLM writes the final answer from the tool result")
        return self.llm_client.send_prompt(
            ANSWER_WITH_TOOL_RESULT_PROMPT, question_with_tool_result, temperature=0.3
        )
