"""
agent.py: the agent itself (decide tool + arguments -> execute -> answer).

NEW IN EXAMPLE 02:
    In step 1 the LLM now returns JSON instead of a single word:
        {"tool": "generate_otp", "arguments": {"number_of_digits": 8}}
"""
import json

from .llm_client import LLMClient
from .tool_registry import ToolRegistry

# The special word the LLM uses when it thinks no tool is needed.
NO_TOOL_NEEDED = "none"

# Prompt for LLM call #1 (choosing a tool AND its arguments).
# In a .format() string, {{ and }} produce a literal { and }.
TOOL_AND_ARGUMENTS_SELECTION_PROMPT = """You choose ONE tool and its arguments for the user's request.
                                        Available tools:
                                        {tool_menu}
                                        - none: no tool is needed (arguments: {{}})
                                        
                                        Reply ONLY with JSON in this exact shape:
                                        {{"tool": "<tool name or none>", "arguments": {{...}}}}"""

# Prompt for LLM call #2 when a tool was used.
ANSWER_WITH_TOOL_RESULT_PROMPT = (
    "Answer the user using ONLY the tool result. Be brief. Never mention tools."
)

# Prompt for LLM call #2 when no tool was needed.
ANSWER_WITHOUT_TOOL_PROMPT = "You are a helpful assistant. Answer briefly."


class ToolUsingAgent:
    """
    Answers a question in 3 steps:
        1. LLM decides the tool AND its arguments  (LLM call #1, returns JSON)
        2. Python executes the tool with them      (no LLM here)
        3. LLM writes the final answer             (LLM call #2)
    """

    def __init__(self, llm_client: LLMClient, tool_registry: ToolRegistry):
        self.llm_client = llm_client
        self.tool_registry = tool_registry

    def extract_json_from_reply(self, llm_reply: str) -> dict | None:
        """
        LLMs often wrap JSON in extra text, e.g.
            'Sure! {"tool": "generate_otp", "arguments": {}}'
        Cut out the part from the first "{" to the last "}" and parse it.
        Returns None if there is no valid JSON.
        for example:  llm_reply = '{"tool": "calculate_expression", "arguments": {"expression": "345 * 876"}}'
        """
        try:
            json_start = llm_reply.index("{")
            json_end = llm_reply.rindex("}") + 1
            parsed = json.loads(llm_reply[json_start:json_end])
        except ValueError:  # no "{" found, or broken JSON (JSONDecodeError is a ValueError)
            return None
        return parsed if isinstance(parsed, dict) else None

    def decide_tool_and_arguments(self, user_question: str) -> tuple[str, dict]:
        """
        STEP 1: Ask the LLM for a JSON plan.
        Returns (tool_name, arguments). On any problem returns (NO_TOOL_NEEDED, {}).
        """
        system_prompt = TOOL_AND_ARGUMENTS_SELECTION_PROMPT.format(
            tool_menu=self.tool_registry.build_tool_menu_for_llm()
        )
        llm_reply = self.llm_client.send_prompt(system_prompt, user_question)
        print(f"   Step 1 | LLM replied {llm_reply!r}")

        plan = self.extract_json_from_reply(llm_reply)
        if plan is None:
            print("   Step 1 | reply is not valid JSON -> no tool will run")
            return NO_TOOL_NEEDED, {}

        tool_name = str(plan.get("tool", NO_TOOL_NEEDED)).strip().lower()
        arguments = plan.get("arguments") or {}

        if tool_name == NO_TOOL_NEEDED:
            print("   Step 1 | LLM decided: no tool is needed")
            return NO_TOOL_NEEDED, {}

        # SAFETY RULE 1: only tools that WE registered may run.
        if not self.tool_registry.is_registered(tool_name):
            print(f"   Step 1 | '{tool_name}' is not a registered tool -> ignoring it")
            return NO_TOOL_NEEDED, {}

        # SAFETY RULE 2: arguments must be a dictionary like {"name": value}.
        if not isinstance(arguments, dict):
            print("   Step 1 | 'arguments' is not a dictionary -> ignoring the plan")
            return NO_TOOL_NEEDED, {}

        print(f"   Step 1 | LLM decided: use tool '{tool_name}' with arguments {arguments}")
        return tool_name, arguments

    def answer_question(self, user_question: str) -> str:
        """Run all 3 steps and return the final answer for the user."""
        chosen_tool_name, tool_arguments = self.decide_tool_and_arguments(user_question)

        if chosen_tool_name == NO_TOOL_NEEDED:
            print("   Step 2 | skipped (no tool to run)")
            return self.llm_client.send_prompt(
                ANSWER_WITHOUT_TOOL_PROMPT, user_question, temperature=0.3
            )

        # STEP 2: Python runs the tool. The LLM may have sent wrong arguments,
        # so we turn those errors into a message instead of crashing.
        try:
            tool_result = self.tool_registry.execute_tool(chosen_tool_name, tool_arguments)
        except (TypeError, ValueError) as error:
            # TypeError  -> wrong or missing argument NAMES (e.g. "digits" instead of "number_of_digits")
            # ValueError -> right name, bad VALUE (e.g. 50 digits, or "eight")
            tool_result = f"Error: {error}"
        print(f"   Step 2 | Python ran {chosen_tool_name}(**{tool_arguments})  ->  {tool_result!r}")

        # STEP 3: final answer based on the real tool result.
        question_with_tool_result = f"{user_question}\n\n(Tool result: {tool_result})"
        print("   Step 3 | LLM writes the final answer from the tool result")
        return self.llm_client.send_prompt(
            ANSWER_WITH_TOOL_RESULT_PROMPT, question_with_tool_result, temperature=0.3
        )
