"""
agent.py: a MULTI-STEP agent (a loop of decide -> execute -> observe).

WHAT IS NEW COMPARED TO EXAMPLE 02?
    Example 02 could run only ONE tool per question. Some questions need
    several tools, and each step needs the RESULT of the step before it:

        "How many days are left until 25 December 2026?"
            step 1: get_today_date()                          -> "2026-12-02"
            step 2: days_between_dates("2026-12-02", "2026-12-25") -> "23"
            done:   write the answer: "23 days are left."

    So the agent runs in a LOOP. In every round the LLM sees what has been
    done so far and decides the NEXT step, or says "finish".

THE LOOP NEEDS SAFETY LIMITS (the LLM might never say "finish"):
    - max_steps:        stop after N tool calls, no matter what
    - repeat detection: stop if the LLM asks for the exact same call again
"""
import json

from .llm_client import LLMClient
from .tool_registry import ToolRegistry

# The special word the LLM uses when it has enough information.
FINISH = "finish"

# Prompt for each round of the loop.
# {tool_menu}      -> the available tools
# {progress_notes} -> every step done so far, with its result
NEXT_STEP_PROMPT = """You solve the user's request step by step using tools.
Available tools:
{tool_menu}
- finish: the results below are enough to answer (arguments: {{}})

Steps already done and their results:
{progress_notes}

Decide the NEXT single step:
- If you still need information, choose ONE tool and fill in its arguments.
- Use values from the results above when a tool needs them.
- If the results above are enough to answer, or no tool is needed, choose "finish".
- Never repeat a step that is already done.

Reply ONLY with JSON: {{"tool": "<tool name or finish>", "arguments": {{...}}}}"""

# Prompt for writing the final answer after the loop ends.
FINAL_ANSWER_PROMPT = (
    "Answer the user's question. If tool results are given, use ONLY those facts "
    "for anything about dates or numbers. If a needed result is missing, say you "
    "could not find it out. Be brief. Never mention tools or steps."
)


class MultiStepAgent:
    """
    Answers a question with a loop:
        repeat (at most max_steps times):
            1. LLM decides the next step (a tool + arguments) or "finish"
            2. Python runs the tool
            3. the result is added to the progress notes for the next round
        finally: LLM writes the answer from all tool results
    """

    def __init__(self, llm_client: LLMClient, tool_registry: ToolRegistry, max_steps: int = 5):
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.max_steps = max_steps  # hard limit, so the loop can never run forever

    # ---------------- helpers ----------------

    def extract_json_from_reply(self, llm_reply: str) -> dict | None:
        """Cut out the part from the first "{" to the last "}" and parse it (same as example_02)."""
        try:
            json_start = llm_reply.index("{")
            json_end = llm_reply.rindex("}") + 1
            parsed = json.loads(llm_reply[json_start:json_end])
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None

    def build_progress_notes(self, completed_steps: list[dict]) -> str:
        """
        Turn the finished steps into text for the LLM, for example:
            1. get_today_date({}) -> 2026-12-02 (Wednesday)
            2. days_between_dates({"start_date": ...}) -> 23
        This is how the LLM "remembers" what happened in earlier rounds.
        """
        if not completed_steps:
            return "(none yet)"
        lines = []
        for number, step in enumerate(completed_steps, start=1):
            arguments_text = json.dumps(step["arguments"])
            lines.append(f"{number}. {step['tool']}({arguments_text}) -> {step['result']}")
        return "\n".join(lines)

    # ---------------- the loop ----------------

    def decide_next_step(self, user_question: str, completed_steps: list[dict]) -> tuple[str, dict]:
        """
        Ask the LLM for the next step. Returns (tool_name, arguments) or (FINISH, {}).
        Anything unexpected is treated as FINISH, so a confused LLM cannot run tools.
        """
        system_prompt = NEXT_STEP_PROMPT.format(
            tool_menu=self.tool_registry.build_tool_menu_for_llm(),
            progress_notes=self.build_progress_notes(completed_steps),
        )
        llm_reply = self.llm_client.send_prompt(system_prompt, user_question)
        print(f"      LLM replied {llm_reply!r}")

        plan = self.extract_json_from_reply(llm_reply)
        if plan is None:
            print("      not valid JSON -> stopping")
            return FINISH, {}

        tool_name = str(plan.get("tool", FINISH)).strip().lower()
        arguments = plan.get("arguments") or {}

        if tool_name == FINISH:
            return FINISH, {}
        if not self.tool_registry.is_registered(tool_name):  # SAFETY RULE 1
            print(f"      '{tool_name}' is not a registered tool -> stopping")
            return FINISH, {}
        if not isinstance(arguments, dict):                  # SAFETY RULE 2
            print("      'arguments' is not a dictionary -> stopping")
            return FINISH, {}
        return tool_name, arguments

    def run_tool_safely(self, tool_name: str, arguments: dict) -> str:
        """Run a tool; turn argument mistakes into an error text the LLM can read next round."""
        try:
            return str(self.tool_registry.execute_tool(tool_name, arguments))
        except (TypeError, ValueError) as error:
            return f"Error: {error}"

    def answer_question(self, user_question: str) -> str:
        """Run the loop, then write the final answer."""
        completed_steps = []        # every tool call so far: {"tool", "arguments", "result"}
        calls_already_made = set()  # used to detect "the same call again"
        stopped_early = False

        for round_number in range(1, self.max_steps + 1):
            print(f"   Round {round_number}")
            tool_name, arguments = self.decide_next_step(user_question, completed_steps)

            if tool_name == FINISH:
                print("      LLM decided: finish")
                break

            # SAFETY RULE 3: the same tool with the same arguments again means
            # the LLM is stuck. Running it again would give the same result.
            call_signature = f"{tool_name}:{json.dumps(arguments, sort_keys=True)}"
            if call_signature in calls_already_made:
                print(f"      repeated call {tool_name}{arguments} -> stopping")
                break
            calls_already_made.add(call_signature)

            result = self.run_tool_safely(tool_name, arguments)
            print(f"      Python ran {tool_name}(**{arguments})  ->  {result!r}")
            completed_steps.append({"tool": tool_name, "arguments": arguments, "result": result})
        else:
            # This "else" belongs to the "for" loop: it runs only if we never hit "break",
            # i.e. the LLM used all max_steps rounds without saying "finish".
            stopped_early = True
            print(f"   Reached the limit of {self.max_steps} steps -> stopping")

        return self.write_final_answer(user_question, completed_steps, stopped_early)

    def write_final_answer(self, user_question: str, completed_steps: list[dict], stopped_early: bool) -> str:
        """Last LLM call: turn all tool results into one friendly answer."""
        print("   Final  | LLM writes the answer from all tool results")
        if not completed_steps:
            # No tools were used: a normal LLM answer.
            return self.llm_client.send_prompt(FINAL_ANSWER_PROMPT, user_question, temperature=0.3)

        message = f"{user_question}\n\nTool results:\n{self.build_progress_notes(completed_steps)}"
        if stopped_early:
            message += "\n\n(Note: the work was stopped before it was complete.)"
        return self.llm_client.send_prompt(FINAL_ANSWER_PROMPT, message, temperature=0.3)
