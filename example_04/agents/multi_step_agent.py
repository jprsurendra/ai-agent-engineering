"""
multi_step_agent.py: EXAMPLE 3, a loop of decide -> run -> observe.

Inherits from ToolWithArgumentsAgent (example 2), so it gets for free:
    - parse_plan() and extract_json_from_reply()   from ToolWithArgumentsAgent
    - run_tool_safely() and log()                  from BaseAgent

It changes (OVERRIDES) two methods:
    - decide_tool():     the LLM now also sees the results of earlier steps
    - answer_question(): instead of ONE decision, repeat it in a LOOP

The loop has safety limits, because the LLM might never say "finish":
    - max_steps:        stop after N rounds, no matter what
    - repeat detection: stop if the LLM asks for the exact same call again
"""
import json

from llm import LLMClient
from tools import ToolRegistry
from .prompts import ANSWER_FROM_ALL_STEPS_PROMPT, FINISH, NEXT_STEP_PROMPT
from .tool_with_arguments_agent import ToolWithArgumentsAgent


class MultiStepAgent(ToolWithArgumentsAgent):
    """Chains several tools: each round can use the results of the previous rounds."""

    log_prefix = "      "  # deeper indent, because each round prints a header first

    def step_label(self, step_number: int) -> str:
        """OVERRIDE: lines are grouped under "Round N", so no "Step N |" label is needed."""
        return ""

    def __init__(self, llm_client: LLMClient, tool_registry: ToolRegistry, max_steps: int = 5):
        # super().__init__ runs the PARENT's __init__, which stores llm_client and
        # tool_registry. Then we add the one thing only this child needs.
        super().__init__(llm_client, tool_registry)
        self.max_steps = max_steps  # hard limit, so the loop can never run forever
        self.completed_steps: list[dict] = []  # the scratchpad for the current question

    # ------------------------------------------------------------------
    # OVERRIDE of step 1: same idea as example 2, but with progress notes
    # ------------------------------------------------------------------
    def decide_tool(self, user_question: str) -> tuple[str, dict]:
        """Ask the LLM for the NEXT step, showing it everything done so far."""
        system_prompt = NEXT_STEP_PROMPT.format(
            tool_menu=self.tool_registry.build_tool_menu_for_llm(),
            progress_notes=self.build_progress_notes(),
        )
        llm_reply = self.llm_client.send_prompt(system_prompt, user_question)
        self.log(f"LLM replied {llm_reply!r}")
        return self.parse_plan(llm_reply, stop_word=FINISH)  # inherited from example 2

    def build_progress_notes(self) -> str:
        """
        Turn the finished steps into text for the LLM, for example:
            1. get_today_date({}) -> 2026-12-02 (Wednesday)
            2. days_between_dates({"start_date": ...}) -> 23
        This is how the LLM "remembers" earlier rounds: we tell it every time.
        """
        if not self.completed_steps:
            return "(none yet)"
        return "\n".join(
            f"{number}. {step['tool']}({json.dumps(step['arguments'])}) -> {step['result']}"
            for number, step in enumerate(self.completed_steps, start=1)
        )

    # ------------------------------------------------------------------
    # OVERRIDE of the recipe: a loop instead of a single decision
    # ------------------------------------------------------------------
    def answer_question(self, user_question: str) -> str:
        self.completed_steps = []   # fresh scratchpad for every new question
        calls_already_made = set()  # to detect "the same call again"
        stopped_early = False

        for round_number in range(1, self.max_steps + 1):
            print(f"   Round {round_number}")
            tool_name, arguments = self.decide_tool(user_question)

            if tool_name == FINISH:
                break

            # SAFETY RULE 3: the same tool with the same arguments again means the LLM is stuck.
            call_signature = f"{tool_name}:{json.dumps(arguments, sort_keys=True)}"
            if call_signature in calls_already_made:
                self.log("repeated call -> stopping")
                break
            calls_already_made.add(call_signature)

            result = self.run_tool_safely(tool_name, arguments)  # inherited from BaseAgent
            self.completed_steps.append({"tool": tool_name, "arguments": arguments, "result": result})
        else:
            # This "else" belongs to the "for" loop: it runs only if the loop never hit
            # "break", i.e. the LLM used all max_steps rounds without saying "finish".
            stopped_early = True
            print(f"   Reached the limit of {self.max_steps} steps -> stopping")

        return self.write_final_answer(user_question, stopped_early)

    def write_final_answer(self, user_question: str, stopped_early: bool) -> str:
        """Last LLM call: turn ALL tool results into one friendly answer."""
        print("   Final  | LLM writes the answer from all tool results")
        if not self.completed_steps:
            return self.answer_without_tool(user_question)  # inherited from BaseAgent

        message = f"{user_question}\n\nTool results:\n{self.build_progress_notes()}"
        if stopped_early:
            message += "\n\n(Note: the work was stopped before it was complete.)"
        return self.llm_client.send_prompt(ANSWER_FROM_ALL_STEPS_PROMPT, message, temperature=0.3)
