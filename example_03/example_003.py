"""
example_003.py
==============
A MULTI-STEP agent: it can use several tools in a row, feeding the result of
one step into the next.

WHAT IS NEW COMPARED TO EXAMPLE 02?
    Example 02: one question -> at most ONE tool.
    Example 03: one question -> a LOOP of tools, until the LLM says "finish".

        "How many days are left until 25 December 2026?"
            Round 1: get_today_date()                               -> 2026-12-02
            Round 2: days_between_dates("2026-12-02", "2026-12-25") -> 23
            Round 3: finish
            Answer : "23 days are left until 25 December 2026."

WHERE IS WHAT:
    llm_client.py      - talks to the LLM (same as before)
    tool_registry.py   - list of tools with arguments (same as example_02)
    safe_calculator.py - math without eval() (same as example_02)
    tools.py           - get_today_date, days_between_dates, calculate_expression
    agent.py           - MultiStepAgent: the loop, with max_steps and repeat detection

HOW TO RUN (from the repository root, the folder that contains example_03):
    python3 -m example_03.example_003
"""
import os

from dotenv import load_dotenv

from example_03 import AVAILABLE_TOOLS, LLMClient, MultiStepAgent, ToolRegistry

if __name__ == "__main__":
    load_dotenv()

    llm_client = LLMClient(
        base_url=os.environ["BASE_URL"],
        api_key=os.environ["API_KEY"],
        model_name=os.environ["MODEL"],
    )
    tool_registry = ToolRegistry(*AVAILABLE_TOOLS)
    agent = MultiStepAgent(llm_client, tool_registry, max_steps=5)

    sample_questions = [
        "How many days are left until 25 December 2026?",             # 2 tools
        "How many hours are left until 25 December 2026?",            # 3 tools
        "What is (345 * 876) + 1000?",                                # 1 tool
        "What is an API?",                                            # 0 tools
    ]
    for question in sample_questions:
        print("\n" + "=" * 70)
        print(f"You   : {question}")
        final_answer = agent.answer_question(question)
        print(f"Agent : {final_answer}")
