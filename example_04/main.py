"""
Run the examples:

    python3 -m example_01_03                 # run all three examples
    python3 -m example_01_03 2               # run only example 2
    python3 -m example_01_03 3 --ask "How many hours until 1 January 2027?"

Always run from the repository root (the folder that contains example_01_03/).
"""
import argparse
import os

from dotenv import load_dotenv

from llm import LLMClient
from tools import AVAILABLE_TOOLS, ToolRegistry
from agents import SingleToolAgent, ToolWithArgumentsAgent, MultiStepAgent
# 1: "Example 1: SingleToolAgent (LLM picks one tool by name)",
# 2: "Example 2: ToolWithArgumentsAgent (tool + arguments as JSON)",
# 3: "Example 3: MultiStepAgent (a loop of several tools)",

if __name__ == "__main__":
    load_dotenv()  # reads BASE_URL, API_KEY and MODEL from the .env file

    llm_params = { "base_url": os.environ["BASE_URL"],
                   "api_key": os.environ["API_KEY"],
                   "model_name":os.environ["MODEL"], }
    llm_client = LLMClient(**llm_params)

    tool_registry = ToolRegistry(*AVAILABLE_TOOLS)

    # =========================================================================================
    #                Example 01: The Smallest Agent (Tools without arguments)
    #                      SingleToolAgent (LLM picks one tool by name)
    # =========================================================================================
    agent_1 = SingleToolAgent(llm_client, tool_registry)
    sample_questions = [
        "What time is it?",    # should use get_current_date_time
        "Toss a coin for me",  # should use flip_a_coin
        "What is an API?",     # no tool needed
    ]
    for question in sample_questions:
        print("\n" + "=" * 70)
        print(f"You   : {question}")
        final_answer = agent_1.answer_question(question)
        print(f"Agent : {final_answer}")

    print("\n" + "#" * 70)
    # =========================================================================================
    #                        Example 02: Tools with Arguments
    #                ToolWithArgumentsAgent (tool + arguments as JSON)
    # =========================================================================================
    agent_2 = ToolWithArgumentsAgent(llm_client, tool_registry)
    sample_questions = [
        "345 * 876 kitna hai?",      # calculate_expression
        "8 digit ka OTP do",         # generate_otp(8)
        "OTP of 50 digits please",   # rejected by our code
    ]
    for question in sample_questions:
        print("\n" + "=" * 70)
        print(f"You   : {question}")
        final_answer = agent_2.answer_question(question)
        print(f"Agent : {final_answer}")

    print("\n" + "#" * 70)
    # =========================================================================================
    #                  Example 03: Multi-Step Agent (Loop)
    #                MultiStepAgent (a loop of several tools)
    # =========================================================================================
    agent_3 = MultiStepAgent(llm_client, tool_registry)
    sample_questions = [
        "How many days are left until 25 December 2026?",     # 2 tools
        "How many hours are left until 25 December 2026?",    # 3 tools
        "What is an API?",                                    # 0 tools
    ]
    for question in sample_questions:
        print("\n" + "=" * 70)
        print(f"You   : {question}")
        final_answer = agent_2.answer_question(question)
        print(f"Agent : {final_answer}")

    print("\n" + "#" * 70)
