"""
main.py: runs the three agents (the ideas of examples 01, 02 and 03) one after another.

How to run (from inside this folder):
    cd example_04
    python3 main.py

Needs a .env file (here or in a parent folder) with BASE_URL, API_KEY and MODEL.
"""
import os

from dotenv import load_dotenv

from agents import MultiStepAgent, SingleToolAgent, ToolWithArgumentsAgent
from llm import LLMClient
from tools import AVAILABLE_TOOLS, ToolRegistry


def ask_sample_questions(agent, sample_questions: list[str]):
    """Send each question to the agent and print the answer."""
    for question in sample_questions:
        print("\n" + "=" * 70)
        print(f"You   : {question}")
        final_answer = agent.answer_question(question)
        print(f"Agent : {final_answer}")


def print_example_title(title: str, subtitle: str):
    print("\n" + "#" * 90)
    print(f"#  {title}")
    print(f"#  {subtitle}")
    print("#" * 90)


if __name__ == "__main__":
    load_dotenv()  # reads BASE_URL, API_KEY and MODEL from the .env file

    llm_params = {"base_url": os.environ["BASE_URL"],
                  "api_key": os.environ["API_KEY"],
                  "model_name": os.environ["MODEL"]}
    llm_client = LLMClient(**llm_params)  # one LLM client, shared by all three agents

    # One registry with ALL tools of the application, shared by all three agents.
    tool_registry = ToolRegistry(*AVAILABLE_TOOLS)

    # =========================================================================================
    #                Example 01: The Smallest Agent (Tools without arguments)
    #                      SingleToolAgent (LLM picks one tool by name)
    # =========================================================================================
    print_example_title("Example 01: The Smallest Agent", "SingleToolAgent (LLM picks one tool by name)")
    # SingleToolAgent shows the LLM only the tools WITHOUT input (it cannot fill in arguments).
    agent_1 = SingleToolAgent(llm_client, tool_registry)
    sample_questions = [
        "What time is it?",  # should use get_current_date_time
        "Toss a coin for me",  # should use flip_a_coin
        "What is an API?",  # no tool needed
    ]
    ask_sample_questions(agent_1, sample_questions)

    print("\n" + "#" * 70)
    # =========================================================================================
    #                        Example 02: Tools with Arguments
    #                ToolWithArgumentsAgent (tool + arguments as JSON)
    # =========================================================================================
    print_example_title("Example 02: Tools with Arguments", "ToolWithArgumentsAgent (tool + arguments as JSON)")
    agent_2 = ToolWithArgumentsAgent(llm_client, tool_registry)
    sample_questions = [
        "345 * 876 kitna hai?",     # calculate_expression
        "8 digit ka OTP do",        # generate_otp(8)
        "OTP of 50 digits please",  # rejected by our code
    ]

    ask_sample_questions(agent_2, sample_questions)

    print("\n" + "#" * 70)
    # =========================================================================================
    #                        Example 03: Multi-Step Agent (Loop)
    #                    MultiStepAgent (a loop of several tools)
    # =========================================================================================
    print_example_title("Example 03: Multi-Step Agent (Loop)", "MultiStepAgent (a loop of several tools)")
    agent_3 = MultiStepAgent(llm_client, tool_registry, max_steps=5)
    sample_questions = [
        "How many days are left until 25 December 2026?",  # 2 tools
        "How many hours are left until 25 December 2026?",  # 3 tools
        "What is an API?",  # 0 tools
    ]

    ask_sample_questions(agent_3, sample_questions)

    print("\n" + "#" * 70)
