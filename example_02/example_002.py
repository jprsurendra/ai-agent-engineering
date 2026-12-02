"""
example_002.py
==============
An agent whose tools need INPUT (arguments).

WHAT IS NEW COMPARED TO EXAMPLE 01?
    Example 01 tools needed no input: get_current_date_time() just runs.
    Real tools need input:

        "What is 345 * 876?"      ->  calculate_expression(expression="345*876")
        "Give me an 8 digit OTP"  ->  generate_otp(number_of_digits=8)

    So in step 1 the LLM has TWO jobs:
        a) choose the tool
        b) pull the input values out of the user's question
    and it replies with JSON:
        {"tool": "generate_otp", "arguments": {"number_of_digits": 8}}

WHERE IS WHAT:
    llm_client.py      - talks to the LLM (same as example 01)
    tool_registry.py   - list of tools, now with an arguments example per tool
    tools.py           - the tools, registered with @agent_tool(...)
    safe_calculator.py - math without eval()
    agent.py           - decide tool + arguments -> execute -> answer

HOW TO RUN (from the repository root, the folder that contains example_02):
    python3 -m example_02.example_002
"""
import os

from dotenv import load_dotenv

from example_02 import AVAILABLE_TOOLS, LLMClient, ToolRegistry, ToolUsingAgent

if __name__ == "__main__":
    load_dotenv()  # reads BASE_URL, API_KEY and MODEL from the .env file

    llm_client = LLMClient(
        base_url=os.environ["BASE_URL"],
        api_key=os.environ["API_KEY"],
        model_name=os.environ["MODEL"],
    )
    tool_registry = ToolRegistry(*AVAILABLE_TOOLS)
    agent = ToolUsingAgent(llm_client, tool_registry)

    sample_questions = [
        "345 * 876 kitna hai?",       # calculate_expression(expression="345*876")
        "8 digit ka OTP do",          # generate_otp(number_of_digits=8)
        "OTP of 50 digits please",    # generate_otp, but our code rejects 50
        "What is the capital of India?",  # no tool needed
    ]
    for question in sample_questions:
        print("\n" + "=" * 70)
        print(f"You   : {question}")
        final_answer = agent.answer_question(question)
        print(f"Agent : {final_answer}")
