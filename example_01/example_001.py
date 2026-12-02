"""
first_smallest_agent.py
=============================
The smallest possible AI agent, written for beginners.

WHAT IS AN AGENT?
    A normal chatbot only TALKS. An agent can also DO things by using "tools"
    (plain Python functions). The important idea:

        The LLM DECIDES which tool to use.  ->  Python RUNS the tool.

HOW THIS AGENT ANSWERS ONE QUESTION (3 steps):
    Step 1. Ask the LLM: "Which tool is needed for this question?"
            The LLM replies with only a tool name, for example "get_current_date_time".
    Step 2. Python runs that tool and gets a real result.
    Step 3. Ask the LLM again: "Write a friendly answer using this tool result."

    If the LLM says no tool is needed ("none"), we skip step 2 and the LLM
    answers from its own knowledge.

HOW TO RUN:
    1. Make sure Ollama is running and a model is pulled (for example qwen2.5:1.5b).
    2. Create a .env file next to this script:
           BASE_URL=http://localhost:11434/v1
           API_KEY=ollama
           MODEL=qwen2.5:1.5b
    3. python3 first_smallest_agent.py
"""

import os
from dotenv import load_dotenv

# # PART 1: LLMClient:-  The LLM connection
from example_01.llm_client import LLMClient
# PART 2: ToolRegistry :- The tool registry (the list of things the agent is allowed to do)
from example_01.tool_registry import ToolRegistry
# PART 3: ToolUsingAgent:-  The agent (decide -> execute -> answer)
from example_01.agent import ToolUsingAgent
# PART 4: TOOLs :- The tools definations (ordinary Python functions, nothing AI about them)- get_current_date_time, flip_a_coin
from example_01.tools import AVAILABLE_TOOLS


# PART 5: Wire everything together and try a few questions
if __name__ == "__main__":
    load_dotenv()  # reads BASE_URL, API_KEY and MODEL from the .env file
    llm_params = { "base_url": os.environ["BASE_URL"],
                   "api_key": os.environ["API_KEY"],
                   "model_name":os.environ["MODEL"], }

    llm_client = LLMClient(**llm_params)

    tool_registry = ToolRegistry(*AVAILABLE_TOOLS)

    agent = ToolUsingAgent(llm_client, tool_registry)

    sample_questions = [
        "What time is it?",    # should use get_current_date_time
        "Toss a coin for me",  # should use flip_a_coin
        "What is an API?",     # no tool needed
    ]
    for question in sample_questions:
        print("\n" + "=" * 70)
        print(f"You   : {question}")
        final_answer = agent.answer_question(question)
        print(f"Agent : {final_answer}")