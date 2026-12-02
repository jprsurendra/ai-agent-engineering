"""
main.py: Planner-Executor agent (trip planning with re-planning).

How to run (from inside this folder):
    cd example_09
    python3 main.py            # sample requests
    python3 main.py --chat     # your own requests (type 'quit' to stop)
    python3 -m pytest -q       # tests, no Ollama needed

Known cities: Delhi, Jaipur, Udaipur. Needs .env with BASE_URL, API_KEY and MODEL.
"""
import os
import sys

from dotenv import load_dotenv

from llm import LLMClient
from planning import PlanExecuteAgent, PlanExecuteResult
from tools import AVAILABLE_TOOLS, ToolRegistry

SAMPLE_REQUESTS = [
    # Goes as planned:
    "Plan a 2-night trip from Delhi to Jaipur for 2 people by train, with a hotel rated "
    "at least 4.0 under Rs. 2500 per night. Include the main attractions and the total cost.",
    # The hotel condition is impossible, so the agent must re-plan:
    "Plan a 2-night trip from Delhi to Jaipur for 2 people by bus, with a hotel under "
    "Rs. 1000 per night. Include the total cost of travel and hotel.",
]


def print_result(result: PlanExecuteResult):
    print(f"\n   finished: {result.stop_reason}, {len(result.records)} steps, {len(result.plans)} plan(s)")
    print(f"\nAgent :\n{result.answer}")


if __name__ == "__main__":
    load_dotenv()
    llm_client = LLMClient(base_url=os.environ["BASE_URL"], api_key=os.environ["API_KEY"],
                           model_name=os.environ["MODEL"])
    agent = PlanExecuteAgent(llm_client, ToolRegistry(*AVAILABLE_TOOLS), max_replans=2, max_total_steps=10)

    if "--chat" in sys.argv:
        print("Ask for a trip plan (cities: Delhi, Jaipur, Udaipur). Type 'quit' to stop.")
        while (request := input("\nYou   : ").strip()).lower() not in {"quit", "exit"}:
            if request:
                print_result(agent.run(request))
    else:
        for request in SAMPLE_REQUESTS:
            print("\n" + "=" * 90)
            print(f"You   : {request}")
            print_result(agent.run(request))
