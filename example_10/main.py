"""
main.py: Multi-Agent Supervisor (one supervisor, three specialists).

How to run (from inside this folder):
    cd example_10
    python3 main.py            # sample requests
    python3 main.py --chat     # your own requests (type 'quit' to stop)
    python3 -m pytest -q       # tests, no Ollama needed

Needs .env with BASE_URL, API_KEY and MODEL.
"""
import os
import sys

from dotenv import load_dotenv

from agents import OrderSupportAgent, PolicyAgent, SalesAnalyticsAgent, SupervisorAgent
from llm import LLMClient

SAMPLE_REQUESTS = [
    "Where is my order ORD-100001, and how many days will I have to return it after delivery?",
    "Can I get a refund for ORD-100002? And how long does a refund take to reach me?",
    "How were sales in the last 30 days, and which 3 products sold the most?",
    "My office chair from ORD-100003 is broken. Is furniture under warranty, and can I still return it?",
    "Book me a flight to Goa for tomorrow.",  # no specialist for this
]


def build_supervisor(llm_client: LLMClient) -> SupervisorAgent:
    # One LLM client shared by every agent; each agent has its own tools.
    return SupervisorAgent(llm_client, [
        OrderSupportAgent(llm_client),
        SalesAnalyticsAgent(llm_client),
        PolicyAgent(llm_client),
    ])


if __name__ == "__main__":
    load_dotenv()
    supervisor = build_supervisor(LLMClient(base_url=os.environ["BASE_URL"], api_key=os.environ["API_KEY"],
                                            model_name=os.environ["MODEL"]))
    if "--chat" in sys.argv:
        print("Ask about orders (ORD-100001 to ORD-100004), sales or shop policies. Type 'quit' to stop.")
        while (request := input("\nYou   : ").strip()).lower() not in {"quit", "exit"}:
            if request:
                print(f"\nAgent : {supervisor.handle(request).answer}")
    else:
        for request in SAMPLE_REQUESTS:
            print("\n" + "=" * 90)
            print(f"You   : {request}")
            print(f"\nAgent : {supervisor.handle(request).answer}")
