"""
example_10: Multi-Agent Supervisor.

    agents/   SupervisorAgent  -> routes, delegates, combines
              SpecialistAgent  -> parent of OrderSupportAgent, SalesAnalyticsAgent, PolicyAgent
              contracts.py     -> AgentTask, AgentReport, RoutingPlan (the messages between agents)
    tools/    each specialist's OWN tools (orders, sales, policy search)
    policies/ the shop's policy documents (same as example 08)

How to run (from inside this folder):
    cd example_10
    python3 main.py
    python3 -m pytest -q
"""
