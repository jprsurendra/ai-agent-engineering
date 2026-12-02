"""
example_05: Customer Support Ticket Triage, a small real-world agent.

Built on the same design as example_04, plus three new ideas:
    1. WRITE tools need the customer's confirmation (yes/no) before they run
    2. Conversation memory, so follow-up messages make sense ("and its refund?")
    3. A fake order database behind the tools, like a real support desk

    llm/      LLMClient              (now also accepts the conversation history)
    tools/    tools.py               support tools, some marked as needing confirmation
              order_database.py      fake orders, refunds and tickets (in memory)
              tool_registry.py       ToolRegistry (now knows which tools need confirmation)
    memory/   conversation_memory.py ConversationMemory
    agents/   BaseAgent
              └── ToolWithArgumentsAgent
                  └── SupportAgent   confirmation + memory

How to run (from inside this folder):
    cd example_05
    python3 main.py             # scripted demo conversation
    python3 main.py --chat      # talk to the agent yourself
    python3 -m pytest -q        # tests, no Ollama needed
"""
