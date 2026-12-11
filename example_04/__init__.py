"""
example_04: one generic code base for the three agents of examples 01-03,
built with parent/child classes.

    llm/     LLMClient             talks to the LLM (Ollama / OpenAI-compatible)
    tools/   tools.py              the tools, registered with @agent_tool
             tool_registry.py      ToolRegistry: the tools one agent may use
    agents/  BaseAgent             the shared 3-step recipe (decide -> run -> answer)
             ├── SingleToolAgent            example 1
             └── ToolWithArgumentsAgent     example 2
                 └── MultiStepAgent         example 3

How to run (from inside this folder):
    cd example_04
    python3 main.py             # runs examples 1, 2 and 3
    python3 -m pytest -q        # tests, no Ollama needed
"""
