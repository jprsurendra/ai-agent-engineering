# # PART 1: LLMClient:-  The LLM connection
# from llm_client import LLMClient
# # from example_01.llm_client import LLMClient
# # PART 2: ToolRegistry :- The tool registry (the list of things the agent is allowed to do)
# from tool_registry import ToolRegistry
# # from example_01.tool_registry import ToolRegistry
# # PART 3: ToolUsingAgent:-  The agent (decide -> execute -> answer)
# from agent import ToolUsingAgent
# # from example_01.agent import ToolUsingAgent
# # PART 4: TOOLs :- The tools definations (ordinary Python functions, nothing AI about them)- get_current_date_time, flip_a_coin
# from tools import AVAILABLE_TOOLS
# from example_01.tools import AVAILABLE_TOOLS

"""
example_01: the smallest AI agent, split into small modules.

Run it from the repository root (the folder that CONTAINS example_01):
    python3 -m example_01.example_001
"""
# The dot means "from THIS package". Relative imports work no matter
# which folder you start Python from, as long as you use `python3 -m`.

# PART 3: ToolUsingAgent:-  The agent (decide -> execute -> answer)
from .agent import ToolUsingAgent
# PART 1: LLMClient:-  The LLM connection
from .llm_client import LLMClient
# PART 2: ToolRegistry :- The tool registry (the list of things the agent is allowed to do)
from .tool_registry import ToolRegistry
# PART 4: TOOLs :- The tools definations (ordinary Python functions, nothing AI about them)- AVAILABLE_TOOLS, get_current_date_time,
from .tools import AVAILABLE_TOOLS

# What `from example_01 import *` exposes (also documents the public API).
__all__ = ["AVAILABLE_TOOLS", "LLMClient", "ToolRegistry", "ToolUsingAgent"]
