# PART 1: LLMClient:-  The LLM connection
from llm_client import LLMClient
# from example_01.llm_client import LLMClient
# PART 2: ToolRegistry :- The tool registry (the list of things the agent is allowed to do)
from tool_registry import ToolRegistry
# from example_01.tool_registry import ToolRegistry
# PART 3: ToolUsingAgent:-  The agent (decide -> execute -> answer)
from agent import ToolUsingAgent
# from example_01.agent import ToolUsingAgent
# PART 4: TOOLs :- The tools definations (ordinary Python functions, nothing AI about them)- get_current_date_time, flip_a_coin
from tools import AVAILABLE_TOOLS
from example_01.tools import AVAILABLE_TOOLS