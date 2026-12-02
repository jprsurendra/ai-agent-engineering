"""
agents: the agent classes of example 05.

    BaseAgent                      the shared 3-step recipe (+ before_running_tool hook)
    └── ToolWithArgumentsAgent     decide = read JSON (tool + arguments)   (from example 04)
        └── SupportAgent           + conversation memory + yes/no confirmation for WRITE tools
"""
from .base_agent import BaseAgent
from .support_agent import SupportAgent
from .tool_with_arguments_agent import ToolWithArgumentsAgent

__all__ = ["BaseAgent", "SupportAgent", "ToolWithArgumentsAgent"]
