"""
agents: the three agents, built as a family of classes.

    BaseAgent                      the shared 3-step recipe (decide -> run -> answer)
    ├── SingleToolAgent            example 1: decide = read ONE tool name
    └── ToolWithArgumentsAgent     example 2: decide = read JSON (tool + arguments)
        └── MultiStepAgent         example 3: repeat the decision in a loop
"""
from .base_agent import BaseAgent
from .multi_step_agent import MultiStepAgent
from .single_tool_agent import SingleToolAgent
from .tool_with_arguments_agent import ToolWithArgumentsAgent

__all__ = ["BaseAgent", "MultiStepAgent", "SingleToolAgent", "ToolWithArgumentsAgent"]
