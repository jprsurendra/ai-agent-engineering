"""
tools.py: the tools (ordinary Python functions, nothing AI about them).

HOW TO ADD A NEW TOOL:
    1. Write a normal function.
    2. Put @agent_tool("when to use it") on the line above it.
    That's all: the decorator adds it to AVAILABLE_TOOLS for you.
"""
import random
from datetime import datetime

# Filled automatically by the @agent_tool decorator below.
AVAILABLE_TOOLS = []


def agent_tool(when_to_use: str):
    """
    Decorator that marks a function as a tool for the agent.

    The tool name is taken from the function name, so the name the LLM sees
    and the Python function name can never get out of sync.
    """
    def add_to_available_tools(tool_function):
        AVAILABLE_TOOLS.append(
            {
                "tool_name": tool_function.__name__,
                "tool_function": tool_function,
                "when_to_use": when_to_use,
            }
        )
        return tool_function  # the function itself is unchanged

    return add_to_available_tools


@agent_tool("the user asks for the current date, day or time")
def get_current_date_time() -> str:
    """Return today's day, date and time, e.g. 'Wednesday, 02 December 2026, 01:07 PM'."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


@agent_tool("the user wants a coin toss (heads or tails)")
def flip_a_coin() -> str:
    """Return 'Heads' or 'Tails' at random."""
    return random.choice(["Heads", "Tails"])