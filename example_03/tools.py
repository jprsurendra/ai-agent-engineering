"""
tools.py: the tools for the multi-step agent.

These tools are designed to be CHAINED: the output of one is the input of the next.
    get_today_date()                       -> "2026-12-02"
    days_between_dates("2026-12-02", "2026-12-25")  -> "23"
    calculate_expression("23 * 24")        -> "552"

HOW TO ADD A NEW TOOL:
    Write a function and put @agent_tool("when to use it", '{"param": <what>}') above it.
"""
from datetime import date

from .safe_calculator import calculate_safely

# Filled automatically by the @agent_tool decorator below.
AVAILABLE_TOOLS = []


def agent_tool(when_to_use: str, arguments_example: str = "{}"):
    """Decorator that registers a function as a tool (same as example_02)."""
    def add_to_available_tools(tool_function):
        AVAILABLE_TOOLS.append(
            {
                "tool_name": tool_function.__name__,
                "tool_function": tool_function,
                "when_to_use": when_to_use,
                "arguments_example": arguments_example,
            }
        )
        return tool_function

    return add_to_available_tools


@agent_tool("you need today's date (returned as YYYY-MM-DD)")
def get_today_date() -> str:
    """Return today's date in YYYY-MM-DD format, plus the day name."""
    today = date.today()
    # Machine-friendly format first, so the LLM can copy it into the next tool.
    return f"{today.isoformat()} ({today.strftime('%A')})"


@agent_tool(
    "you need the number of days from one date to another. Both dates must be YYYY-MM-DD",
    '{"start_date": "YYYY-MM-DD", "end_date": "YYYY-MM-DD"}',
)
def days_between_dates(start_date: str, end_date: str) -> str:
    """Return how many days are between two dates (negative if end_date is earlier)."""
    try:
        start = date.fromisoformat(start_date.strip()[:10])  # keep only "YYYY-MM-DD"
        end = date.fromisoformat(end_date.strip()[:10])
    except ValueError:
        # A clear message helps the LLM fix its next attempt.
        raise ValueError("dates must look like 2026-12-25 (YYYY-MM-DD)")
    return str((end - start).days)


@agent_tool(
    "you need arithmetic on numbers you already know",
    '{"expression": "<math using only 0-9 + - * / ( ) characters>"}',
)
def calculate_expression(expression: str) -> str:
    """Calculate a math expression such as '23 * 24'."""
    print("Before calculate_expression --> expression:--> ", expression)
    expression = expression.replace("×", "*").replace("÷", "/")
    print("After calculate_expression --> expression:--> ", expression)
    return calculate_safely(expression)
