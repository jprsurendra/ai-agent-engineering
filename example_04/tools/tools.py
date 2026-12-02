"""
tools.py: the tools (ordinary Python functions, nothing AI about them).

HOW TO ADD A NEW TOOL:
    1. Write a normal function with named parameters.
    2. Put @agent_tool("when to use it", '{"parameter": <what to put>}') above it.
    The decorator adds it to AVAILABLE_TOOLS for you.

AVAILABLE_TOOLS holds every tool of the application, and main.py gives all of
them to every agent. If one agent should get only some tools, use
select_tools("name1", "name2") to pick them.
"""
import random
import secrets
from datetime import date, datetime

from .safe_calculator import calculate_safely

# Filled automatically by the @agent_tool decorator below.
AVAILABLE_TOOLS = []


def agent_tool(when_to_use: str, arguments_example: str = "{}"):
    """
    Decorator that marks a function as a tool for the agent.

    when_to_use       : tells the LLM WHEN to choose this tool
    arguments_example : shows the LLM the JSON it must send, using the SAME
                        parameter names as the Python function ("{}" = no input)
    """
    def add_to_available_tools(tool_function):
        AVAILABLE_TOOLS.append(
            {
                "tool_name": tool_function.__name__,
                "tool_function": tool_function,
                "when_to_use": when_to_use,
                "arguments_example": arguments_example,
            }
        )
        return tool_function  # the function itself is unchanged

    return add_to_available_tools


def select_tools(*tool_names: str) -> list[dict]:
    """
    Return the definitions of the named tools, in the given order.
    Raises ValueError for a name that does not exist (catches typos early).

        ToolRegistry(*select_tools("get_current_date_time", "flip_a_coin"))
    """
    tools_by_name = {tool["tool_name"]: tool for tool in AVAILABLE_TOOLS}
    unknown_names = [name for name in tool_names if name not in tools_by_name]
    if unknown_names:
        raise ValueError(f"Unknown tool name(s): {unknown_names}")
    return [tools_by_name[name] for name in tool_names]


# =========================================================================================
#                Example 01: The Smallest Agent (tools without arguments)
# =========================================================================================
@agent_tool("the user asks for the current date, day or time")
def get_current_date_time() -> str:
    """Return today's day, date and time, e.g. 'Wednesday, 02 December 2026, 01:07 PM'."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


@agent_tool("the user wants a coin toss (heads or tails)")
def flip_a_coin() -> str:
    """Return 'Heads' or 'Tails' at random."""
    return random.choice(["Heads", "Tails"])


# =========================================================================================
#                Example 02: Tools with Arguments
#                (calculate_expression is also used by example 03)
# =========================================================================================
@agent_tool(
    "the user wants arithmetic, or you need to calculate with numbers that are already known",
    '{"expression": "<math using only 0-9 + - * / ( ) characters>"}',
)
def calculate_expression(expression: str) -> str:
    """Calculate a math expression such as '345*876'."""
    # LLMs sometimes copy the user's symbols: × and ÷ instead of * and /.
    expression = str(expression).replace("×", "*").replace("÷", "/")
    return calculate_safely(expression)  # never eval()


@agent_tool(
    "the user wants a numeric OTP code",
    '{"number_of_digits": <a number from 4 to 10>}',
)
def generate_otp(number_of_digits: int = 6) -> str:
    """Return a random numeric OTP with the given number of digits (4 to 10)."""
    # LLMs often send numbers as text ("8" instead of 8), so convert first.
    number_of_digits = int(number_of_digits)

    # The LLM will happily ask for 50 digits if the user says so.
    # Limits must be checked HERE, in code, never left to the LLM.
    if not 4 <= number_of_digits <= 10:
        raise ValueError("number_of_digits must be between 4 and 10")

    # secrets (not random), because an OTP must be unpredictable.
    return "".join(secrets.choice("0123456789") for _ in range(number_of_digits))


# =========================================================================================
#                Example 03: Multi-Step Agent (tools designed to be chained)
# =========================================================================================
@agent_tool("you need today's date (returned as YYYY-MM-DD)")
def get_today_date() -> str:
    """Return today's date as 'YYYY-MM-DD (DayName)', e.g. '2026-12-02 (Wednesday)'."""
    # date.today(), not datetime.today(): we want only the date, without the time,
    # so the LLM can copy "2026-12-02" straight into days_between_dates.
    today = date.today()
    return f"{today.isoformat()} ({today.strftime('%A')})"


@agent_tool(
    "you need the number of days from one date to another. Both dates must be YYYY-MM-DD",
    '{"start_date": "YYYY-MM-DD", "end_date": "YYYY-MM-DD"}',
)
def days_between_dates(start_date: str, end_date: str) -> str:
    """Return how many days are between two dates (negative if end_date is earlier)."""
    try:
        start = date.fromisoformat(str(start_date).strip()[:10])  # keep only "YYYY-MM-DD"
        end = date.fromisoformat(str(end_date).strip()[:10])
    except ValueError:
        # A clear message helps the LLM fix its next attempt (example 03 retries).
        raise ValueError("dates must look like 2026-12-25 (YYYY-MM-DD)")
    return str((end - start).days)
