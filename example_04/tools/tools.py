"""
tools.py: the tools (ordinary Python functions that take arguments).

HOW TO ADD A NEW TOOL:
    1. Write a normal function with named parameters.
    2. Put @agent_tool("when to use it", '{"parameter": <what to put>}') above it.
    The decorator adds it to AVAILABLE_TOOLS for you.
"""
import secrets
import random
from datetime import datetime

from .safe_calculator import calculate_safely

# Filled automatically by the @agent_tool decorator below.
AVAILABLE_TOOLS = []


def agent_tool(when_to_use: str, arguments_example: str = "{}"):
    """
    Decorator that marks a function as a tool for the agent.

    when_to_use       : tells the LLM WHEN to choose this tool
    arguments_example : shows the LLM the JSON it must send, using the SAME
                        parameter names as the Python function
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

''' =========================================================================================
                Example 01: The Smallest Agent
                Tools without arguments
  ========================================================================================= '''
@agent_tool("the user asks for the current date, day or time")
def get_current_date_time() -> str:
    """Return today's day, date and time, e.g. 'Wednesday, 02 December 2026, 01:07 PM'."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


@agent_tool("the user wants a coin toss (heads or tails)")
def flip_a_coin() -> str:
    """Return 'Heads' or 'Tails' at random."""
    return random.choice(["Heads", "Tails"])

''' =========================================================================================
                Example 02: Tools with Arguments
  ========================================================================================= '''

@agent_tool(
    "the user wants arithmetic on numbers they gave",
    '{"expression": "<math using only 0-9 + - * / ( ) characters>"}',
)
def calculate_expression(expression: str) -> str:
    """Calculate a math expression such as '345*876'."""
    # LLMs sometimes copy the user's symbols: × and ÷ instead of * and /.
    expression = expression.replace("×", "*").replace("÷", "/")
    return calculate_safely(expression)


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


''' =========================================================================================
                Example 03: Multi-Step Agent (Loop)
  ========================================================================================= '''
@agent_tool("you need today's date (returned as YYYY-MM-DD)")
def get_today_date() -> str:
    """Return today's date in YYYY-MM-DD format, plus the day name."""
    today = datetime.today()
    # Machine-friendly format first, so the LLM can copy it into the next tool.
    return f"{today.isoformat()} ({today.strftime('%A')})"


@agent_tool(
    "you need the number of days from one date to another. Both dates must be YYYY-MM-DD",
    '{"start_date": "YYYY-MM-DD", "end_date": "YYYY-MM-DD"}',
)
def days_between_dates(start_date: str, end_date: str) -> str:
    """Return how many days are between two dates (negative if end_date is earlier)."""
    try:
        start = datetime.fromisoformat(start_date.strip()[:10])  # keep only "YYYY-MM-DD"
        end = datetime.fromisoformat(end_date.strip()[:10])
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
