import random
from datetime import datetime
AVAILABLE_TOOLS = []
# ---------------------------------------------------------------------------
# PART 4: The tools definations (ordinary Python functions, nothing AI about them), after defination must be add into AVAILABLE_TOOLS
# ---------------------------------------------------------------------------
def get_current_date_time() -> str:
    """Return today's day, date and time, e.g. 'Wednesday, 02 December 2026, 01:07 PM'."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")

AVAILABLE_TOOLS.append(
                        { "tool_name": "get_current_date_time",
                          "tool_function": get_current_date_time,
                          "when_to_use": "the user asks for the current date, day or time"
                        })

def flip_a_coin() -> str:
    """Return 'Heads' or 'Tails' at random."""
    return random.choice(["Heads", "Tails"])

AVAILABLE_TOOLS.append(
                        { "tool_name": "flip_a_coin",
                          "tool_function": flip_a_coin,
                          "when_to_use": "the user wants a coin toss (heads or tails)"
                        } )