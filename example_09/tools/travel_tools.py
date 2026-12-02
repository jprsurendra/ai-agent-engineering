"""
travel_tools.py: the tools of the trip planner (ordinary Python functions).

Each tool either returns text, or raises:
    NoResultsFound  -> nothing matches; the message tells the agent what DOES exist,
                       so it can re-plan sensibly ("cheapest is Rs. 1400")
    ValueError      -> the arguments are wrong (unknown city, negative budget, ...)
"""
from .safe_calculator import calculate_safely
from .tool_registry import NoResultsFound
from .travel_data import ATTRACTIONS, HOTELS, TRAVEL_OPTIONS

AVAILABLE_TOOLS = []


def agent_tool(when_to_use: str, arguments_example: str = "{}"):
    """Decorator that registers a function as a tool (same as example 04)."""
    def add_to_available_tools(tool_function):
        AVAILABLE_TOOLS.append({"tool_name": tool_function.__name__, "tool_function": tool_function,
                                "when_to_use": when_to_use, "arguments_example": arguments_example})
        return tool_function
    return add_to_available_tools


def known_city(city: str) -> str:
    """'jaipur ' -> 'Jaipur', or a ValueError listing the cities we know."""
    cities = sorted({row[0] for row in TRAVEL_OPTIONS} | {row[1] for row in TRAVEL_OPTIONS})
    for name in cities:
        if name.lower() == str(city).strip().lower():
            return name
    raise ValueError(f"unknown city '{city}'. Known cities: {', '.join(cities)}")


@agent_tool("you need train, bus or flight options and fares between two cities",
            '{"from_city": "Delhi", "to_city": "Jaipur"}')
def get_travel_options(from_city: str, to_city: str) -> str:
    from_city, to_city = known_city(from_city), known_city(to_city)
    options = [row for row in TRAVEL_OPTIONS if row[0] == from_city and row[1] == to_city]
    if not options:
        raise NoResultsFound(f"no direct travel from {from_city} to {to_city}")
    return "; ".join(f"{mode}: Rs. {fare} per person, {time}" for _, _, mode, fare, time in options)


@agent_tool("you need hotels in a city that cost at most a given price per room per night",
            '{"city": "Jaipur", "max_price_per_night": 3000, "min_rating": 4.0}')
def find_hotels(city: str, max_price_per_night: float, min_rating: float = 0) -> str:
    city = known_city(city)
    max_price, min_rating = float(max_price_per_night), float(min_rating)
    if max_price <= 0:
        raise ValueError("max_price_per_night must be more than 0")

    in_city = [row for row in HOTELS if row[0] == city]
    matches = [row for row in in_city if row[2] <= max_price and row[3] >= min_rating]
    if not matches:
        cheapest = min(in_city, key=lambda row: row[2])
        raise NoResultsFound(
            f"no hotel in {city} at or under Rs. {max_price:.0f} per night with rating >= {min_rating}. "
            f"Cheapest available: {cheapest[1]} at Rs. {cheapest[2]} per night (rating {cheapest[3]})")
    return "; ".join(f"{name}: Rs. {price} per night, rating {rating}" for _, name, price, rating in matches)


@agent_tool("you need tourist attractions in a city, with entry fees and closing days",
            '{"city": "Jaipur"}')
def list_attractions(city: str) -> str:
    city = known_city(city)
    rows = [row for row in ATTRACTIONS if row[0] == city]
    if not rows:
        raise NoResultsFound(f"no attractions listed for {city}")
    return "; ".join(f"{name}: Rs. {fee} per person" + (f" (closed on {closed})" if closed else "")
                     for _, name, fee, closed in rows)


@agent_tool("you need arithmetic, e.g. adding up costs. Use numbers from earlier results",
            '{"expression": "<math using only 0-9 + - * / ( ) characters>"}')
def calculate_expression(expression: str) -> str:
    return calculate_safely(str(expression).replace("×", "*").replace("÷", "/").replace(",", ""))
