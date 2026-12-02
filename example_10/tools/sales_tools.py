"""
sales_tools.py: tools of the SALES ANALYTICS agent (fake sales, seeded, dates relative to today).

In a real system this agent would be the Text-to-SQL assistant from example 07.
Here the tools are fixed functions, so this example can focus on how agents work TOGETHER.
"""
import random
from collections import Counter
from datetime import date, timedelta

from .decorator import agent_tool
from .tool_registry import NoResultsFound

SALES_TOOLS: list[dict] = []

_PRODUCTS = {"Bluetooth Headphones": 1499, "USB-C Charger": 799, "Cotton Bedsheet Set": 899,
             "Yoga Mat": 699, "Office Chair": 7499, "Steel Water Bottle": 349}


def _make_sales(today: date) -> list[dict]:
    """120 sales over the last 90 days. Seeded: the same rows on every run."""
    rng = random.Random(7)
    names = list(_PRODUCTS)
    return [{"date": today - timedelta(days=rng.randint(0, 90)), "product": (product := rng.choice(names)),
             "quantity": rng.randint(1, 3), "unit_price": _PRODUCTS[product]} for _ in range(120)]


SALES = _make_sales(date.today())


def sales_in_last(days: int) -> list[dict]:
    days = int(days)
    if not 1 <= days <= 365:
        raise ValueError("days must be between 1 and 365")
    start = date.today() - timedelta(days=days)
    rows = [sale for sale in SALES if sale["date"] >= start]
    if not rows:
        raise NoResultsFound(f"no sales in the last {days} days")
    return rows


@agent_tool(SALES_TOOLS, "you need total revenue, number of sales or units sold for a recent period",
            '{"days": 30}')
def sales_summary(days: int) -> str:
    rows = sales_in_last(days)
    revenue = sum(row["quantity"] * row["unit_price"] for row in rows)
    units = sum(row["quantity"] for row in rows)
    return f"Last {days} days: {len(rows)} sales, {units} units, revenue Rs. {revenue:,}"


@agent_tool(SALES_TOOLS, "you need the best-selling products by units for a recent period",
            '{"days": 30, "limit": 3}')
def top_products(days: int, limit: int = 3) -> str:
    rows = sales_in_last(days)
    units = Counter()
    for row in rows:
        units[row["product"]] += row["quantity"]
    best = units.most_common(max(1, min(int(limit), 10)))
    return "; ".join(f"{number}. {name}: {count} units" for number, (name, count) in enumerate(best, start=1))
