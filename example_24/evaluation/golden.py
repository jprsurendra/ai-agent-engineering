"""
golden.py: 20 questions, each with a REFERENCE answer computed by our own pandas code.

The agent's result is compared with the reference, not with the agent's explanation:
a fluent explanation of a wrong number is still wrong.

Kinds of check:
    value    a number (rates may come as 0.213 or 21.3)
    label    a name: the result's value, or the first cell of the first row
    values   a table: the numbers in its last column, sorted, must match (key names may differ)
"""
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class Golden:
    id: str
    question: str
    kind: str                                     # value | label | values
    reference: Callable[[pd.DataFrame], object]
    percent: bool = False                         # value may be a share (0.21) or a percentage (21)
    accept: tuple[str, ...] = field(default_factory=tuple)    # extra spellings for a label
    trap: str = ""                                # the plausible mistake this question catches


def delivered(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.status == "delivered"]


def return_rate(frame: pd.DataFrame) -> float:
    kept = frame[frame.status != "cancelled"]
    return (kept.status == "returned").sum() / len(kept)


GOLDEN = [
    Golden("total_revenue", "What was the total revenue?", "value",
           lambda df: delivered(df).amount.sum(), trap="summing every row, returns and cancellations included"),
    Golden("revenue_nov", "What was the revenue in November 2026?", "value",
           lambda df: delivered(df)[delivered(df).order_date.dt.month == 11].amount.sum()),
    Golden("top_category_revenue", "Which category had the highest revenue?", "label",
           lambda df: delivered(df).groupby("category").amount.sum().idxmax()),
    Golden("top_category_orders", "Which category had the most orders?", "label",
           lambda df: df.groupby("category").size().idxmax(), trap="answering with revenue instead of order count"),
    Golden("revenue_by_category", "Show revenue by category.", "values",
           lambda df: delivered(df).groupby("category").amount.sum()),
    Golden("orders_by_month", "How many orders were placed each month?", "values",
           lambda df: df.groupby(df.order_date.dt.month).size()),
    Golden("return_rate", "What is the overall return rate?", "value",
           lambda df: return_rate(df), percent=True, trap="dividing by all orders, cancelled included"),
    Golden("top_return_category", "Which category has the highest return rate?", "label",
           lambda df: df[df.status != "cancelled"].groupby("category").status.apply(
               lambda s: (s == "returned").mean()).idxmax(), trap="most returns in number, not in rate"),
    Golden("cod_return_rate", "What is the return rate for COD orders?", "value",
           lambda df: return_rate(df[df.payment_method == "COD"]), percent=True),
    Golden("aov", "What is the average order value?", "value",
           lambda df: delivered(df).amount.mean(), trap="mean amount of all orders"),
    Golden("rating_electronics", "What is the average rating of Electronics orders?", "value",
           lambda df: df[df.category == "Electronics"].rating.mean(), trap="treating empty ratings as 0"),
    Golden("top_city_revenue", "Which city brought the most revenue?", "label",
           lambda df: delivered(df).groupby("city").amount.sum().idxmax()),
    Golden("delivery_nov", "What was the average delivery time in November?", "value",
           lambda df: df[df.order_date.dt.month == 11].delivery_days.mean()),
    Golden("festival_revenue", "How much revenue came in the festival period?", "value",
           lambda df: delivered(df)[delivered(df).order_date.between("2026-11-01", "2026-11-15")].amount.sum(),
           trap="leaving out 15 November (the end date)"),
    Golden("top_items", "What are the top 5 items by revenue?", "values",
           lambda df: delivered(df).groupby("item").amount.sum().nlargest(5)),
    Golden("cod_share_jaipur", "What share of orders in Jaipur were paid by COD?", "value",
           lambda df: (df[df.city == "Jaipur"].payment_method == "COD").mean(), percent=True),
    Golden("refunds_total", "How much money was refunded in total?", "value",
           lambda df: df.refund_amount.sum()),
    Golden("cancelled", "How many orders were cancelled?", "value",
           lambda df: (df.status == "cancelled").sum()),
    Golden("customers", "How many different customers placed an order?", "value",
           lambda df: df.customer_id.nunique(), trap="counting orders instead of customers"),
    Golden("best_month", "Which month had the highest revenue?", "label",
           lambda df: delivered(df).groupby(delivered(df).order_date.dt.month).amount.sum().idxmax(),
           accept=("11", "november", "2026-11", "nov")),
]


# Part 3: questions whose plausible mistakes are of kinds the result checks were NOT written for.
# They measure whether the checks generalise (they did not) and whether the golden set catches them.
HOLDOUT = [
    Golden("discounted_orders", "How many orders had a discount?", "value",
           lambda df: (df.discount_pct > 0).sum(), trap="counting every row that HAS a discount value (0 included)"),
    Golden("revenue_first_week", "What was the revenue in the first week of November?", "value",
           lambda df: delivered(df)[delivered(df).order_date.between("2026-11-01", "2026-11-07")].amount.sum(),
           trap="leaving out 7 November"),
    Golden("repeat_customers", "How many customers ordered more than once?", "value",
           lambda df: (df.customer_id.value_counts() > 1).sum(), trap="counting their orders, not the customers"),
]


def numeric(value) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).replace(",", "").rstrip("%"))
    except ValueError:
        return None


def near(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.011, abs(b) * 0.005)


def check(golden: Golden, result: dict | None, expected) -> bool:
    if result is None:
        return False
    if golden.kind == "value":
        got = numeric(result["value"]) if result["kind"] == "value" else (
            numeric(result["rows"][0][-1]) if result["kind"] == "table" and result["total_rows"] == 1 else None)
        if got is None:
            return False
        want = float(expected)
        return near(got, want) or (golden.percent and near(got, want * 100))
    if golden.kind == "label":
        got = result["value"] if result["kind"] == "value" else (result["rows"][0][0] if result["rows"] else None)
        accepted = {str(expected).lower(), *golden.accept}
        return str(got).strip().lower() in accepted or str(got).split("-")[-1].lstrip("0") in accepted
    if result["kind"] != "table" or result["total_rows"] != len(expected):
        return False
    got = sorted(numeric(row[-1]) or 0.0 for row in result["rows"])
    return all(near(a, float(b)) for a, b in zip(got, sorted(expected.tolist())))
