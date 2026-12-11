"""
result_checks.py: the business rules as CODE CHECKS on the result, not only as prompt text.

Part 1 measured that a wrong business rule gives valid code, a confident number and an
explanation that passes every check: 7 of 20 golden questions. The schema card already TELLS
the model the rules; these checks VERIFY them, on our side, with our copy of the data.

Two kinds:
    range         numbers that cannot be right: a rate above 100, a rating outside 1-5,
                  a count below 0
    fingerprint   numbers that are EXACTLY what a known mistake produces. For every slice of
                  the data (all, each category, city, payment method, month) we compute the
                  wrong number (e.g. revenue with returns and cancellations included). A result
                  equal to a wrong number, and to no right number, is refused with the reason.

A refused result goes back to the model like an error, so it can fix the code.

LIMITS (measured in tests/test_result_checks.py and the README):
    - they were written FROM the mistakes we had seen. On three HOLDOUT questions with new
      kinds of mistakes they caught nothing; only the golden set did.
    - a wrong number can, by chance, be close to a RIGHT number of another slice. So a result is
      compared only with the slices its question names ("Jaipur", "November", ...), or with the
      whole data if it names none. (Measured: comparing with every slice let the wrong overall
      AOV through, because it was within 0.5% of Delhi's right AOV.)
    - "festival" is checked for the whole data only.
"""
import re
from dataclasses import dataclass

import pandas as pd


def near(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.011, abs(b) * 0.005)


MONTHS = {6: "june", 7: "july", 8: "august", 9: "september", 10: "october", 11: "november"}


def slices(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """'all', every category, city and payment method, every month (by name, lower case)."""
    parts = {"all": df}
    for column in ("category", "city", "payment_method"):
        parts.update({str(name).lower(): group for name, group in df.groupby(column)})
    parts.update({MONTHS[month]: group for month, group in df.groupby(df.order_date.dt.month)})
    return parts


def slices_in(question: str, names) -> list[str]:
    """The slices the question names; 'all' if it names none. Measured: comparing with EVERY slice
    let the wrong overall AOV (Rs 4,130) pass, because Delhi's right AOV is Rs 4,121."""
    text = question.lower()
    named = [name for name in names if name != "all" and re.search(rf"\b{re.escape(name)}\b", text)]
    return named or ["all"]


def delivered(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame.status == "delivered"]


def rate(frame: pd.DataFrame, denominator: pd.DataFrame) -> float:
    return (frame.status == "returned").sum() / len(denominator) if len(denominator) else float("nan")


@dataclass(frozen=True)
class Fingerprint:
    name: str
    question: re.Pattern
    message: str
    wrong: dict[str, tuple[float, ...]]        # slice -> numbers the mistake produces
    right: dict[str, tuple[float, ...]]        # slice -> numbers the rule produces
    percent: bool = False

    def matches(self, value: float, names: list[str]) -> bool:
        def hit(table):
            return any(near(value, c) or (self.percent and near(value, c * 100))
                       for name in names for c in table.get(name, ()))
        return hit(self.wrong) and not hit(self.right)


class ResultChecks:
    def __init__(self, df: pd.DataFrame):
        parts = slices(df)
        self.names = list(parts)
        kept = {n: p[p.status != "cancelled"] for n, p in parts.items()}

        def each(function):
            return {name: (function(name, frame),) for name, frame in parts.items()}

        festival = df[df.order_date.between("2026-11-01", "2026-11-15")]
        short = df[(df.order_date >= "2026-11-01") & (df.order_date < "2026-11-15")]
        self.fingerprints = [
            Fingerprint("revenue_not_delivered_only", re.compile(r"(?i)revenue|sales|earn"),
                        "the result includes returned and/or cancelled orders; revenue counts DELIVERED orders only",
                        {n: (p.amount.sum(), kept[n].amount.sum()) for n, p in parts.items()},
                        each(lambda n, p: delivered(p).amount.sum())),
            Fingerprint("aov_not_delivered_only", re.compile(r"(?i)average order value|\baov\b"),
                        "the average includes returned and/or cancelled orders; AOV uses DELIVERED orders only",
                        {n: (p.amount.mean(), kept[n].amount.mean()) for n, p in parts.items()},
                        each(lambda n, p: delivered(p).amount.mean())),
            Fingerprint("return_rate_with_cancelled", re.compile(r"(?i)return rate"),
                        "the return rate divides by all orders; cancelled orders are NOT in the denominator",
                        each(lambda n, p: rate(p, p)), each(lambda n, p: rate(kept[n], kept[n])), percent=True),
            Fingerprint("customers_counted_as_orders", re.compile(r"(?i)customer"),
                        "this is the number of ORDERS; count unique customer_id values",
                        each(lambda n, p: float(len(p))), each(lambda n, p: float(p.customer_id.nunique()))),
            Fingerprint("empty_rating_as_zero", re.compile(r"(?i)rating"),
                        "empty ratings were counted as 0; ignore them (mean() already does)",
                        each(lambda n, p: p.rating.fillna(0).mean()), each(lambda n, p: p.rating.mean())),
            Fingerprint("festival_end_left_out", re.compile(r"(?i)festival"),
                        "15 November is left out; the festival period is 1 to 15 November INCLUDING the 15th",
                        {"all": (delivered(short).amount.sum(), short.amount.sum())},
                        {"all": (delivered(festival).amount.sum(),)}),
        ]
        self.rankings = {column: (delivered(df).groupby(column).amount.sum().idxmax(), df.groupby(column).size().idxmax())
                         for column in ("category", "city", "payment_method")}

    def problems(self, question: str, result: dict) -> list[str]:
        value = single_value(result)
        found = []
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            found += range_problems(question, float(value))
            names = slices_in(question, self.names)
            found += [f"{f.name}: {f.message}" for f in self.fingerprints
                      if f.question.search(question) and f.matches(float(value), names)]
        label = top_label(result)
        if label is not None and re.search(r"(?i)most orders|number of orders|how many orders", question):
            for column, (by_revenue, by_count) in self.rankings.items():
                if label == by_revenue and by_revenue != by_count:
                    found.append("ranked_by_revenue: the question asks for the number of ORDERS, "
                                 f"but this {column} is first by revenue")
        return found


def single_value(result: dict):
    if result["kind"] == "value":
        return result["value"]
    if result["kind"] == "table" and result["total_rows"] == 1 and result["rows"]:
        return result["rows"][0][-1]
    return None


def top_label(result: dict) -> str | None:
    if result["kind"] == "value" and isinstance(result["value"], str):
        return result["value"]
    if result["kind"] == "table" and result["rows"] and isinstance(result["rows"][0][0], str):
        return result["rows"][0][0]
    return None


def range_problems(question: str, value: float) -> list[str]:
    if re.search(r"(?i)\brate\b|share|percent", question) and not 0 <= value <= 100:
        return [f"out_of_range: a rate or share must be between 0 and 100, not {value:g}"]
    if re.search(r"(?i)rating", question) and not 1 <= value <= 5:
        return [f"out_of_range: ratings are between 1 and 5, not {value:g}"]
    if re.search(r"(?i)how many|number of|count", question) and value < 0:
        return [f"out_of_range: a count cannot be negative ({value:g})"]
    return []
