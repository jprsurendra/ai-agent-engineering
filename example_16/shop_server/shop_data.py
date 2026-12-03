"""
shop_data.py: the shop's data and business logic (fake orders, sales and policy documents).

This file knows NOTHING about MCP or LLMs. It is plain Python that raises
ValueError for bad input and LookupError when something does not exist.
server.py wraps these functions as MCP tools. Keeping them apart means you can
test the business logic without any protocol, and swap MCP for something else later.

Same data as example 10:
    ORD-100001 shipped | ORD-100002 delivered 3 days ago | ORD-100003 delivered 25 days ago | ORD-100004 cancelled
"""
import random
import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

RETURN_WINDOW_DAYS = 10
POLICY_FOLDER = Path(__file__).resolve().parent.parent / "policies"

# ---------------------------------------------------------------- orders
_today = date.today()
ORDERS = {
    "ORD-100001": {"product": "Bluetooth headphones", "status": "shipped",
                   "expected_delivery": _today + timedelta(days=2), "delivered_on": None},
    "ORD-100002": {"product": "Cotton bedsheet set", "status": "delivered",
                   "expected_delivery": None, "delivered_on": _today - timedelta(days=3)},
    "ORD-100003": {"product": "Office chair", "status": "delivered",
                   "expected_delivery": None, "delivered_on": _today - timedelta(days=25)},
    "ORD-100004": {"product": "Phone cover", "status": "cancelled",
                   "expected_delivery": None, "delivered_on": None},
}


def find_order(order_id: str) -> tuple[str, dict]:
    order_id = str(order_id).strip().upper()
    if not re.match(r"^ORD-\d{6}$", order_id):
        raise ValueError("order_id must look like ORD-100001")
    if order_id not in ORDERS:
        raise LookupError(f"there is no order {order_id}")
    return order_id, ORDERS[order_id]


def order_status_text(order_id: str) -> str:
    order_id, order = find_order(order_id)
    text = f"{order_id} ({order['product']}): {order['status']}"
    if order["expected_delivery"]:
        text += f", expected delivery {order['expected_delivery']:%d %b %Y}"
    if order["delivered_on"]:
        text += f", delivered on {order['delivered_on']:%d %b %Y}"
    return text


def refund_eligibility_text(order_id: str) -> str:
    order_id, order = find_order(order_id)
    if order["status"] == "cancelled":
        return f"{order_id}: cancelled, nothing to refund"
    if order["status"] != "delivered":
        return f"{order_id}: not delivered yet; a return can be requested after delivery"
    last_day = order["delivered_on"] + timedelta(days=RETURN_WINDOW_DAYS)
    if last_day < date.today():
        return f"{order_id}: return window closed on {last_day:%d %b %Y}"
    return f"{order_id}: refund allowed until {last_day:%d %b %Y}"


# ---------------------------------------------------------------- sales
_PRODUCTS = {"Bluetooth Headphones": 1499, "USB-C Charger": 799, "Cotton Bedsheet Set": 899,
             "Yoga Mat": 699, "Office Chair": 7499, "Steel Water Bottle": 349}


def _make_sales(today: date) -> list[dict]:
    """120 sales over the last 90 days. Seeded: the same rows on every run."""
    rng = random.Random(7)
    names = list(_PRODUCTS)
    return [{"date": today - timedelta(days=rng.randint(0, 90)), "product": (product := rng.choice(names)),
             "quantity": rng.randint(1, 3), "unit_price": _PRODUCTS[product]} for _ in range(120)]


SALES = _make_sales(_today)


def _sales_in_last(days: int) -> list[dict]:
    if not 1 <= int(days) <= 365:
        raise ValueError("days must be between 1 and 365")
    start = date.today() - timedelta(days=int(days))
    rows = [sale for sale in SALES if sale["date"] >= start]
    if not rows:
        raise LookupError(f"no sales in the last {days} days")
    return rows


def sales_summary_text(days: int) -> str:
    rows = _sales_in_last(days)
    revenue = sum(row["quantity"] * row["unit_price"] for row in rows)
    return f"Last {days} days: {len(rows)} sales, {sum(r['quantity'] for r in rows)} units, revenue Rs. {revenue:,}"


def top_products_text(days: int, limit: int = 3) -> str:
    units = Counter()
    for row in _sales_in_last(days):
        units[row["product"]] += row["quantity"]
    best = units.most_common(max(1, min(int(limit), 10)))
    return "; ".join(f"{n}. {name}: {count} units" for n, (name, count) in enumerate(best, start=1))


# ---------------------------------------------------------------- policies
STOP_WORDS = {"the", "a", "an", "is", "are", "of", "to", "and", "or", "in", "on", "for", "it", "my", "i",
              "do", "can", "be", "with", "what", "how", "when", "will", "if", "you", "your", "our", "we"}


def policy_names() -> list[str]:
    """['gst_and_invoices', 'loyalty_program', ...]: the file names without .md"""
    return sorted(file.stem for file in POLICY_FOLDER.glob("*.md"))


def read_policy(name: str) -> str:
    # Only names from the real list: "../../.env" can never be read.
    if name not in policy_names():
        raise LookupError(f"there is no policy called '{name}'. Available: {', '.join(policy_names())}")
    return (POLICY_FOLDER / f"{name}.md").read_text(encoding="utf-8")


def _sections() -> list[tuple[str, str, str]]:
    result = []
    for name in policy_names():
        for block in re.split(r"\n(?=## )", read_policy(name)):
            lines = block.strip().splitlines()
            if lines and lines[0].startswith("## "):
                result.append((name, lines[0][3:].strip(), " ".join(" ".join(lines[1:]).split())))
    return result


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP_WORDS and len(w) > 2}


def search_policies_text(query: str, max_results: int = 2) -> str:
    query_words = _words(query)
    scored = sorted(((len(query_words & _words(heading + " " + text)), name, heading, text)
                     for name, heading, text in _sections()), reverse=True)
    best = [row for row in scored if row[0] > 0][: max(1, min(int(max_results), 4))]
    if not best:
        raise LookupError(f"no policy section matches '{query}'")
    return "\n".join(f"[{name} > {heading}] {text}" for _, name, heading, text in best)
