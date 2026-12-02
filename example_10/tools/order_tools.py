"""
order_tools.py: tools of the ORDER SUPPORT agent (fake orders, like example 05; READ only).

    ORD-100001  shipped, arrives in 2 days
    ORD-100002  delivered 3 days ago           -> refund allowed
    ORD-100003  delivered 25 days ago          -> return window closed
    ORD-100004  cancelled
"""
import re
from datetime import date, timedelta

from .decorator import agent_tool
from .tool_registry import NoResultsFound

ORDER_TOOLS: list[dict] = []
RETURN_WINDOW_DAYS = 10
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
        raise NoResultsFound(f"there is no order {order_id}")
    return order_id, ORDERS[order_id]


@agent_tool(ORDER_TOOLS, "you need the status or delivery date of an order", '{"order_id": "ORD-xxxxxx"}')
def get_order_status(order_id: str) -> str:
    order_id, order = find_order(order_id)
    text = f"{order_id} ({order['product']}): {order['status']}"
    if order["expected_delivery"]:
        text += f", expected delivery {order['expected_delivery']:%d %b %Y}"
    if order["delivered_on"]:
        text += f", delivered on {order['delivered_on']:%d %b %Y}"
    return text


@agent_tool(ORDER_TOOLS, "you need to know if a specific order can be returned or refunded now",
            '{"order_id": "ORD-xxxxxx"}')
def check_refund_eligibility(order_id: str) -> str:
    order_id, order = find_order(order_id)
    if order["status"] == "cancelled":
        return f"{order_id}: cancelled, nothing to refund"
    if order["status"] != "delivered":
        return f"{order_id}: not delivered yet; a return can be requested after delivery"
    last_day = order["delivered_on"] + timedelta(days=RETURN_WINDOW_DAYS)
    if last_day < date.today():
        return f"{order_id}: return window closed on {last_day:%d %b %Y}"
    return f"{order_id}: refund allowed until {last_day:%d %b %Y}"
