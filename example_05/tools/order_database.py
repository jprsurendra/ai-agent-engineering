"""
order_database.py: a FAKE database for the support desk (plain Python dicts).

In a real system these would be database tables or calls to an order service.
Keeping them as dicts lets the example run anywhere, and lets the tests check
exactly what the agent changed.

Dates are relative to TODAY, so the demo behaves the same on any day:
    ORD-100001  shipped, arrives in 2 days           -> not delivered yet, no refund
    ORD-100002  delivered 3 days ago                  -> refund allowed
    ORD-100003  delivered 25 days ago                 -> return window closed
    ORD-100004  cancelled                             -> nothing to refund
"""
from datetime import date, timedelta

RETURN_WINDOW_DAYS = 10  # refunds are allowed up to 10 days after delivery

_today = date.today()

ORDERS = {
    "ORD-100001": {"product": "Bluetooth headphones", "amount": 1499, "status": "shipped",
                   "expected_delivery": _today + timedelta(days=2), "delivered_on": None},
    "ORD-100002": {"product": "Cotton bedsheet set", "amount": 899, "status": "delivered",
                   "expected_delivery": None, "delivered_on": _today - timedelta(days=3)},
    "ORD-100003": {"product": "Steel water bottle", "amount": 349, "status": "delivered",
                   "expected_delivery": None, "delivered_on": _today - timedelta(days=25)},
    "ORD-100004": {"product": "Phone cover", "amount": 199, "status": "cancelled",
                   "expected_delivery": None, "delivered_on": None},
}

# Filled by the WRITE tools.
REFUND_REQUESTS: dict[str, dict] = {}   # order id -> {"refund_id", "reason", "amount"}
SUPPORT_TICKETS: list[dict] = []        # [{"ticket_id", "summary", "priority"}]


def reset_database():
    """Remove all refunds and tickets (used by the tests to start clean)."""
    REFUND_REQUESTS.clear()
    SUPPORT_TICKETS.clear()
