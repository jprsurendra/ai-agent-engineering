"""shop_data.py: ShopEasy's orders and policy sections (fixed test data, as in the earlier examples)."""
import re

ORDERS = {
    "ORD-100001": ("running shoes", 2499, "delivered", "2 December 2026"),
    "ORD-100002": ("cotton innerwear pack", 599, "delivered", "1 December 2026"),
    "ORD-100003": ("laptop backpack", 1899, "shipped", None),
    "ORD-100004": ("steel water bottle", 449, "delivered", "5 December 2026"),
}

POLICIES = {
    "Returns > Return window": "Most items can be returned within 10 days of delivery.",
    "Returns > Items that cannot be returned": "Innerwear, opened cosmetics, gift cards and personalised "
                                               "products cannot be returned, unless they arrive damaged or wrong.",
    "Returns > Refund timeline": "After the returned item passes the quality check, money reaches the original "
                                 "payment method in 5-7 working days.",
    "Shipping > Delivery time": "Metro cities: 2-4 working days. Other cities: 4-7 working days.",
    "Shipping > Sundays and holidays": "We deliver on Sundays in metro cities only.",
}
ORDER_ID = re.compile(r"^ORD-\d{6}$")


def order_status(order_id: str) -> str:
    if not ORDER_ID.match(order_id):
        raise ValueError("order_id must look like ORD-123456")
    order = ORDERS.get(order_id)
    if order is None:
        return f"{order_id}: not found"
    item, price, status, delivered = order
    return f"{order_id}: {item}, paid Rs {price}, status {status}" + (f", delivered on {delivered}" if delivered else "")


def search_policies(query: str) -> str:
    words = {w for w in re.findall(r"[a-z]+", query.lower()) if len(w) > 3}
    scored = sorted(((sum(w in (t + " " + x).lower() for w in words), t, x) for t, x in POLICIES.items()), reverse=True)
    found = [f"[{t}] {x}" for score, t, x in scored[:2] if score > 0]
    return "\n".join(found) or "no matching policy section"
