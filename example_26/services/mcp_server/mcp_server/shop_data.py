"""
shop_data.py: ShopEasy's orders (fixed test data) and the help-center search.

Orders belong to customers. Every order function takes the customer id that agent-api
AUTHENTICATED (the X-Customer-ID header), never one the model chose. Someone else's order
looks exactly like a missing one: "not found", never "belongs to another customer".

The help center: the 10 documents of example 22, cut at their "## " sections and ranked with
example 22's BM25 (keyword ranking; codes like PAY-409 stay whole). Vectors and a reranker
(example 22) are left out here: the platform must run without an embedding model.
"""
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .bm25 import BM25

ORDER_ID = re.compile(r"^ORD-\d{6}$")
HELP_CENTER = Path(__file__).resolve().parent / "help_center"


@dataclass(frozen=True)
class Order:
    order_id: str
    customer_id: str
    item: str
    price_rupees: int
    status: str
    delivered_on: date | None

    def text(self) -> str:
        delivered = f", delivered on {self.delivered_on.day} {self.delivered_on:%B %Y}" if self.delivered_on else ""
        return f"{self.order_id}: {self.item}, paid Rs {self.price_rupees}, status {self.status}{delivered}"


ORDERS = {o.order_id: o for o in [
    Order("ORD-100001", "C1042", "running shoes", 2499, "delivered", date(2026, 12, 2)),
    Order("ORD-100002", "C1042", "cotton innerwear pack", 599, "delivered", date(2026, 12, 1)),
    Order("ORD-100003", "C1042", "laptop backpack", 1899, "shipped", None),
    Order("ORD-100004", "C1042", "steel water bottle", 449, "delivered", date(2026, 12, 5)),
    Order("ORD-100005", "C1042", "study table lamp", 1299, "delivered", date(2026, 11, 10)),
    Order("ORD-100009", "C2077", "gaming laptop", 54999, "delivered", date(2026, 11, 30)),
]}


def own_order(order_id: str, customer_id: str) -> Order | None:
    order = ORDERS.get(order_id)
    return order if order is not None and order.customer_id == customer_id else None


def order_status(order_id: str, customer_id: str) -> str:
    if not ORDER_ID.match(order_id):
        raise ValueError("order_id must look like ORD-123456")
    order = own_order(order_id, customer_id)
    return order.text() if order else f"{order_id}: not found for this customer"


def my_orders(customer_id: str) -> str:
    mine = [o.text() for o in ORDERS.values() if o.customer_id == customer_id]
    return "\n".join(mine) or "no orders"


class HelpCenter:
    def __init__(self, folder: Path = HELP_CENTER):
        self.sections: dict[str, str] = {}
        for path in sorted(folder.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            title = text.split("\n", 1)[0].lstrip("# ").strip()
            for block in re.split(r"\n(?=## )", text):
                if block.startswith("## "):
                    heading, _, body = block.partition("\n")
                    self.sections[f"{title} > {heading[3:].strip()}"] = " ".join(body.split())
        self.index = BM25(list(self.sections), [f"{k} {v}" for k, v in self.sections.items()])

    def search(self, query: str, k: int = 3) -> str:
        found = self.index.search(query, k)
        return "\n".join(f"[{label}] {self.sections[label]}" for label, _ in found) or "no matching help-center section"
