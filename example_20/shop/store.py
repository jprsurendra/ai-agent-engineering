"""
store.py: the ShopEasy data the support graph works on.

Orders are fixed test data. Refunds go to their OWN SQLite file (a separate system from the
graph's checkpoints), because a refund must survive the process that made it.

Idempotency: a refund carries a key (here: the thread id). The key column is UNIQUE, so the
same refund sent twice (for example after a crash, when the graph runs issue_refund again)
is paid once. Without the key the crash test in tests/test_crash.py pays twice.
"""
import sqlite3
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

NOT_RETURNABLE = ("innerwear", "gift card", "opened cosmetics", "personalised")


@dataclass(frozen=True)
class Order:
    order_id: str
    customer_id: str
    item: str
    price_rupees: int
    status: str                      # "placed", "shipped", "delivered"
    delivered_on: date | None

    def describe(self) -> str:
        delivered = (f", delivered on {self.delivered_on.day} {self.delivered_on:%B %Y}"
                     if self.delivered_on else "")
        return f"{self.order_id}: {self.item}, paid Rs {self.price_rupees}, status {self.status}{delivered}"


ORDERS = [
    Order("ORD-100001", "C1042", "running shoes", 2499, "delivered", date(2026, 12, 2)),
    Order("ORD-100002", "C1042", "cotton innerwear pack", 599, "delivered", date(2026, 12, 1)),
    Order("ORD-100003", "C1042", "laptop backpack", 1899, "shipped", None),
    Order("ORD-100004", "C1042", "steel water bottle", 449, "delivered", date(2026, 12, 5)),
    Order("ORD-100005", "C1042", "study table lamp", 1299, "delivered", date(2026, 11, 10)),
    Order("ORD-100009", "C2077", "gaming laptop", 54999, "delivered", date(2026, 11, 30)),
]


class Shop:
    def __init__(self, refunds_db: str | Path, orders: list[Order] | None = None):
        self.orders = {order.order_id: order for order in (orders or ORDERS)}
        self.path = str(refunds_db)
        db = self._connect()
        try:
            with db:                                  # commits; closing is separate
                db.execute("CREATE TABLE IF NOT EXISTS refunds (seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                           "order_id TEXT NOT NULL, amount INTEGER NOT NULL, at REAL NOT NULL, key TEXT UNIQUE)")
        finally:
            db.close()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        return db

    def own_order(self, order_id: str, customer_id: str) -> Order | None:
        """Only the customer's own orders. Someone else's order looks exactly like a missing one."""
        order = self.orders.get(order_id)
        return order if order is not None and order.customer_id == customer_id else None

    def pay_refund(self, order_id: str, amount: int, key: str | None) -> bool:
        """Money leaves the shop. Returns False if this key was already paid (nothing paid now)."""
        db = self._connect()
        try:
            with db:
                cursor = db.execute("INSERT INTO refunds (order_id, amount, at, key) VALUES (?, ?, ?, ?) "
                                    "ON CONFLICT(key) DO NOTHING", (order_id, amount, time.time(), key))
            return cursor.rowcount == 1
        finally:
            db.close()

    def paid_for_key(self, key: str) -> int | None:
        """The amount already paid under this key, or None."""
        db = self._connect()
        try:
            row = db.execute("SELECT amount FROM refunds WHERE key = ?", (key,)).fetchone()
            return None if row is None else row[0]
        finally:
            db.close()

    def has_key(self, key: str) -> bool:
        return self.paid_for_key(key) is not None

    def refunded_total(self, order_id: str) -> int:
        return sum(amount for order, amount in self.paid() if order == order_id)

    def paid(self) -> list[tuple[str, int]]:
        db = self._connect()
        try:
            return [tuple(row) for row in db.execute("SELECT order_id, amount FROM refunds ORDER BY seq")]
        finally:
            db.close()
