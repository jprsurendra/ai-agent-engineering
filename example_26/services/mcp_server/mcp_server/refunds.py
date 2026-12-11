"""
refunds.py: the shop's refund POLICY (code, not the model) and the payment LEDGER.

Policy (example 20's rules):
    delivered, within 10 days of delivery, not a non-returnable item, and not already refunded
    in full. The amount is what is left: price - already refunded.

Ledger: SQLite in the mcp-server's volume, the "bank statement" of what really happened.
Every payment carries an idempotency key; the column is UNIQUE, so the SAME refund sent twice
(after a crash, a retry, two workers) is paid once: INSERT ... ON CONFLICT DO NOTHING.
"""
import json
import sqlite3
import time
from datetime import date
from pathlib import Path

from .shop_data import ORDER_ID, own_order

RETURN_WINDOW_DAYS = 10
NOT_RETURNABLE = ("innerwear", "gift card", "opened cosmetics", "personalised")


class Ledger:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        db = self._connect()
        try:
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS refunds (seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                           "order_id TEXT NOT NULL, amount INTEGER NOT NULL, key TEXT NOT NULL UNIQUE, at REAL NOT NULL)")
        finally:
            db.close()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        return db

    def refunded(self, order_id: str) -> int:
        db = self._connect()
        try:
            return db.execute("SELECT COALESCE(SUM(amount), 0) FROM refunds WHERE order_id = ?", (order_id,)).fetchone()[0]
        finally:
            db.close()

    def paid_for_key(self, key: str) -> int | None:
        db = self._connect()
        try:
            row = db.execute("SELECT amount FROM refunds WHERE key = ?", (key,)).fetchone()
            return None if row is None else row[0]
        finally:
            db.close()

    def pay(self, order_id: str, amount: int, key: str) -> bool:
        db = self._connect()
        try:
            with db:
                cursor = db.execute("INSERT INTO refunds (order_id, amount, key, at) VALUES (?, ?, ?, ?) "
                                    "ON CONFLICT(key) DO NOTHING", (order_id, amount, key, time.time()))
            return cursor.rowcount == 1
        finally:
            db.close()

    def all(self) -> list[tuple]:
        db = self._connect()
        try:
            return db.execute("SELECT order_id, amount, key FROM refunds ORDER BY seq").fetchall()
        finally:
            db.close()


def eligibility(order_id: str, customer_id: str, ledger: Ledger, today: date) -> dict:
    if not ORDER_ID.match(order_id):
        raise ValueError("order_id must look like ORD-123456")
    order = own_order(order_id, customer_id)
    if order is None:
        return {"order_id": order_id, "eligible": False, "amount": 0, "reason": "not found for this customer"}
    remaining = order.price_rupees - ledger.refunded(order_id)
    if order.status != "delivered":
        reason = f"the order is {order.status}, not delivered yet"
    elif any(word in order.item for word in NOT_RETURNABLE):
        reason = f"{order.item} cannot be returned"
    elif (today - order.delivered_on).days > RETURN_WINDOW_DAYS:
        reason = f"delivered {(today - order.delivered_on).days} days ago, outside the {RETURN_WINDOW_DAYS}-day window"
    elif remaining <= 0:
        reason = "already refunded in full"
    else:
        return {"order_id": order_id, "eligible": True, "amount": remaining, "item": order.item,
                "reason": f"delivered {(today - order.delivered_on).days} days ago, within the {RETURN_WINDOW_DAYS}-day window"}
    return {"order_id": order_id, "eligible": False, "amount": 0, "item": order.item, "reason": reason}


def issue(order_id: str, amount: int, key: str, customer_id: str, ledger: Ledger) -> dict:
    """Pays once per key. Checks ownership and the remaining amount right before paying."""
    if ledger.paid_for_key(key) is not None:
        return {"status": "already_paid", "amount": ledger.paid_for_key(key), "order_id": order_id}
    order = own_order(order_id, customer_id)
    if order is None:
        return {"status": "refused", "reason": "not found for this customer"}
    remaining = order.price_rupees - ledger.refunded(order_id)
    if not 0 < amount <= remaining:
        return {"status": "refused", "reason": f"Rs {amount} is not allowed; Rs {remaining} is left to refund"}
    paid = ledger.pay(order_id, amount, key)
    return {"status": "paid" if paid else "already_paid", "amount": amount, "order_id": order_id}


def as_text(result: dict) -> str:
    return json.dumps(result)
