"""
schema_card.py: what the model is told about the data: columns, types, a few rows, and the
BUSINESS RULES.

The model never sees the whole table (5,000 rows would not fit, and should not leave the
sandbox). It sees enough to write correct code.

The business rules matter more than the columns. "Revenue" sounds obvious, but a model that
does not know that returned and cancelled orders are not revenue writes df["amount"].sum():
valid code, a confident number, and wrong by about 10%. The golden set measures exactly that.
"""
from pathlib import Path

import pandas as pd

COLUMNS = {
    "order_id": "text, unique, e.g. ORD-200001",
    "order_date": "date (datetime64), 2026-06-01 to 2026-11-30",
    "customer_id": "text code, e.g. C1042 (no names: there is no personal data)",
    "city": "text, 12 Indian cities",
    "category": "text: Electronics, Fashion, Home & Kitchen, Beauty, Books, Grocery",
    "item": "text, product name",
    "quantity": "int, units in the order",
    "unit_price": "int, rupees per unit before discount",
    "discount_pct": "int, 0-40",
    "amount": "int, rupees the customer paid = quantity * unit_price * (100 - discount_pct) / 100, rounded",
    "payment_method": "text: UPI, Card, COD, NetBanking, EMI",
    "status": "text: delivered, returned, cancelled",
    "refund_amount": "int, rupees refunded (= amount for returned orders, else 0)",
    "rating": "float 1-5, EMPTY (NaN) if the customer gave no rating; only delivered orders have ratings",
    "delivery_days": "float, days from order to delivery; EMPTY (NaN) for cancelled orders",
}

BUSINESS_RULES = """\
- Revenue = sum of `amount` of DELIVERED orders only. Returned and cancelled orders are not revenue.
- Number of orders = rows, unless the question says delivered/returned/cancelled.
- Return rate = returned orders / (delivered + returned orders). Cancelled orders are not counted.
- Average order value (AOV) = revenue / number of delivered orders.
- Average rating: ignore empty ratings (pandas mean() already does).
- Months are calendar months of `order_date`. "Festival period" = 1 to 15 November 2026."""


def load(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["order_date"])


def schema_card(path: str | Path, sample_rows: int = 3) -> str:
    frame = load(path)
    sample = frame.head(sample_rows).to_string(index=False)
    columns = "\n".join(f"  {name:<15} {meaning}" for name, meaning in COLUMNS.items())
    return (f"DATAFRAME `df`: ShopEasy orders, {len(frame)} rows, one row per order.\n\n"
            f"COLUMNS:\n{columns}\n\nBUSINESS RULES:\n{BUSINESS_RULES}\n\n"
            f"FIRST {sample_rows} ROWS:\n{sample}")
