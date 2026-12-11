"""
generate.py: makes dataset/orders.csv, ShopEasy's orders from June to November 2026.

The data is invented, and SEEDED: the same seed always gives the same file, so every golden
question has one known right answer (tests/test_dataset.py checks the file's hash).

Columns (the schema card in agent/schema_card.py explains them to the model):
    order_id, order_date, customer_id, city, category, item, quantity, unit_price,
    discount_pct, amount, payment_method, status, refund_amount, rating, delivery_days

There is no personal data: customer_id is a code, no names, phones or addresses.

Some patterns are put in on purpose, so the questions have interesting answers:
    - Electronics sells most by amount; Fashion most by number of orders
    - Fashion has the most returns (sizes); returns are not revenue
    - November has a festival (Diwali) peak; delivery is slower in that month
    - COD is more common in smaller cities and is returned more often
"""
import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PATH = HERE / "orders.csv"
SEED = 2026

CITIES = {   # city: (weight, is_metro)
    "Mumbai": (14, True), "Delhi": (14, True), "Bengaluru": (12, True), "Hyderabad": (9, True),
    "Chennai": (8, True), "Pune": (8, True), "Kolkata": (7, True), "Jaipur": (8, False),
    "Lucknow": (6, False), "Ahmedabad": (7, False), "Indore": (4, False), "Patna": (3, False),
}
CATALOG = {   # category: [(item, price)], order weight, return rate
    "Electronics": ([("Bluetooth earbuds", 1499), ("Smartwatch", 3999), ("Power bank", 1199),
                     ("Android phone", 15999), ("Laptop", 52999), ("LED TV 43 inch", 27999)], 18, 0.06),
    "Fashion": ([("Cotton kurta", 799), ("Jeans", 1299), ("Running shoes", 2499), ("Saree", 1899),
                 ("T-shirt pack", 699)], 30, 0.18),
    "Home & Kitchen": ([("Pressure cooker", 1899), ("Mixer grinder", 3299), ("Bedsheet set", 999),
                        ("Steel water bottle", 449), ("Study table lamp", 1299)], 20, 0.05),
    "Beauty": ([("Face wash", 299), ("Hair oil", 249), ("Perfume", 1199), ("Sunscreen", 449)], 14, 0.04),
    "Books": ([("Exam guide", 499), ("Novel", 349), ("Cookbook", 599)], 10, 0.02),
    "Grocery": ([("Basmati rice 5 kg", 699), ("Dry fruits 1 kg", 1299), ("Tea 1 kg", 549)], 8, 0.01),
}
PAYMENTS = ["UPI", "Card", "COD", "NetBanking", "EMI"]
START, END = date(2026, 6, 1), date(2026, 11, 30)
FESTIVAL = (date(2026, 11, 1), date(2026, 11, 15))      # Diwali 2026 is on 8 November


def generate(rows: int = 5000, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    days = [START + timedelta(days=i) for i in range((END - START).days + 1)]
    day_weights = [3.0 if FESTIVAL[0] <= d <= FESTIVAL[1] else 1.4 if d.month == 10 else 1.0 for d in days]
    cities, city_weights = list(CITIES), [w for w, _ in CITIES.values()]
    categories, category_weights = list(CATALOG), [CATALOG[c][1] for c in CATALOG]
    orders = []
    for number, day in enumerate(sorted(rng.choices(days, weights=day_weights, k=rows)), start=1):
        city = rng.choices(cities, weights=city_weights)[0]
        metro = CITIES[city][1]
        category = rng.choices(categories, weights=category_weights)[0]
        items, _, return_rate = CATALOG[category]
        item, price = rng.choice(items)
        quantity = 1 if price > 5000 else rng.choices([1, 2, 3], weights=[75, 20, 5])[0]
        discount = rng.choice([0, 0, 0, 5, 10, 15, 20] + ([30, 40] if FESTIVAL[0] <= day <= FESTIVAL[1] else []))
        amount = round(quantity * price * (100 - discount) / 100)
        payment_weights = [40, 25, 30 if not metro else 12, 10, 8 if price > 10000 else 1]
        payment = rng.choices(PAYMENTS, weights=payment_weights)[0]
        returned_chance = return_rate * (1.8 if payment == "COD" else 1.0)
        status = ("cancelled" if rng.random() < 0.04 else "returned" if rng.random() < returned_chance else "delivered")
        delivery = None if status == "cancelled" else rng.randint(1, 4) + (0 if metro else 2) + (
            2 if day.month == 11 and day <= FESTIVAL[1] else 0)
        rating = rng.choices([1, 2, 3, 4, 5], weights=[4, 6, 15, 40, 35])[0] if status == "delivered" \
            and rng.random() < 0.6 else None
        orders.append({
            "order_id": f"ORD-{200000 + number}", "order_date": day.isoformat(),
            "customer_id": f"C{rng.randint(1000, 2999)}", "city": city, "category": category, "item": item,
            "quantity": quantity, "unit_price": price, "discount_pct": discount, "amount": amount,
            "payment_method": payment, "status": status,
            "refund_amount": amount if status == "returned" else 0,
            "rating": "" if rating is None else rating, "delivery_days": "" if delivery is None else delivery,
        })
    return orders


def write(path: Path = DEFAULT_PATH, rows: int = 5000, seed: int = SEED) -> Path:
    orders = generate(rows, seed)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(orders[0]))
        writer.writeheader()
        writer.writerows(orders)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--out", default=str(DEFAULT_PATH))
    options = parser.parse_args()
    print(f"wrote {write(Path(options.out), options.rows)}")
