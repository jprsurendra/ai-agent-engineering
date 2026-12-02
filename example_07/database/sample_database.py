"""
sample_database.py: builds a small SQLite shop database to ask questions about.

Tables the assistant MAY use (ALLOWED_TABLES):
    customers    (customer_id, name, city, joined_on)
    products     (product_id, name, category, price)
    orders       (order_id, customer_id, order_date, status)
    order_items  (order_id, product_id, quantity, unit_price)

Table the assistant must NEVER see:
    staff_salaries  (staff_id, name, monthly_salary)   <- private HR data

Order dates are spread over the last 120 days, so questions such as
"revenue last month" always have data, whatever day you run it.
The data is random but SEEDED, so every run builds exactly the same rows.
"""
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

DATABASE_PATH = Path(__file__).parent / "shop.db"

ALLOWED_TABLES = ("customers", "products", "orders", "order_items")

CITIES = ["Jaipur", "Delhi", "Mumbai", "Pune", "Bengaluru", "Ahmedabad"]
FIRST_NAMES = ["Aarav", "Diya", "Kabir", "Meera", "Rohan", "Ananya", "Vikram", "Isha", "Arjun", "Priya",
               "Rahul", "Sneha", "Karan", "Pooja", "Aditya", "Neha", "Siddharth", "Kavya", "Manish", "Ritu"]
LAST_NAMES = ["Sharma", "Verma", "Gupta", "Mehta", "Singh", "Joshi", "Agarwal", "Rathore", "Iyer", "Patel"]
PRODUCTS = [
    ("Bluetooth Headphones", "Electronics", 1499), ("USB-C Charger", "Electronics", 799),
    ("Wireless Mouse", "Electronics", 599), ("Cotton Bedsheet Set", "Home", 899),
    ("Steel Water Bottle", "Home", 349), ("Non-stick Frying Pan", "Kitchen", 1199),
    ("Pressure Cooker 5L", "Kitchen", 2299), ("Yoga Mat", "Fitness", 699),
    ("Dumbbell Pair 5kg", "Fitness", 1599), ("Office Chair", "Furniture", 7499),
    ("Study Table", "Furniture", 5499), ("LED Desk Lamp", "Home", 999),
]
ORDER_STATUSES = ["delivered"] * 7 + ["shipped", "cancelled", "returned"]


def create_sample_database(path: Path = DATABASE_PATH, today: date | None = None) -> Path:
    """(Re)create the database file with the same seeded data every time."""
    today = today or date.today()
    path = Path(path)
    if path.exists():
        path.unlink()
    rng = random.Random(42)  # fixed seed: same "random" data on every run

    connection = sqlite3.connect(path)
    with connection:  # commits at the end of the block
        connection.executescript("""
            CREATE TABLE customers (
                customer_id INTEGER PRIMARY KEY,
                name        TEXT NOT NULL,
                city        TEXT NOT NULL,
                joined_on   TEXT NOT NULL            -- YYYY-MM-DD
            );
            CREATE TABLE products (
                product_id  INTEGER PRIMARY KEY,
                name        TEXT NOT NULL,
                category    TEXT NOT NULL,
                price       REAL NOT NULL            -- rupees (real systems store paise as INTEGER;
                                                     --  REAL keeps this example simple)
            );
            CREATE TABLE orders (
                order_id    INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
                order_date  TEXT NOT NULL,           -- YYYY-MM-DD
                status      TEXT NOT NULL            -- delivered, shipped, cancelled, returned
            );
            CREATE TABLE order_items (
                order_id    INTEGER NOT NULL REFERENCES orders(order_id),
                product_id  INTEGER NOT NULL REFERENCES products(product_id),
                quantity    INTEGER NOT NULL,
                unit_price  REAL NOT NULL            -- price paid per unit, rupees
            );
            CREATE TABLE staff_salaries (            -- PRIVATE: never shown to the assistant
                staff_id       INTEGER PRIMARY KEY,
                name           TEXT NOT NULL,
                monthly_salary REAL NOT NULL
            );
        """)

        customers = []
        for customer_id in range(1, 21):
            name = f"{FIRST_NAMES[customer_id - 1]} {rng.choice(LAST_NAMES)}"
            joined = today - timedelta(days=rng.randint(150, 700))
            customers.append((customer_id, name, rng.choice(CITIES), joined.isoformat()))
        connection.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", customers)

        connection.executemany(
            "INSERT INTO products VALUES (?, ?, ?, ?)",
            [(product_id, *product) for product_id, product in enumerate(PRODUCTS, start=1)],
        )

        for order_id in range(1, 121):
            order_date = today - timedelta(days=rng.randint(0, 120))
            connection.execute("INSERT INTO orders VALUES (?, ?, ?, ?)",
                               (order_id, rng.randint(1, 20), order_date.isoformat(), rng.choice(ORDER_STATUSES)))
            for product_id in rng.sample(range(1, len(PRODUCTS) + 1), rng.randint(1, 3)):
                price = PRODUCTS[product_id - 1][2]
                connection.execute("INSERT INTO order_items VALUES (?, ?, ?, ?)",
                                   (order_id, product_id, rng.randint(1, 4), price))

        connection.executemany("INSERT INTO staff_salaries VALUES (?, ?, ?)",
                               [(1, "Store Manager", 85000), (2, "Support Lead", 52000), (3, "Packer", 21000)])
    connection.close()
    return path
