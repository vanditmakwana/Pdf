"""Creates a demo SQLite database with sample sales data.
Run once:  python create_demo_db.py
Replace this with your own DB whenever you're ready.
"""
import sqlite3
from pathlib import Path

DB = Path(__file__).parent / "sales.db"
if DB.exists():
    DB.unlink()

con = sqlite3.connect(DB)
cur = con.cursor()

cur.executescript("""
CREATE TABLE products (
    product_id   INTEGER PRIMARY KEY,
    name         TEXT NOT NULL,
    category     TEXT NOT NULL,
    price        REAL NOT NULL
);

CREATE TABLE customers (
    customer_id  INTEGER PRIMARY KEY,
    name         TEXT NOT NULL,
    city         TEXT NOT NULL
);

CREATE TABLE sales (
    sale_id      INTEGER PRIMARY KEY,
    product_id   INTEGER NOT NULL REFERENCES products(product_id),
    customer_id  INTEGER NOT NULL REFERENCES customers(customer_id),
    quantity     INTEGER NOT NULL,
    sale_date    TEXT NOT NULL
);
""")

products = [
    (1, "iPhone 15",        "Electronics", 79999),
    (2, "Samsung Galaxy",   "Electronics", 65999),
    (3, "MacBook Air",      "Electronics", 114999),
    (4, "Nike Air Max",     "Footwear",     8999),
    (5, "Adidas Ultraboost","Footwear",    12999),
    (6, "Levi's Jeans",     "Clothing",     3499),
    (7, "Sony Headphones",  "Electronics", 14999),
    (8, "Coffee Mug",       "Home",          499),
]
customers = [
    (1, "Ravi Kumar",  "Mumbai"),
    (2, "Priya Singh", "Delhi"),
    (3, "Amit Patel",  "Ahmedabad"),
    (4, "Sneha Rao",   "Bangalore"),
]
sales = [
    (1, 1, 1, 2, "2026-01-05"),
    (2, 1, 2, 1, "2026-01-12"),
    (3, 1, 3, 3, "2026-02-02"),
    (4, 2, 4, 1, "2026-02-15"),
    (5, 3, 1, 1, "2026-03-01"),
    (6, 4, 2, 4, "2026-03-10"),
    (7, 5, 3, 2, "2026-03-18"),
    (8, 6, 4, 5, "2026-04-01"),
    (9, 7, 1, 3, "2026-04-10"),
    (10, 7, 2, 2, "2026-04-22"),
    (11, 8, 3, 10, "2026-05-01"),
    (12, 1, 4, 2, "2026-05-08"),
    (13, 4, 1, 3, "2026-05-15"),
    (14, 7, 4, 1, "2026-05-20"),
]

cur.executemany("INSERT INTO products  VALUES (?,?,?,?)",   products)
cur.executemany("INSERT INTO customers VALUES (?,?,?)",     customers)
cur.executemany("INSERT INTO sales     VALUES (?,?,?,?,?)", sales)
con.commit()
con.close()

print(f"Created {DB} with {len(products)} products, {len(customers)} customers, {len(sales)} sales.")
