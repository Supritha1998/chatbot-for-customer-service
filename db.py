"""SQLite 'shop' database, loaded from orders.csv + an audit log of every action the bot takes.

python db.py --reset   -> wipe and regenerate the demo data
"""
import csv
import sqlite3
import sys
from datetime import date, timedelta

DB_PATH = "shop.db"
CSV_PATH = "orders.csv"

def conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init_db(reset=False):
    with conn() as c:
        if reset:
            c.execute("DROP TABLE IF EXISTS orders")
            c.execute("DROP TABLE IF EXISTS events")
        c.execute("""CREATE TABLE IF NOT EXISTS orders(
            order_id TEXT PRIMARY KEY, customer TEXT, email TEXT, item TEXT, price INTEGER,
            status TEXT, order_date TEXT, eta_days INTEGER)""")
        c.execute("""CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT, action TEXT, ts TEXT DEFAULT CURRENT_TIMESTAMP)""")
        if c.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0:
            _seed(c)


def _seed(c):
    """Load the demo orders from orders.csv (edit that file to change the demo data)."""
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            order_date = str(date.today() - timedelta(days=int(r["days_ago"])))
            eta = int(r["eta_days"]) if r["eta_days"] else None
            c.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?)",
                      (r["order_id"], r["customer"], r["email"], r["item"], int(r["price"]),
                       r["status"], order_date, eta))


def get_order(oid):
    with conn() as c:
        row = c.execute("SELECT * FROM orders WHERE order_id=?", (oid,)).fetchone()
    return dict(row) if row else None


def set_status(oid, status, action):
    with conn() as c:
        c.execute("UPDATE orders SET status=? WHERE order_id=?", (status, oid))
        c.execute("INSERT INTO events(order_id, action) VALUES (?,?)", (oid, action))


def sample_orders(limit=10):
    with conn() as c:
        rows = c.execute("SELECT order_id, email, item, status FROM orders ORDER BY order_id LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def churn_risk(email):
    """Heuristic stand-in (0-1). REPLACE with your churn model's predict_proba for this customer."""
    with conn() as c:
        cancels = c.execute("""SELECT COUNT(*) FROM events e JOIN orders o ON o.order_id=e.order_id
                               WHERE o.email=? AND e.action IN ('cancelled','refund')""", (email,)).fetchone()[0]
        spend = c.execute("SELECT COALESCE(SUM(price),0) FROM orders WHERE email=?", (email,)).fetchone()[0]
    return round(min(1.0, 0.25 + 0.3 * cancels + spend / 40000), 2)


if __name__ == "__main__":
    init_db(reset="--reset" in sys.argv)
    print("Database ready:", DB_PATH)
