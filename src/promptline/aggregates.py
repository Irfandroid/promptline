from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from .spec import ROOT

SALES_DIR = ROOT / "data" / "sales"
STOCK_PATH = ROOT / "data" / "stock.csv"


def load_sales(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_stock(path: Path = STOCK_PATH) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def latest_sales_path(directory: Path = SALES_DIR) -> Path:
    paths = sorted(directory.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"no sales files in {directory}")
    return paths[-1]


def summarize(rows: list[dict], outlet: str, date: str | None = None) -> dict:
    selected = [row for row in rows if outlet in ("all", row["outlet"])]
    if date:
        selected = [row for row in selected if row["date"] == date]
    paid = [row for row in selected if row["status"] == "paid"]
    voided = [row for row in selected if row["status"] == "void"]

    revenue_by_item: Counter[str] = Counter()
    qty_by_item: Counter[str] = Counter()
    order_ids = set()
    total_sales = 0
    discount_total = 0
    units = 0

    for row in paid:
        quantity = int(row["qty"])
        line_total = quantity * int(row["price"]) - int(row["discount"])
        total_sales += line_total
        discount_total += int(row["discount"])
        units += quantity
        order_ids.add(row["order_id"])
        revenue_by_item[row["item"]] += line_total
        qty_by_item[row["item"]] += quantity

    top_items = [
        {"item": item, "qty": qty_by_item[item], "revenue": revenue}
        for item, revenue in revenue_by_item.most_common(3)
    ]

    low_stock = []
    for row in load_stock():
        if outlet in ("all", row["outlet"]) and int(row["on_hand"]) <= int(row["reorder_level"]):
            low_stock.append(
                {
                    "outlet": row["outlet"],
                    "item": row["item"],
                    "on_hand": int(row["on_hand"]),
                    "reorder_level": int(row["reorder_level"]),
                }
            )

    orders = len(order_ids)
    return {
        "outlet": "Semua outlet" if outlet == "all" else outlet,
        "date": date or sorted({row["date"] for row in selected})[-1] if selected else date,
        "sales_total": total_sales,
        "orders": orders,
        "avg_ticket": round(total_sales / orders) if orders else 0,
        "units": units,
        "discount_total": discount_total,
        "void_orders": len(voided),
        "top_items": top_items,
        "low_stock": low_stock[:5],
    }
