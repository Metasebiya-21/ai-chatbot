"""Made-up stores, products and orders. Replace with the shop company's own product list and order API."""

from __future__ import annotations

import json
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from bank_assistant.shop import Order, Product, Store


class DemoShop:
    today: date | None = None  # a fixed day for tests

    def __init__(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        stores = {k: Store(s["name"], Decimal(s["delivery"]), s["days"], s["pickup"]) for k, s in data["stores"].items()}
        self._products = [Product(p["id"], stores[p["store"]], p["kind"], p["name"], p["words"], p["about"], Decimal(p["price"]), p["stock"],
                                  Decimal(p["was"]) if "was" in p else None, tuple(p.get("for", ())), tuple(p.get("sizes", ())), tuple(p.get("colours", ())))
                          for p in data["products"]]
        self._orders, self._joined = data["orders"], data["joined"]

    def products(self) -> list[Product]:
        return self._products

    def orders(self, number: str) -> list[Order]:
        today, by_id = self.today or date.today(), {p.id: p for p in self._products}
        return [Order(o["number"], by_id[o["product"]], o["count"], o["status"], today - timedelta(o["days_ago"]),
                      today + timedelta(o["due_in"]) if o["due_in"] is not None else None, o["way"]) for o in self._orders.get(number, [])]

    def customers(self) -> list[dict[str, str]]:
        """Made-up customers to choose from in a shop of its own, where the login is the shop's."""
        return [{"id": n, "name": n, "about": f"{len(o)} orders"} for n, o in self._orders.items()]

    def joined(self, customer_id: str) -> str | None:
        """Which customer of the shop a bank customer is, once they have joined the two. In a real app the bank's side keeps this, never the shop."""
        return self._joined.get(customer_id)
