"""Made-up stores, products and orders. Replace with the shop company's own product list and order API."""

from __future__ import annotations

import json
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from bank_assistant.shop import Order, Product, Store
from bank_assistant.store_door import Contact


class DemoShop:
    today: date | None = None  # a fixed day for tests

    def __init__(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        stores = {k: Store(s["name"], Decimal(s["delivery"]), s["days"], s["pickup"]) for k, s in data["stores"].items()}
        self._products = [Product(p["id"], stores[p["store"]], p["kind"], p["name"], p["words"], p["about"], Decimal(p["price"]), p["stock"],
                                  Decimal(p["was"]) if "was" in p else None, tuple(p.get("for", ())), tuple(p.get("sizes", ())), tuple(p.get("colours", ())))
                          for p in data["products"]]
        self._orders, self._people = {o["number"]: o for o in data["orders"]}, data["people"]

    def products(self) -> list[Product]:
        return self._products

    def order(self, number: str) -> Order | None:
        if not (o := self._orders.get(number)):
            return None
        today, by_id = self.today or date.today(), {p.id: p for p in self._products}
        return Order(o["number"], by_id[o["product"]], o["count"], o["status"], today - timedelta(o["days_ago"]),
                     today + timedelta(o["due_in"]) if o["due_in"] is not None else None, o["way"])

    # What follows is no part of a store: the app keeps it. It is here only because both are made up in one file.

    def customers(self) -> list[dict[str, str]]:
        """To choose from in a shop of its own, where the login is the shop's."""
        return [{"id": k, "name": p["name"], "about": f"{len(p['orders'])} orders"} for k, p in self._people.items() if k.startswith("K-")]

    def placed(self, customer_id: str) -> list[str]:
        return self._people.get(customer_id, {}).get("orders", [])

    def contact(self, customer_id: str) -> Contact | None:
        p = self._people.get(customer_id)
        return Contact(p["name"], p["phone"], p["address"]) if p else None
