"""Made-up customers and accounts. Replace with the bank's real read-only balance API."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

from bank_assistant.adapters.demo_transactions import made_up
from bank_assistant.models import Account, Transaction
from bank_assistant.ports import BankUnavailable


class DemoBank:
    today: date | None = None  # a fixed day for tests

    def __init__(self, path: Path) -> None:
        self._customers = {c["id"]: c for c in json.loads(path.read_text(encoding="utf-8"))["customers"]}

    def customers(self) -> list[dict[str, str]]:
        return [{"id": c["id"], "name": c["name"], "about": c["about"]} for c in self._customers.values()]

    def accounts(self, customer_id: str) -> list[Account]:
        customer = self._customers[customer_id]
        if customer.get("system_down"):
            raise BankUnavailable("demo: the bank's system is switched off for this customer")
        return [Account(a["kind"], a["name"], a["number"], Decimal(a["available"]), a["currency"], a["status"])
                for a in customer["accounts"]]

    def transactions(self, customer_id: str) -> list[Transaction]:
        if self._customers[customer_id].get("system_down"):
            raise BankUnavailable("demo: the bank's system is switched off for this customer")
        main = next((a.available for a in self.accounts(customer_id) if a.status == "active"), Decimal(0))
        return made_up(customer_id, self.today or date.today(), main)
