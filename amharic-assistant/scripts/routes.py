"""Training data for the router: INJONGO's Amharic requests, relabelled with this assistant's routes."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INJONGO = ROOT / "data" / "injongo"  # filled by scripts/get_data.sh

ROUTES = {
    "balance": "balance",
    "interest_rate": "question", "exchange_rate": "question", "pin_change": "question",
    "transfer": "transfer", "freeze_account": "card",
    "spending_history": "spending", "transactions": "spending",
    "pay_bill": "bill", "bill_balance": "bill", "min_payment": "bill",
}


def load(split: str) -> list[tuple[str, str]]:
    """(text, route) pairs. The hand-written extras join the training split only."""
    rows = [json.loads(line) for line in (INJONGO / f"amh_{split}.jsonl").open(encoding="utf-8")]
    data = [(r["text"], ROUTES.get(r["intent"], "other")) for r in rows]
    if split == "train":
        extra = json.loads((ROOT / "data" / "router_extra.json").read_text(encoding="utf-8"))
        data += [(t, route) for route, texts in extra.items() if route != "note" for t in texts]
    return data
