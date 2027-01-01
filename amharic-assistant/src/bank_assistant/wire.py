"""A reply as plain JSON, shared by the HTTP API and the browser demo."""

from __future__ import annotations

from typing import Any

from bank_assistant.models import Reply
from bank_assistant.replies import money
from bank_assistant.spending import TYPES, birr, said_day, title


def to_json(reply: Reply) -> dict[str, Any]:
    return {
        "kind": reply.kind.value,
        "text": reply.text,
        "accounts": [{"name": a.name, "number": a.masked, "balance": money(a.available, a.currency),
                      "status": a.status} for a in reply.accounts],
        "source": reply.source and {"title": reply.source.title, "version": reply.source.version},
        "options": [{"label": o.label, "say": o.say} for o in reply.options],
        **({"card": {"service": reply.card.service, "rows": [list(r) for r in reply.card.rows]}} if reply.card else {}),
        **({"transactions": [{"day": said_day(t.day), "party": title(t), "type": TYPES.get(t.kind, "") if t.party else "", "reason": t.reason if t.party else "", "side": t.side, "amount": birr(t.amount), "balance": birr(t.balance) if t.balance is not None and reply.balances else ""} for t in reply.transactions]}
           if reply.transactions else {}),
        **({"products": [{"name": p.name, "about": p.about, "store": p.store.name, "price": birr(p.price), "was": birr(p.was) if p.was else ""} for p in reply.products]} if reply.products else {}),
        "trace": reply.trace,
    }
