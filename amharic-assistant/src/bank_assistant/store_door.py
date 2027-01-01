"""The only way out to a store. Metasebiya's governing rule (2027-01-01): a store gets the order, the name, the phone number and the address. The
customer's balance and chat go to nobody.

Nothing is filtered out of a text here, because nothing of the chat comes in: hand_over takes the customer, the chosen products and the way they get
them, and builds a new message of fixed fields. Products, sizes and colours must be ones of the store's own list. Name, phone and address come from
what the customer entered in the app, never from the chat, and are refused if they look like anything else. There is no field for a note.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from bank_assistant.ports import Shop
from bank_assistant.shop import DELIVERY, PICKUP, Line, Order, Product

NAME = re.compile(r"[^\W\d_]+(?:[ ./'’-]+[^\W\d_]+){0,5}[.]?")
PHONE = re.compile(r"(?:\+251|0)[79]\d{8}")
MONEY = re.compile(r"ብር|ሳንቲም|ሂሳብ|ሒሳብ|ሐሳብ|birr|etb|balance|account|[$€£%]", re.I)
LONG_NUMBER = re.compile(r"(?:\d[\s,.-]?){5,}")  # no house number is that long; a balance or an account number is
ADDRESS = re.compile(r"[\w\s,፣./#()-]{5,100}")


class Refused(ValueError):
    """Something does not belong in a message to a store, so nothing is sent at all."""


@dataclass(frozen=True)
class Contact:
    """What the customer entered in the app for deliveries."""
    name: str
    phone: str
    address: str = ""


class StoreDoor:
    def __init__(self, store: Shop, placed: Callable[[str], list[str]], contact: Callable[[str], Contact | None]) -> None:
        """placed: the numbers of the orders a customer made in this app. contact: their delivery details. Both are kept on this side."""
        self._store, self._placed, self._contact = store, placed, contact

    def products(self) -> list[Product]:
        return [_clean(p) for p in self._store.products()]

    def orders(self, customer_id: str) -> list[Order]:
        """Each order is asked for by its own number, so the store is not told who asks."""
        found = [self._store.order(n) for n in self._placed(customer_id)]
        return [replace(o, product=_clean(o.product)) for o in found if o]

    def hand_over(self, customer_id: str, lines: list[Line], way: str) -> dict[str, Any]:
        """The whole message that a store would get for an order. This release sends it nowhere."""
        contact, listed = self._contact(customer_id), {p.id: p for p in self._store.products()}
        if not contact or not NAME.fullmatch(contact.name) or MONEY.search(contact.name) or len(contact.name) > 60:
            raise Refused("name")
        if not PHONE.fullmatch(contact.phone):
            raise Refused("phone")
        if way not in (DELIVERY, PICKUP):
            raise Refused("way")
        if way == DELIVERY and (not ADDRESS.fullmatch(contact.address) or MONEY.search(contact.address) or LONG_NUMBER.search(contact.address)):
            raise Refused("address")
        if not lines or len({listed[x.product.id].store.name for x in lines if x.product.id in listed}) != 1:
            raise Refused("order")
        order = []
        for x in lines:
            p = listed.get(x.product.id)
            if not p or type(x.count) is not int or not 0 < x.count <= p.stock or x.size not in ("", *p.sizes) or x.colour not in ("", *p.colours):
                raise Refused("order")
            order.append({"product": p.id, "count": x.count, "size": x.size, "colour": x.colour})
        return {"order": order, "way": way, "name": contact.name, "phone": contact.phone, **({"address": contact.address} if way == DELIVERY else {})}


def _clean(p: Product) -> Product:
    """What comes in from a store: short, and without the marks that part one fact from the next for the model."""
    short = lambda text, most: " ".join(re.sub(r"[;|=<>{}\[\]\s]+", " ", text).split())[:most]
    return replace(p, name=short(p.name, 60), about=short(p.about, 160), words=short(p.words, 200))
