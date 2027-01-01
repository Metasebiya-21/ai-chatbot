"""The shop inside the assistant (ASSISTANT_SHOP=on, only together with ASSISTANT_UNDERSTAND).

    the short call says "shop" -> the model reads what to look up (adapters/shopper.py)
        -> code: each detail against the customer's own words, the look-up, the basket, every sum (shop.py)
        -> the model words the facts, and code checks numbers, prices and claims; or, on the way to a payment, a fixed sentence and a card

Chat, memory, feelings and the safety checks are the same as for the bank. The stores are other companies, so this file is the only
door between the two (see ports.Shop): the shop gets the customer's number at the shop when orders are asked for, and nothing else. It never
gets the bank's customer number, a balance, a message or a feeling. The bank's figures are read only for "can I afford it" and before a card,
and only the customer sees them. A card waits for a yes in the very next message only.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from decimal import Decimal

from bank_assistant import shop
from bank_assistant.adapters.shopper import Shopper
from bank_assistant.adapters.teller import details
from bank_assistant.amharic import fold, heard_dont, mask, stems
from bank_assistant.assistant import CLAIMS, NO, STOP, YES
from bank_assistant.models import Reply, ReplyKind, Session, Trace
from bank_assistant.ports import BankAccounts, BankUnavailable, Shop
from bank_assistant.replies import SAY_AGAIN

FAILED = (OSError, RuntimeError, KeyError, ValueError)
ORDER_IT = re.compile(r"(?:(?:አዎ|እሺ|በቃ)[\s፣]+)?(?:እዘዝ|እዘዘው|እዘዥው|ይታዘዝ|ግዛ|ግዛው|ግዢው|ይሰረዝ|ሰርዝ|ሰርዘው|ሰርዢው|ልክ ነው)(?:ልኝ)?")
# "Ordered", "bought", "paid": nothing here can do that.
DONE = re.compile(r"(?<!\w)(?:ታዝ[ዟዘ]\w*ል|አዝ[ዣዘዤ]\w*ለሁ|ገዝቼ\w*ለሁ|ገዛሁ\w*|ተገዝ[ቷተ]\w*ል|ተከፍ[ሏለ]\w*ል|ከፍዬ\w*ለሁ|ተሰር[ዟዘ]\w*ል|ሰር[ዤዣ]\w*ለሁ)(?!\w|\?)")
WITH_ORDERS = ("orders", "cancel order", "remove")  # the only requests that need the customer's orders
SUM = re.compile(r"(\d[\d,]*) ብር")


class Shopping:
    def __init__(self, goods: Shop, shopper: Shopper, talker, bank: BankAccounts | None, number_at_shop: Callable[[str], str | None]) -> None:
        """bank: read only, None in a shop of its own. number_at_shop: the customer's number at the shop, or None until they have joined the two themselves."""
        self._goods, self._shopper, self._talker, self._bank, self._number = goods, shopper, talker, bank, number_at_shop

    def warm_up(self) -> None:
        self._shopper.warm_up()

    def open(self, session: Session) -> str:
        """What the short call reads about the shop: that the customer was there just now, and what lies in the basket."""
        visit = session.shop
        if not visit or not any(m["content"].startswith("shop") for m in session.chat[-4:] if m["role"] == "assistant"):
            return ""
        return "shop" + (f", looking at: {', '.join(p.name for p in visit.shown)}" if visit.shown else "") + (f", basket: {', '.join(x.product.name for x in visit.basket.values())}" if visit.basket else "")

    def at_the_card(self, session: Session, text: str, trace: Trace) -> Reply | None:
        """Yes or no to the card that was just shown. Any other message closes the card; the basket stays."""
        visit = session.shop
        if not visit or not visit.card:
            return None
        card, visit.card = visit.card, ""
        bare = text.strip(" ።.!")
        yes = YES.fullmatch(bare) or ORDER_IT.fullmatch(bare) and (card == "cancel") == ("ሰር" in bare)
        if yes and not heard_dont(text):
            with trace.step("shop", card=card, asked="confirmed, nothing done"):
                if card == "buy":
                    visit.basket.clear()
                return Reply(ReplyKind.CHAT, shop.BOUGHT if card == "buy" else shop.UNBOUGHT)
        if NO.fullmatch(bare) or STOP.search(text):
            with trace.step("shop", card=card, asked="left"):
                return Reply(ReplyKind.CHAT, shop.LEFT_IT)
        return None

    def reply(self, session: Session, text: str, asked: str, trace: Trace, mood: str) -> Reply:
        """asked: the message with long numbers hidden."""
        visit = session.shop = session.shop or shop.Visit()
        with trace.step("read shop") as d:
            try:
                line = self._shopper.read(asked, visit)
            except FAILED:
                d["result"] = "unavailable"
                return Reply(ReplyKind.UNAVAILABLE, SAY_AGAIN)
            look = self._checked(line, asked, visit, " ".join(m["content"] for m in session.chat if m["role"] == "user"))
            d["line"], d["look"] = line, look.what
        visit.last = (asked, line)
        with trace.step("shop: look up") as d:
            rows = available = None
            if self._bank and look.what in ("afford", "buy"):
                try:
                    rows = self._bank.transactions(session.customer_id) if look.what == "afford" else None
                    available = next((a.available for a in self._bank.accounts(session.customer_id) if a.status == "active"), None)
                except BankUnavailable:
                    pass
            today = getattr(self._bank, "today", None) or date.today()
            number = self._number(session.customer_id) if look.what in WITH_ORDERS else None
            d["sent to the shop"] = "the customer's number there" if number else "nothing"
            if not number and look.what in ("orders", "cancel order"):
                visit.asked = ""
                return Reply(ReplyKind.CHAT, shop.NOT_JOINED)
            orders = [replace(o, product=_clean(o.product)) for o in self._goods.orders(number)] if number else []
            found = shop.look_up(look, visit, [_clean(p) for p in self._goods.products()], orders, today, rows, available, self._bank is not None)
            d["result"] = f"{len(found.facts)} facts, {len(found.products)} products"
        if look.what == "afford":
            session.figures = True
        if found.say:
            return Reply(ReplyKind.PREPARED if found.card else ReplyKind.CHAT, found.say, card=found.card)
        with trace.step("tell") as d:
            try:
                written = self._shopper.tell(asked, found.facts, mood)
                d["found"] = self._wrong(written, asked, found, visit)
            except FAILED:
                written, d["found"] = "", "failed"
            if d["found"]:
                d["refused"] = mask(written)
                written = re.sub(r" \([^)]*\)", "", "። ".join(found.facts[:4]) + "።")
        visit.asked = next(iter(re.findall(r"[^።!?\n]+[?？]", written)[-1:]), "").strip()
        return Reply(ReplyKind.CHAT, written, products=found.products)

    def _checked(self, line: str, text: str, visit: shop.Visit, earlier: str = "") -> shop.Look:
        """Every detail must be in the customer's own words. Amounts and counts are read by code."""
        said = details(line.replace("| cheapest", "| cheapest: yes"))
        before = visit.last[0] if visit.last else ""
        told = set(stems(f"{text} {before}"))
        # Only things that somebody named.
        items = [i for x in said.get("item", "").split(",") if (i := x.strip()) and all(any(w in t or t in w for t in told if len(t) > 1) for w in stems(i))]
        amounts = self._talker.amounts_in(f"{said.get('most', '')} ብር") & self._talker.amounts_in(f"{text} {before} ብር") if "most" in said else set()
        size = said.get("size", "")
        if size.isdigit() and not {int(size)} & self._said(f"{text} . {earlier}"):
            size = ""
        colour = said.get("colour", "")
        if said.get("what") == "cancel order" and not items and visit.last and details(visit.last[1]).get("what") == "orders":
            items = [details(visit.last[1]).get("item", "")]  # "cancel it", right after a question about one order
        return shop.Look(said.get("what", "find"), ", ".join(items), said.get("kind", ""), said.get("for", ""), Decimal(amounts.pop()) if len(amounts) == 1 else None,
                         int(said["count"]) if said.get("count", "0") != "0" else None, size, colour if fold(colour)[:2] in fold(text) else "",
                         tuple(int(n) for n in re.findall(r"\d", said.get("pick", ""))), "cheapest" in said, said.get("way", ""), text, "" if items or "pick" in said else said.get("maybe", ""))

    def _said(self, text: str) -> set[int]:
        """Every number in these words. Small ones in words are only read next to "birr"."""
        return self._talker.numbers(text) | {n for w in re.split(r"[\s፣።,.!?]+", text) if w for n in self._talker.amounts_in(f"{w} ብር")} | self._talker.amounts_in(text)

    def _wrong(self, reply: str, asked: str, found: shop.Found, visit: shop.Visit) -> str:
        """Why these words may not be shown, or ""."""
        if len(reply) < 2 or not re.search(r"[ሀ-ፚ]", reply):
            return "nothing written"
        if CLAIMS.search(reply):
            return "said that it is a person"
        if DONE.search(reply):
            return "said that something was bought, paid or cancelled"
        facts = " . ".join(found.facts)
        if self._said(reply) - self._said(f"{facts} . {asked}") - {1, 2, 3}:
            return "a number that is not in the facts"
        if set(map(_birr, SUM.findall(reply))) - set(map(_birr, SUM.findall(f"{facts} . {asked}"))) - {Decimal(n) for n in self._talker.amounts_in(asked)}:
            return "a number given as money that is none"
        return "a price that is another product's" if _swapped(reply, found) else ""


def _swapped(reply: str, found: shop.Found) -> bool:
    """Does a sum stand behind one product that only belongs to another one? Checked for the products of this answer."""
    own = {fold(p.name): {p.price, p.was, p.store.delivery} for p in found.products}
    text = fold(reply)
    others = {d for f in found.facts for d in map(_birr, SUM.findall(f))} - {v for p in found.products for v in (p.price, p.was)}
    places = sorted((m.start(), n) for n in own for m in re.finditer(re.escape(n), text))
    for m in SUM.finditer(text):
        name = next((n for at, n in reversed(places) if at < m.start()), None)
        # Only the first sum behind a name: what comes later may be a total or a difference.
        if name and not SUM.search(text[max(at for at, n in places if n == name and at < m.start()):m.start()]) and _birr(m[1]) not in own[name] | others:
            return True
    return False


def _clean(p: shop.Product) -> shop.Product:
    """The shop's texts come from outside: short, and without the marks that part one fact from the next for the model."""
    short = lambda text, most: " ".join(re.sub(r"[;|=<>{}\[\]\s]+", " ", text).split())[:most]
    return replace(p, name=short(p.name, 60), about=short(p.about, 160), words=short(p.words, 200))


def _birr(text: str) -> Decimal:
    return Decimal(text.replace(",", ""))
