"""The shop's side of the assistant: what it looks up, adds up and may prepare. No model in here.

The model reads a message into a Look (adapters/shopper.py); this code finds the products, does every sum and keeps the basket;
the model then words the facts. Buying and cancelling an order end at a card that waits for the customer's own yes.
Whether something can be afforded is worked out with the same code as a budget (planning.py), from the bank's own figures.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal

from bank_assistant import planning
from bank_assistant.amharic import fold, stems
from bank_assistant.models import Card, Transaction
from bank_assistant.spending import birr, said_day

# English name for the model -> Amharic for the customer.
KINDS = {"phone": "ስልኮች", "electronics": "ኤሌክትሮኒክስ", "clothes": "ልብሶች", "shoes": "ጫማዎች", "bags": "ቦርሳዎች", "beauty": "የውበት ዕቃዎች", "kitchen": "የወጥ ቤት ዕቃዎች",
         "home": "የቤት ዕቃዎች", "baby": "የሕፃን ዕቃዎች", "books": "መጻሕፍትና ደብተር", "food": "የምግብ ዕቃዎች", "sport": "የስፖርት ዕቃዎች", "gifts": "ስጦታዎች"}
WHATS = ("find", "details", "compare", "afford", "add", "remove", "basket", "buy", "orders", "cancel order")
WHOM = ("woman", "man", "girl", "boy", "baby")
GIFTS = ("gifts", "beauty", "bags", "clothes", "kitchen", "books", "baby", "sport")  # where to look when somebody wants a present and names no thing
STATUS = {"waiting": "ሱቁ ገና አላረጋገጠም", "confirmed": "ሱቁ አረጋግጧል፣ ገና አልወጣም", "on the way": "መንገድ ላይ ነው", "delivered": "ደርሷል"}
DELIVERY, PICKUP = "delivery", "pickup"
SHOWN = 3  # products in one answer: more cannot be listened to


@dataclass(frozen=True)
class Store:
    name: str
    delivery: Decimal
    days: int
    pickup: str


@dataclass(frozen=True)
class Product:
    id: str
    store: Store
    kind: str
    name: str
    words: str  # other words people use for it
    about: str
    price: Decimal
    stock: int
    was: Decimal | None = None
    whom: tuple[str, ...] = ()
    sizes: tuple[str, ...] = ()
    colours: tuple[str, ...] = ()


@dataclass(frozen=True)
class Order:
    number: str
    product: Product
    count: int
    status: str  # a key of STATUS
    day: date
    due: date | None
    way: str


@dataclass(frozen=True)
class Look:
    """What one message asks of the shop, after code has checked every detail against the customer's words."""
    what: str
    item: str = ""
    kind: str = ""
    whom: str = ""
    most: Decimal | None = None
    count: int | None = None
    size: str = ""
    colour: str = ""
    picks: tuple[int, ...] = ()  # places in the list shown last, from 1
    cheapest: bool = False
    way: str = ""
    said: str = ""  # the whole message: between things that fit equally well, its words decide
    maybe: str = ""  # nobody named these: what the model thinks would help with the need they told


@dataclass
class Line:
    product: Product
    count: int = 1
    size: str = ""
    colour: str = ""

    @property
    def sum(self) -> Decimal:
        return self.product.price * self.count


@dataclass
class Visit:
    """What this chat knows about the shop."""
    shown: list[Product] = field(default_factory=list)
    basket: dict[str, Line] = field(default_factory=dict)
    focus: Product | None = None  # the one thing that the last messages were about: "buy it"
    way: str = ""
    asked: str = ""  # the question that the shop asked last
    last: tuple[str, str] | None = None  # the last message about the shop and how it was read
    paying: list[Line] = field(default_factory=list)  # what the card is about
    card: str = ""  # "buy" or "cancel": waits for a yes in the very next message, and for no other

    def seen(self) -> str:
        """What the model reads before the next message."""
        parts = ["Shown: " + "; ".join(f"{i} = {p.name}, {birr(p.price)}, {p.about}" for i, p in enumerate(self.shown, 1))] if self.shown else []
        parts += ["Basket: " + "; ".join(f"{x.product.name} x{x.count}" for x in self.basket.values())] if self.basket else []
        return "\n".join(parts)


@dataclass(frozen=True)
class Found:
    facts: tuple[str, ...]
    products: tuple[Product, ...] = ()
    say: str = ""  # a fixed sentence instead of the model's words: every step towards a payment
    card: Card | None = None


def product_line(p: Product) -> str:
    """One product as the model reads it."""
    parts = [f"{p.name}፦ {birr(p.price)}" + (f" (በፊት {birr(p.was)} ነበር)" if p.was else ""), p.about]
    parts += [f"ቁጥር {'፣ '.join(p.sizes)}"] if p.sizes else []
    parts += [f"ቀለም {'፣ '.join(p.colours)}"] if p.colours else []
    return "፣ ".join([*parts, *([] if p.stock else ["አልቋል"])])


def _score(p: Product, words: list[str]) -> int:
    """How many of the wanted words this product has. The name counts twice."""
    name, more = set(stems(p.name)), set(stems(p.words))
    return sum(2 if w in name else 1 if w in more else 0 for w in words)


def search(products: list[Product], look: Look) -> tuple[list[Product], str]:
    """The products that fit, best first, and what is missing when nothing fits exactly."""
    if "," in look.item:  # several things: the best of each
        each = [search(products, replace(look, item=i.strip())) for i in look.item.split(",")]
        return list({p.id: p for found, _ in each for p in found[:max(1, SHOWN // len(each))]}.values()), "፤ ".join(m for _, m in each if m)
    words, here = stems(look.item), products
    if words:
        scored = [(p, _score(p, words)) for p in here]
        best = max((s for _, s in scored), default=0)
        here = [p for p, s in sorted(scored, key=lambda x: (-x[1], -_score(x[0], stems(look.said)))) if s and s * 2 >= best]
        if not here:
            near = [p.name for p in products if p.kind == look.kind and p.stock]
            return [], f"«{look.item}» በሱቁ ውስጥ አልተገኘም" + (f"; {KINDS[look.kind]} ውስጥ ያሉት፦ {'፣ '.join(near)}" if near else "")
    missing = ""
    if look.kind and look.kind != "gifts" and not words:
        here = [p for p in products if p.kind == look.kind]
    elif not words and (look.whom or look.kind == "gifts"):
        here = [p for k in GIFTS for p in products if p.kind == k]
    if look.whom:
        here = sorted((p for p in here if look.whom in p.whom), key=lambda p: len(p.whom)) or [p for p in here if not p.whom]
    if look.colour:
        here = [p for p in here if any(c[:2] == fold(look.colour)[:2] for c in map(fold, p.colours))] or here
    if here and not any(p.stock for p in here):
        return here[:SHOWN], "አልቋል፣ መቼ እንደሚመጣ አይታወቅም"
    here = [p for p in here if p.stock]
    if look.most is not None and here:
        within = [p for p in here if p.price <= look.most]
        if not within:
            low = min(here, key=lambda p: p.price)
            return [low], f"እስከ {birr(look.most)} የሚሆን አልተገኘም፤ ርካሹ በ{birr(low.price - look.most)} ይበልጣል"
        here = within
    if look.cheapest:
        here = sorted(here, key=lambda p: p.price)
    elif not words and look.kind in ("", "gifts"):  # a present: one of each kind, so that there is a choice
        here = list({p.kind: p for p in reversed(here)}.values())[::-1]
    return here, missing


def chosen(visit: Visit, products: list[Product], look: Look) -> list[Product]:
    """Which product a message means: one from the list, one named, or the only one in question."""
    if look.picks:
        return [visit.shown[i - 1] for i in look.picks if 0 < i <= len(visit.shown)]
    if "," in look.item:
        return [p for i in look.item.split(",") for p in chosen(visit, products, replace(look, item=i.strip()))[:1]]
    if look.item:
        words = stems(look.item)
        seen = [p for p in visit.shown if _score(p, words)]
        found = seen or search(products, Look("find", look.item, look.kind, look.whom))[0]
        if found:
            score = lambda p: (_score(p, words), _score(p, stems(look.said)))
            return [p for p in found if score(p) == max(map(score, found))]
        return []
    if look.what == "buy" and visit.basket:
        return [x.product for x in visit.basket.values()]
    return [visit.focus] if visit.focus else list(visit.shown[:1]) if len(visit.shown) == 1 else []


def look_up(look: Look, visit: Visit, products: list[Product], orders: list[Order], today: date,
            rows: list[Transaction] | None = None, available: Decimal | None = None, bank: bool = True) -> Found:
    """bank: False in a shop of its own, where no account can be seen."""
    visit.asked, visit.card = "", ""
    visit.way = look.way or visit.way
    if look.what in ("orders", "cancel order"):
        return _orders(look, visit, orders)
    if look.what == "basket":
        return _basket(visit)
    if look.what == "remove" and not any(_score(x.product, stems(look.item)) for x in visit.basket.values()) and any(_score(o.product, stems(look.item)) for o in orders):
        return _orders(replace(look, what="cancel order"), visit, orders)  # not in the basket, but ordered
    if look.what == "remove":
        gone = [x for x in visit.basket.values() if look.item and _score(x.product, stems(look.item))] or (
            [] if look.item else [visit.basket[p.id] for p in chosen(visit, products, look) if p.id in visit.basket] or (list(visit.basket.values()) if len(visit.basket) == 1 else []))
        for x in gone:
            del visit.basket[x.product.id]
        told = f"ከጋሪው ወጥቷል፦ {'፣ '.join(x.product.name for x in gone)}" if gone else "ከጋሪው የትኛው እንዲወጣ እንደተፈለገ ግልጽ አይደለም"
        return Found((told, *_basket(visit).facts))
    if look.what == "find" and not look.picks:
        return _find(look, visit, products)
    wanted = chosen(visit, products, look)
    if len(wanted) == 1:
        visit.focus = wanted[0]
    if look.what == "compare":
        wanted = wanted if len(wanted) > 1 else visit.shown
        return _compare(wanted[:SHOWN]) if len(wanted) > 1 else _find(look, visit, products)
    if look.what in ("add", "buy") and not wanted and not look.item:
        wanted = [] if look.what == "add" and not (look.count and visit.basket) else [x.product for x in visit.basket.values()]
        if look.what == "add":
            wanted = wanted[-1:]  # "make it two"
    if not wanted:
        if look.item or look.kind or not visit.shown:
            return _find(look, visit, products)
        return Found(("የትኛው ዕቃ እንደሆነ ግልጽ አይደለም", *map(product_line, visit.shown)))
    if look.what in ("details", "find"):
        visit.shown = wanted[:SHOWN] if not look.picks else visit.shown
        facts = [product_line(p) for p in wanted[:SHOWN]]
        return Found((*facts, *_ways(wanted[0])), tuple(wanted[:SHOWN]))
    if len(wanted) > 1 and not look.picks and "," not in look.item and not (look.what == "buy" and all(p.id in visit.basket for p in wanted)):
        visit.shown = wanted[:SHOWN]
        return Found(("ከእነዚህ የትኛው እንደሆነ መጠየቅ አለበት", *map(product_line, visit.shown)), tuple(visit.shown))
    if look.what == "afford":
        return _afford(look, visit, wanted, rows or [], available, today, bank)
    for p in wanted:
        if not p.stock:
            return Found((f"{p.name} አልቋል፣ መቼ እንደሚመጣ አይታወቅም",))
        x = visit.basket.get(p.id) or Line(p)
        x.count = look.count or x.count
        x.size = next((s for s in p.sizes if s == look.size.upper()), x.size)
        x.colour = next((c for c in p.colours if look.colour and fold(c)[:2] == fold(look.colour)[:2]), x.colour)
        if x.count > p.stock:
            return Found((f"{p.name} ያለው ብዛት {p.stock} ብቻ ነው",))
        visit.basket[p.id] = x
    if look.what == "add":
        return Found((f"ወደ ጋሪው ገብቷል፦ {'፣ '.join(p.name for p in wanted)}", *_basket(visit).facts, "ገና ምንም አልተገዛም"))
    return _checkout(visit, wanted[0].store, available, bank)


def _find(look: Look, visit: Visit, products: list[Product]) -> Found:
    if not (look.item or look.maybe or look.kind or look.whom or look.most or look.colour or look.cheapest):  # only looking around
        less = [p for p in products if p.was and p.stock][:SHOWN]
        visit.shown = less
        return Found((f"በሱቁ ያሉት ዓይነቶች፦ {'፣ '.join(KINDS.values())}", "አሁን ዋጋቸው የቀነሰ፦", *map(product_line, less)), tuple(less))
    here = []
    if look.maybe and not look.item:
        here, missing = search(products, replace(look, item=look.maybe, kind=""))
        missing = "" if here else missing
    if not here:
        here, missing = search(products, look)
    visit.shown, visit.focus = here[:SHOWN] or visit.shown, None
    if not here:
        return Found((*(missing.split("; ") if missing else ["የሚስማማ ዕቃ አልተገኘም"]), f"በሱቁ ያሉት ዓይነቶች፦ {'፣ '.join(KINDS.values())}"))
    more = [f"ሌሎች {len(here) - SHOWN} ዕቃዎችም አሉ"] if len(here) > SHOWN else []
    most = [f"እስከ {birr(look.most)} ያሉት፦"] if look.most is not None and not missing else []
    return Found((*([missing] if missing else []), *most, *map(product_line, here[:SHOWN]), *more), tuple(here[:SHOWN]))


def _ways(p: Product) -> tuple[str, ...]:
    s = p.store
    return (f"ሱቅ፦ {s.name}፣ ማድረሻ {birr(s.delivery)}፣ በ{s.days} ቀን ይደርሳል፣ ከ{s.pickup} ራስዎ ከወሰዱ ማድረሻ የለም",)


def _compare(wanted: list[Product]) -> Found:
    low, high = min(wanted, key=lambda p: p.price), max(wanted, key=lambda p: p.price)
    return Found((*map(product_line, wanted), f"{high.name} ከ{low.name} በ{birr(high.price - low.price)} ይበልጣል", f"ከእነዚህ ርካሹ፦ {low.name}"), tuple(wanted))


def _basket(visit: Visit) -> Found:
    lines = list(visit.basket.values())
    if not lines:
        return Found(("ጋሪው ባዶ ነው",))
    parts = [f"{x.product.name}{f' (ቁጥር {x.size})' if x.size else ''}፦ " + (f"{x.count} ሲሆን {birr(x.sum)}" if x.count > 1 else birr(x.sum)) for x in lines]
    return Found((f"በጋሪው ያለው፦ {' / '.join(parts)}", f"የዕቃዎቹ ድምር፦ {birr(sum((x.sum for x in lines), Decimal(0)))}"), tuple(x.product for x in lines))


def _afford(look: Look, visit: Visit, wanted: list[Product], rows: list[Transaction], available: Decimal | None, today: date, bank: bool = True) -> Found:
    """The bank's figures for a thing from the shop: what stays, until when it must last, and how much a day that is."""
    visit.shown = wanted[:SHOWN] if not look.picks else visit.shown
    count = look.count or 1
    price = sum((p.price for p in wanted), Decimal(0)) * count
    way = sum((d for d in {p.store.name: p.store.delivery for p in wanted}.values()), Decimal(0))
    total = price + way
    name = " እና ".join(p.name for p in wanted)
    facts = [f"{name}፦ {birr(price)}፣ ከነማድረሻው በጠቅላላ {birr(total)}"]
    if available is None:
        return Found((*facts, "የሂሳቡን ቀሪ አሁን ማየት አልተቻለም" if bank else "ይህ ረዳት የደንበኛውን የባንክ ሂሳብ አያይም"), tuple(wanted))
    money = planning.facts(planning.Plan(goals={name: total}), rows, today, available)
    if available < total:
        return Found((*facts, f"አሁን በሂሳቡ ያለው፦ {birr(available)}", f"ለዚህ የሚጎድለው፦ {birr(total - available)}", *(f for f in money if f.startswith("የሚቀጥለው ደሞዝ"))), tuple(wanted))
    # The plan's own line for the thing is left out, and what it says about a day is after this purchase.
    return Found((*facts, *(f for f in money if not f.startswith(f"{name}፦")), f"ጠቅላላው ከተከፈለ በሂሳቡ የሚቀረው፦ {birr(available - total)}"), tuple(wanted))


ASK_SIZE = "{name}፦ ስንት ቁጥር ይሁንልዎት? ያሉት፦ {sizes}።"
ASK_WAY = "ዕቃው ይድረስዎት ወይስ ራስዎ ከ{pickup} ይወስዱታል? ማድረሻው {delivery} ነው።"
REVIEW = "የግዢው ዝርዝር ይህ ነው። ልክ ከሆነ «አዎ» ይበሉ። እስካሁን ምንም አልተከፈለም።"
MORE_STORES = " ከ{names} የመረጧቸው በሌላ ክፍያ ይከፈላሉ።"
SHORT = "ጠቅላላው {total} ነው፣ በሂሳብዎ ያለው ግን {available} ነው። ስለዚህ አሁን መግዛት አይቻልም፤ ዕቃው በጋሪዎ ይቆያል።"
REVIEW_CANCEL = "ይህ ትዕዛዝ ይሰረዝ? ልክ ከሆነ «አዎ» ይበሉ። እስካሁን አልተሰረዘም።"
BOUGHT = "ይህ ማሳያ ስለሆነ ምንም አልተገዛም፣ ምንም አልተከፈለም። በእውነተኛው መተግበሪያ እዚህ ላይ ክፍያውን ራስዎ ያጸድቃሉ።"
UNBOUGHT = "ይህ ማሳያ ስለሆነ ትዕዛዙ አልተሰረዘም። በእውነተኛው መተግበሪያ እዚህ ላይ ይሰረዛል።"
NO_CONTACT = "ስምዎ፣ ስልክዎ ወይም አድራሻዎ በመተግበሪያው ላይ አልተሟላም። ካስተካከሉት በኋላ እንደገና ይሞክሩ፣ ዕቃው በጋሪዎ ይቆያል። ምንም አልተከፈለም።"
NOTHING_OPEN = "እስካሁን የተመረጠ ዕቃ የለም። ምን ልፈልግልዎት?"
LEFT_IT = "እሺ፣ ትቼዋለሁ። ምንም አልተከፈለም።"


def _checkout(visit: Visit, store: Store, available: Decimal | None, bank: bool = True) -> Found:
    """One missing thing at a time, then the card. One card for one store, because each store is paid on its own."""
    lines = [x for x in visit.basket.values() if x.product.store == store]
    for x in lines:
        if x.product.sizes and not x.size:
            visit.shown, visit.asked = [x.product], ASK_SIZE.format(name=x.product.name, sizes="፣ ".join(x.product.sizes))
            return Found((), say=visit.asked)
    if not visit.way:
        visit.asked = ASK_WAY.format(pickup=store.pickup, delivery=birr(store.delivery))
        return Found((), say=visit.asked)
    way = store.delivery if visit.way == DELIVERY else Decimal(0)
    total = sum((x.sum for x in lines), way)
    if available is not None and total > available:
        return Found((), say=SHORT.format(total=birr(total), available=birr(available)))
    rows = [(x.product.name + (f" ×{x.count}" if x.count > 1 else ""), "፣ ".join(v for v in (x.size and f"ቁጥር {x.size}", x.colour, birr(x.sum)) if v)) for x in lines]
    rows += [("ሱቅ", store.name), ("ማድረሻ", birr(way)) if way else ("መውሰጃ", f"{store.pickup}፣ ራስዎ ይወስዳሉ"), ("ጠቅላላ", birr(total))]
    rows += [("ሱቁ የሚያገኘው", f"የዕቃው ዝርዝር፣ ስም{'፣ ስልክና አድራሻ' if way else 'ና ስልክ'}። የሂሳብ መረጃ አያገኝም")] if bank else []
    others = list(dict.fromkeys(x.product.store.name for x in visit.basket.values() if x.product.store != store))
    visit.card, visit.paying = "buy", lines
    return Found((), say=REVIEW + (MORE_STORES.format(names="፣ ከ".join(others)) if others else ""), card=Card("ከሱቅ መግዛት", tuple(rows)))


def _orders(look: Look, visit: Visit, orders: list[Order]) -> Found:
    if not orders:
        return Found(("ምንም ትዕዛዝ የለም",))
    words = stems(look.item)
    named = [o for o in orders if words and _score(o.product, words)]
    open_ = [o for o in orders if o.status != "delivered"]
    if look.what == "cancel order":
        can = [o for o in (named or open_) if o.status in ("waiting", "confirmed")]
        if len(can) == 1 and (named or len(open_) == 1):
            o = can[0]
            visit.card = "cancel"
            return Found((), say=REVIEW_CANCEL, card=Card("ትዕዛዝ መሰረዝ", (("ዕቃ", o.product.name), ("የትዕዛዝ ቁጥር", o.number), ("የሚመለሰው", birr(o.product.price * o.count + (o.product.store.delivery if o.way == DELIVERY else 0))))))
        why = ["ለማድረስ የወጣ ወይም የደረሰ ትዕዛዝ መሰረዝ አይቻልም"] if not can else ["ከእነዚህ የትኛው እንዲሰረዝ መጠየቅ አለበት"]
        return Found((*why, *map(order_line, named or open_)))
    shown = named or open_ or orders
    return Found((*([f"«{look.item}» የሚል ትዕዛዝ አልተገኘም"] if words and not named else []), *map(order_line, shown[:SHOWN])))


def order_line(o: Order) -> str:
    due = f"፣ ይደርሳል ተብሎ የሚጠበቀው {said_day(o.due)}" if o.due and o.status != "delivered" else ""
    return f"{o.product.name}{f' ({o.count})' if o.count > 1 else ''}፦ የታዘዘው {said_day(o.day)}፣ {STATUS[o.status]}{due}"
