"""What came in, what went out and how it compares, worked out from the customer's transactions.

The model only says what to look up (a Look). Every sum, difference and share is made here, and the model gets finished facts
in Amharic (Found.facts) to explain. If its words do not pass the check, the facts themselves are the reply.

Months are Ethiopian. A month that is not over is compared with the same days of the month before, never with the whole of it.
Money moved between the customer's own accounts is neither income nor spending.

A bank record says who was paid and by which type of transaction, not what for. So everything is grouped by the registered name, and a
purpose is only what the customer wrote as the reason or told in this chat (Known.purposes). It is never guessed from a name.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from decimal import Decimal

from bank_assistant import named
from bank_assistant.amharic import fold
from bank_assistant.models import Transaction

KINDS = {  # the bank's types of transaction, as the model writes them -> as the customer reads them
    "transfer": "የሂሳብ ዝውውር", "payment": "የነጋዴ ክፍያ", "bill": "የቢል ክፍያ", "airtime": "የአየር ሰዓት", "cash": "ከኤቲኤም የወጣ ጥሬ ገንዘብ",
    "fees": "የባንክ ክፍያ", "salary": "ደሞዝ"}
ASKED = tuple(KINDS)
NAMELESS = "ስም ያልተመዘገበበት"
OWN = "own"  # between the customer's own accounts
TYPES = {**KINDS, OWN: "ወደ ሌላ ሂሳቤ"}
EMPTY = frozenset(map(fold, ("ወጪ", "ገቢ", "ብር", "ገንዘብ", "ክፍያ", "ግብይት")))  # money itself is no purpose
CHOSEN = ("transfer", "payment", "")  # paid to somebody by the customer's own choice: here it may matter what it was for
MONTHS = ("መስከረም", "ጥቅምት", "ኅዳር", "ታኅሣሥ", "ጥር", "የካቲት", "መጋቢት", "ሚያዝያ", "ግንቦት", "ሰኔ", "ሐምሌ", "ነሐሴ", "ጳጉሜን")
PERIODS = ("today", "yesterday", "this week", "last week", "this month", "last month", "3 months")
WHATS = ("list", "total", "groups", "compare", "review", "loans", "balance", "note")
FIRST = date(2023, 9, 12).toordinal() - 1  # 1 Meskerem 2016, the first year of a round of four
NO_LOANS = "ስለ ብድር ወይም ዕዳ መረጃ እዚህ አይታየኝም።"
MOST = 200  # rows on the screen


@dataclass(frozen=True)
class Look:
    what: str = "total"
    period: str = ""  # nothing: this month, or three months for one person
    month: str = ""
    side: str = ""
    kind: str = ""
    about: str = ""  # what the money was for, in the customer's own word
    who: str = ""
    amount: str = ""  # digits: the sum that is missing, as the customer says
    sort: str = ""


@dataclass(frozen=True)
class Found:
    facts: tuple[str, ...]
    rows: tuple[Transaction, ...] = ()  # shown on the screen as a list
    main: tuple[str, ...] = ()  # the sums that answer the question: a reply without any of them is not shown
    ask: str = ""  # whose payment the customer is asked about


@dataclass
class Known:
    """What this chat knows beyond the bank's record."""
    purposes: dict[str, str] = field(default_factory=dict)  # registered name -> what the customer said it was for
    asked: set[str] = field(default_factory=set)  # nobody is asked twice about the same name


# ---------- the Ethiopian calendar ----------

def ethiopian(day: date) -> tuple[int, int, int]:
    n = day.toordinal() - 1 - FIRST
    rounds, n = divmod(n, 1461)
    year = min(n // 365, 3)  # the last year of four has the extra day, at its end
    n -= year * 365
    return 2016 + rounds * 4 + year, n // 30 + 1, n % 30 + 1


def gregorian(year: int, month: int, day: int) -> date:
    rounds, y = divmod(year - 2016, 4)
    return date.fromordinal(FIRST + 1 + rounds * 1461 + y * 365 + (month - 1) * 30 + day - 1)


def month_of(day: date, back: int = 0) -> tuple[date, date]:
    """First and last day of the month `back` months before the one that holds this day. Pagumen's few days count as part of Nehase."""
    year, month, _ = ethiopian(day)
    at = year * 12 + min(month, 12) - 1 - back
    return gregorian(at // 12, at % 12 + 1, 1), gregorian((at + 1) // 12, (at + 1) % 12 + 1, 1) - timedelta(1)


def said_day(day: date) -> str:
    _, month, d = ethiopian(day)
    return f"{MONTHS[month - 1]} {d}"


def said_month(day: date) -> str:
    return MONTHS[min(ethiopian(day)[1], 12) - 1]


# ---------- periods ----------

@dataclass(frozen=True)
class Span:
    first: date
    last: date
    name: str  # "በዚህ ወር (ታኅሣሥ 1 እስከ 23)"

    def holds(self, t: Transaction) -> bool:
        return self.first <= t.day <= self.last


def _span(name: str, first: date, last: date) -> Span:
    return Span(first, last, f"{name} ({said_day(first)})" if first == last else f"{name} ({said_day(first)} እስከ {said_day(last)})")


def spans(look: Look, today: date) -> tuple[Span, Span | None]:
    """The period that was asked for, and the one before it to compare with: the same number of days if the period is not over."""
    if look.month in MONTHS:
        back = next(b for b in range(13) if said_month(month_of(today, b)[0]) == look.month or look.month == MONTHS[12] and said_month(month_of(today, b)[0]) == MONTHS[11])
        first, last = month_of(today, back)
        if back:
            before = month_of(today, back + 1)
            return _span(f"በ{look.month}", first, last), _span(f"በ{said_month(before[0])}", *before)
    if look.period == "today" and not look.month:
        return _span("ዛሬ", today, today), _span("ትናንት", today - timedelta(1), today - timedelta(1))
    if look.period == "yesterday" and not look.month:
        return _span("ትናንት", today - timedelta(1), today - timedelta(1)), _span("ከዚያ በፊት በነበረው ቀን", today - timedelta(2), today - timedelta(2))
    if look.period in ("this week", "last week") and not look.month:
        monday = today - timedelta(today.weekday())
        if look.period == "this week":
            return _span("በዚህ ሳምንት", monday, today), _span("ባለፈው ሳምንት በተመሳሳይ ቀናት", monday - timedelta(7), today - timedelta(7))
        return _span("ባለፈው ሳምንት", monday - timedelta(7), monday - timedelta(1)), _span("ከዚያ በፊት በነበረው ሳምንት", monday - timedelta(14), monday - timedelta(8))
    if look.period == "last month" and not look.month:
        return _span("ባለፈው ወር", *month_of(today, 1)), _span("ከዚያ በፊት በነበረው ወር", *month_of(today, 2))
    if look.period == "3 months" and not look.month:
        first = month_of(today, 3)[0] + (today - month_of(today)[0]) + timedelta(1)
        return _span("ባለፉት 3 ወራት", first, today), None
    first, last = month_of(today)
    before, its_last = month_of(today, 1)
    if today == last:
        return _span("በዚህ ወር", first, today), _span("ባለፈው ወር", before, its_last)
    return _span("በዚህ ወር እስካሁን", first, today), _span("ባለፈው ወር በተመሳሳይ ቀናት", before, min(before + (today - first), its_last))


# ---------- sums ----------

def birr(amount: Decimal) -> str:
    return f"{amount:,.0f} ብር" if amount == amount.to_integral() else f"{amount:,.2f} ብር"


def _amounts(sums: list[Decimal]) -> tuple[str, ...]:
    return tuple(birr(s).removesuffix(" ብር") for s in sums if s)


def _sum(rows: list[Transaction]) -> Decimal:
    return sum((t.amount for t in rows), Decimal(0))


def title(t: Transaction) -> str:
    """The name in the bank's record. Cash and charges have none: then the type of transaction."""
    return t.party or (t.reason if t.kind == "fees" and t.reason else TYPES.get(t.kind, NAMELESS))


def purpose(t: Transaction, known: Known) -> str:
    return known.purposes.get(t.party, "") or (t.reason if t.kind != "fees" else "")


def _by_name(rows: list[Transaction], known: Known) -> dict[str, Decimal]:
    sums: dict[str, Decimal] = defaultdict(Decimal)
    for t in rows:
        why = purpose(t, known)
        sums[title(t) + (f" «{why}»" if why else "")] += t.amount
    return dict(sorted(sums.items(), key=lambda kv: -kv[1]))


def _change(now: Decimal, before: Decimal) -> str:
    return "ልዩነት የለም" if now == before else f"በ{birr(abs(now - before))} {'ጨምሯል' if now > before else 'ቀንሷል'}"


def _line(t: Transaction) -> str:
    return f"{said_day(t.day)}፣ {title(t)}፣ {birr(t.amount)} {'ገቢ' if t.side == 'in' else 'ወጪ'}" + (f"፣ ምክንያት «{t.reason}»" if t.reason and t.kind != "fees" else "")


def _named(t: Transaction, who: str) -> bool:
    """Every word of the name as the customer said it, with any one-letter "to" or "from" in front."""
    party = fold(t.party).split()
    return all(any(w == p or len(w) > 2 and (w[1:] == p or len(p) > 2 and w[:-1] == p[:-1]) for p in party) or named.known(w, t.party) for w in fold(who).split())


def _people(rows: list[Transaction], who: str) -> list[str]:
    """The registered names that fit what the customer said. Their own name first: a father's name only when nobody is called so."""
    parties = list(dict.fromkeys(t.party for t in rows if t.party and t.kind != OWN and _named(t, who)))
    first = [p for p in parties if named.known(fold(who).split()[0], p.split()[0])]
    return first or parties


def _ask(rows: list[Transaction], known: Known, names: list[str]) -> tuple[tuple[str, ...], str]:
    """The first of these names whose payment nobody has explained yet, as a question for the model to ask."""
    for name in names:
        if name not in known.asked and any(t.party == name and t.kind in CHOSEN and t.side == "out" and not purpose(t, known) for t in rows):
            return (f"ገና ያልተነገረ፦ ለ{name} የተከፈለው ለምን እንደነበር",), name
    return (), ""


def look_up(look: Look, rows: list[Transaction], today: date, available: Decimal | None = None, known: Known | None = None) -> Found:
    """rows: oldest first. available: what the account holds now."""
    known = known or Known()
    if look.what == "loans":
        return Found((NO_LOANS,))
    if fold(look.about) in EMPTY:
        look = replace(look, about="")
    if look.amount and look.what in ("list", "total"):
        look = replace(look, what="balance")  # one sum: the entry that fits it, with its name
    if look.what == "balance":
        return _balance(look, rows, today, available)
    if look.what == "note":
        look = replace(look, what="total", about="", kind="", side=look.side or "out")
    if look.who and look.what != "compare" and not look.period and not look.month:
        look = replace(look, period="3 months")  # "how much have I sent her so far": one month would hide the rest
    span, before = spans(look, today)
    real = [t for t in rows if t.kind != OWN]
    if look.what == "review":
        return _review(real, today, known) if look.period != "last month" and look.month in ("", said_month(today)) else _groups(real, span, known)
    side = look.side or ("out" if look.sort and not look.kind and not look.who else "in" if look.kind == "salary" else "out" if look.kind in ("payment", "bill", "airtime", "cash", "fees") or look.about else "")
    people = _people(rows, look.who) if look.who else []
    people = people or [p for p, why in known.purposes.items() if look.who and named.known(fold(look.who), why)]  # "my mother", once they said who that is

    def wanted(t: Transaction) -> bool:
        return (not side or t.side == side) and (not look.kind or t.kind == look.kind) and (not look.who or t.party in people) and (not look.about or _about(t, look.about, known))
    what = f"{'ከ' if side == 'in' else 'ለ' if side == 'out' else ''}{people[0] if len(people) == 1 else look.who} " if look.who else f"{KINDS[look.kind]} " if look.kind else f"«{look.about}» የሚል ስም ወይም ምክንያት ያለው " if look.about else ""
    chosen = [t for t in (rows if look.what == "list" and not look.kind else real) if span.holds(t) and wanted(t)]
    if look.about and not any(_about(t, look.about, known) for t in real):
        return _unknown(look.about, real, span, known)
    if look.who and not people:
        return Found((f"በ«{look.who}» ስም የተመዘገበ ግብይት አልተገኘም", "በባንኩ የተመዘገበውን ስም መጠየቅ ያስፈልጋል"))
    if not chosen and look.what != "compare":
        return Found(_nothing(look, real, span, wanted, what, today))
    chosen.sort(key=lambda t: (t.amount if look.sort == "largest" else t.day, t.day), reverse=True)
    if look.what == "groups":
        return _groups([t for t in real if wanted(t)], span, known, side or "out")
    if look.what == "compare":
        return _compare([t for t in real if wanted(t)], span, before, side or "out", what, today, known)
    facts, main = [], []
    if len(people) > 1:
        facts.append(f"በዚህ ስም በባንኩ ያሉት፦ {' / '.join(people)}")
    money = [t for t in chosen if t.kind != OWN]
    for s, word in (("out", "የወጣ"), ("in", "የገባ")):
        part = [t for t in money if t.side == s]
        if side == s or not side and (part or not look.who and not look.kind and not look.about):
            facts.append(f"{span.name} {what}{word}፦ {birr(_sum(part))}፣ {len(part)} ጊዜ")
            main.append(_sum(part))
    if not side and not look.who and not look.kind and not look.about:
        kept = _sum([t for t in money if t.side == "in"]) - _sum([t for t in money if t.side == "out"])
        main.append(abs(kept))
        facts.append(f"ከገቢው የተረፈ፦ {birr(kept)}" if kept >= 0 else f"ወጪው ከገቢው በ{birr(-kept)} ይበልጣል")
    if look.about and any(span.holds(t) and t.side == side and t.kind in CHOSEN and not purpose(t, known) and not _about(t, look.about, known) for t in real):
        facts.append("ለምን እንደነበሩ መዝገቡ የማያሳያቸው ሌሎች ክፍያዎችም አሉ")
    if before and look.what == "total" and side:
        then = _sum([t for t in real if before.holds(t) and wanted(t)])
        facts.append(f"{before.name}፦ {birr(then)}፣ ስለዚህ {_change(_sum(money), then)}")
    if len(chosen) == 1 and look.what != "list":
        facts.append(f"ግብይቱ፦ {_line(chosen[0])}")
    if len(chosen) > 1:
        largest = sorted(money or chosen, key=lambda t: -t.amount)[: 3 if look.sort else 1]
        facts.append(f"{'ትልልቆቹ' if len(largest) > 1 else 'ትልቁ'}፦ {' / '.join(map(_line, largest))}")
    if look.what == "list":
        facts += [f"የቅርብ ጊዜው፦ {_line(max(chosen, key=lambda t: t.day))}"]
        if len(chosen) > 1:
            facts.append("ሙሉ ዝርዝሩ ከመልሱ በታች ለደንበኛው ይታያል")
    return Found(tuple(facts), tuple(chosen[:MOST]) if look.what == "list" else (), _amounts(main) if look.what == "total" and not look.sort else ())


def _nothing(look: Look, real: list[Transaction], span: Span, wanted, what: str, today: date) -> tuple[str, ...]:
    word = {"in": "የገባ ገንዘብ", "out": "የወጣ ገንዘብ"}.get(look.side, "ግብይት")
    facts = [f"{span.name} {what}{word} አልተገኘም"]
    if earlier := [t for t in real if wanted(t) and t.day <= today]:
        facts.append(f"የመጨረሻው፦ {_line(max(earlier, key=lambda t: t.day))}")
    return tuple(facts)


def only_name(reply: str, rows: list[Transaction]) -> str:
    """The registered name in this reply if it is the only one, also without its legal form."""
    text = fold(reply)
    names = {t.party for t in rows if t.party and t.kind != OWN and " ".join(fold(t.party).split()[:2]) in text}
    return names.pop() if len(names) == 1 else ""


def note(known: Known, rows: list[Transaction], said: dict[str, str], asking: str, before: str = "") -> tuple[str, ...]:
    """Keeps what the customer told about a payment, for this chat. before: who the last look-up was about. said gets the registered name it is about."""
    people = _people(rows, said["who"]) if said.get("who") else []
    people = people or ([asking] if asking else _people(rows, before) if before else [])  # "there", "to him": the one just asked or talked about
    why = said.get("about", "")
    if len(people) != 1 or not why:
        if len(people) != 1:
            said.update(what="list", side="out")
        return ("ገና ያልተነገረ፦ ስለየትኛው ተቀባይ እንደሆነ",) if why else ()
    known.purposes[people[0]] = why
    said["who"] = people[0]
    said["side"] = next(t.side for t in reversed(rows) if t.party == people[0])
    said.setdefault("period", "this month")
    return (f"ተይዟል፦ ለ{people[0]} የሚከፈለው «{why}» ነው",)


def _about(t: Transaction, word: str, known: Known) -> bool:
    """Does the customer's word stand in the registered name, the written reason or what they told about this payment?"""
    text = f"{t.party} {t.reason} {known.purposes.get(t.party, '')}"
    return all(named.known(w, text) for w in fold(word).split())


def _unknown(word: str, real: list[Transaction], span: Span, known: Known) -> Found:
    """The bank's record does not say what was food or a taxi. The customer does, and it is kept for the rest of the chat."""
    open_ = [t for t in real if span.holds(t) and t.side == "out" and t.party and not purpose(t, known)]
    facts = [f"«{word}» የሚል ስም ወይም ምክንያት ያለው ክፍያ አልተገኘም", "በባንኩ መዝገብ ላይ ያለው የተቀባዩ ስም ነው፣ ክፍያው ለምን እንደነበር አይታይም"]
    if open_:
        facts += ["ምክንያታቸው ያልታወቀ ትልልቅ ክፍያዎች፦ " + " / ".join(f"{k}፣ {birr(v)}" for k, v in list(_by_name(open_, known).items())[:3]), f"ገና ያልተነገረ፦ ከእነዚህ ለ{word} የተከፈለው የትኛው እንደሆነ"]
    return Found(tuple(facts), tuple(sorted(open_, key=lambda t: t.day, reverse=True)[:MOST]))


def _groups(real: list[Transaction], span: Span, known: Known, side: str = "out") -> Found:
    rows = [t for t in real if span.holds(t) and t.side == side]
    total = _sum(rows)
    if not rows:
        return Found((f"{span.name} {'የወጣ' if side == 'out' else 'የገባ'} ገንዘብ አልተገኘም",))
    facts = [f"{span.name} በጠቅላላ {'የወጣ' if side == 'out' else 'የገባ'}፦ {birr(total)}"]
    sums = _by_name(rows, known)
    facts += [f"{k}፦ {birr(v)}፣ ከጠቅላላው {v * 100 / total:.0f}%" for k, v in list(sums.items())[:5]]
    if len(sums) > 5:
        facts.append(f"ሌሎች፦ {birr(sum(list(sums.values())[5:], Decimal(0)))}")
    ask, name = _ask(rows, known, list(sums)) if side == "out" else ((), "")
    return Found((*facts, *ask), ask=name)


def _compare(real: list[Transaction], span: Span, before: Span | None, side: str, what: str, today: date, known: Known) -> Found:
    real = [t for t in real if t.side == side]
    word = "የወጣ" if side == "out" else "የገባ"
    if not before:  # the last three whole months, one by one
        sums = [(said_month(month_of(today, b)[0]), _sum([t for t in real if month_of(today, b)[0] <= t.day <= month_of(today, b)[1]])) for b in (3, 2, 1)]
        facts = [f"በ{name} {what}{word}፦ {birr(v)}" for name, v in sums]
        facts += [f"ከ{a[0]} ወደ {b[0]}፦ {_change(b[1], a[1])}" for a, b in zip(sums, sums[1:])]
        facts.append(f"በዚህ ወር እስካሁን፣ ወሩ ገና አላለቀም፦ {birr(_sum([t for t in real if t.day >= month_of(today)[0]]))}")
        return Found(tuple(facts))
    now, then = [t for t in real if span.holds(t)], [t for t in real if before.holds(t)]
    facts = [f"{span.name} {what}{word}፦ {birr(_sum(now))}", f"{before.name} ({said_day(before.first)} እስከ {said_day(before.last)})፦ {birr(_sum(then))}"
             if "(" not in before.name else f"{before.name}፦ {birr(_sum(then))}", f"{word} ገንዘብ {_change(_sum(now), _sum(then))}"]
    a, b = _by_name(now, known), _by_name(then, known)
    moved = sorted(((a.get(k, Decimal(0)) - b.get(k, Decimal(0)), k) for k in {*a, *b}), key=lambda x: -abs(x[0]))
    if len(moved) > 1:
        for up, head in ((True, "በብዛት የጨመረው"), (False, "በብዛት የቀነሰው")):
            facts += [f"{head}፦ {k}፣ ከ{birr(b.get(k, Decimal(0)))} ወደ {birr(a.get(k, Decimal(0)))}" for d, k in [x for x in moved if (x[0] > 0) == up and x[0]][:2]]
    ask, name = _ask(now, known, [k for d, k in moved if d > 0][:2]) if side == "out" else ((), "")
    return Found((*facts, *ask), main=_amounts([_sum(now), abs(_sum(now) - _sum(then))]), ask=name)


def _balance(look: Look, rows: list[Transaction], today: date, available: Decimal | None) -> Found:
    """How the balance came about, entry by entry. If the bank's own figures do not add up, that is said and never argued away."""
    if not rows:
        return Found(("በሂሳቡ ላይ ምንም ግብይት አልተገኘም",))
    since = spans(look, today)[0].first if look.period or look.month else today - timedelta(6)
    shown = [t for t in rows if t.day >= since]
    shown = shown if len(shown) >= 3 else rows[-5:]
    now = available if available is not None else shown[-1].balance
    facts, money = [], Decimal(0)
    if look.amount:
        facts.append(_claimed(Decimal(look.amount), rows, month_of(today, 2)[0]))
    came, went = [t for t in shown if t.side == "in"], [t for t in shown if t.side == "out"]
    if now is not None and shown[0].balance is not None:
        first = shown[0]
        start = first.balance + (first.amount if first.side == "out" else -first.amount)
        facts.append(f"ከ{said_day(first.day)} በፊት የነበረው ቀሪ፦ {birr(start)}")
        money = now - (start + _sum(came) - _sum(went))
    facts.append(f"ከዚያ ወዲህ የገባ፦ {birr(_sum(came))}፣ የወጣ፦ {birr(_sum(went))}")
    if fees := [t for t in went if t.kind == "fees"]:
        facts.append(f"ከወጣው ውስጥ የባንክ ክፍያ፦ {birr(_sum(fees))} ({'፣ '.join(f'{title(t)} {birr(t.amount)}' for t in fees[-4:])})")
    if now is not None:
        facts.append(f"አሁን ያለው ቀሪ፦ {birr(now)}")
    if len(shown) <= 4:
        facts.append("ግብይቶች፦ " + " / ".join(_line(t) + (f"፣ ቀሪ {birr(t.balance)}" if t.balance is not None else "") for t in shown))
    elif went:
        facts.append("ትልልቆቹ ወጪዎች፦ " + " / ".join(_line(t) for t in sorted(went, key=lambda t: -t.amount)[:2]))
    facts.append(f"ያልተብራራ ልዩነት፦ {birr(abs(money))}፣ በባንኩ ሠራተኛ መጣራት አለበት" if money else "ዝርዝሩ ከነቀሪው ከመልሱ በታች ለደንበኛው ይታያል")
    return Found(tuple(facts), tuple(reversed(shown[-MOST:])), (birr(abs(money)).removesuffix(" ብር"),) if money else ())


def _claimed(amount: Decimal, rows: list[Transaction], since: date) -> str:
    """The latest entry of this amount, alone or together with a bank charge of the same day."""
    out = [t for t in rows if t.side == "out" and t.day >= since]
    for t in reversed(out):
        if t.amount == amount:
            return f"{birr(amount)} የሚገጥመው፦ {_line(t)}"
        for fee in out:
            if t.kind != "fees" == fee.kind and fee.day == t.day and t.amount + fee.amount == amount:
                return f"{birr(amount)} የሚገጥመው፦ {_line(t)} እና {title(fee)} {birr(fee.amount)}"
    return f"{birr(amount)} የሚገጥም ግብይት አልተገኘም፣ በባንኩ ሠራተኛ መጣራት አለበት"


def _review(real: list[Transaction], today: date, known: Known) -> Found:
    """Feedback needs a judgement that can be checked, so code picks what stands out and what it would save."""
    span, before = spans(Look(), today)
    rows, old = [t for t in real if span.holds(t)], [t for t in real if before.holds(t)]
    out, came = [t for t in rows if t.side == "out"], _sum([t for t in rows if t.side == "in"])
    if not out:
        return _groups(real, span, known)
    spent, then = _sum(out), _sum([t for t in old if t.side == "out"])
    facts = [f"{span.name} የገባ፦ {birr(came)}፣ የወጣ፦ {birr(spent)}፣ " + (f"ከወሩ ገቢ ገና ያልወጣ፦ {birr(came - spent)}" if came >= spent else f"ወጪው ከገቢው በ{birr(spent - came)} ይበልጣል"),
             f"ካለፈው ወር ተመሳሳይ ቀናት ({birr(then)}) ጋር ሲነጻጸር ወጪው {_change(spent, then)}"]
    free = lambda rows: _by_name([t for t in rows if t.side == "out" and t.kind in CHOSEN], known)
    now, was = free(out), free(old)
    change = {k: now[k] - was[k] for k in now if k in was}  # paid in both months: one new coat is no habit
    name = ""
    if change and (fall := min(change.values())) < 0:
        k = min(change, key=change.__getitem__)
        facts.append(f"ጥሩ ጎን፦ ለ{k} የተከፈለው በ{birr(-fall)} ቀንሷል")
    elif came > spent:
        facts.append(f"ጥሩ ጎን፦ ከገቢው {birr(came - spent)} ተርፏል")
    if change and (rise := max(change.values())) > 0:
        k = max(change, key=change.__getitem__)
        facts.append(f"ትኩረት የሚፈልግ፦ ለ{k} የተከፈለው ከ{birr(was[k])} ወደ {birr(now[k])} ጨምሯል")
        ask, name = _ask(out, known, [k])
        # Whether less is possible depends on what it is for, so first that is asked.
        facts += ask or [f"ሊሞከር የሚችል፦ ለ{k} የሚከፈለው ወደ ባለፈው ወር መጠን ቢመለስ {birr(rise)} ይተርፋል"]
    k, v = next(iter(_by_name(out, known).items()))
    facts.insert(2, f"ትልቁ ወጪ፦ {k} {birr(v)}")
    return Found(tuple(facts), ask=name)
