"""A budget planned together with the customer: a bonus, a trip, a wish, or money that must last until the next salary.

The model reads what the customer said into a Plan (adapters/teller.py) and puts the facts below into words; every sum, date and
share is worked out here. The plan stays in the chat and grows with each message. What is still missing is named, so that the
model can ask for one thing at a time. Nothing is moved, paid or reserved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal

from bank_assistant.models import Transaction
from bank_assistant.spending import OWN, birr, ethiopian, month_of, said_day

SHARES = ((re.compile(r"ግማ[ሽሹ]"), Decimal(1) / 2), (re.compile(r"ሩብ"), Decimal(1) / 4), (re.compile(r"ሲሶ"), Decimal(1) / 3))
PERCENT = re.compile(r"(\d{1,3}) ?(?:%|በመቶ|ፐርሰንት)")


@dataclass
class Plan:
    sum: Decimal | None = None  # the money to plan, such as a bonus. None: what is in the account
    goals: dict[str, Decimal | None] = field(default_factory=dict)  # what it is for -> how much; None: not said yet

    days: int | None = None  # how long it must last, when they said so; otherwise until the next salary

    def shown(self) -> str:
        """The plan as the model reads it before the next message."""
        parts = [f"money = {birr(self.sum)}"] if self.sum else []
        parts += [f"days = {self.days}"] if self.days else []
        return "; ".join(parts + [f"{k} = {birr(v) if v is not None else '?'}" for k, v in self.goals.items()])


def share(words: str, plan: Plan, name: str) -> Decimal | None:
    """"half", "a quarter", "20%" of the money to plan, or of what is left of it."""
    whole = plan.sum
    if whole is None:
        return None
    if re.search(r"ቀሪ|ከቀረ|የቀረ|የተረፈ|ከተረፈ", words):
        whole = max(whole - sum((v for k, v in plan.goals.items() if v is not None and k != name), Decimal(0)), Decimal(0))
        if "ሙሉ" in words or not any(r.search(words) for r, _ in SHARES) and not PERCENT.search(words):
            return whole
    if (m := PERCENT.search(words)) and 0 < int(m[1]) <= 100:
        return (whole * int(m[1]) / 100).quantize(Decimal(1))
    return next(((whole * part).quantize(Decimal(1)) for words_, part in SHARES if words_.search(words)), None)


def next_salary(rows: list[Transaction], today: date) -> date | None:
    """The same day of the Ethiopian month as the last salary."""
    paid = [t.day for t in rows if t.kind == "salary"]
    if not paid or (today - max(paid)).days > 45:
        return None
    day = min(ethiopian(max(paid))[2], 30)
    return next(d for back in (0, -1, -2) if (d := month_of(today, back)[0] + timedelta(day - 1)) > today)


def every_month(rows: list[Transaction], today: date) -> set[tuple[str, Decimal]]:
    """Who got the same sum in both of the last two whole months: that is what a record can tell about rent, school or a subscription."""
    paid = [{(t.party, t.amount) for t in rows if t.side == "out" and t.party and t.kind != OWN and month_of(today, b)[0] <= t.day <= month_of(today, b)[1]} for b in (1, 2)]
    return paid[0] & paid[1]


def still_due(rows: list[Transaction], today: date, until: date) -> list[tuple[str, Decimal]]:
    """Payments of last month that come every month, whose day falls between now and then, and that were not made yet."""
    due = []
    first, last = month_of(today, 1)
    monthly = every_month(rows, today)
    for t in rows:
        if (t.party, t.amount) in monthly and first <= t.day <= last:
            again = month_of(today)[0] + (t.day - first)
            if today < again < until and not any(r.party == t.party and r.day > last for r in rows):
                due.append((t.party, t.amount))
    return due


def facts(plan: Plan, rows: list[Transaction], today: date, available: Decimal | None) -> tuple[str, ...]:
    said, missing = [], []
    known = {k: v for k, v in plan.goals.items() if v is not None}
    spent = sum(known.values(), Decimal(0))
    if plan.sum:
        said.append(f"የሚታቀደው ገንዘብ፦ {birr(plan.sum)}")
    said += [f"{k}፦ {birr(v)}" for k, v in known.items()]
    if plan.sum and known:
        left = plan.sum - spent
        said.append(f"ከዚህ ገንዘብ ገና ያልተመደበ፦ {birr(left)}" if left > 0 else "ገንዘቡ በሙሉ ተመድቧል" if not left else f"ዕቅዱ ከገንዘቡ በ{birr(-left)} ይበልጣል")
    if plan.sum and plan.days and plan.sum > spent:
        said.append(f"ያልተመደበው ለ{plan.days} ቀን ሲካፈል በቀን፦ {birr(((plan.sum - spent) / plan.days).quantize(Decimal(1), rounding='ROUND_DOWN'))}")
    if available is not None and not plan.sum:  # a bonus is planned apart from the money of the month
        said.append(f"አሁን በሂሳቡ ያለው፦ {birr(available)}")
        if until := next_salary(rows, today):
            days, due = (until - today).days, still_due(rows, today, until)
            said.append(f"የሚቀጥለው ደሞዝ የሚጠበቀው፦ {said_day(until)}፣ {days} ቀን ቀርቷል")
            if due:
                said.append("እስከዚያ የሚጠበቁ ክፍያዎች፦ " + "፣ ".join(f"{p} {birr(a)}" for p, a in due))
            free = available - sum((a for _, a in due), Decimal(0)) - spent
            if free <= 0:
                said.append(f"እስከ ደሞዝ የሚጎድለው፦ {birr(-free)}")
            else:
                said.append(f"እስከ ደሞዝ በቀን ማውጣት የሚቻለው፦ {birr((free / days).quantize(Decimal(1), rounding='ROUND_DOWN'))}")
                monthly = every_month(rows, today)
                recent = [t for t in rows if t.side == "out" and t.kind != OWN and (t.party, t.amount) not in monthly and t.day > today - timedelta(30)]
                said.append(f"ባለፉት 30 ቀናት በየወሩ ከሚከፈሉት ውጪ በቀን የወጣው በአማካይ፦ {birr((sum((t.amount for t in recent), Decimal(0)) / 30).quantize(Decimal(1)))}")
    missing += [f"{k} ምን ያህል እንደሚያስፈልግ" for k, v in plan.goals.items() if v is None]
    if not plan.goals:
        missing.append("ገንዘቡን ለምን ለምን እንደሚፈልጉት" if plan.sum else "በቅድሚያ ምን ወጪ እንዳለባቸው")
    return (*said, *([f"ገና ያልተነገረ፦ {missing[0]}"] if missing else []))
