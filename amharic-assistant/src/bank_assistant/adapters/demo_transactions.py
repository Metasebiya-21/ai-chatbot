"""Made-up transactions of the demo customers, counted back from today, so that "this month" always holds something.

They tell a story that can be checked: for Selam, cafes rise and taxis fall, and she moves money between her own accounts."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal

from bank_assistant.models import Transaction
from bank_assistant.spending import OWN, month_of

# day of the Ethiopian month, side, kind, party, then the amount this month, last month, two, three and four months ago (0: none)
EVERY_MONTH = {
    "selam": [
        (1, "in", "salary", "ደሞዝ", 24500, 24500, 24500, 23000, 23000),
        (2, "out", "rent", "የቤት ኪራይ", 7500, 7500, 7500, 7000, 7000),
        (2, "out", OWN, "ወደ የልጆች ቁጠባ ሂሳብ", 1000, 1000, 1000, 500, 500),
        (3, "out", "food", "የሰፈር ሱቅ", 1640, 1480, 1550, 1390, 1420),
        (4, "out", "transport", "ታክሲ", 350, 900, 820, 760, 700),
        (5, "out", "school", "የልጆች ትምህርት ቤት", 2800, 2800, 2800, 2800, 0),
        (6, "out", "cafe", "ቡና ቤት", 480, 220, 260, 180, 200),
        (7, "out", "people", "አበበ", 1500, 0, 2000, 1000, 0),
        (8, "out", "phone", "የስልክ ካርድ", 200, 200, 150, 200, 150),
        (9, "in", "received", "ሄኖክ", 3000, 0, 1200, 0, 0),
        (10, "out", "utilities", "መብራት", 420, 390, 405, 380, 370),
        (11, "out", "cafe", "ምግብ ቤት", 950, 400, 350, 420, 0),
        (12, "out", "phone", "ኢንተርኔት", 999, 999, 999, 999, 999),
        (13, "out", "food", "አትክልት ተራ", 720, 680, 640, 700, 610),
        (14, "out", "transport", "ታክሲ", 280, 750, 690, 0, 640),
        (15, "out", "health", "ፋርማሲ", 0, 560, 0, 310, 0),
        (16, "out", "shopping", "የልብስ ሱቅ", 1850, 0, 900, 0, 2400),
        (17, "out", "cafe", "ምግብ ቤት", 1120, 380, 0, 300, 250),
        (18, "out", "cash", "ኤቲኤም", 1000, 1500, 1000, 1000, 1500),
        (18, "out", "fees", "የኤቲኤም ክፍያ", 10, 10, 10, 10, 10),
        (19, "out", "people", "አልማዝ", 1000, 1000, 1000, 1000, 1000),
        (19, "out", "fees", "የማስተላለፊያ ክፍያ", 12, 12, 12, 12, 12),
        (21, "out", "utilities", "ውሃ", 180, 165, 170, 160, 150),
        (22, "out", "food", "የሰፈር ሱቅ", 890, 1210, 1100, 950, 980),
        (26, "out", "transport", "ታክሲ", 400, 610, 580, 640, 500),
        (28, "out", "shopping", "የቤት ዕቃ", 600, 1300, 0, 750, 0),
        (30, "out", "fees", "የባንክ ክፍያ", 15, 15, 15, 15, 15)],
    "dawit": [
        (1, "in", "salary", "ደሞዝ", 9200, 9200, 7000, 6400, 6500),
        (2, "out", "rent", "የቤት ኪራይ", 4000, 4000, 3500, 3500, 3500),
        (5, "out", "food", "ገበያ", 2600, 2600, 2000, 1900, 1950),
        (9, "out", "people", "ብርቱካን", 1800, 500, 500, 0, 0),
        (12, "out", "transport", "አውቶቡስ", 620, 600, 580, 590, 600),
        (15, "out", "phone", "የስልክ ካርድ", 450, 200, 200, 150, 200),
        (20, "out", "cafe", "ካፌ", 780, 350, 300, 280, 310)],
    "hana": [
        (3, "in", "received", "የሱቅ ሽያጭ", 38500, 31200, 29800, 27000, 25500),
        (4, "out", "shopping", "ዕቃ አቅራቢ", 24000, 21000, 19500, 18000, 17500),
        (6, "out", "people", "ሠራተኛ", 3000, 3000, 3000, 3000, 3000),
        (8, "out", "transport", "ጭነት", 1500, 1800, 1400, 1300, 1250),
        (12, "in", "received", "አልማዝ", 12000, 0, 8000, 0, 0),
        (16, "out", "utilities", "መብራት", 860, 790, 810, 760, 740)],
}


def made_up(customer_id: str, today: date, available: Decimal = Decimal(0)) -> list[Transaction]:
    """Oldest first, all in the customer's first account, whose balance today is the end of the story."""
    rows = []
    for day, side, kind, party, *amounts in EVERY_MONTH.get(customer_id, ()):
        for back, amount in enumerate(amounts):
            first, last = month_of(today, back)
            at = min(first + timedelta(day - 1), last)
            if amount and at <= today:
                rows.append(Transaction(at, side, Decimal(amount), kind, party))
    rows.sort(key=lambda t: t.day)
    done = []
    for t in reversed(rows):
        done.append(replace(t, balance=available))
        available += t.amount if t.side == "out" else -t.amount
        if available < 0:  # early in a month the salary is more than what is left: some of it then went to another own account
            moved = (-available // 100 + 1) * 100
            last = done.pop()
            done += [Transaction(t.day, "out", moved, OWN, "ወደ ሌላ ሂሳቤ", last.balance), replace(last, balance=last.balance + moved)]
            available += moved
    return done[::-1]
