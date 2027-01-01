"""Made-up transactions of the demo customers, counted back from today, so that "this month" always holds something.

They tell a story that can be checked: for Selam, payments to one business rise and to another fall, and she moves money between her own accounts."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal

from bank_assistant.models import Transaction
from bank_assistant.spending import OWN, month_of

# Every name is made up. A record holds what a bank has: the registered name, the type of transaction, and the reason if the customer wrote one.
# day of the Ethiopian month, side, type, registered name, reason, then the amount this month, last month, two, three and four months ago (0: none)
EVERY_MONTH = {
    "selam": [
        (1, "in", "salary", "ጮራ ምሕንድስና ኃ.የተ.የግ.ማ", "", 24500, 24500, 24500, 23000, 23000),
        (2, "out", "transfer", "ከበደ መንግሥቱ አያሌው", "የቤት ኪራይ", 7500, 7500, 7500, 7000, 7000),
        (2, "out", OWN, "ሰላም ተፈሪ በላይ", "የልጆች ቁጠባ", 1000, 1000, 1000, 500, 500),
        (3, "out", "payment", "ሙሉጌታ አበራ ደምሴ", "", 1640, 1480, 1550, 1390, 1420),
        (4, "out", "payment", "ፈለቀ ጎዳና ትራንስፖርት አ.ማ", "", 350, 900, 820, 760, 700),
        (5, "out", "bill", "ብሩህ ዘር ትምህርት ቤት", "", 2800, 2800, 2800, 2800, 0),
        (6, "out", "payment", "ትዕግሥት ለማ ካሣ", "", 480, 220, 260, 180, 200),
        (7, "out", "transfer", "አበበ ተስፋዬ ወልዴ", "", 1500, 0, 2000, 1000, 0),
        (8, "out", "airtime", "ምሥራቅ ቴሌኮም አ.ማ", "", 200, 200, 150, 200, 150),
        (9, "in", "transfer", "ሄኖክ ታደሰ በቀለ", "", 3000, 0, 1200, 0, 0),
        (10, "out", "bill", "የምሥራቅ ኤሌክትሪክ አገልግሎት", "", 420, 390, 405, 380, 370),
        (11, "out", "payment", "ዘነበች እና ልጆቿ ኃ.የተ.የግ.ማ", "", 950, 400, 350, 420, 0),
        (12, "out", "bill", "ምሥራቅ ቴሌኮም አ.ማ", "", 999, 999, 999, 999, 999),
        (13, "out", "payment", "ፋጡማ አህመድ ሁሴን", "", 720, 680, 640, 700, 610),
        (14, "out", "payment", "ፈለቀ ጎዳና ትራንስፖርት አ.ማ", "", 280, 750, 690, 0, 640),
        (15, "out", "payment", "ሰናይት ፋርማሲ", "", 0, 560, 0, 310, 0),
        (16, "out", "payment", "ናርዶስ ኃይሌ ንጉሤ", "", 1850, 0, 900, 0, 2400),
        (17, "out", "payment", "ዘነበች እና ልጆቿ ኃ.የተ.የግ.ማ", "", 1120, 380, 0, 300, 250),
        (18, "out", "cash", "", "", 1000, 1500, 1000, 1000, 1500),
        (18, "out", "fees", "", "የኤቲኤም ክፍያ", 10, 10, 10, 10, 10),
        (19, "out", "transfer", "አልማዝ ግርማ ኃይሉ", "", 1000, 1000, 1000, 1000, 1000),
        (19, "out", "fees", "", "የማስተላለፊያ ክፍያ", 12, 12, 12, 12, 12),
        (21, "out", "bill", "የምሥራቅ ውሃ አገልግሎት", "", 180, 165, 170, 160, 150),
        (22, "out", "payment", "ሙሉጌታ አበራ ደምሴ", "", 890, 1210, 1100, 950, 980),
        (26, "out", "payment", "ፈለቀ ጎዳና ትራንስፖርት አ.ማ", "", 400, 610, 580, 640, 500),
        (28, "out", "payment", "በላይነህ ወርቁ እና ወንድሞቹ", "", 600, 1300, 0, 750, 0),
        (30, "out", "fees", "", "ወርኃዊ የሂሳብ ክፍያ", 15, 15, 15, 15, 15)],
    "dawit": [
        (1, "in", "salary", "ጋራ ሕንፃ ተቋራጭ", "", 9200, 9200, 7000, 6400, 6500),
        (2, "out", "transfer", "ይርጋለም አስፋው ደስታ", "ኪራይ", 4000, 4000, 3500, 3500, 3500),
        (5, "out", "payment", "ሰይድ ሙሐመድ አሊ", "", 2600, 2600, 2000, 1900, 1950),
        (9, "out", "transfer", "ብርቱካን ዓለሙ ታፈሰ", "", 1800, 500, 500, 0, 0),
        (12, "out", "payment", "ቀበና አውቶቡስ ድርጅት", "", 620, 600, 580, 590, 600),
        (15, "out", "airtime", "ምሥራቅ ቴሌኮም አ.ማ", "", 450, 200, 200, 150, 200),
        (20, "out", "payment", "ዮዲት ሰለሞን አበበ", "", 780, 350, 300, 280, 310)],
    "hana": [
        (3, "in", "payment", "ዕለታዊ የነጋዴ ሽያጭ ገቢ", "", 38500, 31200, 29800, 27000, 25500),
        (4, "out", "transfer", "ነጋሽ እና ቤተሰቡ ጅምላ ንግድ", "", 24000, 21000, 19500, 18000, 17500),
        (6, "out", "transfer", "መሠረት ዳኜ ሞላ", "ደመወዝ", 3000, 3000, 3000, 3000, 3000),
        (8, "out", "transfer", "ገብሬ ሹሜ ዋቅጅራ", "", 1500, 1800, 1400, 1300, 1250),
        (12, "in", "transfer", "አልማዝ ግርማ ኃይሉ", "", 12000, 0, 8000, 0, 0),
        (16, "out", "bill", "የምሥራቅ ኤሌክትሪክ አገልግሎት", "", 860, 790, 810, 760, 740)],
}


def made_up(customer_id: str, today: date, available: Decimal = Decimal(0)) -> list[Transaction]:
    """Oldest first, all in the customer's first account, whose balance today is the end of the story."""
    rows = []
    for day, side, kind, party, reason, *amounts in EVERY_MONTH.get(customer_id, ()):
        for back, amount in enumerate(amounts):
            first, last = month_of(today, back)
            at = min(first + timedelta(day - 1), last)
            if amount and at <= today:
                rows.append(Transaction(at, side, Decimal(amount), kind, party, reason=reason))
    rows.sort(key=lambda t: t.day)
    done = []
    for t in reversed(rows):
        done.append(replace(t, balance=available))
        available += t.amount if t.side == "out" else -t.amount
        if available < 0:  # early in a month the salary is more than what is left: some of it then went to another own account
            moved = (-available // 100 + 1) * 100
            last = done.pop()
            done += [Transaction(t.day, "out", moved, OWN, "", last.balance), replace(last, balance=last.balance + moved)]
            available += moved
    return done[::-1]
