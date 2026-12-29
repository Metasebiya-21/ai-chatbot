"""Every fixed Amharic sentence the assistant can say, in one place for a native speaker to review.

Balances and names are filled in from the bank's response, never written by a model.
"""

from __future__ import annotations

from decimal import Decimal

from bank_assistant.models import Account, Option, Route

SHOW_BALANCE = Option("ቀሪ ሂሳብ", "ቀሪ ሂሳቤ ስንት ነው?")
ASK_FEES = Option("የማስተላለፊያ ክፍያ", "ገንዘብ ለማስተላለፍ ክፍያው ስንት ነው?")
ASK_HOURS = Option("የሥራ ሰዓት", "ቅርንጫፍ ስንት ሰዓት ይከፈታል?")
SPECIALIST = Option("ባለሙያ አገናኘኝ", "ከባለሙያ ጋር አገናኘኝ")
START = (SHOW_BALANCE, ASK_FEES, ASK_HOURS)

GREETING = "ሰላም! ቀሪ ሂሳብዎን ላሳይዎት ወይም ስለ ባንኩ አገልግሎት ጥያቄዎን ልመልስ እችላለሁ።"
NOT_UNDERSTOOD = "ይቅርታ፣ ጥያቄዎን በደንብ አልተረዳሁም። ከእነዚህ አንዱን ነው የፈለጉት?"
NOT_SURE = "ለዚህ እርግጠኛ መልስ አላገኘሁም። ከእነዚህ አንዱን ነው የፈለጉት?"
NO_ANSWER = "ለዚህ ጥያቄ በባንኩ ሰነዶች ውስጥ መልስ አላገኘሁም። ባለሙያ ሊረዳዎት ይችላል።"
OFF_TOPIC = "ይቅርታ፣ በዚህ ልረዳዎት አልችልም። ቀሪ ሂሳብዎን ላሳይዎት ወይም ስለ ባንኩ አገልግሎት ልመልስ እችላለሁ።"
HANDOFF = "ከባለሙያ ጋር ላገናኝዎት እችላለሁ። ይህን ውይይት ያያሉ፤ እንደገና ማስረዳት አያስፈልግዎትም።"
TOO_LONG = "መልእክቱ በጣም ረጅም ነው። እባክዎ በአጭሩ ይጠይቁ።"
NO_ACCOUNT_DATA = "አሁን ከባንኩ ሲስተም ሂሳብዎን ማግኘት አልቻልኩም። እባክዎ ትንሽ ቆይተው እንደገና ይሞክሩ።"
NO_ACCOUNTS = "በስምዎ የተከፈተ ሂሳብ አላገኘሁም።"
OWN_ACCOUNTS_ONLY = "ለደህንነት ሲባል የእርስዎን ሂሳብ ብቻ ነው ማሳየት የምችለው።"
OTHER_BANK = "የማየው በዚህ ባንክ ያሉ ሂሳቦችዎን ብቻ ነው።"
PIN_IN_CHAT = "ፒን ወይም የይለፍ ቃል እዚህ አይጻፉ። ለማንም አይንገሩ፤ እኔም በፍጹም አልጠይቅዎትም።"

LATER = {
    Route.TRANSFER: "ገንዘብ ማስተላለፍ በዚህ ረዳት ገና አልተጀመረም። ከመተግበሪያው «ማስተላለፍ» ገጽ መላክ ይችላሉ። ምንም ገንዘብ አልተላከም።",
    Route.CARD: "ካርድ ማገድ ወይም መክፈት በዚህ ረዳት ገና አልተጀመረም። ካርድዎ አልታገደም።",
    Route.SPENDING: "ወጪዎችን እና ግብይቶችን ማሳየት በዚህ ረዳት ገና አልተጀመረም። በመተግበሪያው «ግብይቶች» ገጽ ላይ ያገኟቸዋል።",
    Route.BILL: "ክፍያ መክፈል በዚህ ረዳት ገና አልተጀመረም። ከመተግበሪያው «ክፍያዎች» ገጽ መክፈል ይችላሉ። ምንም ክፍያ አልተፈጸመም።",
}

NOTHING_SENT = "ይህ ማሳያ ነው፤ ምንም አልተላከም፣ ምንም አልተከፈለም።"
NO_ADVICE = "ለዚህ የጸደቀ ምክር የለኝም። እባክዎ ወደ ቅርንጫፍ ይሂዱ ወይም ወደ ባንኩ ይደውሉ።"
ADVICE_DRAFT = "ረቂቅ፣ በባንክ ባለሙያ ገና አልተረጋገጠም"
CANCEL = Option("ተወው", "አይ ተወው")

STATUS = {"dormant": "የቦዘነ", "blocked": "የታገደ"}


def money(amount: Decimal, currency: str) -> str:
    return f"{amount:,.2f} {'ብር' if currency == 'ETB' else currency}"


ONE_BALANCE = "በእርስዎ {name} ({number}) ያለው ቀሪ ገንዘብ {money} ነው።"
MANY_BALANCES = "የእርስዎ ሂሳቦች እነዚህ ናቸው።"
NOT_HELD = "{wanted} የለዎትም። ያሉዎት ሂሳቦች እነዚህ ናቸው።"


def balance(accounts: list[Account]) -> str:
    if len(accounts) == 1:
        a = accounts[0]
        note = f" ይህ ሂሳብ {STATUS[a.status]} ነው።" if a.status in STATUS else ""
        return ONE_BALANCE.format(name=a.name, number=a.masked, money=money(a.available, a.currency)) + note
    return MANY_BALANCES


def account_not_held(wanted: str) -> str:
    return NOT_HELD.format(wanted=wanted)
