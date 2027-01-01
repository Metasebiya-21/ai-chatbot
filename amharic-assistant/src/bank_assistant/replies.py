"""Every fixed Amharic sentence the assistant can say, in one place for a native speaker to review.

Balances and names are filled in from the bank's response, never written by a model.
"""

from __future__ import annotations

from decimal import Decimal

from bank_assistant.models import Account, Option, Route

SHOW_BALANCE = Option("ቀሪ ሂሳብ", "ቀሪ ሂሳቤ ስንት ነው?")
ASK_FEES = Option("የማስተላለፊያ ክፍያ", "ገንዘብ ለማስተላለፍ ክፍያው ስንት ነው?")
ASK_HOURS = Option("የሥራ ሰዓት", "ቅርንጫፍ ስንት ሰዓት ይከፈታል?")
SPECIALIST = Option("የባለሙያ እርዳታ", "ከባለሙያ ጋር አገናኘኝ")
START = (SHOW_BALANCE, ASK_FEES, ASK_HOURS)

NICE_TO_MEET = "ሰላም {name}፣ ስለተዋወቅን ደስ ብሎኛል። ምን ልርዳዎት?"
GREETING = "ሰላም! ቀሪ ሂሳብዎን ላሳይዎት ወይም ስለ ባንኩ አገልግሎት ጥያቄዎን ልመልስ እችላለሁ።"
NOT_UNDERSTOOD = "ይቅርታ፣ ጥያቄዎን በደንብ አልተረዳሁም። ከእነዚህ አንዱን ነው የፈለጉት?"
SAY_AGAIN = "ይቅርታ፣ በደንብ አልሰማሁዎትም። እባክዎ እንደገና ይንገሩኝ።"
NOT_SURE = "ለዚህ እርግጠኛ መልስ አላገኘሁም። ከእነዚህ አንዱን ነው የፈለጉት?"
NO_ANSWER = "ለዚህ ጥያቄ በባንኩ ሰነዶች ውስጥ መልስ አላገኘሁም። ባለሙያ ሊረዳዎት ይችላል።"
OFF_TOPIC = "ይቅርታ፣ በዚህ ልረዳዎት አልችልም። ቀሪ ሂሳብዎን ላሳይዎት ወይም ስለ ባንኩ አገልግሎት ልመልስ እችላለሁ።"
# Nobody stands behind the demo, so it must not offer to connect anyone. Change this when bank staff can take over a chat.
HANDOFF = "ይህ የሙከራ ማሳያ ስለሆነ ከባለሙያ ጋር ላገናኝዎት አልችልም። እባክዎ በአቅራቢያዎ ወዳለ የባንኩ ቅርንጫፍ ይሂዱ።"
WHO = "እኔ {bank} ዲጂታል ረዳት ነኝ፣ ሰው አይደለሁም። "
APP_NAME = "መተግበሪያው {app} ይባላል። "
WHAT_I_DO = ("ቀሪ ሂሳብዎን ማሳየት፣ ስለ ባንኩ አገልግሎት ጥያቄዎን መመለስ እና የዝውውር ዝርዝር ማዘጋጀት እችላለሁ። "
             "ሂሳብ መክፈት ወይም ገንዘብ መላክ አልችልም።")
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


LEFT = "ከ{name} {taken} ብር ቢወጣ {left} ይቀራል።"


def left(accounts: list[Account], taken: int) -> str:
    """What stays in each account when an amount goes out. Worked out here, never by the model."""
    able = [a for a in accounts if a.status == "active" and a.available >= taken]
    return " ".join(LEFT.format(name=a.name, taken=f"{taken:,}", left=money(a.available - taken, a.currency)) for a in able) or NOT_ENOUGH


def account_not_held(wanted: str) -> str:
    return NOT_HELD.format(wanted=wanted)

# ---------- transfers and bills, one question at a time (flows.py) ----------
ASK = {
    "recipient": "ለማን ልላክ?",
    "amount": "ስንት ብር ነው?",
    "way": "በዚሁ ባንክ ሂሳብ ነው፣ ወደ ሌላ ባንክ ነው ወይስ በስልክ ቁጥር?",
    "bank": "ወደ የትኛው ባንክ ነው?",
    "wallet": "ወደ የትኛው ዋሌት ነው?",
    "number": "እባክዎ የተቀባዩን የሂሳብ ቁጥር ይንገሩኝ።",
    "bill": "የምን ክፍያ ነው? ለምሳሌ የመብራት፣ የውሃ ወይም የኢንተርኔት።",
}
WHICH_BANK = "በዚሁ ባንክ ሂሳብ ነው ወይስ ወደ ሌላ ባንክ?"
BOTH_BANKS = "ሁለቱንም ሰማሁ። "
NOT_AN_ACCOUNT = "ይህ ስልክ ቁጥር ይመስላል። እባክዎ የተቀባዩን የሂሳብ ቁጥር ይንገሩኝ፣ ወይም በስልክ ቁጥር ልላክ?"
NO_NUMBER = "የሂሳብ ቁጥሩን ካላወቁ በስልክ ቁጥር መላክ እንችላለን። ካወቁት ደግሞ ትክክለኛውን ቁጥር ይንገሩኝ።"  # it was wrong, or the customer does not have it
NUMBER_UNCLEAR = "ቁጥሩን በደንብ አልሰማሁትም። እባክዎ ቁጥሮቹን አንድ በአንድ ይንገሩኝ።"
# A number is read back digit by digit (spoken.py): only the customer can tell that a digit is missing.
CHECK_NUMBER = "የሰማሁት ቁጥር {number} ነው። ትክክል ነው?"
CHECK_LENGTH = ("የሰማሁት ቁጥር {number} ነው፣ {heard} አሃዝ። {bank} የሂሳብ ቁጥር ግን አብዛኛውን ጊዜ {usual} አሃዝ ነው። "
                "ትክክል ነው?")
RIGHT_OR_WRONG = (Option("አዎ፣ ትክክል ነው", "አዎ ትክክል ነው"), Option("አይ፣ እንደገና ልንገርዎት", "አይ እንደገና"))
ASK_PHONE = "እባክዎ የተቀባዩን ስልክ ቁጥር ይንገሩኝ።"
WAYS = (Option("በዚሁ ባንክ", "በዚሁ ባንክ"), Option("ወደ ሌላ ባንክ", "ወደ ሌላ ባንክ"), Option("በስልክ ቁጥር", "በስልክ ቁጥር"))
NOT_ENOUGH = "በሂሳብዎ ያለው ገንዘብ ለዚህ አይበቃም።"
REVIEW_TRANSFER = "የዝውውሩ ዝርዝር ይህ ነው። እባክዎ ያረጋግጡ።"
REVIEW_BILL = "የክፍያው ዝርዝር ይህ ነው። እባክዎ ያረጋግጡ።"
SERVICE = {"own": "በባንኩ ውስጥ መላክ", "other": "ወደ ሌላ ባንክ መላክ", "phone": "በስልክ ቁጥር መላክ", "wallet": "ወደ ዋሌት መላክ",
           "bill": "የቢል ክፍያ", "airtime": "የአየር ሰዓት"}
ROWS = {"recipient": "ተቀባይ", "bank": "ባንክ", "wallet": "ዋሌት", "number": "የሂሳብ ቁጥር", "amount": "መጠን", "bill": "የክፍያ ዓይነት",
        "from": "ከሂሳብ"}
PHONE_ROW = "ስልክ ቁጥር"
NOW_TO = "ተቀባዩ አሁን {name} ነው።"  # the number given before is read back right after it
NEW_TRANSFER = "እሺ፣ አዲስ ጥያቄ እንጀምር።"
CANCELLED = "እሺ፣ ተሰርዟል። ምንም አልተላከም።"
SAY_YES = "ለማረጋገጥ «አዎ» ይበሉ፣ ለመተው «ተወው» ይበሉ።"
CONFIRMED = "ይህ ማሳያ ስለሆነ ምንም አልተላከም። በእውነተኛው መተግበሪያ እዚህ ላይ በፒንዎ ያጸድቃሉ።"
# The customer may harm themselves, or somebody threatens them. No money, no questions, and no phone number until one is confirmed.
IN_DANGER = "ይህን በመስማቴ በጣም አዝናለሁ፣ ብቻዎን አይደሉም። የገንዘቡ ጉዳይ ይቆይ። እባክዎ አሁኑኑ ለሚያምኑት ሰው ይንገሩ። አደጋ ላይ ከሆኑ በአቅራቢያዎ ወዳለ ሐኪም ቤት ወይም ፖሊስ ጣቢያ ይሂዱ።"
MAYBE_FRAUD = "ይጠንቀቁ፣ ይህ ማጭበርበር ሊሆን ይችላል። ማንም ቢጠይቅዎት ገንዘብ አይላኩ፣ ፒንዎን ወይም ኮድ አይንገሩ። በመጀመሪያ ባለሙያችንን ያማክሩ።"
NOT_CERTAIN = "ስለዚህ ጉዳይ ከባንኩ እርግጠኛ መረጃ የለኝም።"  # in place of a promise that no page holds
NOTHING_OPEN = "የተጀመረ ጥያቄ የለም። በምን ልርዳዎት?"
NOTED = "እሺ፣ አስታውሳለሁ። በምን ልርዳዎት?"  # after a message that only told something
NOT_TOLD = "ይህን አልነገሩኝም።"
MORE_ON_PAGE = "ገደቦቹንና ዝርዝሩን ከታች ያለውን ርዕስ በመንካት ያገኛሉ።"  # after an explanation that left out a number of its page
NOTHING_ABOUT = "ስለ {name} ይህን የሚመልስ የጸደቀ መረጃ የለኝም።"  # the bank's other product, and no document answers it
BALANCE_SHOWN = "ቀሪ ሂሳብ በመተግበሪያው ታይቷል።"  # what is remembered of a balance: that it was shown
RESUME = Option("የጀመርኩትን ቀጥል", "የጀመርኩትን ቀጥል")
NOT_CAUGHT = "ይቅርታ፣ አልያዝኩትም።"


def who(bank: str = "የባንኩ", app: str = "") -> str:
    """"Who are you?" With the bank's own names, if there is a file with them (names.py)."""
    return WHO.format(bank=bank if bank.startswith("የ") else f"የ{bank}") + (APP_NAME.format(app=app) if app else "") + WHAT_I_DO
