"""How a reply sounds: the same facts as on the screen, with every number as Amharic words.

The voice model must never see digits. "18,450.75 ብር" has to be heard as one exact amount, so plain
code turns it into words and a test checks every step.
"""

from __future__ import annotations

import re
from decimal import Decimal

from bank_assistant.models import Reply, ReplyKind
from bank_assistant.replies import STATUS

_UNITS = ("ዜሮ", "አንድ", "ሁለት", "ሦስት", "አራት", "አምስት", "ስድስት", "ሰባት", "ስምንት", "ዘጠኝ")
_TENS = ("", "አስር", "ሃያ", "ሠላሳ", "አርባ", "ሃምሳ", "ስድሳ", "ሰባ", "ሰማንያ", "ዘጠና")
_SCALES = ((10**9, "ቢሊዮን"), (10**6, "ሚሊዮን"), (1000, "ሺህ"), (100, "መቶ"))


def words(n: int) -> str:
    """18450 -> አስራ ስምንት ሺህ አራት መቶ ሃምሳ"""
    if n < 10:
        return _UNITS[n]
    for size, name in _SCALES:
        if n >= size:
            head, rest = divmod(n, size)
            return f"{words(head)} {name}" + (f" {words(rest)}" if rest else "")
    tens, unit = divmod(n, 10)
    if not unit:
        return _TENS[tens]
    return f"{'አስራ' if tens == 1 else _TENS[tens]} {_UNITS[unit]}"


def digits(run: str) -> str:
    """4410 -> አራት አራት አንድ ዜሮ, for account and phone numbers."""
    return " ".join(_UNITS[int(d)] for d in run)


def money(amount: Decimal, currency: str = "ETB") -> str:
    birr, cents = divmod(int((abs(amount) * 100).to_integral_value()), 100)
    unit = "ብር" if currency == "ETB" else currency
    said = f"{words(birr)} {unit}" + (f" ከ{words(cents)} ሳንቲም" if cents else "")
    return f"ከዜሮ በታች {said}" if amount < 0 else said


# Numbers the bank's documents say digit by digit, not as an amount.
_PHONE = re.compile(r"(?<=በ)8000(?=\s+(?:ደው|ይደው))")


# Codes to dial (*123#), the start of a phone number (+251), and example PINs are also said digit by digit.
_CODE = re.compile(r"\*(\d+)#|\+(\d+)|(?<=እንደ )(\d{4})(?= ወይም \d{4})|(?<=\d{4} ወይም )(\d{4})")


def _code(m: re.Match) -> str:
    if m[1]:
        return f"ኮከብ {digits(m[1])} መሰላል"
    return f"ፕላስ {digits(m[2])}" if m[2] else digits(m[3] or m[4])


# "1000 2233 4455 6": an account or phone number in groups. The commas make short pauses.
_GROUPS = re.compile(r"(?<![\d,.])\d{4}(?: \d{4})* \d{1,4}(?![\d,.])")


def _number(m: re.Match) -> str:
    whole, _, part = m[0].replace(",", "").partition(".")
    return words(int(whole)) + (f" ነጥብ {digits(part)}" if part else "")


def text(written: str) -> str:
    """Replace every number in a written sentence with words."""
    written = _GROUPS.sub(lambda m: "፣ ".join(map(digits, m[0].split())), written)
    out = _PHONE.sub(lambda m: digits(m[0]), _CODE.sub(_code, written))
    out = re.sub(r"(\d{1,2}):(\d{2})", lambda m: words(int(m[1])) + ("" if m[2] == "00" else f" ሰዓት ከ{words(int(m[2]))} ደቂቃ"), out)
    out = re.sub(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", _number, out)
    out = re.sub(r"[«»“”()]", "", out).replace("!", "።")
    return re.sub(r"\s+", " ", out).strip()


def reply(r: Reply) -> str:
    """What to read out for a reply. Balances come from the accounts, not from the sentence."""
    if r.card:  # from the checked rows, so what is heard is what is shown
        rows = [f"{name} {digits(re.sub(' ', '', value)) if re.fullmatch(r'[+0-9 ]{8,}', value) else text(value)}" for name, value in r.card.rows]
        first, _, rest = r.text.partition("።")
        return f"{text(first)}። {r.card.service}፣ {'፣ '.join(rows)}።" + (f" {text(rest)}" if rest.strip() else "")
    if r.kind is not ReplyKind.BALANCE or not r.accounts:
        said = text(r.text)
        if r.options and r.kind is ReplyKind.UNSURE:
            said += "".join(f" {text(o.label).rstrip('?')}።" for o in r.options)  # one sentence each, so each can be a ready clip
        return said
    lines = []
    if len(r.accounts) > 1:
        lines.append(text(r.text))
    elif (before := r.text.partition("በእርስዎ")[0].strip()):
        lines.append(text(before))
    for a in r.accounts:
        status = f" ይህ ሂሳብ {STATUS[a.status]} ነው።" if a.status in STATUS else ""
        # የቁጠባ ሂሳብ -> በቁጠባ ሂሳብ: "in" replaces the leading "of".
        lines.append(f"በ{a.name.removeprefix('የ')} ውስጥ {money(a.available, a.currency)} አለ።{status}")
    return " ".join(lines)
