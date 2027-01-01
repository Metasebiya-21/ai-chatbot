"""Names in a reply about the customer's money: each must be known, and a sum beside it must be that person's or shop's.

The model only lists the names and sums that the reply holds. Whether they are right is decided here, from the looked-up facts."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from bank_assistant.amharic import fold, stem
from bank_assistant.models import Transaction

BEFORE = "ለከበየ"  # to, from, at, of: one letter in front of a name
AFTER = "ንምስና"
SUM = re.compile(r"(\d[\d,]*(?:\.\d+)?) ብር")


def wrong(named: list[tuple[str, str]], facts: tuple[str, ...], rows: tuple[Transaction, ...], told: str, about: str = "", parties: tuple[str, ...] = ()) -> str:
    """Why these names may not be shown, or "". told: what the customer said and what the assistant remembers. about: the one the look-up was for.
    parties: every registered name in the account. Its first letter belongs to it, also when it looks like "from" or "to"."""
    whole = {w for p in parties for w in re.findall(r"[^\W\d_]+", fold(p))}
    data = " ".join([*facts, *(t.party for t in rows)])
    for name, amount in named:
        words = [w for w in re.findall(r"[^\W\d_]+", fold(name)) if len(w) > 1]
        if not all(known(w, data, whole) or known(w, told, whole) or _yours(w, told) for w in words):
            return "a name that is not in the data"
        if not amount or about and all(known(w, about) for w in words):
            continue
        sums = _sums(words, facts, rows)
        if sums and _number(amount) not in sums:
            return "a sum that is not this name's"
    return ""


def broken(reply: str, parties: tuple[str, ...]) -> bool:
    """Does a registered name stand in the reply with a wrong word in front, such as a first name that lost a letter?"""
    said = re.findall(r"[^\W\d_]+", fold(reply))
    names = [re.findall(r"[^\W\d_]+", fold(p)) for p in dict.fromkeys(parties)]
    pairs = [(tuple(name[i:i + 2]), name[i - 1]) for name in names for i in range(1, len(name) - 1)]
    for pair, first in pairs:
        if sum(p == pair for p, _ in pairs) > 1:
            continue  # "PLC" behind many names
        for j in range(len(said) - 1):
            if tuple(said[j:j + 2]) == pair and not (j and said[j - 1] in (first, *(b + first for b in BEFORE))):
                return True
    return False


def _sums(words: list[str], facts: tuple[str, ...], rows: tuple[Transaction, ...]) -> set[Decimal]:
    """What the data gives for this name: its own entries, and the first sum behind it in a fact. Empty: the data cannot tell."""
    out = {t.amount for t in rows if all(known(w, t.party) for w in words)}
    for part in (p for f in facts for p in re.split(r" / |(?<=ወጪ) እና ", f)):
        text = fold(part)
        ends = [text.find(next(v for v in _ways(w) if v in text)) for w in words if any(v in text for v in _ways(w))]
        if words and len(ends) == len(words) and (m := SUM.search(part if len(part) == len(text) else text, max(ends))):
            out |= {_number(x[1]) for x in SUM.finditer(part if len(part) == len(text) else text, m.start())}
    return out


def _number(text: str) -> Decimal | None:
    try:
        return Decimal(text.replace(",", "").rstrip("."))
    except InvalidOperation:
        return None


def _ways(word: str) -> list[str]:
    """The word as it stands, then without a small letter in front or behind."""
    ways = [word] + ([word[1:]] if word[0] in BEFORE and len(word) > 2 else [])
    return ways + [w[:-1] for w in ways if w[-1] in AFTER and len(w) > 2]


def known(word: str, text: str, whole: set[str] = frozenset()) -> bool:
    """Is this name in the text? Exactly, but for "to", "from", "and" and the like around either one."""
    have = {v for w in re.findall(r"[^\W\d_]+", fold(text)) for v in ([w] if w in whole else _ways(w))}
    return any(v in have for v in _ways(word))


def _yours(word: str, told: str) -> bool:
    """ "My mother" comes back as "your mother", "my child" as "the children"."""
    if word[-1] not in "ዎች":
        return False
    return stem(word.removesuffix("ዎ")) in {stem(w) for w in re.findall(r"[^\W\d_]+", fold(told))}
