"""Amharic text handling shared by the router, the search and the balance path. Standard library only.

Amharic writes the same sound with different letters (ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ, ጸ/ፀ) and glues short
words onto nouns (ለ "to", በ "in", የ "of", ከ "from"; endings such as ዬ "my"). Matching raw
strings therefore misses most of what a customer means.
"""

from __future__ import annotations

import re
import unicodedata


def _fold_table() -> dict[int, str]:
    table: dict[int, str] = {}
    for src, dst in (("ሐ", "ሀ"), ("ኀ", "ሀ"), ("ሠ", "ሰ"), ("ዐ", "አ"), ("ጸ", "ፀ")):
        for i in range(7):
            table[ord(src) + i] = chr(ord(dst) + i)
    for src, dst in (("ሃ", "ሀ"), ("ሓ", "ሀ"), ("ኃ", "ሀ"), ("ኣ", "አ"), ("ዓ", "አ")):
        table[ord(src)] = dst
    return table


_FOLD = _fold_table()

# Longest first, so እንደ is tried before እ-. A prefix is removed only if two letters remain.
_PREFIXES = ("ስለ", "እንደ", "ወደ", "የ", "በ", "ለ", "ከ")
_SUFFIXES = ("ዎቼን", "ዎቼ", "ዎችን", "ዎች", "ኛውን", "ኛው", "ውን", "ዬን", "ቱን", "ዋን", "ዬ", "ው", "ን", "ቱ", "ዋ", "ና", "ስ", "ም")


def fold(text: str) -> str:
    """One spelling per sound, no punctuation, lower-case Latin."""
    text = unicodedata.normalize("NFC", text or "").translate(_FOLD).lower()
    text = re.sub(r"(?<=\d)[,፣](?=\d{3})", "", text)
    # Combining marks (category M) stay: dropping them would change Latin and Ethiopic letters.
    return " ".join("".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in text).split())


def tokens(text: str) -> list[str]:
    return fold(text).split()


def _to_sixth_order(ch: str) -> str:
    """ሳቤ -> ሳብ: the last vowel carries "my"/"the", so compare words without it."""
    code = ord(ch)
    if 0x1200 <= code <= 0x1357 and (code - 0x1200) % 8 < 7:
        return chr(code - (code - 0x1200) % 8 + 5)
    return ch


def stem(token: str) -> str:
    """A light stem for search: strip one glued preposition, one ending and the last vowel."""
    if not ("\u1200" <= token[:1] <= "\u137f"):
        return token
    for p in _PREFIXES:
        if token.startswith(p) and len(token) - len(p) >= 2:
            token = token[len(p):]
            break
    for s in _SUFFIXES:
        if token.endswith(s) and len(token) - len(s) >= 2:
            token = token[: -len(s)]
            break
    # Plural -ኦች: ልጆች -> ልጅ, ካርዶች -> ካርድ.
    if len(token) >= 3 and token[-1] == "ች" and (ord(token[-2]) - 0x1200) % 8 == 6:
        token = token[:-1]
    return token[:-1] + _to_sixth_order(token[-1])


def stems(text: str) -> list[str]:
    return [stem(t) for t in tokens(text)]


_SECRET = re.compile(r"\+?\d(?:[\s-]?\d){3,}")


def mask(text: str) -> str:
    """Hide PINs, phone and account numbers (any run of four or more digits) before anything is logged."""
    return _SECRET.sub("••••", text)


# English words written in Amharic or Latin letters, as people mix them -> the words the router and the rules know.
_MIXED = [(re.compile(p, re.I), to) for p, to in (
    (r"\s*(?<![a-z])(?:birr?|etb)(?![a-z])", " ብር"),
    (r"(?<!\S)(?:ትራንስፈር|ትራንስፐር|ሴንድ|transfer|send)\s+(?:አድርግ|አርግ)", "አስተላልፍ"),
    (r"(?<!\S)(?:ቼክ|check)\s+(?:አድርግልኝ|አርግልኝ|አድርጊልኝ|አድርጉልኝ|አድርግ|አርግ)", "አሳየኝ"),
    (r"(?<!\S)አካውንቴን\s+(?=አሳየ|አሳይ|ማየት|ልይ)", "ሂሳቤን "),  # the router's data has አካውንቴን mostly in requests to freeze it
    (r"(?<!\S)(?:ብሎክ|block)\s+(?:አድርግ|አርግ)", "አግድ"),
)]
# "ለአበበ" is often written as it is said, "ላበበ". Only known names are taken apart: ላቀው is a name of its own.
_NAMES = frozenset(fold(
    "አበበ አበበች አበራ አልማዝ አስቴር አለሙ አለማየሁ አለም አለምነሽ አማኑኤል አሸናፊ አንተነህ አቤል አብርሃም አብዱ አህመድ አሊ አሚና አደም "
    "አዳም አዲሱ አዱኛ አዜብ አያሌው አየለች አይዳ አስፋው አሰፋ አስራት አስቻለው አስማማው አበባው አበባ አክሊሉ አንዱአለም አትንኩት አያና").split())


def usual_words(text: str) -> str:
    """The message with mixed-in English words, and names joined to ለ, written the usual way."""
    for pattern, usual in _MIXED:
        text = pattern.sub(usual, text)
    text = re.sub(r"(?<!\S)ላ(\w+)", lambda m: f"ለአ{m[1]}" if fold("አ" + m[1]) in _NAMES else m[0], text)
    return _finished(text)


# The two words that ask for a transfer, for when the end was cut off: አስተላል, ማስተላ.
_TRANSFERS = (("አስተላልፍልኝ", "አስተላልፍልኝ"), ("ማስተላለፍ", "ማስተላለፍ እፈልጋለሁ"))


def _finished(text: str) -> str:
    """Finishes a cut-off "transfer" at the end of the message. Only the last word, and never a name or an amount."""
    before, _, last = text.rstrip(" ።.!").rpartition(" ")
    heard = _consonants(fold(last))
    for word, whole in _TRANSFERS:
        if len(heard) >= 4 and heard[:4] == _consonants(word)[:4] and _consonants(word).startswith(heard) and (
                len(heard) < len(_consonants(word)) and fold(last) not in ("አስተላልፍ", "አስተላልፊ", "አስተላለፈ")):
            return f"{before} {whole}".strip()
    return text


def _consonants(word: str) -> str:
    return "".join(map(_to_sixth_order, word))


def heard_dont(text: str) -> bool:
    """"Don't send / transfer / pay" with a wrong vowel or a lost ending, as speech recognition writes it: አተላክ, ገንዘቡን አታስተማ.

    The አ and the ት carry the "don't", so both must be there. A half verb counts only as the last word, where it was cut off.
    """
    words = tokens(text)
    for i, word in enumerate(words):
        if not (m := re.search(r"^.?አ[ተ-ቶ](\w+)$", word)):
            continue
        verb, last = _consonants(m[1]), i == len(words) - 1
        if re.match("ልክ|ስትልልፍ|ክፍል", verb) or last and (verb == "ል" or re.match("ስት|ክፍ", verb)):
            return True
    return False
