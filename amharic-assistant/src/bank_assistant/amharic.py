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
    """Hide PINs, phone and account numbers, in digits (any run of four or more) or in words, before anything is logged."""
    return _SECRET.sub("••••", hide(text))


# English words written in Amharic or Latin letters, as people mix them -> the words the router and the rules know.
_MIXED = [(re.compile(p, re.I), to) for p, to in (
    (r"\s*(?<![a-z])(?:birr?|etb)(?![a-z])", " ብር"),
    (r"(?<!\S)(?:ትራንስፈር|ትራንስፐር|ሴንድ|transfer|send)\s+(?:አድርግ|አርግ)", "አስተላልፍ"),
    (r"(?<!\S)(?:ቼክ|check)\s+(?:አድርግልኝ|አርግልኝ|አድርጊልኝ|አድርጉልኝ|አድርግ|አርግ)", "አሳየኝ"),
    (r"(?<!\S)አካውንቴን\s+(?=አሳየ|አሳይ|ማየት|ልይ)", "ሂሳቤን "),  # the router's data has አካውንቴን mostly in requests to freeze it
    (r"(?<!\S)(?:አክቲቬት|አክቲቭ|activate)\s+ማድረግ", "ማስጀመር"),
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


# ---------- secrets and numbers said in words ----------

_ONES = {fold(w): str(n) for n, w in enumerate("ዜሮ አንድ ሁለት ሶስት አራት አምስት ስድስት ሰባት ስምንት ዘጠኝ".split())}
_TENS = {fold(w): n for w, n in zip("አስር አስራ ሃያ ሰላሳ አርባ ሃምሳ ስልሳ ስድሳ ሰባ ሰማንያ ሰማኒያ ዘጠና".split(), "112345667889")}
_BIG = {fold(w) for w in "መቶ ሺ ሺህ ሽህ ሚሊዮን".split()}
# A PIN, password or code, named with any ending: ፒኔ, የፒኑ. Not ኮፒ ("copy"), which holds the same letters.
_SECRET_NAME = re.compile(r"(?<!\w)[የበከለ]?ፒ[ንኔኑኗ]|ይለፍ|ማረጋገጫ|ፓስወርድ|[ሚም][ስሥ][ጥጢ]ር\w*\s+(?:ቁጥ[ርሬሩ]|ኮድ)|(?<!\w)(?:pin|otp|password)(?!\w)", re.I)


def counted(text: str) -> set[int]:
    """How many of something, from one to nine, in words: "three children", "my second shop". Other numbers are read as amounts."""
    found = set()
    for word in fold(text).split():
        for w in (word, word[1:]) if word[0] in "የለበከ" else (word,):
            found |= {int(n) for one, n in _ONES.items() if n != "0" and len(one) <= len(w) <= len(one) + 3
                      and w[: len(one) - 1] + _to_sixth_order(w[len(one) - 1]) == one}
    return found


def names_secret(text: str) -> bool:
    return bool(_SECRET_NAME.search(text))


def _said_numbers(text: str) -> list[tuple[int, int, list[str]]]:
    """Every run of number words, or of short numbers, that stand next to each other: where it is, and its words."""
    runs: list[tuple[int, int, list[str]]] = []
    for m in re.finditer(r"\w+", text):
        word = fold(m[0])
        word = word if word in _ONES or word in _TENS or word in _BIG or re.fullmatch(r"\d{1,3}", word) else word[:-1] if word[-1:] in "ንምና" else word
        if not (word in _ONES or word in _TENS or word in _BIG or re.fullmatch(r"\d{1,3}", word)):
            continue
        if runs and re.fullmatch(r"[\s፣,.-]+", text[runs[-1][1]:m.start()]):
            runs[-1] = (runs[-1][0], m.end(), [*runs[-1][2], word])
        else:
            runs.append((m.start(), m.end(), [word]))
    return runs


def _digit_by_digit(words: list[str]) -> bool:
    """A phone or account number rather than an amount: "two three", "three forty" and zero are in no amount."""
    pairs = zip(words, words[1:])
    return len(words) >= 5 and ("ዜሮ" in words or any(a in _ONES and (b in _ONES or b in _TENS) or a in _TENS and b in _TENS for a, b in pairs))


# "አንድሺህ", "ሃምሳሁለት": number words written without the space between them.
_JOINED = re.compile(rf"(?:{'|'.join(sorted(map(re.escape, {*_ONES, *_TENS, *_BIG}), key=len, reverse=True))})")


def spaced_numbers(text: str) -> str:
    """Puts the space back into number words that were joined: "አንድሺህ ሃያሁለት" -> "አንድ ሺህ ሃያ ሁለት"."""
    def split(m: re.Match) -> str:
        word = fold(m[0])
        if word in _ONES or word in _TENS or word in _BIG or len(word) != len(m[0]):
            return m[0]
        for end in (len(word), len(word) - 1):  # "... ሁለትን": the ending stays on the last one
            if end < len(word) and word[-1] not in "ንምና":
                break
            parts, at = [], 0
            while at < end and (part := _JOINED.match(word, at, end)):
                parts.append(m[0][at:part.end()])
                at = part.end()
            if at == end and len(parts) > 1:
                return " ".join(parts) + m[0][end:]
        return m[0]
    # The microphone also writes "አምድ ሺ" for one thousand. Only before "thousand": the word itself means a column.
    text = re.sub(r"(?<!\w)[አኣዓዐ]ምድ\s*(?:ሺህ|ሺሕ|ሽህ|ሺ)(\w?)", lambda m: "አንድ ሺህ" + (m[1] and " " + m[1]), text)
    return re.sub(r"[^\W\d]+", split, text)


def _join(words: list[str]) -> set[str]:
    """Every way to write number words as digits, side by side: "twenty-two thirty-three" is 2233. A ten and the digit after it are
    one pair, as everybody says it. Only "hundred" leaves a choice: "two hundred five" is 205 or 200 and 5."""
    if not words:
        return {""}
    first, rest = words[0], words[1:]
    one = lambda w: w in _ONES and w != "ዜሮ" or w in "123456789"
    digit = lambda w: _ONES.get(w, w)
    if first == "መቶ" or one(first) and rest[:1] == ["መቶ"]:
        head, rest = ("1", rest) if first == "መቶ" else (digit(first), rest[1:])
        out = {head + "00" + tail for tail in _join(rest)}
        if rest and rest[0] in _TENS:
            out |= {head + tail for tail in _join(rest)}
        elif rest and one(rest[0]):
            out |= {head + "0" + digit(rest[0]) + tail for tail in _join(rest[1:])}
        return out
    if first in _TENS:
        out = {_TENS[first] + digit(rest[0]) + tail for tail in _join(rest[1:])} if rest and one(rest[0]) else set()
        if not out or rest[1:2] == ["መቶ"]:  # "twenty two hundred": 20 200 or 22 100
            out |= {_TENS[first] + "0" + tail for tail in _join(rest)}
        return out
    return set() if first in _BIG else {digit(first) + tail for tail in _join(rest)}


def _head(words: list[str]) -> tuple[str, int] | None:
    """A 1 and zeros said as one big number at the start: "ten thousand" -> 10000. How many words it took."""
    one = words[0] in ("አንድ", "1")
    for said, digits in ((["መቶ", "ሺህ"], "100000"), (["አስር", "ሺህ"], "10000"), (["አስር", "ሚሊዮን"], "10000000"), (["ሚሊዮን"], "1000000"), (["ሺህ"], "1000")):
        for skip in (1, 0) if one else (0,):
            part = ["ሺህ" if w in _BIG - {"መቶ", "ሚሊዮን"} else w for w in words[skip:skip + len(said)]]
            if part == said and not (skip and said[0] == "አስር"):
                return digits, skip + len(said)
    return None


def mostly_number(text: str) -> bool:
    """Nothing but a number, or a number and a word or two: "ቁጥሩ ... ነው". Not "one minute, please"."""
    text = spaced_numbers(text)
    numbers = sum(len(words) for _, _, words in _said_numbers(text)) + len(re.findall(r"\d{4,}", text))
    others = len(re.findall(r"\w+", text)) - numbers
    return numbers > 0 and (others == 0 or numbers >= 3 or bool(re.search(r"\d{4,}", text)))


def heard_digits(text: str) -> str:
    """All the digits in a message as far as they are certain, to say back what was heard. "" when they can be read in two ways."""
    out = ""
    for _, _, words in _said_numbers(spaced_numbers(text)):
        head = _head(words) or ("", 0)
        read = _join(words[head[1]:])
        if len(read) != 1:
            return ""
        out += head[0] + read.pop()
    return out


def said_number(text: str) -> tuple[set[str], str]:
    """An account number said in words that starts with "one thousand", in any grouping -> (what it can be, the text without it).

    "አንድ ሺህ አስራ አንድ ሃያ ሁለት ..." -> {"10001122..."}. More than one reading means that nobody can be sure."""
    for start, end, words in _said_numbers(text):
        if len(words) < 4 or re.match(r"\s*ብር", text[end:]):
            continue
        head = _head(words)
        if words[0] in ("አንድ", "1") and words[1] in ("ሶስት", "3") and words[2] == "ዜሮ":
            head = ("1000", 3)  # "one, three zeros"
        found = {head[0] + rest for rest in _join(words[head[1]:])} if head else set()
        if head and head[1] == 3 and words[2] == "ዜሮ":
            found |= _join(words)  # or one, three, zero
        # Shorter is an amount: "one thousand two hundred fifty".
        if found and max(map(len, found)) >= 10 and (head[0] == "1000" or _digit_by_digit(words[head[1]:])):
            return found, f"{text[:start]} {text[end:]}"
    return set(), text


def writes_secret(text: str) -> bool:
    """A PIN or code said in words, "my PIN is four eight two one". An amount next to the word for it is something else."""
    text = spaced_numbers(text)
    return names_secret(text) and any(len(words) >= 3 and not re.match(r"\s*ብር", text[end:]) for _, end, words in _said_numbers(text))


def spells_number(text: str) -> bool:
    return any(_digit_by_digit(words) for _, _, words in _said_numbers(spaced_numbers(text)))


def hide(text: str) -> str:
    """The message without a PIN, a code, or a phone or account number said in words. Amounts stay."""
    text = spaced_numbers(text)
    secret = names_secret(text)
    for start, end, words in reversed(_said_numbers(text)):
        if secret and len(words) >= 2 or _digit_by_digit(words):
            text = f"{text[:start]}•••{text[end:]}"
    return re.sub(r"\d{3,}(?!\d|\s*ብር)", "•••", text) if secret else text
