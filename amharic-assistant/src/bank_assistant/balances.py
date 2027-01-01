"""Work out which account a customer means. Plain code: a wrong guess here shows the wrong money."""

from __future__ import annotations

import re

from bank_assistant import amharic
from bank_assistant.amharic import fold, stem, tokens

# Order matters: "የልጆች ቁጠባ" is a child account, not a savings account.
_KINDS = (
    ("child", "የልጆች ሂሳብ", ("ልጅ", "ልጆች", "child")),
    ("time", "የጊዜ ገደብ ተቀማጭ", ("ተቀማጭ", "deposit")),
    ("loan", "የብድር ሂሳብ", ("ብድር", "loan")),
    ("current", "ተንቀሳቃሽ ሂሳብ", ("ተንቀሳቃሽ", "ቼኪንግ", "current", "checking")),
    ("savings", "የቁጠባ ሂሳብ", ("ቁጠባ", "savings", "saving")),
)
KIND_STEMS = [(kind, name, {stem(w) for w in words}) for kind, name, words in _KINDS]

RELATIVES = {stem(fold(w)) for w in ("እናት", "አባት", "ወንድም", "እህት", "ባለቤት", "ሚስት", "ባል", "ጓደኛ", "አጎት", "አክስት", "ጎረቤት")}
# The customer's own bank is not in this list: its name comes from a private file (names.py) and becomes "this bank" before.
OTHER_BANKS = tuple(fold(w) for w in (
    "ቴሌብር", "ቴሌ ብር", "telebirr", "አዋሽ", "ዳሽን", "አቢሲኒያ", "ኤምፔሳ", "ኤም ፔሳ", "mpesa",
    "ዘመን ባንክ", "ኅብረት ባንክ", "ህብረት ባንክ", "ወጋገን", "ንብ ባንክ", "ብርሃን ባንክ", "ቡና ባንክ", "ኦሮሚያ ባንክ"))


SECRET_WORDS = ("ፒን", "ፒኔ", "pin", "ይለፍ ቃል", "ሚስጥር", "ምስጢር", "password")
NOT_FOLLOW_UP = ("ወለድ", "ክፍያ", "መክፈት", "እንዴት")  # "የቁጠባ ወለድ?" is a question, not a balance


def account_kind(text: str) -> tuple[str, str] | None:
    """The kind of account named in the text, as (kind, Amharic name), or None when none is named."""
    said = {stem(t) for t in tokens(text)} | {_without_ending(t) for t in tokens(text)}
    for kind, name, words in KIND_STEMS:
        if said & words:
            return kind, name
    return None


def _without_ending(token: str) -> str:
    """ቁጠባውስ ("and the savings one?") carries two endings; the stemmer removes only one."""
    return stem(re.sub(r"(ው|ዋ)?ስ$", "", stem(token))) if token.endswith("ስ") else stem(token)


def asks_about_someone_else(text: str) -> bool:
    """Another person's account, by relation or by a typed account number."""
    if re.search(r"\d(?:[\s-]?\d){7,}", text):
        return True
    for t in tokens(text):
        base = t[1:] if t[0] in "የበከለ" else t
        # የእናቴ, የወንድሜ, የባለቤቴን: relation word plus "my", in any spelling of the last vowel.
        if stem(t) in RELATIVES or stem(base) in RELATIVES or stem(base.rstrip("ን")) in RELATIVES:
            return True
    return False


def names_other_bank(text: str) -> bool:
    folded = fold(text)
    return any(name in folded for name in OTHER_BANKS)


def writes_secret(text: str) -> bool:
    """A PIN or password in the chat: a short number, in digits or in words, next to the word for it."""
    folded = fold(text)
    return amharic.writes_secret(text) or bool(re.search(r"(?<!\d)\d{4,6}(?!\d| ብር)", folded)) and any(w in folded for w in SECRET_WORDS)
