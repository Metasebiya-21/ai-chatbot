"""Is the customer asking about something said earlier in this chat? Rules only; the chat model then answers from the chat.

SAID is certain ("what did I tell you?"). The rest is a guess from a word the customer used before, so an answer
that the chat does not hold is dropped and the message goes the usual way. Amounts for a transfer never come from here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Set

from bank_assistant.amharic import hide, names_secret, stem, tokens
from bank_assistant.search import terms

SAID, OWN_LIFE, NEW_WORD, SAME_WORD = "said so", "the customer's own life", "a word only the customer used", "a word the customer used"
_SAID = re.compile(
    r"ስሜ ማን|ስሜን (?:ታ|ያ|አስታ)|እንደምባል|ታስታውሳለህ|ታስታውሻለሽ|ያስታውሳሉ|ታስታውሱ|ታውቃለህ|ታውቂያለሽ|ምን ብዬ|ቅድም (?:ምን|የ)"
    r"|(?:ብዬ|ብዬህ|ብዬሽ|ብያችሁ|ነግሬህ|ነግሬሽ|ያልኩ|ያልኩህ|ያልኩሽ|ያልኩት) (?:ነበር|ነው)|ያልኩ[ህሽት]?\s*[?？]")
_WHICH = re.compile(r"ማን|የት|ወዴት|መቼ|ስንት|ምን|የትኛ")
_SERVICE = re.compile(r"እንዴት|ይቻላል|እችላለሁ|ይችላል|ያስከፍላል|ያስፈልጋል|ምንድን ነው|ምንድነው|ባንክ")
_MINE = re.compile(r"([ቤቴሜሬሴሼኬኔዬዴጄሌጬፌጌኜቼጤዼ](?:\s+ሥራ|\s+ስራ|\s+ስም)?)\s+(?:ምንድን ነው|ምንድነው)")  # "what is my work?", unlike "what is an overdraft?"
_NO_FACT = re.compile(rf"[?？]|{_SERVICE.pattern}|እፈልጋለሁ")


# "What is my mother's name?", "what is my shop's rent?": nobody but the customer can have said it. Only with "is" or "are":
# "how much shall I save for my son?" asks for advice, and anything with money or an account in it is for the bank.
_LIFE = re.compile(r"(?:^|\s)[የለከበ]?(?:እናቴ|አባቴ|ባለቤቴ|ሚስቴ|ባሌ|ልጄ|ልጆቼ|እህቴ|ወንድሜ|ጓደኛዬ|እጮኛዬ|አጎቴ|አክስቴ|አያቴ|ሱቄ|ቤቴ|ሥራዬ|ስራዬ|ዕቁቤ|እቁቤ|መኪናዬ)(?=\s)")
_IS = re.compile(r"(?:ነው|ናት|ናቸው|ይባላል|ትባላለች|ይባላሉ)[\s?？።]*$")
_BANK = re.compile(r"[ሂሒ]ሳብ|ብድር|ካርድ|ቀሪ|ፒን|ክፍያ|ገንዘብ|ብር|ወለድ|ቢል|ባንክ|ገደብ|አካውንት|እንዴት|ለምን|ይቻላል")
# A message that may only tell something: a whole sentence about oneself that asks and wants nothing.
_ONESELF = re.compile(r"[ሌሔሜሬሴሼቄቤቴቼኔኜኤኬዌዜዤዬዴጄጌጤጬጼፄፌፔሁኩኝ](?=\W|$)|(?:አለን|ነን|[ላማራሳሻቃባታቻናኛካዋዛያዳጃጋጣጫጻፋ]ችን|ናል|ለን)(?=\W|$)|(?:^|\s)የም[ኖነሠሰኖ]\S+")
_ASKS = re.compile(r"[?？]|ማን(?=\W|$)|የት(?=\W|$)|መቼ|ስንት|ምን|የትኛ|እንዴት|ለምን|ይቻላል|እችላለሁ|ይችላል|እፈልጋለሁ|ፈልጌ|ወይስ|(?:^|\s)[ልይት]\S+\s+(?:ወይ|እንዴ)")

# About a card, an account or the app, or only a name for a service ("changing my photo"): never a mere fact.
_OF_THE_BANK = re.compile(r"ካርድ|[ሂሒ]ሳቤ|አካውንቴ|አፑ|አፕ|መተግበሪያ|ኤቲኤም|(?:^|\s)[መማ]\S+(?<![ላለ])[ትቅድርልስክግብምንዝጥፍ]\s*$")


def may_tell(text: str) -> bool:
    if names_secret(text) or hide(text) != text:
        return False  # "noted" would be untrue: it is never kept
    return len(text.split()) >= 3 and bool(_ONESELF.search(text)) and not (_ASKS.search(text) or _OF_THE_BANK.search(text))


_NUMBER = re.compile(r"\d|መቶ|ሺህ|(?:^|\s)ሺ(?=\s)")
_TROUBLE = re.compile(r"በዛ|ከበደ|አልች|አልቻ|አቃተ|አቅም|ፈራ|ጨነቀ|ደነገጥ|አጣሁ|እጥፍ")


def corrects(text: str, said: Iterable[str]) -> bool:
    """"My shop's rent went up to 7 thousand" after "my shop's rent is 5 thousand": the same thing with a new number."""
    if not _NUMBER.search(text) or _TROUBLE.search(text):
        return False
    now = _words(text)
    return any(_NUMBER.search(line) and not _ASKS.search(line) and len({w for w in now & _words(line) if not _NUMBER.search(w)}) >= 2
               for line in said)


def _short(word: str) -> str:
    """ዕቁባችን and ዕቁቡ: the light stemmer leaves different ends, so only the start is compared."""
    return stem(word[:3]) if len(word) > 3 else word


def _words(text: str) -> set[str]:
    return {_short(t) for t in terms(text) if t[0] != "#" and len(t) > 1}


def asks(text: str, said: Iterable[str], known: Set[str]) -> str:
    """How the message points back into the chat, or "". `said`: what the customer wrote. `known`: words of the documents."""
    if _SAID.search(text):
        return SAID
    if _LIFE.search(text) and _WHICH.search(text) and _IS.search(text) and not _BANK.search(text) and len(tokens(text)) <= 6:
        return OWN_LIFE
    if not _WHICH.search(text) or _SERVICE.search(_MINE.sub(r"\1 ምን ነው", text)) or len(tokens(text)) > 9:
        return ""
    asked, found, known = _words(text), "", {_short(w) for w in known}
    for line in said:
        if _NO_FACT.search(line):
            continue
        shared = asked & _words(line)
        if shared - known:
            return NEW_WORD
        found = SAME_WORD if shared else found
    return found
