"""Is the customer asking about something said earlier in this chat? Rules only; the chat model then answers from the chat.

SAID is certain ("what did I tell you?"). The rest is a guess from a word the customer used before, so an answer
that the chat does not hold is dropped and the message goes the usual way. Amounts for a transfer never come from here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Set

from bank_assistant.amharic import stem, tokens
from bank_assistant.search import terms

SAID, NEW_WORD, SAME_WORD = "said so", "a word only the customer used", "a word the customer used"
_SAID = re.compile(
    r"ስሜ ማን|ስሜን (?:ታ|ያ|አስታ)|እንደምባል|ታስታውሳለህ|ታስታውሻለሽ|ያስታውሳሉ|ታስታውሱ|ታውቃለህ|ታውቂያለሽ|ምን ብዬ|ቅድም (?:ምን|የ)"
    r"|(?:ብዬ|ብዬህ|ብዬሽ|ብያችሁ|ነግሬህ|ነግሬሽ|ያልኩ|ያልኩህ|ያልኩሽ|ያልኩት) (?:ነበር|ነው)|ያልኩ[ህሽት]?\s*[?？]")
_WHICH = re.compile(r"ማን|የት|ወዴት|መቼ|ስንት|ምን|የትኛ")
_SERVICE = re.compile(r"እንዴት|ይቻላል|እችላለሁ|ይችላል|ያስከፍላል|ያስፈልጋል|ምንድን ነው|ምንድነው|ባንክ")
_MINE = re.compile(r"([ቤቴሜሬሴሼኬኔዬዴጄሌጬፌጌኜቼጤዼ](?:\s+ሥራ|\s+ስራ|\s+ስም)?)\s+(?:ምንድን ነው|ምንድነው)")  # "what is my work?", unlike "what is an overdraft?"
_NO_FACT = re.compile(rf"[?？]|{_SERVICE.pattern}|እፈልጋለሁ")


def _short(word: str) -> str:
    """ዕቁባችን and ዕቁቡ: the light stemmer leaves different ends, so only the start is compared."""
    return stem(word[:3]) if len(word) > 3 else word


def _words(text: str) -> set[str]:
    return {_short(t) for t in terms(text) if t[0] != "#" and len(t) > 1}


def asks(text: str, said: Iterable[str], known: Set[str]) -> str:
    """How the message points back into the chat, or "". `said`: what the customer wrote. `known`: words of the documents."""
    if _SAID.search(text):
        return SAID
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
