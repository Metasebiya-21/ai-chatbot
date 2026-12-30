"""What the customer's own bank and its app are called, from a file outside this repository.

    {"bank": "...", "app": "...", "bank_words": ["...", ...], "app_words": ["...", ...], "not_before": ["..."]}

`bank` and `app` are how the assistant writes them. The word lists hold every way people write or say them, misheard ones
too. In a message they become "this bank" and "the app", the words that the router, the search and the transfers know.
`product` is another service of the same bank, such as a wallet named after it, with `product_words` for how people say it. It
is never mixed up with the app: a question about it is only answered from documents that name it. `about` holds one
approved sentence each for "bank", "app" and "product", for "what is ...?" and "what is the difference?".
`only_with`: a word such as "agent": a page with it in the title only answers a question that says it too.
`not_before`: words that make it the name of something else, such as a wallet named after the bank.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from bank_assistant.amharic import fold


_BANK = re.compile(r"(?:ይህ|(?:[በየከለ]|ወደ|ስለ)?ዚሁ) ባንክ[ንምስ]?")
_APP = re.compile(r"(?:[በየከለ]|ስለ)?\s?መተግበሪያው[ንምስ]?")
_WHAT_IS = re.compile(r"ምንድን\s?(?:ነው|ናቸው|ነች)|ምንድነው|ምን ማለት\s?(?:ነው)?|ምንድን|(?:ንገ[ረሪሩ]|አስረ[ዳጂዱ]|አብራራ|አብራሪ|አብራሩ)(?:ል)?ኝ|መረጃ ስ[ጠጪጡ]ኝ")
_DIFFER = re.compile(r"(?:ያላቸው )?(?:ል[ዩይ]ነ\w*|የሚለ[ያየ]\w*|ይለያ\w*)|አንድ (?:ናቸው|ነው|አይነት)\w*|ተመሳሳይ\w*")
_SMALL = set("እና ና ወይስ በ መካከል መሀከል ያለው ነው ናቸው ምን አለ አላቸው ጋር ስለ እስቲ እባክህ እባክሽ እባክዎ".split())


class Names:
    def __init__(self, bank: str, app: str, bank_words: list[str], app_words: list[str], not_before: list[str] = (),
                 product: str = "", product_words: list[str] = (), about: dict[str, str] | None = None,
                 only_with: list[str] = ()) -> None:
        self._only_with = only_with
        self.bank, self.app, self.product, self._about = bank, app, product, about or {}
        self._product = pattern([product, *product_words], ()) if product else None
        self._app, self._bank = pattern([app, *app_words], ()), pattern([bank, *bank_words], not_before)

    @classmethod
    def load(cls, file: Path) -> Names:
        return cls(**json.loads(file.read_text(encoding="utf-8")))

    def about_product(self, text: str) -> bool:
        return bool(self._product and self._product.search(text))

    def may_answer(self, title: str, text: str) -> bool:
        return all(w in text for w in self._only_with if w in title)

    def explain(self, text: str) -> str:
        """"What is ...?" with nothing but the names in it, or how they differ. Reads a message that went through `usual`."""
        asks = _DIFFER.search(text) or _WHAT_IS.search(text)
        if not asks:
            return ""
        named = {"bank": bool(_BANK.search(text)), "app": bool(_APP.search(text)), "product": self.about_product(text)}
        left = _APP.sub(" ", _BANK.sub(" ", self._product.sub(" ", text) if self._product else text))
        left = [w for w in re.findall(r"\w+", _WHAT_IS.sub(" ", _DIFFER.sub(" ", left))) if w not in _SMALL]
        if left or not any(named.values()) or _DIFFER.search(text) and sum(named.values()) < 2:
            return ""
        return " ".join(self._about[k] for k, said in named.items() if said and k in self._about)

    def all(self) -> str:
        """What the bank, its app and its other product are called, in sentences."""
        return " ".join(self._about.values()) or f"የባንኩ ስም {self.bank}፣ የመተግበሪያው ስም {self.app} ነው።"

    def usual(self, text: str) -> str:
        if self._product:
            text = self._product.sub(lambda m: f"{m['to'] or ''}{m['of'] or ''}{self.product}{m['end']}", text)
        text = self._app.sub(lambda m: f"{m['to'] or ''}{m['of'] or ''}መተግበሪያው{m['end']}", text)
        return self._bank.sub(_this_bank, text)


def _this_bank(m: re.Match) -> str:
    if m["to"]:
        return f"ወደዚሁ ባንክ{m['end']}"
    return f"{m['of'].strip()}ዚሁ ባንክ{m['end']}" if m["of"] else f"ይህ ባንክ{m['end']}"


def _letter(ch: str) -> str:
    """Any letter with the same sound: ሀ, ሐ and ኀ."""
    same = [c for c in map(chr, range(0x1200, 0x1358)) if fold(c) == fold(ch)] if "ሀ" <= ch <= "ፚ" else []
    return f"[{''.join(same)}]" if len(same) > 1 else re.escape(ch)


def pattern(words: list[str], not_before: list[str] | tuple) -> re.Pattern:
    longest = sorted({w.strip() for w in words if w.strip()}, key=len, reverse=True)
    any_of = "|".join(r"[\s.-]*".join("".join(map(_letter, part)) for part in w.split()) for w in longest)
    other = "".join(rf"(?!\s*{re.escape(w)}[ንምስ]?(?!\w))" for w in not_before)
    return re.compile(rf"(?<!\w)(?P<to>ወደ\s*)?(?P<of>[በየከለ]|ስለ\s*)?(?:{any_of})(?P<end>[ንምስ]?)(?!\w){other}", re.I)
