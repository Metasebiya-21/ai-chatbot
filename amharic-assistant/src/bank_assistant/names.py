"""What the customer's own bank and its app are called, from a file outside this repository.

    {"bank": "...", "app": "...", "bank_words": ["...", ...], "app_words": ["...", ...], "not_before": ["..."]}

`bank` and `app` are how the assistant writes them. The word lists hold every way people write or say them, misheard ones
too. In a message they become "this bank" and "the app", the words that the router, the search and the transfers know.
`not_before`: words that make it the name of something else, such as a wallet named after the bank.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from bank_assistant.amharic import fold


class Names:
    def __init__(self, bank: str, app: str, bank_words: list[str], app_words: list[str], not_before: list[str] = ()) -> None:
        self.bank, self.app = bank, app
        self._app, self._bank = _pattern([app, *app_words], ()), _pattern([bank, *bank_words], not_before)

    @classmethod
    def load(cls, file: Path) -> Names:
        return cls(**json.loads(file.read_text(encoding="utf-8")))

    def usual(self, text: str) -> str:
        text = self._app.sub(lambda m: f"{m['to'] or ''}{m['of'] or ''}መተግበሪያው{m['end']}", text)
        return self._bank.sub(_this_bank, text)


def _this_bank(m: re.Match) -> str:
    if m["to"]:
        return f"ወደዚሁ ባንክ{m['end']}"
    return f"{m['of']}ዚሁ ባንክ{m['end']}" if m["of"] else f"ይህ ባንክ{m['end']}"


def _letter(ch: str) -> str:
    """Any letter with the same sound: ሀ, ሐ and ኀ."""
    same = [c for c in map(chr, range(0x1200, 0x1358)) if fold(c) == fold(ch)] if "ሀ" <= ch <= "ፚ" else []
    return f"[{''.join(same)}]" if len(same) > 1 else re.escape(ch)


def _pattern(words: list[str], not_before: list[str] | tuple) -> re.Pattern:
    longest = sorted({w.strip() for w in words if w.strip()}, key=len, reverse=True)
    any_of = "|".join(r"[\s.-]*".join("".join(map(_letter, part)) for part in w.split()) for w in longest)
    other = "".join(rf"(?!\s*{re.escape(w)}(?!\w))" for w in not_before)
    return re.compile(rf"(?<!\w)(?P<to>ወደ\s*)?(?P<of>[በየከለ])?(?:{any_of})(?P<end>[ንምስ]?)(?!\w){other}", re.I)
