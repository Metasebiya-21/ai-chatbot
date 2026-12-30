"""Other banks by name, and how long each bank's account numbers usually are, from a file outside this repository.

    {"banks": [{"bank": "...", "own": true, "said": ["...", ...], "digits": [13]}, ...]}

`said`: other names and spellings. `own`: the customer's own bank. `digits`: the usual lengths. Leave it empty when they are
not certain: then the length is not checked. A different length is a reason to ask, never to refuse.
"""

from __future__ import annotations

import json
from pathlib import Path

from bank_assistant.amharic import fold
from bank_assistant.names import pattern


class Banks:
    def __init__(self, banks: list[dict]) -> None:
        self._own = next((tuple(b.get("digits") or ()) for b in banks if b.get("own")), ())
        others = [b for b in banks if not b.get("own")]
        self._digits = {fold(b["bank"]): tuple(b.get("digits") or ()) for b in others}
        self._said = [(b["bank"], pattern([b["bank"], *b.get("said", [])], ())) for b in others]

    @classmethod
    def load(cls, file: Path) -> Banks:
        return cls(json.loads(file.read_text(encoding="utf-8"))["banks"])

    def usual(self, text: str) -> str:
        """Every spelling of a bank's name becomes the one in the file."""
        for name, said in self._said:
            text = said.sub(lambda m, name=name: f"{m['to'] or ''}{m['of'] or ''}{name}{m['end']}", text)
        return text

    def digits(self, bank: str | None) -> tuple[int, ...]:
        """The usual lengths at a bank; None is the customer's own. Empty: not known."""
        return self._own if bank is None else self._digits.get(fold(bank), ())

    def count(self, text: str) -> int:
        """How many different other banks a message names."""
        return sum(bool(said.search(text)) for _, said in self._said)
