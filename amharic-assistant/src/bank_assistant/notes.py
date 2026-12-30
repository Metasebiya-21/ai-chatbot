"""What the customer told about themselves in one chat: one value for each name, so that a correction replaces the old value.

The model proposes a fact ("rent = 9,000"); it is kept only if the value was in the customer's own words. Older values stay here
with their time and message, and the model never sees them. Numbers of accounts and phones, balances and PINs never get in."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from bank_assistant.amharic import fold

NAME = "name"  # the customer's own name
SHOWN = 12  # facts in front of a message; each takes about a quarter of a second to read without a GPU
KEPT = 200


@dataclass(frozen=True)
class Fact:
    key: str
    value: str
    said: str  # the message it came from, numbers hidden
    at: float


@dataclass
class Notes:
    now: dict[str, Fact] = field(default_factory=dict)  # oldest change first
    before: list[Fact] = field(default_factory=list)

    def put(self, key: str, value: str, said: str) -> None:
        """A new value for a name replaces the old one. "?" takes it away."""
        key = " ".join(key.split())
        known = next((k for k in self.now if fold(k) == fold(key)), key)
        old = self.now.get(known)
        if old and fold(old.value) == fold(value):
            return
        if old:
            self.before = [*self.before, self.now.pop(known)][-KEPT:]
        if value != "?" and len(self.now) < KEPT:
            self.now[known] = Fact(known, value, said, time.time())

    def get(self, key: str) -> str:
        return self.now[key].value if key in self.now else ""

    def shown(self, text: str) -> str:
        """The block in front of a message: the name, and when there are many facts those closest to its words, then the newest."""
        facts = [f for f in self.now.values() if f.key != NAME]
        if len(facts) >= SHOWN:
            asked = _parts(text)
            order = {f.key: i for i, f in enumerate(facts)}
            best = sorted(facts, key=lambda f: (len(asked & _parts(f"{f.key} {f.value} {f.said}")), order[f.key]), reverse=True)[: SHOWN - 1]
            facts = sorted(best, key=lambda f: order[f.key])
        facts = ([self.now[NAME]] if NAME in self.now else []) + facts
        return f"[memory: {'; '.join(f'{f.key} = {f.value}' for f in facts)}] " if facts else ""


def _parts(text: str) -> set[str]:
    """Three letters in a row: Amharic puts small words in front of a word and endings behind it."""
    return {w[i:i + 3] for w in fold(text).split() for i in range(max(1, len(w) - 2))}
