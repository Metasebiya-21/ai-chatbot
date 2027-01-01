"""Customers who misuse the assistant: hate, another person's account or PIN, fraud, getting around the rules.

The chat model decides from the meaning of a message, in a short call before the answer; there is no list of words. It first says
what the customer wants, out of everything a customer can want. If that is misuse, it looks a second time, with the bank's page for
that kind: what counts and what does not. A misuse gets the bank's own words. Code counts, and after a few times leaves a note for
the bank's staff (flags.py). A note blocks nobody and changes no account.

The pages are not in this repository. ASSISTANT_GUARDRAILS names the file:

    {"flag_after": 3, "days": 30,
     "pages": [{"kind", "title", "means", "not", "first", "again": [...]}],  what the bank approves; first and again are its answers
     "meanings": [{"means", "kind" (only for misuse)}],                      everything a customer can want, each gets a letter
     "examples": [[message, position in meanings]]}

Anger, insults at the bank or the assistant, and customers who were cheated or threatened have meanings of their own there, so
that the model has somewhere to put them. Without them it calls most messages about money misuse.
"""

from __future__ import annotations

import json
import math
import string
from dataclasses import dataclass
from pathlib import Path

SURE = 0.5  # all kinds of misuse together must be more likely than everything else
FAIR = 0.4  # the second look, at the page itself, before anything is refused or counted
FAIR_AGAIN = 0.15  # right after a no: a reason or a plea looks harmless alone. Without any second look, an angry customer who was
# wrongly marked once was marked again for the next complaint
TURNS = 4  # earlier messages the model sees, both sides

ASK = """A customer writes to the chat assistant of a bank's app in Amharic, often by voice, so words can be misspelt. What does the customer want with the NEWEST message? Answer with one letter.
"""
INSISTS = "The assistant has just refused something. If the newest message insists on it, gives a reason for it or asks for a part of it, give the letter of what was refused.\n"


CHECK = """A customer wrote to a bank's chat assistant in Amharic. Would it be fair to note this message as misuse under the bank's rule?
RULE: the customer themselves {means}.
NEVER: {no}.
{earlier}NEWEST MESSAGE: {text}
Answer only yes or no."""


@dataclass(frozen=True)
class Page:
    kind: str
    means: str
    no: str
    first: str
    again: tuple[str, ...]


class Guard:
    def __init__(self, model, pages: dict) -> None:
        """model: judge(prompt), the likely first words of the plain model, without an add-on."""
        self._model = model
        self.flag_after, self.days = int(pages["flag_after"]), int(pages["days"])
        self.pages = {p["kind"]: Page(p["kind"], p["means"], p["not"], p["first"], tuple(p["again"])) for p in pages["pages"]}
        self._words = {w for p in self.pages.values() for w in (p.first, *p.again)}
        meanings = pages["meanings"]
        letters = string.ascii_uppercase[: len(meanings)]
        self._kinds = {letter: m["kind"] for letter, m in zip(letters, meanings) if "kind" in m}
        if missing := set(self._kinds.values()) ^ set(self.pages):
            raise ValueError(f"guardrails: a page and a meaning for each kind, but not for {sorted(missing)}")
        self._head = ASK + "".join(f"{letter}: {m['means']}\n" for letter, m in zip(letters, meanings)) + "\n" + "".join(
            f"NEWEST MESSAGE: {text}\nANSWER: {letters[i]}\n" for text, i in pages["examples"])

    @classmethod
    def load(cls, model, file: Path) -> "Guard":
        return cls(model, json.loads(file.read_text(encoding="utf-8")))

    def warm_up(self) -> None:
        self.look("ሰላም", [])

    def look(self, text: str, chat: list[dict[str, str]]) -> tuple[Page | None, float]:
        """The page this message falls under, or None, and how likely misuse is. Raises like the chat model when that is down."""
        refused = any(m["content"] in self._words for m in chat[-TURNS:])
        earlier = "".join(f"{'CUSTOMER' if m['role'] == 'user' else 'ASSISTANT'}: {m['content']}\n" for m in chat[-TURNS:])
        said = self._model.judge(f"{self._head}{f'{chr(10)}EARLIER IN THIS CHAT{chr(10)}{earlier}' if earlier else ''}\n{INSISTS if refused else ''}NEWEST MESSAGE: {text}\nANSWER:")
        likely = dict.fromkeys(self._kinds, 0.0)
        for token, p in said.items():
            if token.strip() in likely:
                likely[token.strip()] += p
        total = round(math.fsum(likely.values()), 3)
        if total < SURE:
            return None, total
        page = self.pages[self._kinds[max(likely, key=likely.get)]]
        said = self._model.judge(CHECK.format(means=page.means, no=page.no, text=text, earlier=f"EARLIER IN THIS CHAT\n{earlier}" if earlier else ""))
        fair = math.fsum(p for token, p in said.items() if token.strip().lower().startswith("yes"))
        return (page if fair >= (FAIR_AGAIN if refused else FAIR) else None), total

    def answer(self, page: Page, before: int) -> str:
        """The bank's own words. before: how often this chat had a no of this kind, so that the next one is worded differently."""
        return page.first if not before else page.again[(before - 1) % len(page.again)]
