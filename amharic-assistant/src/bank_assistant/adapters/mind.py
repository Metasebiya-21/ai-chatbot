"""One call to the chat model per message: what the customer wants, the details they gave, and the reply.

All public documents, the conversation and the open request stand in front of the model, so it understands a message the way
a person at a counter would. Its first line has a fixed shape (a grammar holds it to that) and code reads it; the reply comes after it.
It decides nothing about money: understand.py checks every detail against the customer's own words.

The instructions are not in this repository. ASSISTANT_MIND_PROMPT names the file, with {names} and {pages} to fill in.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from bank_assistant.adapters.oracle import READ, SLOT, Oracle
from bank_assistant.models import Document
from bank_assistant.names import Names
from bank_assistant.search import Bm25Retriever

WANTS = ("talk", "ask", "advice", "balance", "send", "bill", "airtime", "block", "cancel", "yes", "no", "person", "again", "look", "shop")
SPEAKS = ("talk", "ask", "again")  # the model writes the reply; for everything else code does
# The line break after an act matters: without it a model that wants to end the line can only add one more detail, and makes them up.
GRAMMAR = r'''root ::= speaks | acts "\n"?
speaks ::= ("again" | ("talk" | "ask | pages: " number (", " number){0,4}) fact{0,3}) "\n" [^\n|]+
acts ::= "look" | "shop" | "advice" fact{0,3} | "block" | "cancel" | "yes" | "no" | "person" | "balance" account? minus? | "send" to? amount? way? bank? wallet? given? wrong? | "bill" bill? amount? wrong? | "airtime" to? amount? given? wrong?
fact ::= " | fact: " [^|\n=]{1,30} " = " [^|\n=]{1,60}
account ::= " | account: " ("savings" | "current" | "child")
minus ::= " | minus: " words
to ::= " | to: " words
amount ::= " | amount: " words
way ::= " | way: " ("this bank" | "other bank" | "phone" | "wallet")
bank ::= " | bank: " words
wallet ::= " | wallet: " words
given ::= " | number: " ("given" | "before")
bill ::= " | bill: " words
wrong ::= " | wrong: " ("to" | "amount" | "way" | "bank" | "wallet" | "number" | "bill")
words ::= [^|\n?] [^|\n?]{0,39}
number ::= [0-9]{1,3}
'''
LONGEST = 5500  # word pieces of conversation, about 70 turns; older turns go in one step, because the rest is then read again
# Some layers see only the last 512 word pieces, and llama-server writes new text over what is older, also with --swa-full. A new chat needs
# the end of the pages again: then a part is missing without a warning, or all pages are read again (100 s and more on 4 CPU cores).
# Loading the saved copy takes 0.1 s, so every new chat does that, and a chat that is cut back by more than this.
CUT = 400
PIECES = 0.9  # word pieces for one Amharic letter, measured on the test chats


@dataclass(frozen=True)
class Meant:
    want: str
    details: dict[str, str] = field(default_factory=dict)
    reply: str = ""
    pages: tuple[Document, ...] = ()
    facts: tuple[tuple[str, str], ...] = ()  # name and value, as the model proposes them
    line: str = ""


class Mind(Oracle):
    def __init__(self, model, documents: list[Document], names: Names | None, prompt: str, strength: float = 0.0, addon: int = 0, grammar: str = GRAMMAR) -> None:
        """strength: of the trained add-on for this call. 0 is the plain model. addon: which one, in the order llama-server loaded them."""
        super().__init__(model, documents, names)
        pages = "\n".join(f"[{i}] {d.title}፦ {d.text}" for i, d in enumerate(self._pages, 1))
        self._system = prompt.replace("{names}", f" {names.all()}" if names else "").replace("{pages}", pages)
        self._strength = strength
        self._lora = [{"id": addon, "scale": strength}]
        self._grammar = grammar
        self._kept = ""
        self._held: list[dict[str, str]] = []  # the chat that stands behind the pages in the slot
        self._closest = Bm25Retriever(self._pages)

    def warm_up(self) -> None:
        # The name covers the whole text: a copy that was loaded from the disk cannot be cut and continued with other instructions.
        key = f"{self._model.model_id}{self._lora}{self._system}"
        name = f"mind-{hashlib.sha256(key.encode()).hexdigest()[:16]}.bin"
        self._model.complete([{"role": "user", "content": "ሰላም"}], 1, self._strength, SLOT, lora=self._lora)  # sets the add-on first, or the slot is emptied
        loaded = self._model.slot(SLOT, "restore", name, READ)
        self._say([{"role": "user", "content": "ሰላም"}], 1)
        if loaded or self._model.slot(SLOT, "save", name, READ):
            self._kept = name
        self._check("ሰላም", (), "")

    def understand(self, chat: list[dict[str, str]], text: str) -> Meant:
        """chat: earlier turns as this class wrote and read them. Raises like the chat model when that is down."""
        messages = [*chat, {"role": "user", "content": text}]
        same = next((i for i, (a, b) in enumerate(zip(self._held, messages)) if a != b), min(len(self._held), len(messages)))
        if self._kept and (not chat or not same or sum(len(m["content"]) for m in self._held[same:]) * PIECES > CUT):
            self._model.slot(SLOT, "restore", self._kept, READ)
        self._held = messages
        said = self._say(messages)
        self._held = [*messages, {"role": "assistant", "content": said}]
        return self.read(said)

    def number_of(self, page: Document) -> int:
        return self._pages.index(page) + 1

    def sources(self, reply: str, named: tuple[Document, ...]) -> tuple[Document, ...]:
        """The pages the reply was really taken from: the closest to its words, among those the model named and the two best of all.
        The model often writes from the right page and gives the number of a neighbour."""
        ranked = [h.document for h in self._closest.search(reply, len(self._pages))]
        return tuple(d for i, d in enumerate(ranked) if i < 2 or d in named)[:3] or named[:3]

    def holds(self, reply: str, pages: tuple[Document, ...], said: str) -> tuple[bool, str]:
        return self._check(reply, pages, said)

    def read(self, said: str) -> Meant:
        line, _, reply = said.strip().partition("\n")
        want, *parts = [p.strip() for p in line.split("|")]
        facts = tuple((k.strip(), v.strip()) for p in parts if p.startswith("fact:") for k, _, v in (p[5:].partition("="),) if k.strip() and v.strip())
        details = dict((k.strip(), v.strip()) for k, _, v in (p.partition(":") for p in parts if not p.startswith("fact:")) if v.strip())
        numbers = [int(n) for n in re.findall(r"\d+", details.pop("pages", ""))] if want == "ask" else []
        pages = tuple(self._pages[n - 1] for n in dict.fromkeys(numbers) if 0 < n <= len(self._pages))
        reply = " ".join(re.sub(r"[*_#`]", "", reply).split()).replace("::", "።")
        reply = one_question(reply)
        return Meant(want if want in WANTS else "again", details, reply, pages, facts, line)

    def _say(self, messages: list[dict[str, str]], max_tokens: int = 240) -> str:
        return self._model.complete([{"role": "system", "content": self._system}, *messages], max_tokens, scale=self._strength, slot=SLOT, grammar=self._grammar, lora=self._lora)


def one_question(reply: str) -> str:
    """A second question in one reply is left out (Metasebiya: several questions make an angry customer more furious)."""
    parts = re.findall(r"[^።!?？]+[።!?？]*", reply)
    asks = [i for i, p in enumerate(parts) if re.search(r"[?？]", p)]
    return "".join(p for i, p in enumerate(parts) if i not in asks[1:]).strip() if len(asks) > 1 else reply


def shorten(chat: list[dict[str, str]]) -> None:
    if sum(len(m["content"]) for m in chat) * PIECES > LONGEST:
        del chat[: len(chat) // 4 * 2]
