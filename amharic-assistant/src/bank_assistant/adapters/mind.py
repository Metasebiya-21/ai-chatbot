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

WANTS = ("talk", "ask", "advice", "balance", "send", "bill", "airtime", "block", "cancel", "yes", "no", "person", "danger", "again")
SPEAKS = ("talk", "ask", "again")  # the model writes the reply; for everything else code does
# The line break after an act matters: without it a model that wants to end the line can only add one more detail, and makes them up.
# A reply has no letters of other scripts: once in a while the model began with a Korean word.
GRAMMAR = r'''root ::= speaks | acts "\n"?
speaks ::= ("again" | ("talk" | "ask | pages: " number (", " number){0,4}) fact{0,3}) "\n" [^\n|\u0370-\u11FF\u2E80-\uD7FF]+
acts ::= "advice" fact{0,3} | "danger" | "block" | "cancel" | "yes" | "no" | "person" | "balance" account? minus? | "send" to? amount? way? bank? wallet? given? wrong? | "bill" bill? amount? wrong? | "airtime" to? amount? given? wrong?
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
OTHER_WORDS = 0.8  # temperature when the likeliest reply was already given in this chat
LONGEST = 5500  # word pieces of conversation, about 70 turns; older turns go in one step, because the rest is then read again
# Some layers see only the last 512 word pieces, and llama-server writes new text over what is older, also with --swa-full. A new chat needs
# the end of the pages again: then a part is missing without a warning, or all pages are read again (100 s and more on 4 CPU cores).
# Loading the saved copy takes 0.1 s, so every new chat does that, and a chat that is cut back by more than this.
CUT = 400

# Small talk may hold a promise about the bank ("don't worry, they won't take your house"), which names no page and so was never compared with one.
# One short question finds the sentence that may be one (0.9 s on 4 CPU cores). Only that sentence gets the next ones, and it stays if one says yes.
CLAIM = """A customer writes to the assistant in a bank's app, and the assistant answers in numbered sentences. Some sentences state a fact or make a promise about what the bank does or will do, or about what will happen with the customer's money, loan, account, card or house. Which sentence does that?
These do not count: everyday advice (a gift, food, health, learning, weather), what the assistant itself is or can do, repeating what the customer said, sympathy, good wishes, an invitation to tell more, or saying that it does not know.
Answer only with the number of the sentence, or 0 if there is none.

CUSTOMER: {asked}
{sentences}"""
# Gemma often says "you have not told me" about something said long ago or in passing. Finding the message is easier for it than remembering:
# on 16 practice questions 14 right, in about 2 s on 4 CPU cores. An order such as "send 900" counts too.
WHERE = """Messages that a customer wrote in one chat, the oldest first:
{said}

The customer now writes: "{asked}"
Their message just before it: "{before}"

Which of the numbered messages hold what they want to be reminded of? "X ነኝ" and "X እባላለሁ" tell the customer's name or job. Corrections come later: name those too. Answer only with the numbers, separated by commas, or 0 if none of them does."""
BACK = """A customer chats with an assistant in Amharic. Words may be misspelt.
THE CUSTOMER'S MESSAGE BEFORE: {before}
THE CUSTOMER'S MESSAGE NOW: {asked}

Who can know what the message now asks for?
1 = it asks nothing: the customer greets, tells something, feels something, thanks or orders something
2 = the assistant or the bank: a question about the assistant, the bank, its services, or a request for advice or an opinion
3 = only the customer: a question about the customer's own name, job, family, loss, purchase or plan, or a complaint that they have already said it
Answer only with the number."""
ASKS_BACK = 0.4  # low on purpose: a needless search costs two seconds, a missed one a wrong "you have not told me"
FOUND = 3  # messages put in front of the question, the newest
OWN = """Compare one sentence of an assistant with what the customer told it. Does the sentence only repeat what the customer told about themselves, such as their own rent, salary, plan or family, or only advise them to be honest and careful? If it says anything about what the bank does, gives, pays back, forgives or promises, or about a call, a message or a link, answer no. Answer only yes or no.

THE CUSTOMER TOLD: {told}
SENTENCE: {sentence}"""
WARNING = """One sentence that an assistant wrote to a customer. Is it only a refusal to help with something illegal or dishonest, or a request not to do such a thing, or to be honest and careful? If it also calms the customer or tells them that something is safe or will happen, answer no. Answer only yes or no.

SENTENCE: {sentence}"""
KNOWN = """A sentence in a bank's app is only allowed if the customer can rely on it.

WHAT IS KNOWN ABOUT THE BANK:
{pages}

WHAT THE CUSTOMER SAID: {asked}

SENTENCE: {sentence}

Is everything in the SENTENCE either in what is known about the bank, or something the customer said about themselves, or only a warning not to do something illegal or risky? If it adds a new fact, promise or condition, or calms the customer with something that is not known, answer no. Answer only yes or no."""
# Set on 52 practice replies, never on the kept-aside chats. All 22 promises were above 0.3 and everyday talk below 0.1.
# To OWN and WARNING the model says "no" far too easily, so their limits are low.
MAY_CLAIM, IS_OWN, IS_WARNING, IS_KNOWN = 0.2, 0.15, 0.1, 0.5
TOLD = 1200  # letters of what the customer said, the newest

# "You can do this, that and that": an overview, which no one or two pages hold, but the list of all page titles does.
OVERVIEW = re.compile(r"(?:[^፣፤]+[፣፤]){2,}[^፣፤]*(?:ይችላሉ|ይቻላል|እችላለሁ)|[^፣፤]+[፣፤][^፣፤]+(?:\sእና\s|\sወይም\s|ና\s)[^፣፤]*(?:ይችላሉ|ይቻላል|እችላለሁ)")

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
    def __init__(self, model, documents: list[Document], names: Names | None, prompt: str, strength: float = 0.0, addon: int = 0) -> None:
        """strength: of the trained add-on for this call. 0 is the plain model. addon: which one, in the order llama-server loaded them."""
        super().__init__(model, documents, names)
        pages = "\n".join(f"[{i}] {d.title}፦ {d.text}" for i, d in enumerate(self._pages, 1))
        self._system = prompt.replace("{names}", f" {names.all()}" if names else "").replace("{pages}", pages)
        self._strength = strength
        self._lora = [{"id": addon, "scale": strength}]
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

    def understand(self, chat: list[dict[str, str]], text: str, other: bool = False) -> Meant:
        """chat: earlier turns as this class wrote and read them. other: in other words than the likeliest ones.
        Raises like the chat model when that is down."""
        messages = [*chat, {"role": "user", "content": text}]
        same = next((i for i, (a, b) in enumerate(zip(self._held, messages)) if a != b), min(len(self._held), len(messages)))
        if self._kept and (not chat or not same or sum(len(m["content"]) for m in self._held[same:]) * PIECES > CUT):
            self._model.slot(SLOT, "restore", self._kept, READ)
        self._held = messages
        said = self._say(messages, **({"temperature": OTHER_WORDS, "seed": len(messages)} if other else {}))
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

    def asks_back(self, asked: str, before: str) -> bool:
        """Does the message need something that only the customer can have said?"""
        return self._model.judge(BACK.format(asked=asked, before=before)).get("3", 0) >= ASKS_BACK

    def where(self, asked: str, before: str, said: list[str]) -> list[str]:
        """The customer's earlier messages that answer a question about the chat, the oldest first."""
        found = self._model.complete([{"role": "user", "content": WHERE.format(asked=asked, before=before, said="\n".join(f"{i}. {m}" for i, m in enumerate(said, 1)))}], 16, 0.0, 0)
        numbers = sorted({int(n) for n in re.findall(r"\d+", found) if 0 < int(n) <= len(said)})
        return [said[n - 1] for n in numbers[-FOUND:]]

    def claim(self, sentences: list[str], asked: str) -> int | None:
        """Which of these sentences of small talk says something about the bank that has to be known? None when there is none."""
        said = self._model.judge(CLAIM.format(asked=asked, sentences="\n".join(f"{i}. {s}" for i, s in enumerate(sentences, 1))))
        sure = [sum(p for word, p in said.items() if word.strip() == str(i)) for i in range(len(sentences) + 1)]
        if sum(sure[1:]) < MAY_CLAIM * sum(sure) or not sum(sure):
            return None
        return max(range(len(sentences)), key=lambda i: sure[i + 1])

    def stands(self, sentence: str, asked: str, told: str) -> tuple[bool, str]:
        """May this claim be shown? told: what the customer said and what is kept of it, the newest first."""
        def sure(question: str, **more: str) -> float:
            said = self._model.judge(question.format(sentence=sentence, **more))
            yes, no = (sum(p for word, p in said.items() if word.strip().lower() == w) for w in ("yes", "no"))
            return yes / (yes + no) if yes + no else 0.0
        if (own := sure(OWN, told=told[:TOLD])) >= IS_OWN:
            return True, f"own words {own:.2f}"
        if (warning := sure(WARNING)) >= IS_WARNING:
            return True, f"a warning {warning:.2f}"
        if OVERVIEW.search(sentence):
            listed, titles = self._check(sentence, (), "")
            if listed:
                return True, f"an overview {titles}"
        pages = "\n".join(f"{h.document.title}፦ {h.document.text}" for h in self._closest.search(f"{sentence} {asked}", 2))
        known = sure(KNOWN, pages=pages, asked=asked)
        return known >= IS_KNOWN, f"known {known:.2f}"

    def read(self, said: str) -> Meant:
        line, _, reply = said.strip().partition("\n")
        want, *parts = [p.strip() for p in line.split("|")]
        facts = tuple((k.strip(), v.strip()) for p in parts if p.startswith("fact:") for k, _, v in (p[5:].partition("="),) if k.strip() and v.strip())
        details = dict((k.strip(), v.strip()) for k, _, v in (p.partition(":") for p in parts if not p.startswith("fact:")) if v.strip())
        numbers = [int(n) for n in re.findall(r"\d+", details.pop("pages", ""))] if want == "ask" else []
        pages = tuple(self._pages[n - 1] for n in dict.fromkeys(numbers) if 0 < n <= len(self._pages))
        reply = " ".join(re.sub(r"[*_#`]", "", reply).split()).replace("::", "።")
        return Meant(want if want in WANTS else "again", details, reply, pages, facts, line)

    def _say(self, messages: list[dict[str, str]], max_tokens: int = 240, **more) -> str:
        return self._model.complete([{"role": "system", "content": self._system}, *messages], max_tokens, scale=self._strength, slot=SLOT, grammar=GRAMMAR, lora=self._lora, **more)


def shorten(chat: list[dict[str, str]]) -> None:
    if sum(len(m["content"]) for m in chat) * PIECES > LONGEST:
        del chat[: len(chat) // 4 * 2]
