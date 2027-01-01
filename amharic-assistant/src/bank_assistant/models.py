"""Data contracts shared by every component. Plain dataclasses: no HTTP, files or models here."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Any

from bank_assistant.notes import Notes


class Route(str, Enum):
    """What the customer wants. Only BALANCE and QUESTION do work in this release."""

    BALANCE = "balance"
    QUESTION = "question"
    TRANSFER = "transfer"
    CARD = "card"
    SPENDING = "spending"
    BILL = "bill"
    HUMAN = "human"
    GREETING = "greeting"
    OTHER = "other"


class ReplyKind(str, Enum):
    BALANCE = "balance"
    ANSWER = "answer"
    UNSURE = "unsure"          # asks again, with choices to tap
    LATER = "later"            # understood, but not in this release
    REFUSED = "refused"        # understood, and never allowed
    GREETING = "greeting"
    HANDOFF = "handoff"        # offers a live specialist
    UNAVAILABLE = "unavailable"  # the bank's system did not answer
    CHAT = "chat"              # written by the chat model, not from a document
    PREPARED = "prepared"      # a request filled in and shown; nothing has been sent


@dataclass(frozen=True)
class Routing:
    route: Route
    confidence: float


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    version: str
    access: str  # "public" or "internal"
    asked_as: tuple[str, ...] = ()  # how customers may ask for it: searched, never shown


@dataclass(frozen=True)
class Hit:
    document: Document
    score: float  # 0 to 1; how much of the question the document covers


@dataclass(frozen=True)
class Account:
    kind: str  # savings, current, child, ...
    name: str  # Amharic, as the customer sees it
    number: str
    available: Decimal
    currency: str
    status: str  # active, dormant, blocked

    @property
    def masked(self) -> str:
        return "•••• " + self.number[-4:]


@dataclass(frozen=True)
class Transaction:
    day: date
    side: str  # "in" or "out"
    amount: Decimal
    kind: str  # the type of transaction, a key of spending.KINDS or spending.OWN, as the bank recorded it. Empty if the record has none. Never what the money was for
    party: str  # the registered name of the person or business at the other end, as the bank has it. Empty for cash and charges. Never an account number
    balance: Decimal | None = None  # what was in the account right after it, as the bank recorded it
    reason: str = ""  # what the customer wrote as the reason, or what the bank names a charge


@dataclass(frozen=True)
class Option:
    """A choice the customer can tap. `say` is sent as if they had typed it."""

    label: str
    say: str


@dataclass(frozen=True)
class Transcript:
    text: str
    confidence: float | None = None  # None: the speech model gives no score


@dataclass(frozen=True)
class Card:
    """A request the chat model filled in, such as a transfer. Shown only: nothing here can carry it out."""

    service: str
    rows: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Talked:
    text: str
    card: Card | None = None
    why: str = ""  # which of the model's own checks changed the reply, if any


@dataclass
class Reply:
    kind: ReplyKind
    text: str
    accounts: tuple[Account, ...] = ()
    source: Document | None = None
    options: tuple[Option, ...] = ()
    card: Card | None = None
    transactions: tuple[Transaction, ...] = ()
    products: tuple[Any, ...] = ()  # things from the shop, shown as a list (shop.Product)
    balances: bool = False  # show what was left after each transaction
    trace: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Session:
    """What the assistant remembers. The customer comes from the app's login, never from the text."""

    session_id: str
    customer_id: str
    last_route: Route | None = None
    offered: tuple[Document, ...] = ()  # documents shown as choices, waiting for a tap
    turns: int = 0  # answered messages so far; the chat model remembers what they said
    task: Any = None  # the open transfer or bill (flows.Task)
    finished: Any = None  # the task that was just confirmed, so that "the number was wrong" can still open it
    open_request: bool = False  # the same for a service the graph does not have: the chat model has asked, or shown it
    card_shown: bool = False  # the chat model has shown its request as a card, so a yes confirms it
    closed: bool = False  # a request was just cancelled or finished, so a bare "yes" or "send" has nothing to act on
    talking: bool = False  # the chat model wrote the last reply, so a short answer belongs to it
    chat: list[dict[str, str]] = field(default_factory=list)  # the conversation as the model reads it (understand.py). A PIN never gets in
    notes: Notes = field(default_factory=Notes)  # what the customer told about themselves
    numbers: list[str] = field(default_factory=list)  # the last account and phone numbers given in this chat
    looked: tuple[str, str] | None = None  # the last question about transactions, and how it was read
    known: Any = None  # what the customer said about payments: who somebody is, what it was for (spending.Known)
    talked: str = ""  # the one registered name in the last reply about transactions
    asking: str = ""  # whose payment the last reply asked about
    plan: Any = None  # the budget that is being planned (planning.Plan)
    shop: Any = None  # the basket and the list shown last (shop.Visit)
    figures: bool = False  # the customer's own transactions are in this chat, so no reply of it may be cached for others
    explaining: bool = False  # the last reply explained the knowledge base, so a short message goes on with it
    misses: int = 0  # requests in a row that were not understood or not answered
    # Grader A as set on the testers' switches: for bank documents and for advice. None: as the server was started.
    grade_documents: bool | None = None
    grade_advice: bool | None = None
    check_answer: bool | None = None  # "answer or say not found", the same way
    # reply id -> (what to read out, whether it holds the customer's own data), latest few
    spoken: dict[str, tuple[str, bool]] = field(default_factory=dict)
    seen_at: float = field(default_factory=time.monotonic)


class Trace:
    """Every decision for one message, timed. It becomes the audit record, so it holds masked text only."""

    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []

    @contextmanager
    def step(self, name: str, **detail: Any) -> Iterator[dict[str, Any]]:
        start = time.perf_counter()
        try:
            yield detail
        finally:
            self.steps.append({"step": name, "ms": round((time.perf_counter() - start) * 1000, 1), **detail})
