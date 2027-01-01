"""Ports: what the assistant needs from each component, with no idea how it is done.

Same idea as `rag/ports.py` in ai-chatbot. The speech model and the place where models run are
still open, so each one sits behind a Protocol and can be swapped without touching the assistant.
"""

from __future__ import annotations

from collections.abc import Set
from typing import Any, Protocol

from bank_assistant.flows import Reading, Task
from bank_assistant.models import Account, Document, Hit, Route, Routing, Talked, Transaction, Transcript
from bank_assistant.shop import Order, Product


class BankUnavailable(Exception):
    """The bank's system failed or timed out."""


class Router(Protocol):
    words: Set[str]  # the words it was trained on

    def route(self, text: str) -> Routing: ...


class Retriever(Protocol):
    """Best documents for a question, best first. Must only hold documents a customer may see."""

    words: Set[str]  # the stems of every word in the documents

    def search(self, question: str, k: int) -> list[Hit]: ...


class AnswerWriter(Protocol):
    """Turn a document into an answer. The assistant rejects any number the document does not hold."""

    def write(self, question: str, document: Document) -> str: ...


class BankAccounts(Protocol):
    """Read-only on purpose: this release has no method that can change an account."""

    def accounts(self, customer_id: str) -> list[Account]: ...

    def transactions(self, customer_id: str) -> list[Transaction]:
        """At least the last five months, of all the customer's accounts, in any order."""
        ...


class TalkerUnavailable(Exception):
    """The chat model failed or took too long. The fixed replies are used instead."""


class Talker(Protocol):
    """Optional chat model. It keeps each session's conversation and can only fill in a request, never send it."""

    def talk(self, session_id: str, text: str, accounts: list[Account]) -> Talked: ...

    def prepare(self, accounts: list[Account]) -> None:
        """Called when a customer opens the chat, to do ahead what does not need their message."""

    def remember(self, session_id: str, text: str, said: str) -> None:
        """Adds a turn that the rules answered to the conversation."""

    def told(self, session_id: str) -> list[str]:
        """What the customer wrote in this conversation, as far as it is kept, and the facts made from it."""

    def recall(self, session_id: str, text: str, sure: bool = True) -> str | None:
        """Answers a question about the conversation itself, from the conversation only.
        Not sure that it is one: None when the conversation does not hold the answer."""

    def resolve(self, session_id: str, text: str) -> str:
        """The message with what it refers to earlier in the conversation put in, or unchanged."""

    def urgent(self, text: str) -> bool:
        """True for words about suicide or self-harm, which no document or balance should answer."""

    def works_out(self, text: str) -> bool:
        """True for a sum, which the talker's own code works out."""


class Reader(Protocol):
    """Reads one message of a transfer or a bill into details. It decides nothing: flows.py picks the next step."""

    def read(self, text: str, task: Task | None) -> Reading | None:
        """None when the message is not for the graph, such as a possible fraud or a service the graph does not have."""
        ...

    def kind(self, text: str) -> str:
        """"tells" for a message that only tells about the customer's own life, "worry" for a money problem, or "something else"."""
        ...

    def guess(self, text: str) -> tuple[Route | None, float]:
        """What a message that the router could not place asks for, allowing for cut-off and misheard words, and how sure."""
        ...


class Adviser(Protocol):
    """Optional approved advice. Grader A checks that an entry fits the question, grader B that the answer stays within it.

    None means that the message is not about money advice. Otherwise: text, entry_id, title, grader_a, grader_b,
    used_entry_text. text is None when it is about advice but no approved entry fits.
    """

    def advise(self, question: str, grade: bool | None = None) -> dict[str, Any] | None:
        """grade switches grader A for this question; None keeps the setting the server was started with."""
        ...


class Expert(Protocol):
    """Optional: knows every public document and explains them in its own words, with the conversation in mind."""

    def explain(self, session_id: str, text: str) -> Any | None:
        """text, pages (the documents it used), holds (False: it said something that they do not) and check."""
        ...


class DocumentGrader(Protocol):
    """Optional second look at the documents by the chat model: find picks by meaning, fits is grader A.

    grades says whether grader A is on when a session has not set it. When it is off, find is still used and fits is not.
    """

    grades: bool
    checks_answer: bool  # whether answers() is asked before a document is quoted, when a session has not set it

    def find(self, question: str) -> list[Document]: ...

    def fits(self, question: str, document: Document) -> float: ...

    def answers(self, question: str, document: Document) -> bool:
        """False when the model, given only this document, says that the answer is not in it."""
        ...

    def named(self, question: str) -> Document | None:
        """The document whose title, or a listed way to ask for it, is exactly what the customer wrote."""
        ...

    def about_service(self, question: str) -> bool:
        """True when the customer asks about the bank or its app, so only the documents may answer."""
        ...


class SpeechToText(Protocol):
    def transcribe(self, wav: bytes) -> Transcript: ...


class TextToSpeech(Protocol):
    """Gets text with every number already in words (see spoken.py). Returns a WAV file."""

    def speak(self, text: str) -> bytes: ...


class Shop(Protocol):
    """The stores, which are other companies. What is not a parameter here is never sent to it."""

    def products(self) -> list[Product]:
        """The whole list, kept on this side, so that a search tells the shop nothing."""
        ...

    def orders(self, number: str) -> list[Order]:
        """number: the customer's number at the shop, never the bank's."""
        ...


class AuditLog(Protocol):
    def record(self, entry: dict[str, Any]) -> None: ...
