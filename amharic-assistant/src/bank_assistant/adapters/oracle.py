"""The chat model as the expert on the whole knowledge base.

All public documents stand in its instructions, about 10,000 word pieces for 108 documents, so it can give an overview, explain
one subject, follow the conversation and combine documents. Reading them takes about two minutes without a GPU. That is
done once: they stay loaded in a slot of llama-server that nothing else uses, and a question reads only what is new.

Nothing it writes is shown unchecked. It names the documents it used; every number must be in them, and the model must
then agree, with only those documents in front of it, that the reply adds nothing (the question of grader B).
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from dataclasses import dataclass

from bank_assistant.models import Document
from bank_assistant.names import Names

SLOT = 1  # in llama-server, for this alone
PAGES = 5  # documents one reply may use
TURNS = 8  # earlier messages it sees, both sides
NOT_THERE = re.compile(r"[^።]*?(?:መረጃ (?:የለ|አላገኘ|አልተ)\w*|አልተገለጸም|አልተጠቀሰም)")
READ = 500  # word pieces: a kept copy with fewer than this is an empty one
HOLDS = 0.5  # how sure the check must be that nothing was added

SYSTEM = """You are the digital assistant of an Ethiopian bank, inside its mobile app. You are a program, not a person.{names}
You know the app completely, because everything about it is in the KNOWLEDGE below. You are its expert: explain it in your own simple words, like a friendly, patient colleague who listens.

KNOWLEDGE (numbered pages):
{pages}

HOW YOU ANSWER
- Natural, warm, spoken Amharic, always in the polite form (እርስዎ: ይችላሉ, ይፈልጋሉ, ልርዳዎት), never አንተ or አንቺ. Two short sentences, about 25 words at most, because the customer waits while you write. No lists, no markdown, no English.
- Every fact about the bank, every step, number, fee, limit and time comes from the KNOWLEDGE, exactly as it is there. Do not mix up two services. If it is not there, say honestly that you do not have that information, and offer the closest thing that is there. Never guess.
- Answer exactly what was asked. Asked for a price, a fee, an interest rate, a time or a place that the KNOWLEDGE does not give, begin with "ስለዚህ መረጃ የለኝም" in your own words. Another service is no answer.
- Use the whole conversation. A short message such as "and the fee?" or "the second one" belongs to what was said before.
- A broad question (what can the app do, tell me everything, how does it work): name the main groups of services in the KNOWLEDGE, such as accounts, sending money, paying bills and shops, cards, loans, and shopping, then ask which one they want to hear about.
- One subject (tell me about cards): say in one sentence what the customer can do there, then ask which one.
- A question that needs several pages: combine them.
- An unclear message: ask one specific question about it. Never repeat a sentence that you already said. Do not greet again in the middle of a conversation.
- The messages come from speech recognition, so words can be cut off or misspelt. Work out what was meant.
- You cannot send money, block a card or open an account yourself. You explain how the customer does it in the app.

FORMAT
First line: the numbers of the pages that your reply is based on, five at most, such as [12, 40]. [0] if the reply holds no fact about the bank, or is only an overview.
Second line: your reply."""

CHECK = """APPROVED TEXT: {text}

ANSWER: {answer}

Does the ANSWER say only things that are in the APPROVED TEXT? A question to the customer, or saying that some information is not available, is fine. If the ANSWER adds a new fact, number, promise or condition, or says the opposite, answer no. Answer only yes or no."""


@dataclass(frozen=True)
class Explained:
    text: str
    pages: tuple[Document, ...]  # empty for an overview, a question back or "I do not have that"
    holds: bool  # False: the check found something that the documents do not say, so the text must not be shown
    check: str


class Oracle:
    def __init__(self, model, documents: list[Document], names: Names | None = None) -> None:
        """model: GemmaTalker, for the running server, its conversations and its reading of numbers in words."""
        self._model = model
        self._pages = [d for d in documents if d.access == "public"]
        pages = "\n".join(f"[{i}] {d.title}፦ {d.text}" for i, d in enumerate(self._pages, 1))
        self._system = SYSTEM.format(names=f" {names.all()}" if names else "", pages=pages)
        self._titles = "The app has these pages: " + "፣ ".join(d.title for d in self._pages) + f". {names.all() if names else ''} The assistant is a program."
        self._kept, self._held = "", []  # the copy on the disk, and the messages that now stand behind the documents in the slot
        self._one = threading.Lock()
        self._said: dict[str, str] = {}  # its own reply -> the line with page numbers that stood above it

    def warm_up(self) -> None:
        """Read the documents, or load what an earlier start kept on the disk, which takes a second instead of two minutes."""
        name = f"knowledge-{hashlib.sha256((self._model.model_id + self._system).encode()).hexdigest()[:16]}.bin"
        # llama-server empties a slot whose add-on setting changes, also one just restored. This sets it to "off" first.
        self._model.complete([{"role": "user", "content": "ሰላም"}], 1, 0, SLOT)
        loaded = self._model.slot(SLOT, "restore", name, READ)
        self._ask([{"role": "user", "content": "ሰላም"}], 1)
        self._kept = name if loaded else ""
        for wait in () if loaded else (0, 2, 5):  # once an empty copy was kept, so the next start read everything again
            time.sleep(wait)
            if self._model.slot(SLOT, "save", name, READ):
                self._kept = name
                break
            self._ask([{"role": "user", "content": "ሰላም"}], 1)
        self._check("ሰላም", (), "")

    def explain(self, session_id: str, text: str) -> Explained | None:
        """None when the model wrote nothing usable. Raises like the chat model when that is down."""
        before = self._model.conversation(session_id)[-TURNS:]
        while before and before[0]["role"] != "user":
            before = before[1:]
        messages = [{**m, "content": f"{self._said.get(m['content'], '[0]')}\n{m['content']}"} if m["role"] == "assistant" else m
                    for m in before]
        numbers, reply = _split(self._ask([*messages, {"role": "user", "content": text}]))
        if reply in {m["content"] for m in before}:  # never the same sentences twice
            numbers, reply = _split(self._ask([*messages, {"role": "user", "content": f"{text} (በሌላ አነጋገር)"}]))
        if len(reply) < 2 or not re.search(r"[ሀ-ፚ]", reply):
            return None
        pages = tuple(self._pages[n - 1] for n in dict.fromkeys(numbers) if 0 < n <= len(self._pages))[:PAGES]
        said_before = " . ".join([text, *(m["content"] for m in before if m["role"] == "user")])
        holds, check = self._check(reply, pages, said_before)
        first = m[0] if (m := NOT_THERE.match(reply)) else ""
        if not holds and first and not self._model.numbers(first):
            # "I have no information about the interest rate" promises nothing. What came after it did not hold, so that is left out.
            reply, pages, holds, check = f"{first}።", (), True, f"{check}, so only that it is not there"
        if holds:
            self._said[reply] = f"[{', '.join(map(str, numbers)) or 0}]"
            while len(self._said) > 1000:
                self._said.pop(next(iter(self._said)))
        return Explained(reply, pages, holds, check)

    def _check(self, reply: str, pages: tuple[Document, ...], said: str) -> tuple[bool, str]:
        source = "\n".join(f"{d.title}፦ {d.text}" for d in pages)
        allowed = self._model.numbers(f"{source} . {said}") if pages else set()  # an overview has no number to give
        if self._model.numbers(reply) - allowed - {1, 2}:  # "one", "two" are also words like "a" and "both"
            return False, "a number that is not in the documents"
        sure = 0.0
        # An overview may name some pages too. The list of titles stays loaded, so with many pages it is the quicker one to try.
        texts = [source] if len(pages) == 1 else [source, self._titles] if len(pages) == 2 else [self._titles, source] if pages else [self._titles]
        for text in texts:
            said = self._model.judge(CHECK.format(text=text, answer=reply))
            yes, no = (sum(p for word, p in said.items() if word.strip().lower() == w) for w in ("yes", "no"))
            sure = yes / (yes + no) if yes + no else 0.0
            if sure >= HOLDS:
                break
        return sure >= HOLDS, f"{sure:.2f}"

    def _ask(self, messages: list[dict[str, str]], max_tokens: int = 220) -> str:
        with self._one:
            if self._kept and messages[: len(self._held)] != self._held:
                # Some layers of the model see only the last 512 word pieces, and llama-server writes over older ones. After a long
                # chat the end of the documents is gone for them, and the next chat waited until all were read again. This takes 0.1 s.
                self._model.slot(SLOT, "restore", self._kept, READ)
            self._held = list(messages)
            said = self._model.complete([{"role": "system", "content": self._system}, *messages], max_tokens, scale=0, slot=SLOT)
            self._held.append({"role": "assistant", "content": said})
            return said


def _split(said: str) -> tuple[list[int], str]:
    line = re.match(r"\s*\[([\d,\s]*)\]\s*", said)
    reply = said[line.end():] if line else said
    reply = re.sub(r"[*_#`]|\[[\d,\s]*\]", "", reply)
    return [int(n) for n in re.findall(r"\d+", line[1])] if line else [], " ".join(reply.split()).replace("::", "።")
