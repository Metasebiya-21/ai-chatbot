"""A chat model for what the rules and documents do not cover: Gemma 4 with a trained add-on.

The model, its instructions and its own checks are not in this repository. ASSISTANT_GEMMA_DIR names the
folder that holds them, as a package called `brain` with a `chat_v5` module. That module starts
llama.cpp (`llama-server` must be on PATH) on this machine only, so nothing the customer writes leaves it.
It prepares a request, such as a transfer, as rows to show. It cannot send anything to a bank.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import json
import math
import re
import sys
import tempfile
import threading
import urllib.request
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

from bank_assistant.amharic import tokens
from bank_assistant.models import Account, Card, Document, Talked
from bank_assistant.ports import TalkerUnavailable

CONVERSATIONS_KEPT = 200
WHICH_WAY = "በዚሁ ባንክ ሂሳብ ነው፣ ወደ ሌላ ባንክ ነው ወይስ በስልክ ቁጥር?"


class GemmaTalker:
    def __init__(self, folder: Path) -> None:
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
        self._chat = importlib.import_module("brain.chat_v5")
        self._lock = threading.Lock()  # one model, and its balance is a module setting: one turn at a time
        self._talks: dict[str, object] = {}
        self._server = self._chat.start()

    def talk(self, session_id: str, text: str, accounts: list[Account]) -> Talked:
        # "APP:" is how the bank app itself reports a result, so a customer must not be able to write it.
        text = re.sub(r"^(?:\s*APP\s*:)+\s*", "", text, flags=re.I)
        with self._lock:
            talk = self._talks.pop(session_id, None) or self._chat.Talk()
            self._talks[session_id] = talk  # newest last
            while len(self._talks) > CONVERSATIONS_KEPT:
                self._talks.pop(next(iter(self._talks)))
            self._tell_balance(talk, accounts)
            try:
                said = talk.turn(text)
            except (OSError, RuntimeError, KeyError, ValueError) as e:
                self._talks.pop(session_id, None)
                raise TalkerUnavailable from e
        if not said["card"] and "የትኛው ባንክ" in said["text"] and not self._bank_named(talk):
            # Nobody said that it goes to another bank. The model must see the question that was really asked.
            said["text"] = talk.history[-1]["content"] = WHICH_WAY
            said["why"] = "assumed another bank"
        card = said["card"] and Card(said["card"]["service"], tuple((k, v) for k, v in said["card"]["rows"]))
        return Talked(said["text"], card or None, said["why"])

    @staticmethod
    def _bank_named(talk) -> bool:
        """The customer mentioned a bank, or gave an account number, somewhere in this conversation."""
        said = " ".join(m["content"] for m in talk.history if m["role"] == "user")
        return bool(re.search(r"ባንክ|\d{8,}", said)) or bool(talk.number)

    def urgent(self, text: str) -> bool:
        return bool(self._chat.fixed.DESPAIR.search(self._chat.money.same(text).lower()))

    def works_out(self, text: str) -> bool:
        spelled = self._chat.money.spell(text)
        return bool(self._chat.sums.looks_like_one(spelled) or self._chat.money.numbers(spelled) and "ስንት" in text)

    def complete(self, messages: list[dict[str, str]], max_tokens: int = 200,
                 scale: float | None = None) -> str:
        """The model without a conversation or a balance. scale is the add-on's strength; 0 is plain Gemma."""
        said = self._ask(messages, max_tokens, self._chat.STRENGTH if scale is None else scale)
        return said["message"]["content"].strip()

    def judge(self, prompt: str) -> dict[str, float]:
        """The first word the model would answer, with probabilities. The graders ask plain Gemma, add-on off."""
        said = self._ask([{"role": "user", "content": prompt}], 1, 0, logprobs=True, top_logprobs=20)
        first = said["logprobs"]["content"][0]["top_logprobs"]
        return {t["token"]: math.exp(t["logprob"]) for t in first}

    def _ask(self, messages, max_tokens: int, strength: float, **more) -> dict:
        body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "lora": [{"id": 0, "scale": strength}],
                "chat_template_kwargs": {"enable_thinking": False}, **more}
        request = urllib.request.Request(f"http://127.0.0.1:{self._chat.PORT}/v1/chat/completions",
                                         json.dumps(body).encode(), {"Content-Type": "application/json"})
        with self._lock, urllib.request.urlopen(request, timeout=300) as r:
            return json.load(r)["choices"][0]

    def close(self) -> None:
        """Stop the model with the app, or it keeps its memory and its port."""
        self._server.terminate()

    def _tell_balance(self, talk, accounts: list[Account]) -> None:
        """Only the first active account's whole birr, from the bank. No other bank fact is given."""
        first = next((a for a in accounts if a.status == "active" and a.currency == "ETB"), None)
        birr = int(max(first.available, Decimal(0))) if first else 0
        data = f"balance {self._chat.money.words(birr)} ብር" if first else "none"
        system = self._chat.system(self._chat.SERVICES, data)
        self._chat.BALANCE, self._chat.SYSTEM = birr, system  # version 6 as first shared reads these
        talk.balance, talk.system, talk.last = birr, system, (0, "")  # the corrected copy reads these


ABOUT = """What is this message to a bank's app about? Answer with one letter.
A: the bank's app or services: how to do something in it, a card, PIN, code, account, transfer, payment, bill, statement, branch, fee, rate or limit
B: advice on handling money: how to save, spend less, get out of debt, plan, start a business, or tell whether an offer is a fraud
C: anything else: small talk, weather, feelings, general knowledge

MESSAGE: ለልጄ የትምህርት ቤት ክፍያ በአፑ መክፈል ይቻላል
ANSWER: A
MESSAGE: ወር ሳይደርስ ብሬ ያልቃል ምን ላድርግ
ANSWER: B
MESSAGE: የይለፍ ቃሌን ረሳሁት
ANSWER: A
MESSAGE: ዛሬ በጣም ደክሞኛል
ANSWER: C
MESSAGE: {question}
ANSWER:"""


class SwitchedAdvice:
    """The advice file with either grader switched off. A grader that is off is never asked, and nothing is held back."""

    def __init__(self, advice, grader_a: bool, grader_b: bool) -> None:
        self._grader_a, self._grader_b = grader_a, grader_b
        if not grader_b:
            advice.grade_b = lambda question, entry, answer: 1.0
        self._graded, self._ungraded = advice, copy.copy(advice)
        self._ungraded.grade_a = lambda question, entry: 1.0

    def advise(self, question: str, grade: bool | None = None) -> dict | None:
        grade = self._grader_a if grade is None else grade
        # Grader A also kept greetings and the weather away from the entries, so ask first what the message is about.
        if not grade and self._ungraded.is_advice(question) < 0.5:
            return None
        found = (self._graded if grade else self._ungraded).advise(question)
        if found and not grade:
            found["grader_a"] = "off"
        if found and not self._grader_b:
            found["grader_b"] = "off"
        return found


class GradedDocuments:
    """The advice file's search and grader A, used on the bank's documents."""

    def __init__(self, make: Callable[[Path], object], documents: list[Document], grades: bool = True,
                 judge: Callable[[str], dict[str, float]] | None = None) -> None:
        self.grades = grades
        self._documents = {d.doc_id: d for d in documents if d.access == "public"}
        self._names = {" ".join(tokens(n)): d for d in self._documents.values() for n in (*d.asked_as, d.title)}
        entries = [{"id": d.doc_id, "title": d.title, "text": d.text, "asked_as": list(d.asked_as) or [d.title],
                    "word_for_word": True} for d in self._documents.values()]
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "entries.json"
            file.write_text(json.dumps({"entries": entries}, ensure_ascii=False), encoding="utf-8")
            self._graders = make(file)
        self._judge = judge
        # Reading the list of titles takes about 25 seconds without a GPU, so do it before the first customer asks.
        threading.Thread(target=self._warm_up, daemon=True).start()

    def _warm_up(self) -> None:
        with contextlib.suppress(Exception):  # the first question then pays for it instead
            self.find("ሰላም")

    def find(self, question: str) -> list[Document]:
        return [self._documents[e["id"]] for e in self._graders.find(question)]

    def fits(self, question: str, document: Document) -> float:
        return self._graders.grade_a(question, {"title": document.title, "text": document.text})

    def named(self, question: str) -> Document | None:
        return self._names.get(" ".join(tokens(question)))

    def about_service(self, question: str) -> bool:
        if self._judge is None:
            return False
        said = self._judge(ABOUT.format(question=question))
        a, b, c = (sum(p for word, p in said.items() if word.strip() == letter) for letter in "ABC")
        return a > max(b, c)
