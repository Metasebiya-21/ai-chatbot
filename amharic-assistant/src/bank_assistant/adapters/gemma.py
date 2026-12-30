"""A chat model for what the rules and documents do not cover: Gemma 4 with a trained add-on.

The model, its instructions and its own checks are not in this repository. ASSISTANT_GEMMA_DIR names the
folder that holds them, as a package called `brain` with a `chat_v5` module. That module starts
llama.cpp (`llama-server` must be on PATH) on this machine only, so nothing the customer writes leaves it.
It prepares a request, such as a transfer, as rows to show. It cannot send anything to a bank.
"""

from __future__ import annotations

import copy
import importlib
import inspect
import json
import math
import re
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

from bank_assistant import facts, replies, turns
from bank_assistant.amharic import fold, heard_digits, hide, mostly_number, names_secret, said_number, spaced_numbers, spells_number, tokens
from bank_assistant.flows import A_PHONE, BANK_ACCOUNT, NUMBER, OTHER, OWN, PHONE, WALLET, WAY, Reading, Task
from bank_assistant.models import Account, Card, Document, Route, Talked
from bank_assistant.ports import TalkerUnavailable

CONVERSATIONS_KEPT = 200
SAID_KEPT = 500  # the customer's own messages in one conversation, for questions about it
PAUSE = 1.5  # seconds without a message before the facts are updated, so that a customer who goes on writing never waits for it
AIRTIME = "የአየር ሰዓት"  # as the model names this service
# "Top up my own phone": the model asked for whom, although it had been told.
OWN_AIRTIME = re.compile(r"(?=.*(?:^|\s)(?:ለራሴ|ለኔ|ለእኔ)(?:\W|$))(?=.*(?:ካርድ|የአየር ሰዓት|ኤርታይም)).*(?:^|\s)ሙ[ላይ](?:ልኝ|\W|$)")
WHICH_WAY = "በዚሁ ባንክ ሂሳብ ነው፣ ወደ ሌላ ባንክ ነው ወይስ በስልክ ቁጥር?"


READ = """You read messages to an Amharic bank app. Copy details out of the customer's LAST message only. Copy the words as written, without ለ or ወደ in front. Never guess.
Answer with one line of JSON:
{{"service": "send" | "bill" | "other", "recipient": who gets the money or null, "bank": name of another bank or null, "wallet": name of a mobile wallet or null, "bill": what is being paid for or null}}
"other" is for airtime, paying a shop, asking someone for money, a savings plan or anything else.

LAST: ለእናቴ 500 ብር ላክላት
{{"service": "send", "recipient": "እናቴ", "bank": null, "wallet": null, "bill": null}}
LAST: የውሃ ክፍያ ክፈልልኝ
{{"service": "bill", "recipient": null, "bank": null, "wallet": null, "bill": "የውሃ"}}
OPEN REQUEST: send, known: recipient, amount. ASKED: bank
LAST: ጮራ
{{"service": "send", "recipient": null, "bank": "ጮራ", "wallet": null, "bill": null}}
OPEN REQUEST: send, known: recipient, amount, way. ASKED: number
LAST: ይቅርታ ለከበደ ማለቴ ነው
{{"service": "send", "recipient": "ከበደ", "bank": null, "wallet": null, "bill": null}}
LAST: የመቶ ብር ካርድ ሙላልኝ
{{"service": "other", "recipient": null, "bank": null, "wallet": null, "bill": null}}

{context}LAST: {text}
"""
# What the code can read without the model.
WAYS = ((OTHER, re.compile(r"ሌላ\s*ባንክ|ሌላ ባንክ")), (OWN, re.compile(r"በዚሁ|(?:ለ|የ|ወደ)ዚሁ ባንክ|ይህ ባንክ|በዚህ ባንክ|እዚሁ|እዚህ ባንክ|ይሄው ባንክ|ይኸው ባንክ|በባንኩ ውስጥ")),
        (PHONE, re.compile(r"በስልክ|ስልክ ቁጥ")), (WALLET, re.compile(r"ዋሌት")))
# Another bank by its name: "ለጮራ ባንክ", "ወደ ባንክ ኦፍ ጮራ". Not "this bank", "another bank" or "which bank".
_NO_NAME = r"(?!(?:[በለየከ]?ዚሁ|ወደዚሁ|ይህ|ይሄ|ይሄው|ይኸው|በዚህ|የዚህ|ለዚህ|እዚሁ|እዚህ|ሌላ|[በለየከ]ሌላ|የትኛው|የቱ|የየትኛው|ወደ|ከ|የ|በ|ለ|አንድ|ሁለት|ሌሎች|ገንዘብ|ብር|ብሩን|ገንዘቡን|ነው|ላክ|ባንክ(?!\s+ኦፍ)|ሳይሆን)\s)"
BANK = re.compile(rf"(?:^|\s)(?:ወደ\s+)?{_NO_NAME}((?:[^\W\d]+\s+)(?:(?:ኢንተርናሽናል|ቤቶች)\s+)?ባንክ(?:\s+ኦፍ\s+[^\W\d]+)?|[ለበየ]?ባንክ\s+ኦፍ\s+[^\W\d]+)(?=\W|$)")


def _bank_in(text: str, person: str = "") -> str:
    m = BANK.search(text)
    if not m or re.match(r"\s*(?:[ሂሒ]ሳብ|አካውንት)", text[m.end():]):  # "Sara's bank account" names no bank
        return ""
    name = m[1] if m[1].startswith("ባንክ") else re.sub(r"^[ለበየ](?=\w{2})", "", m[1])
    return "" if m[1].startswith("ከ") or person and fold(name).startswith(fold(person)) else name


FROM = re.compile(r"(?:^|\s)(ከ\S+(?:\s+ሂሳቤ?)?)(?=\s|$)")
FILLER = re.compile(r"\b(?:በዚሁ|ለዚሁ|የዚሁ|ወደዚሁ|ይህ|በዚህ|እዚሁ|እዚህ|ባንክ|ሂሳብ|ወደ|ሌላ|በስልክ|ስልክ|ቁጥር|ብር|ነው|ይሁን|አይ|አዎ|እሺ|ላይ|ውስጥ|በባንኩ|ሂሳቤ)\b|[\W\d]+")


SEND = re.compile(r"(?:^|\s)(?:ላክ|ላኪ|ላኩ)(?:ልኝ|ልን|ለት|ላት)?(?:\W|$)")
# "to X" where X is nobody: myself, this, rent, or "in order to" with a verb.
_NOBODY = re.compile(r"ራሴ\w*|እኔ|ኔ|ማን|ምን|ሌላ|እሱ|እሷ|እርሱ|እርሷ|እነሱ|ሱ|ሷ|ዚህ\w*|ዚያ\w*|ነገ|ዛሬ|አሁን|ቤት|ኪራይ|ክፍያ|ቁጠባ|ትምህርት|ብድር|ሂሳብ\w*|ሒሳብ\w*|ባንክ|ስልክ|[መማ]\w*[ክልምርስብትንውይድግፍቅዝጥ]")


def _named(text: str) -> str | None:
    """Whom an order names, by its ለ ("to"). Only for when the model took the name for an ordinary word."""
    return next((w for w in re.findall(r"(?:^|\s)ለ(\w{2,})(?=\s)", text) if not _NOBODY.fullmatch(w)), None)


DONT_KNOW = re.compile(r"አላውቅ|አላስታ|የለኝም|ምን")

GUESS = """Speech recognition wrote down what a customer said to an Amharic bank app. Words can be cut off at the start or the end, and letters can be wrong. What does the customer want? Answer with one letter.
A: see their own balance
B: send or transfer money
C: block a lost or stolen card or an account
D: pay a bill
E: top up airtime
F: see spending or past transactions
G: ask how something works, a fee, a rate, opening hours
H: talk to a person
I: NOT to send or pay, or to cancel
J: something else, or it cannot be understood

HEARD: ቀሪ ሂሳ
ANSWER: A
HEARD: ገንዘብ ማስተላ
ANSWER: B
HEARD: ለሰብለ 200 ብር አትላ
ANSWER: I
HEARD: ካርዴ ጠፍ
ANSWER: C
HEARD: ክፍያው ስን
ANSWER: G
HEARD: ዛሬ በጣም
ANSWER: J
HEARD: {text}
ANSWER:"""
GUESSES = {"A": Route.BALANCE, "B": Route.TRANSFER, "C": Route.CARD, "D": Route.BILL, "H": Route.HUMAN}
# The other letters change nothing: a question still goes to the documents and the advice, and the rest asks again.
# F is one of them because the model takes unclear balance requests for spending.

RESOLVE = """You help an Amharic bank app follow a conversation. Rewrite the customer's LAST message so that it can be understood without the chat: put in the person, amount or topic it refers to, in the words of the chat. If it already makes sense alone, or starts a new topic, repeat it unchanged. Do not answer it. Add nothing that was not said. Write only the message, in Amharic.

CHAT:
Customer: የቁጠባ ደብተር ጠፋብኝ
App: ወደ ቅርንጫፍ ይሂዱ።
LAST: ስንት ያስከፍላል?
REWRITTEN: የጠፋ የቁጠባ ደብተር ለመተካት ስንት ያስከፍላል?

CHAT:
Customer: ለወንድሜ 200 ብር ላክ
App: ይህ ማሳያ ነው።
LAST: ለእሱ ሌላ 100 ላክለት
REWRITTEN: ለወንድሜ ሌላ 100 ብር ላክለት

CHAT:
Customer: ለልጄ ሂሳብ መክፈት እችላለሁ?
App: አዎ፣ በቅርንጫፍ መክፈት ይችላሉ።
LAST: ለእናቴስ?
REWRITTEN: ለእናቴ ሂሳብ መክፈት እችላለሁ?

CHAT:
Customer: ካርዴ በማሽኑ ውስጥ ቀረ
App: ወደ ቅርንጫፉ ይደውሉ።
LAST: መቼ ይመለሳል?
REWRITTEN: በማሽኑ ውስጥ የቀረው ካርዴ መቼ ይመለሳል?

CHAT:
Customer: የቼክ ደብተር እፈልጋለሁ
App: በቅርንጫፍ ይጠይቁ።
LAST: ሰላም ዋልክ
REWRITTEN: ሰላም ዋልክ

CHAT:
{chat}
LAST: {text}
REWRITTEN:"""
JOINING = re.compile("ስንት|ነው|ናቸው|ምን|እንዴት|መቼ|የት|ለምን|ይቻላል|እችላለሁ|ይችላል|አለ|ስለ|ላይ|ውስጥ|ለ?ማግኘት|ጊዜ")
KEPT = 10  # messages the model sees in full, about five turns; of older ones only the customer's own words are kept
NOTE = "ቀደም ብዬ ያልኳቸው፦ "
NOTED = "እሺ፣ አስታውሳለሁ።"
NOTE_CHARS = 500
NOT_TOLD = re.compile(r"አልነገ|አልገለ|አልተጠቀሰ|አልተገለ|አልተነገ|አልተናገ|አላነሱ|አልጠቀሱ|አላውቅም|መረጃ የለ|አላገኘሁ")
NAME = re.compile(r"(?:^|\s)ስሜ(?=\s)(?!.*[?？])")
ABOUT_ME = re.compile(r"ነኝ|አለኝ|አሉኝ|(?:^|\s)[ለከየ]?(?:ልጄ|ልጆቼ|እህቴ|ወንድሜ|እናቴ|አባቴ|ባለቤቴ|ባሌ|ሚስቴ|ጓደኛዬ|ደሞዜ|ሥራዬ|ስራዬ)|እፈልጋለሁ|ልገዛ|ለመግዛት")


PARTS = 5  # a customer's instructions are read ahead in this many steps

CLAIMED = """A bank's assistant, a program that can only talk, wrote this to a customer:
{reply}

Does it claim that the assistant itself did, or will do, something at the bank or in an account: sent or paid money, opened, closed, blocked or changed anything, called or told somebody, or registered a request? Remembering what the customer said, or chatting, is not that. Answer only yes or no."""


class GemmaTalker:
    def __init__(self, folder: Path, search_chat: bool = True) -> None:
        self._search_chat = search_chat  # whether a question about the chat also sees its closest earlier messages
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
        self._chat = importlib.import_module("brain.chat_v5")
        self._lock = threading.Lock()  # one model, and its balance is a module setting: one turn at a time
        self._talks: dict[str, object] = {}
        self._memory = threading.Lock()  # for _talks. Never held while the model works, so a fixed reply does not wait for it
        self._server = self._chat.start()
        self.slots, self.model_id = self._about_server()
        # The same request as the private code makes, but in the add-on's own slot. Version 7 first puts marks in place of numbers and
        # then calls "written"; version 6 has only "model".
        setattr(self._chat, "written" if hasattr(self._chat, "written") else "model", self._model)
        self._news, self._newest = threading.Event(), 0.0
        threading.Thread(target=self._compact, daemon=True).start()

    # ---------- what the customer told, compacted (facts.py) ----------

    def _keep(self, talk, text: str) -> None:
        """Called with _memory held. A PIN, a code or an account number is never kept."""
        if not hasattr(talk, "said"):
            talk.said, talk.facts, talk.new = [], [], []
        line = " ".join(text.split())[:200]
        if len(tokens(line)) < 2 or facts.secret(line):
            return
        talk.said, talk.new = [*talk.said, line][-SAID_KEPT:], [*talk.new, line]
        self._newest = time.monotonic()
        self._news.set()

    def _compact(self) -> None:
        """In the background, after the reply: the model writes what changed in the list of facts."""
        while True:
            self._news.wait()
            while (rest := self._newest + PAUSE - time.monotonic()) > 0:
                time.sleep(rest)
            with self._memory:
                self._news.clear()
                talk = next((t for t in reversed(self._talks.values()) if getattr(t, "new", None)), None)
                if not talk:
                    continue
                self._news.set()  # until nothing is left
                new, talk.new, known = talk.new[:3], talk.new[3:], list(talk.facts)
            try:
                changed = facts.apply(known, self.complete(facts.request(known, new), 220, scale=0))
            except (OSError, RuntimeError, KeyError, ValueError):
                continue  # these messages stay among the ones that the word search finds
            with self._memory:
                talk.facts = changed

    def talk(self, session_id: str, text: str, accounts: list[Account]) -> Talked:
        # "APP:" is how the bank app itself reports a result, so a customer must not be able to write it.
        text = hide(re.sub(r"^(?:\s*APP\s*:)+\s*", "", text, flags=re.I)) if names_secret(text) else re.sub(r"^(?:\s*APP\s*:)+\s*", "", text, flags=re.I)
        with self._lock:
            with self._memory:
                talk = self._talk_of(session_id)
                self._keep(talk, text)
            self._tell_balance(talk, accounts)
            self._shorten(talk)
            if own := self._own_airtime(talk, text):
                return own
            before = list(talk.history)
            try:
                said = talk.turn(text)
            except (OSError, RuntimeError, KeyError, ValueError) as e:
                talk.history = before
                raise TalkerUnavailable from e
        if not said["card"] and "የትኛው ባንክ" in said["text"] and not self._bank_named(talk):
            # Nobody said that it goes to another bank. The model must see the question that was really asked.
            said["text"] = talk.history[-1]["content"] = WHICH_WAY
            said["why"] = "assumed another bank"
        card = said["card"] and Card(said["card"]["service"], tuple((k, v) for k, v in said["card"]["rows"]))
        if card and card.service == AIRTIME:  # "50 ብር", as on every other card, also when the customer said it in words
            rows = tuple((k, self._in_digits(v)) for k, v in card.rows)
            for (_, words), (_, digits) in zip(card.rows, rows):
                said["text"] = said["text"].replace(words, digits)
            card = Card(card.service, rows)
        return Talked(said["text"], card or None, said["why"])

    def _in_digits(self, value: str) -> str:
        amounts = [n for n, _ in self._chat.money.amounts(value)] if value.endswith("ብር") else []
        return f"{amounts[0]:,} ብር" if len(amounts) == 1 and amounts[0] else value

    def _own_airtime(self, talk, text: str) -> Talked | None:
        """Airtime for the customer's own phone, written by code. The model sees it later like a turn of its own."""
        money = self._chat.money
        amounts = [n for n, _ in money.amounts(text)]
        waiting, talk.own_airtime = getattr(talk, "own_airtime", False), False
        if waiting and not amounts and (bare := re.fullmatch(r"(\d[\d,]*)", text.strip(" ።.!"))):
            amounts = [int(bare[1].replace(",", ""))]
        if not (OWN_AIRTIME.search(text) or waiting and amounts) or len(amounts) > 1 or not all(amounts):
            return None
        said, line, card = replies.ASK["amount"], "", None
        if amounts:
            said, line = replies.REVIEW_BILL, f"\n>> {AIRTIME} | ራሴ | {money.words(amounts[0])} ብር"
            card = Card(AIRTIME, (("ለማን", "ለራስዎ"), (replies.ROWS["amount"], f"{amounts[0]:,} ብር")))
        talk.history += [{"role": "user", "content": text}, {"role": "assistant", "content": said + line}]
        talk.own_airtime = not amounts  # so that the next message is read as the amount
        return Talked(said, card, None)

    def warm_up(self) -> None:
        """Read the long instructions once, so that no customer waits for it."""
        system = self._chat.system(self._services(), "balance ")
        self._ask([{"role": "system", "content": system}, {"role": "user", "content": "ሰላም"}], 1, self._chat.STRENGTH)
        self.complete([{"role": "user", "content": READ.format(context="", text="ሰላም")}], 1, scale=0)
        self.kind("ሰላም")
        self.guess("ሰላም")
        self.complete([{"role": "user", "content": RESOLVE.format(chat="", text="ሰላም")}], 1, scale=0)
        self.complete(facts.request([], ["ሰላም"]), 1, scale=0)

    def prepare(self, accounts: list[Account]) -> None:
        """Read this customer's instructions before they write. The balance stands in the middle of them, so all that comes
        after it is new for every customer, about 9 seconds without a GPU. In parts, so that a message never waits for all of it."""
        _, system = self._instructions(accounts)
        for part in range(1, PARTS + 1):
            if turns.busy():  # the message itself is more important
                return
            text = system[:len(system) * part // PARTS]
            self._ask([{"role": "system", "content": text}, {"role": "user", "content": "ሰላም"}], 1, self._chat.STRENGTH)

    def read(self, text: str, task: Task | None) -> Reading | None:
        reading = self._details(text, task)
        return reading and self._checked(reading, text, task)

    def _checked(self, reading: Reading, text: str, task: Task | None) -> Reading:
        """Where the money goes never changes on a guess: a phone number is no account number, and two banks are asked about."""
        found, unclear = dict(reading.details), reading.unclear
        known = task.details.get("way") if task else None
        again = task and task.details.get("phone_said")  # the same number a second time is meant as it is
        if "number" in found and self._chat.account.is_phone(found["number"]) and found["number"] != again:
            by_phone = "በስልክ" in text
            way = known if found.get("way") == PHONE and not by_phone and known else found.get("way") or known
            if way in (OWN, OTHER) and not by_phone:
                found["phone_said"], unclear = found.pop("number"), A_PHONE
                if found.get("way") == PHONE:
                    del found["way"]
            elif way != WALLET:
                found["way"] = PHONE
        elif "number" in found and (found.get("way") or known) in (PHONE, WALLET):
            found["spelled"] = "yes"  # it does not look like a phone number, so it is read back even if it was typed
        if unclear == WAY:
            for name in ("way", "bank", "wallet", "number", "spelled", "phone_said"):
                found.pop(name, None)
        elif not unclear and "number" not in found and spells_number(text) and (task is None or "number" not in task.details):
            unclear = NUMBER
        elif (not unclear and task and task.asked == "way" and not found.keys() & {"way", "number"}
              and re.search(r"ባንክ|[ሂሒ]ሳብ|አካውንት", text)):
            unclear = BANK_ACCOUNT
        return Reading(reading.kind, found, reading.whole, unclear)

    def number_in(self, text: str, asked: bool) -> tuple[str | None, str, bool, bool]:
        """The account or phone number in a message: (its digits, the text without it, was it put together from words, is it unclear)."""
        text = spaced_numbers(text)
        said, rest = said_number(text)
        usual = [n for n in said if self._chat.OWN.fullmatch(n)]
        number = usual[0] if len(usual) == 1 else next(iter(said)) if len(said) == 1 else None
        unclear = bool(said) and number is None
        if not said:
            number, rest, _ = self._chat.account.find(text, asked)
        if asked and not number and not unclear and not re.search(r"ብር|መጠን", text) and mostly_number(text):
            number = heard_digits(text) or ("" if spells_number(text) else "".join(re.findall(r"\d{4,}", text))) or None
            unclear, rest = not number, "" if number else text
        spelled = bool(number) and number not in re.sub(r"\D", " ", text).split()
        return number, rest, spelled, unclear or not number and spells_number(rest)

    def amounts_in(self, text: str) -> set[int]:
        """Every amount in the customer's own words, also without the word birr."""
        rest, halves = _with_halves(spaced_numbers(text))
        found = {n for n, _ in self._chat.money.amounts(rest) if n} | self._chat.app_check.spoken_numbers(rest)
        return {int(n) for n in (found or {int(n) for n in re.findall(r"\d+", rest)}) | ({halves} if halves else set()) if n}

    def amount_cut(self, text: str) -> bool:
        return _amount_cut(spaced_numbers(text), self._chat.money)

    def checked(self, reading: Reading, text: str, task: Task | None) -> Reading:
        return self._checked(reading, text, task)

    def is_phone(self, number: str) -> bool:
        return self._chat.account.is_phone(number)

    def allowed(self, history: list[dict[str, str]], reply: str) -> str | None:
        """What must be said instead: the reply asks for a PIN, or claims that something was done. None when it is fine."""
        before = ""
        for sentence in self._chat.SENTENCE.findall(reply):
            if instead := self._chat.safe.check(history, before, sentence):
                return instead
            before += " " + sentence
        return None

    def only_talk(self, instead: str, reply: str) -> bool:
        """The list of words above takes every "I did" for a bank action, also in small talk. True only if the model is sure that none is claimed."""
        if instead != self._chat.safe.CANT:
            return False
        said = self.judge(CLAIMED.format(reply=reply))
        yes, no = (sum(p for word, p in said.items() if word.strip().lower() == w) for w in ("yes", "no"))
        return no > 0.9 * (yes + no) > 0

    def must_warn(self, text: str) -> str | None:
        return self._chat.safe.must_warn(text)

    def despair(self, text: str) -> str | None:
        return self._chat.fixed.say(text) if self.urgent(text) else None

    def _details(self, text: str, task: Task | None) -> Reading | None:
        """The details in one message. Code reads numbers, amounts and ways; the model reads names, and only names said."""
        chat, money = self._chat, self._chat.money
        if chat.safe.must_warn(text):
            return None  # possible fraud: the model's own warning answers
        found: dict[str, str] = {}
        asked = task.asked if task else None
        text = spaced_numbers(text)
        said, rest = said_number(text)
        # How long an account number is, or how it starts, never refuses one. The bank's usual shape only picks between readings.
        usual = [n for n in said if chat.OWN.fullmatch(n)]
        number = usual[0] if len(usual) == 1 else next(iter(said)) if len(said) == 1 else None
        unread = bool(said) and number is None
        if not said:
            number, rest, _ = chat.account.find(text, asked == "number")
        numeric = asked in ("number", "check") and not re.search(r"ብር|መጠን", text) and mostly_number(text)
        if numeric and not number and not unread:  # we asked for the number, so these are its digits and no amount
            number = heard_digits(text) or ("" if spells_number(text) else "".join(re.findall(r"\d{4,}", text)))
            unread = not number
        if number:
            found["number"] = number
            if number not in re.sub(r"\D", " ", text).split():
                found["spelled"] = "yes"  # put together from words or pieces, so it is read back
            if number.startswith("1000") and len(number) >= 10 and not (task and task.details.get("way")):
                found["way"] = OWN
        elif spells_number(rest):
            rest = hide(rest)  # a number that could not be read is no amount
        rest, halves = _with_halves(rest)
        amounts = [halves] if halves else [n for n, _ in money.amounts(rest)]
        if numeric or re.search(r"ተኩል|ግማሽ", rest):
            amounts = []  # half of something that was not understood: ask again rather than take a part of it
        elif amounts and asked != "amount" and not (task and re.search(r"ብር", rest)) and _amount_cut(rest, money):
            amounts = []  # "a hundred" may have been "a hundred and fifty birr": ask
        elif not amounts and asked == "amount":
            amounts = sorted(self._chat.app_check.spoken_numbers(rest)) or [int(n) for n in re.findall(r"\d+", rest)]
        if amounts and amounts[-1]:
            found["amount"] = str(amounts[-1])  # "not 150, 300": the last one counts
        ways, unclear = [w for w, words in WAYS if words.search(rest)], None
        if {OWN, OTHER} <= set(ways):  # "not this bank, another one" says which; "this bank" and "another bank" does not
            after = [w for w, words in WAYS if words.search(re.split(r"ሳይሆን|አይደለም", rest)[-1])]
            ways, unclear = (after, None) if len(after) == 1 else ([], WAY)
        if ways:
            found["way"] = ways[0]
        unclear = unclear or (NUMBER if unread else None)
        left = " ".join(w for w in FILLER.sub(" ", rest).split() if money.same(w) not in money.WORD)
        if task and (source := FROM.search(rest)) and re.search(r"ሂሳቤ|ቁጠባ|ተንቀሳቃሽ", source[1]):
            found["from"] = source[1][1:]
            left = left.replace(source[1].split()[0], "").strip()
        other_bank = _bank_in(rest, task.details.get("recipient", "") if task else "")
        if other_bank and OWN in ways and not re.search(r"ሳይሆን|አይደለም", rest):
            unclear = WAY  # "this bank" and another one by its name
        if task and other_bank and "recipient" in task.details:
            if unclear == WAY:
                return Reading(task.kind, found, whole=True, unclear=WAY)
            if not FILLER.sub(" ", rest.replace(other_bank, " ")).replace("ለ ", " ").replace("ሳይሆን", " ").strip(" ለበየ"):
                return Reading(task.kind, {**found, "way": OTHER, "bank": other_bank}, whole=True)
        if task and (not left or numeric and not re.search(r"ባንክ|ዋሌት|ተቀባ|ስሙ|ስሟ|(?:^|\s)ለ\w", rest)):
            return Reading(task.kind, found, whole=True, unclear=unclear)
        if asked in ("bank", "wallet", "bill") and not found and len(left.split()) <= 3 and not DONT_KNOW.search(left):
            return Reading(task.kind, {asked: left}, whole=True)  # the question says what a short answer is
        words = self._read_names(rest, task)
        to = _named(rest) if not (task and "recipient" in task.details) else None
        if words["service"] == "other" and not task and to and "amount" in found and SEND.search(rest):
            words = {"service": "send"}  # a name that is also a word, such as "Hope" or "Peace"
        if words["service"] == "other" and not task:
            return None
        kind = {"send": "transfer", "bill": "bill"}.get(words["service"]) or (task.kind if task else None)
        for name in ("bill",) if kind == "bill" else ("recipient", "bank", "wallet"):
            value = words.get(name)
            if value and self._chat.app_check.heard(value, rest) and not money.numbers(value) and money.same(value.split()[0]) not in money.WORD:
                found[name] = _whole(value, rest)
        if kind == "transfer" and "recipient" not in found and to and SEND.search(rest):
            found["recipient"] = to
        if other_bank:  # "to Chora Bank" is where the money goes, not to whom
            found["bank"] = other_bank
            if fold(found.get("recipient", "")).split()[:1] == fold(other_bank).split()[:1]:
                del found["recipient"]
        if (task and task.asked != "recipient" and "recipient" in task.details and "recipient" in found
                and not re.search(r"(?:^|\s)ለ\S|(?:^|\s)አይ(?:\W|$)|ሳይሆን|ማለቴ|ተቀባ|ስሙ|ስሟ", rest)):
            del found["recipient"]  # a misheard word is no new person: the money goes where it was said to go
        if "bank" in found and not FILLER.sub(" ", found["bank"]).strip():
            del found["bank"]  # "this bank" is no name
        if "wallet" in found:
            found["way"] = WALLET
        elif "bank" in found and found.get("way") == OWN and not re.search(r"ሳይሆን|አይደለም", rest):
            unclear = WAY
        elif "bank" in found:
            found["way"] = OTHER
        return Reading(kind, found, unclear=unclear)

    def guess(self, text: str) -> tuple[Route | None, float]:
        """One word from plain Gemma. It names a service and never writes the message anew, so it cannot change a name or a number."""
        said = self.judge(GUESS.format(text=text))
        letter = max(said, key=said.get).strip()
        return GUESSES.get(letter), sum(p for word, p in said.items() if word.strip() == letter)

    def _read_names(self, text: str, task: Task | None) -> dict:
        context = ""
        if task:
            service = "send" if task.kind == "transfer" else "bill"
            context = (f"EARLIER: {' / '.join(task.said)}\nOPEN REQUEST: {service}, known: {', '.join(task.details) or 'nothing'}. "
                       f"ASKED: {task.asked}\n")
        said = self.complete([{"role": "user", "content": READ.format(context=context, text=text)}], 90, scale=0)
        line = re.search(r"\{.*?\}", said, re.S)
        read = json.loads(line[0]) if line else {}
        return {"service": "other", **{k: v for k, v in read.items() if isinstance(v, str) and v.strip()}}

    @staticmethod
    def _bank_named(talk) -> bool:
        """The customer mentioned a bank, or gave an account number, somewhere in this conversation."""
        said = " ".join(m["content"] for m in talk.history if m["role"] == "user")
        return bool(re.search(r"ባንክ|\d{8,}", said)) or bool(talk.number)

    def _talk_of(self, session_id: str):
        talk = self._talks.pop(session_id, None) or self._chat.Talk()
        self._talks[session_id] = talk  # newest last
        while len(self._talks) > CONVERSATIONS_KEPT:
            self._talks.pop(next(iter(self._talks)))
        return talk

    def remember(self, session_id: str, text: str, said: str) -> None:
        """A turn that the rules answered, so that the model knows the whole conversation and not only its own part."""
        with self._memory:
            talk = self._talk_of(session_id)
            self._keep(talk, text)
            talk.history += [{"role": "user", "content": _no_numbers(text)}, {"role": "assistant", "content": _no_numbers(said)}]
            self._shorten(talk)

    def resolve(self, session_id: str, text: str) -> str:
        """The message with what it refers to put in: "and the fee?" becomes a question about the overdraft fee."""
        talk = self._talks.get(session_id)
        if not talk or not talk.history:
            return text
        chat = self._as_text(talk)
        said = self.complete([{"role": "user", "content": RESOLVE.format(chat=chat, text=text)}], 60, scale=0)
        said = said.strip().split("\n")[0].strip()
        money, known = self._chat.money, f"{chat} . {text}"
        if not said or len(said) > 200 or money.numbers(said) - money.numbers(known):
            return text
        stems = {w[:3] for w in tokens(known)} | {w[1:4] for w in tokens(known)}
        new = [w for w in tokens(said) if w[:3] not in stems and w[1:4] not in stems and not JOINING.match(w)]
        return text if new else said  # small joining words may be new, a new subject may not

    def kind(self, text: str) -> str:
        """"tells" only when the model is quite sure: a worry that gets a mere "noted" is worse than a fact that gets advice."""
        said = self.judge(TELLS.format(text=text))
        a, b = (sum(p for word, p in said.items() if word.strip() == letter) for letter in "AB")
        return "tells" if a >= 0.8 else "worry" if b >= 0.5 else "something else"

    def told(self, session_id: str) -> list[str]:
        talk = self._talks.get(session_id)
        return [*getattr(talk, "said", ()), *getattr(talk, "facts", ())]

    def recall(self, session_id: str, text: str, sure: bool = True) -> str | None:
        """Answers a question about the conversation itself, such as "do you remember my name?"."""
        with self._memory:
            talk = self._talks.get(session_id)
            said, known = list(getattr(talk, "said", ())), list(getattr(talk, "facts", ()))
        if not said:
            return None
        money, told = self._chat.money, _whole_thousands(" . ".join((*known, *said, text)))
        for search in ((True, False) if self._search_chat else (False,)):  # a number that nobody said: once more, from the facts alone
            answer = self.complete(facts.question(known, said, text, search), 60)
            answer = re.sub(r"[*_#`]", "", answer).partition(">>")[0].strip().split("\n")[0].strip()
            if answer and not money.numbers(_whole_thousands(answer)) - money.numbers(told):
                return None if not sure and NOT_TOLD.search(answer) else answer
        return None

    @staticmethod
    def _as_text(talk) -> str:
        """The chat as lines. The note becomes ordinary lines again: the model overlooked a name inside one long note."""
        who, lines = {"user": "Customer", "assistant": "App"}, []
        for m in talk.history:
            if m["content"].startswith(NOTE):
                lines += [f"Customer: {said}" for said in m["content"].removeprefix(NOTE).split(" / ")]
            elif m["content"] != NOTED:
                lines.append(f"{who[m['role']]}: {m['content'].partition(chr(10) + '>>')[0][:200]}")
        return "\n".join(lines)

    @staticmethod
    def _shorten(talk) -> None:
        """A long chat costs memory and time. Older turns become one note: what the customer said, not what was answered."""
        if len(talk.history) <= KEPT + 2:
            return
        old, talk.history = talk.history[:-KEPT], talk.history[-KEPT:]
        said: list[str] = []
        for m in old:
            if m["role"] == "user":
                note = m["content"].startswith(NOTE)
                said += m["content"].removeprefix(NOTE).split(" / ") if note else [m["content"].replace(" / ", " ")[:100]]
        while len(" / ".join(said)) > NOTE_CHARS and len(said) > 1:
            # Questions go first and what customers told about themselves goes last, the name last of all.
            said.remove(min(said, key=lambda line: 2 if NAME.search(line) else 1 if ABOUT_ME.search(line) else 0))
        talk.history[:0] = [{"role": "user", "content": NOTE + " / ".join(said)}, {"role": "assistant", "content": NOTED}]

    def urgent(self, text: str) -> bool:
        return bool(self._chat.fixed.DESPAIR.search(self._chat.money.same(text).lower()))

    def works_out(self, text: str) -> bool:
        spelled = self._chat.money.spell(text)
        return bool(self._chat.sums.looks_like_one(spelled) or self._chat.money.numbers(spelled) and "ስንት" in text)

    def _about_server(self) -> tuple[int, str]:
        """How many conversations llama-server keeps ready side by side, and which model it runs."""
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self._chat.PORT}/props", timeout=30) as r:
                props = json.load(r)
            model = Path(props.get("model_path") or "").resolve()  # versions 6 and 7 use one file, and a newer file has another size
            return int(props.get("total_slots", 1)), f"{model.name} {model.stat().st_size if model.is_file() else 0} {props.get('build_info')}"
        except (OSError, ValueError):
            return 1, ""

    def slot(self, slot: int, action: str, name: str, at_least: int = 1) -> bool:
        """Save what a slot has read to the disk, or load it again. False when that did not work, or only for a few word pieces."""
        request = urllib.request.Request(f"http://127.0.0.1:{self._chat.PORT}/slots/{slot}?action={action}",
                                         json.dumps({"filename": name}).encode(), {"Content-Type": "application/json"})
        try:
            with self._lock, urllib.request.urlopen(request, timeout=900) as r:
                return json.load(r).get("n_restored" if action == "restore" else "n_saved", 0) >= at_least
        except (OSError, ValueError):
            return False

    def numbers(self, text: str) -> set[int]:
        """Every number in a text, in digits or words."""
        text = _whole_thousands(re.sub(r"(?<=\d),(?=\d{3})", "", text))
        return {n for n in self._chat.money.numbers(text) if n} | {int(n) for n in re.findall(r"\d+", text)}

    def conversation(self, session_id: str) -> list[dict[str, str]]:
        """What both sides said lately, oldest first, without the rows of a card."""
        with self._memory:
            talk = self._talks.get(session_id)
            history = list(talk.history) if talk else []
        return [{"role": m["role"], "content": m["content"].partition("\n>>")[0]} for m in history]

    def complete(self, messages: list[dict[str, str]], max_tokens: int = 200,
                 scale: float | None = None, slot: int = 0, **more) -> str:
        """The model without a conversation or a balance. scale is the add-on's strength; 0 is plain Gemma."""
        said = self._ask(messages, max_tokens, self._chat.STRENGTH if scale is None else scale, slot, **more)
        return said["message"]["content"].strip()

    def judge(self, prompt: str) -> dict[str, float]:
        """The first word the model would answer, with probabilities. The graders ask plain Gemma, add-on off."""
        said = self._ask([{"role": "user", "content": prompt}], 1, 0, logprobs=True, top_logprobs=20)
        first = said["logprobs"]["content"][0]["top_logprobs"]
        return {t["token"]: math.exp(t["logprob"]) for t in first}

    def _ask(self, messages, max_tokens: int, strength: float, slot: int = 0, **more) -> dict:
        with self._lock:
            return self._send(messages, max_tokens, strength, slot, **more)

    def _model(self, history: list[dict[str, str]], system: str | None = None) -> str:
        """Called by the private code while talk() holds the lock."""
        messages = [{"role": "system", "content": system or self._chat.SYSTEM}, *history]
        return self._send(messages, 200, self._chat.STRENGTH)["message"]["content"].strip()

    def _send(self, messages, max_tokens: int, strength: float, slot: int = 0, **more) -> dict:
        body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "lora": [{"id": 0, "scale": strength}],
                "chat_template_kwargs": {"enable_thinking": False}, **more}
        if self.slots > 1:  # the knowledge base has its own slot (oracle.py), so nothing else may push it out
            body["id_slot"] = slot
        request = urllib.request.Request(f"http://127.0.0.1:{self._chat.PORT}/v1/chat/completions",
                                         json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=900) as r:
            return json.load(r)["choices"][0]

    def close(self) -> None:
        """Stop the model with the app, or it keeps its memory and its port."""
        self._server.terminate()

    def _tell_balance(self, talk, accounts: list[Account]) -> None:
        birr, system = self._instructions(accounts)
        self._chat.BALANCE, self._chat.SYSTEM = birr, system  # version 6 as first shared reads these
        talk.balance, talk.system, talk.last = birr, system, (0, "")  # the corrected copy reads these

    def _instructions(self, accounts: list[Account]) -> tuple[int, str]:
        """Only the first active account's whole birr, from the bank. No other bank fact is given."""
        first = next((a for a in accounts if a.status == "active" and a.currency == "ETB"), None)
        birr = int(max(first.available, Decimal(0))) if first else 0
        data = f"balance {self._chat.money.words(birr)} ብር" if first else "none"
        return birr, self._chat.system(self._services(), data)

    def _services(self) -> list:
        """The list of services that the version was trained with. Version 7 has a shorter one than its code can check."""
        return getattr(self._chat, "SHORT", self._chat.SERVICES)


ANSWER = ("You are an Amharic bank assistant. Answer the customer's question only from the TEXT, in one or two short Amharic "
          "sentences. If the TEXT does not contain the answer, write exactly: ይህን መረጃ አላገኘሁም።\n\nTEXT: ")
NOT_FOUND = re.compile(r"አላገኘሁም|ማግኘት አልቻልኩም|አልተገኘም|አልተገለጸም|አልተገለፀም|አልተጠቀሰም|አይገልጽም|አይገልፅም|አልተካተተም|መረጃ የለ|አላውቅም")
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


TELLS = """A customer writes to a bank's chat in Amharic. Which is it? Answer with one letter.
A: only tells something about their own life: a name, place, job, family, price, date or amount. No problem and no request
B: a money problem, worry or plan that calls for advice
C: asks for something, or reports a problem with the app, a card, an account or a payment

MESSAGE: ቤቴ አዳማ ነው
ANSWER: A
MESSAGE: የቤቴ ኪራይ ከአቅሜ በላይ ሆነ
ANSWER: B
MESSAGE: የላክሁት ብር አልደረሰም
ANSWER: C
MESSAGE: የልጄ ትምህርት ቤት ክፍያ 3 ሺ ብር ሆኗል
ANSWER: A
MESSAGE: ወንድሜ ገንዘብ አበድረኝ ይለኛል
ANSWER: B
MESSAGE: ካርዴን ማሽኑ ዋጠው
ANSWER: C
MESSAGE: {text}
ANSWER:"""

HALF = re.compile(r"((?:[\w,]+\s+)*?[\w,]+\s+(?:መቶ|ሺህ|ሺ|ሽህ|ሚሊዮን))\s+(?:ተኩል|ከግማሽ)")


SCALE = re.compile(r"(?<![\d.])(\d[\d,]*(?:\.\d+)?)\s*(መቶ|ሺህ|ሺ|ሽህ|ሚሊዮን)(?:\s+(\d{1,3})(?![\d,.]))?")


def _in_digits(text: str) -> str:
    """2 ሺህ 500 -> 2500 and 50 ሺህ -> 50000, which the model's own code reads as 1000."""
    def one(m: re.Match[str]) -> str:
        n = float(m[1].replace(",", "")) * {"መቶ": 100, "ሚሊዮን": 10**6}.get(m[2], 1000) + int(m[3] or 0)
        return f"{int(n)}"
    return SCALE.sub(one, text)


def _with_halves(text: str) -> tuple[str, int]:
    """አንድ ሺህ ተኩል is 1,500: the text without it, and the amount. 0 when there is no such amount."""
    from brain import money
    if m := re.search(r"(\d[\d,]*)\s*(መቶ|ሺህ|ሺ|ሽህ|ሚሊዮን)\s+(?:ተኩል|ከግማሽ)", text):
        scale = {"መቶ": 100, "ሚሊዮን": 10**6}.get(m[2], 1000)
        return text.replace(m[0], " "), int(m[1].replace(",", "")) * scale + scale // 2
    if not (m := HALF.search(text)):
        return _in_digits(text), 0
    words = m[1].split()
    scale = {"መቶ": 100, "ሚሊዮን": 10**6}.get(words[-1], 1000)
    for start in range(len(words) - 1):  # the longest run in front of ተኩል that is one clear number
        run = " ".join(words[start:])
        read = {n for n, _ in money.amounts(run + " ብር")}
        if len(read) == 1 and None not in read and all(money.same(w) in money.WORD or w[0].isdigit() for w in words[start:]):
            return text.replace(m[0].removeprefix(" ".join(words[:start])).strip(), " "), read.pop() + scale // 2
    return text, 0


def _amount_cut(text: str, money) -> bool:
    """An amount in words that is the first or last thing heard, so a part of it may be missing.

    Speech recognition writes amounts in words. At the end the word ብር is missing. At the start nobody is named before or after.
    """
    words = [money.same(w) for w in re.findall(r"\w+", text)]
    if not words:
        return False
    return words[-1] in money.WORD or words[0] in money.WORD and not any(w[0] == "ለ" and w not in money.WORD for w in words)


def _whole(name: str, text: str) -> str:
    """The name as it was written. The model once cut ላልማዝ down to ማዝ; only a one-letter "to" or "of" may go."""
    first, *more = name.split()
    said = re.findall(r"\w+", text)
    if any(w.startswith(fold(first)) or w[1:].startswith(fold(first)) for w in map(fold, said)):
        return name
    written = next((w for w in said if fold(first) in fold(w)), None)
    return " ".join([written.removeprefix("ለ"), *more]) if written else name


def _no_numbers(text: str) -> str:
    """Account and phone numbers stay out of what the model remembers. Amounts stay in."""
    return re.sub(r"\d{8,}|(?:\d{2,4}[ -]){2,}\d{1,4}", "•••", hide(text))


def _whole_thousands(text: str) -> str:
    """Writes "12 ሺ" and "8 ሺ 250" as 12000 and 8250, so that they equal the same amount in words."""
    return re.sub(r"(?<!\d)(\d{1,3})\s*(?:ሺህ|ሺ|ሽህ)(?:\s+(\d{1,3})(?!\d))?", lambda m: str(int(m[1]) * 1000 + int(m[2] or 0)), text)


class SwitchedAdvice:
    """The advice file with either grader switched off. A grader that is off is never asked, and nothing is held back."""

    def __init__(self, advice, grader_a: bool, grader_b: bool, nli=None) -> None:
        self._grader_a, self._grader_b = grader_a, grader_b
        if nli:  # it replaces the chat model's yes or no; the advice file's own rule for numbers still comes first
            rules = copy.copy(advice)
            rules.judge = lambda prompt: {"yes": 1.0}
            advice.grade_b = lambda question, entry, answer: (
                nli.holds(answer, entry["text"]) if rules.grade_b(question, entry, answer) else 0.0)
        if not grader_b:
            advice.grade_b = lambda question, entry, answer: 1.0
        self._graded, self._ungraded = advice, copy.copy(advice)
        self._ungraded.grade_a = lambda question, entry: 1.0

    @classmethod
    def made_by(cls, make: Callable, complete, judge, grader_a: bool, grader_b: bool, nli=None) -> "SwitchedAdvice":
        """A file whose make() takes the NLI model uses it for both graders itself. For an older one it is put in here."""
        if "entail" in inspect.signature(make).parameters:
            entail = (lambda premise, statement: nli.follows(statement, premise)) if nli else None
            return cls(make(complete, judge, entail), grader_a, grader_b)
        return cls(make(complete, judge), grader_a, grader_b, nli)

    def warm_up(self) -> None:
        """The model reads the list of advice topics, which takes a while without a GPU."""
        self._ungraded.find("ሰላም")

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
                 judge: Callable[[str], dict[str, float]] | None = None,
                 complete: Callable[..., str] | None = None, checks_answer: bool = False) -> None:
        self.grades, self.checks_answer, self._complete = grades, checks_answer, complete
        self._documents = {d.doc_id: d for d in documents if d.access == "public"}
        self._names = {" ".join(tokens(n)): d for d in self._documents.values() for n in (*d.asked_as, d.title)}
        entries = [{"id": d.doc_id, "title": d.title, "text": d.text, "asked_as": list(d.asked_as) or [d.title],
                    "word_for_word": True} for d in self._documents.values()]
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "entries.json"
            file.write_text(json.dumps({"entries": entries}, ensure_ascii=False), encoding="utf-8")
            self._graders = make(file)
        self._judge = judge

    def warm_up(self) -> None:
        """Reading the list of titles takes about 25 seconds without a GPU, so do it before the first customer asks."""
        self.about_service("ሰላም")
        self.find("ሰላም")

    def find(self, question: str) -> list[Document]:
        return [self._documents[e["id"]] for e in self._graders.find(question)]

    def fits(self, question: str, document: Document) -> float:
        return self._graders.grade_a(question, {"title": document.title, "text": document.text})

    def answers(self, question: str, document: Document) -> bool:
        """Plain Gemma answers from the text or says "not found". Only that choice is used: its wording is never shown."""
        if self._complete is None:
            return True
        said = self._complete([{"role": "system", "content": ANSWER + document.text}, {"role": "user", "content": question}], 120, scale=0)
        return not NOT_FOUND.search(said)

    def named(self, question: str) -> Document | None:
        return self._names.get(" ".join(tokens(question)))

    def about_service(self, question: str) -> bool:
        if self._judge is None:
            return False
        said = self._judge(ABOUT.format(question=question))
        a, b, c = (sum(p for word, p in said.items() if word.strip() == letter) for letter in "ABC")
        return a > max(b, c)
