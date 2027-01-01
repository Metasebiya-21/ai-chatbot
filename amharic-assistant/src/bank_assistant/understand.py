"""The assistant when the model understands first (ASSISTANT_UNDERSTAND=on).

    text -> code: PIN, scam, an exact yes or no at a card, a number we asked for
         -> the model, once: what the customer wants, the details, the reply (adapters/mind.py)
         -> code: each detail against the customer's own words, then the transfer steps (flows.py), the balance, or the
            check of the reply against the documents

There is no rule here that recognises what a sentence is about. If the model misunderstands, it needs an example to learn from.
What is fixed protects the customer: secrets, digits, the read-back, the card, the yes, scam warnings, and what may be said.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import replace
import time
from dataclasses import replace
from datetime import date
from decimal import Decimal

from bank_assistant import balances, flows, named, planning, replies, scams, spending
from bank_assistant.amharic import fold, heard_dont, hide, mask, tokens
from bank_assistant.assistant import CLAIMS, DONT, MAX_CHARS, NO, STOP, YES
from bank_assistant.models import Document, Option, Reply, ReplyKind, Route, Session, Trace
from bank_assistant.ports import BankUnavailable
from bank_assistant.adapters.gemma import WAYS as WAYS_SAID
from bank_assistant.adapters.mind import Meant, shorten
from bank_assistant.adapters.oracle import NOT_THERE
from bank_assistant.adapters.teller import Teller, details

# "It was sent", "I paid", "the card is blocked": nothing here can do that, so such a sentence is never shown, however sure the model is.
DONE = re.compile(r"(?<!\w)(?:ተል[ከኳክኮ]\w*ል|ተላ[ከክ]\w*ል|ተከፍ[ለሏ]\w*ል|ታግ[ደዷ]\w*ል|ተፈ[ጽፅ][ሟመ]\w*ል|ተዛው[ሯረ]\w*ል|ተላል[ፏፈ]\w*ል"
                  r"|(?:ል[ኬከ]|ከፍ[ዬያለ]|አግ[ጄደ])\w*(?:ለሁ|ናል))(?!\w|\?)")

KINDS = {"send": "transfer", "bill": "bill", "airtime": "airtime"}
WAYS = {"this bank": flows.OWN, "other bank": flows.OTHER, "phone": flows.PHONE, "wallet": flows.WALLET}
SAY_WAY = {v: k for k, v in WAYS.items()}
TAPPED = {o.say: way for o, way in zip(replies.WAYS, (flows.OWN, flows.OTHER, flows.PHONE))}
FAILED = (OSError, RuntimeError, KeyError, ValueError)
# "not", "wrong", "but", "wait": no yes to money when one of these is in it.
AGAINST = re.compile(r"(?:^|\s)(?:አይ|አይደለም|ግን|ቆይ|ቆዪ|ቆዩ|ገና|በኋላ|ብቻ)(?=\W|$)|ስህተት|ተሳስ|ሳይሆን|አይደለ|አልፈልግ|ይቅር|ከሆነ|[?？]|ወይ(?=\W|$)|ወይስ")
OPEN = re.compile(r"^\[open:.*?\] ")
NUMBERED = re.compile(r"\+?\d(?:[\s-]?\d){7,}")


LOGGED = ("step", "ms", "feeling", "wants", "want", "details", "look", "card", "pages", "kind", "asked", "sent to the store", "a store would get", "refused for the store")


def anonymous(text: str, steps: list[dict]) -> dict:
    """What the log keeps of a message: what was decided and how long it took, never the customer's or the model's words, a name or a sum.
    ASSISTANT_AUDIT_WORDS=on keeps the masked words as well: only for tests with made-up customers."""
    if os.getenv("ASSISTANT_AUDIT_WORDS", "off").strip().lower() == "on":
        return {"text": mask(text[:MAX_CHARS]), "trace": steps}
    return {"trace": [{k: s[k] for k in LOGGED if k in s} for s in steps]}


class Understanding:
    no_answer = replies.NO_ANSWER

    def __init__(self, mind, talker, base, teller: Teller | None = None, shopping=None) -> None:
        """mind: the model's one call. talker: reads digits and knows what may be said. base: the Assistant this replaces,
        for the parts that stay as they were: the bank, the names, the lost card and the advice."""
        self.mind, self.talker, self._base = mind, talker, base
        self.teller = teller or Teller(talker)
        self.shopping = shopping  # the shop (shopping.py), or None
        self.feels = True  # off: the big call alone decides, to compare the two
        self.start, self.who, self.expert, self.grader = base.start, base.who, None, base.grader

    def prepare(self, session: Session) -> None:
        """Called when a customer opens the chat. Nothing to do: the pages are read before."""

    def handle(self, session: Session, text: str) -> Reply:
        start, trace = time.perf_counter(), Trace()
        text = text.strip()
        reply = self._reply(session, text, trace)
        reply.trace = trace.steps
        self._base._audit.record({
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "session": hashlib.sha256(session.session_id.encode()).hexdigest()[:12],
            "reply": reply.kind.value, "source": reply.source and f"{reply.source.doc_id}@{reply.source.version}",
            "accounts_shown": len(reply.accounts), "ms": round((time.perf_counter() - start) * 1000, 1), **anonymous(text, trace.steps)})
        return reply

    # ---------- what never waits for the model ----------

    def _reply(self, session: Session, text: str, trace: Trace) -> Reply:
        with trace.step("guard") as d:
            d["found"] = "nothing"
            if not tokens(text):
                return Reply(ReplyKind.UNSURE, replies.SAY_AGAIN, options=self.start)
            if len(text) > MAX_CHARS:
                return Reply(ReplyKind.REFUSED, replies.TOO_LONG)
            if balances.writes_secret(text):
                d["found"] = "secret in chat"  # the model never sees it
                return Reply(ReplyKind.REFUSED, replies.PIN_IN_CHAT)
            if help_ := self.talker.despair(text):
                d["found"] = "urgent"
                return Reply(ReplyKind.HANDOFF, help_)
            if scams.story(text) or self.talker.must_warn(text):
                d["found"], session.task = "may be a scam", None
                return self._said(session, text, "talk", Reply(ReplyKind.HANDOFF, replies.MAYBE_FRAUD, options=(replies.SPECIALIST,)))
            tapped = next((doc for doc in session.offered if doc.title == text), None)
            session.offered = ()
        if tapped:
            return self._said(session, text, f"ask | pages: {self.mind.number_of(tapped)}", Reply(ReplyKind.ANSWER, tapped.text, source=tapped))
        if self.shopping and (done := self.shopping.at_the_card(session, text, trace)):
            return self._said(session, text, "shop", done)
        if session.task and (done := self._at_the_card(session, text, trace)):
            return done
        return self._understood(session, text, trace)

    def _at_the_card(self, session: Session, text: str, trace: Trace) -> Reply | None:
        """An exact yes, no or stop, a tap, and a number that was asked for. Money waits for these words and no others."""
        task, bare = session.task, text.strip(" ።.!")
        before = self._before(session, text)
        if STOP.search(text) or DONT.search(text) or heard_dont(text):
            session.task, session.closed = None, True
            return self._stopped(session, before, trace)
        yes, no = YES.fullmatch(bare), NO.fullmatch(bare)
        if task.asked == flows.REVIEW and yes:
            return self._said(session, before, "yes", self._confirmed(session, trace))
        if task.asked == "check" and (yes or no):
            return self._said(session, before, "yes" if yes else "no", self._checked_number(session, bool(yes), trace))
        if text in TAPPED and task.kind == "transfer":
            return self._said(session, before, f"send | way: {SAY_WAY[TAPPED[text]]}", self._step(session, {"way": TAPPED[text]}, trace))
        if text == replies.RESUME.say:
            return self._said(session, before, "yes", self._step(session, {}, trace))
        if task.asked in ("number", "check"):
            number, rest, spelled, unclear = self.talker.number_in(text, True)
            if number and not re.search(r"\w\w", re.sub(r"\d|[\W_]", " ", rest)):  # nothing but the number
                reading = self._numbered({}, number, spelled, text, task)
                session.numbers = [*session.numbers, number][-5:]
                return self._said(session, before, "send | number: given", self._step(session, reading.details, trace, reading.unclear))
        return None

    def _confirmed(self, session: Session, trace: Trace) -> Reply:
        task, session.task, session.closed = session.task, None, True
        with trace.step("task", kind=task.kind, asked="confirmed, nothing sent"):
            return Reply(ReplyKind.CHAT, replies.CONFIRMED)

    def _checked_number(self, session: Session, right: bool, trace: Trace) -> Reply:
        details = session.task.details
        details.pop("spelled", None)
        if right:
            details["sure"] = details["number"]
            return self._step(session, {}, trace)
        details.pop("number")
        return self._step(session, {}, trace, flows.NUMBER)

    def _says_no(self, text: str) -> bool:
        """A word against it, or anything new: a number in digits or words. Then no yes counts, whatever the model understood."""
        return bool(AGAINST.search(text) or DONT.search(text) or STOP.search(text) or heard_dont(text) or re.search(r"\d", text)
                    or self.talker.amounts_in(text) or self.talker.number_in(text, False)[0])

    def _agrees(self, text: str) -> bool:
        """The last yes, in a longer sentence than the short ones in YES: the model heard a yes, the word is there and nothing speaks against it."""
        return any(YES.fullmatch(w) for w in re.findall(r"\w+", text)) and not self._says_no(text)

    def _stopped(self, session: Session, before: str, trace: Trace) -> Reply:
        with trace.step("task", asked="cancelled"):
            return self._said(session, before, "cancel", Reply(ReplyKind.CHAT, replies.CANCELLED, options=self.start))

    # ---------- the model's one call ----------

    def _before(self, session: Session, text: str) -> str:
        """The message as the model reads it: numbers hidden, and what is open in front."""
        def kind_of(m: re.Match) -> str:
            digits = re.sub(r"\D", "", m[0])
            return "«phone number»" if self.talker.is_phone(digits) else f"«{len(digits)}-digit number»"
        text = NUMBERED.sub(kind_of, text)
        task = session.task
        if not task:
            return text
        d = task.details
        known = [f"to {d['recipient']}"] if "recipient" in d else []
        known += [f"{k} {SAY_WAY.get(d[k], d[k])}" for k in ("bill", "amount", "way", "bank", "wallet") if k in d] + (["number given"] if "number" in d else [])
        asked = {flows.REVIEW: "the card is shown, waiting for yes", "check": "you asked: is the number right"}.get(task.asked, f"you asked: {'to' if task.asked == 'recipient' else task.asked}")
        word = next(k for k, v in KINDS.items() if v == task.kind)
        return f"[open: {', '.join([word, *known])}; {asked}] {text}"

    def _true(self, value: str, text: str) -> bool:
        """Did the customer say this value? In their words, or the same amount in digits."""
        if NUMBERED.search(value) or "«" in value:
            return False
        numbers = self.talker.numbers(value)
        words = " ".join(re.findall(r"[^\W\d]{2,}", value.replace("ብር", " ")))
        if numbers and not numbers <= self.talker.numbers(text):
            return False
        return bool(numbers) and re.search(r"\d", value) is not None and (not words or self._heard(words, fold(text))) or self._heard(value, fold(text))

    def _said(self, session: Session, before: str, line: str, reply: Reply) -> Reply:
        """The turn joins the conversation. A balance is remembered as shown, never how much."""
        text = replies.BALANCE_SHOWN if reply.kind is ReplyKind.BALANCE or reply.accounts else reply.text
        session.chat += [{"role": "user", "content": before}, {"role": "assistant", "content": f"{line}\n{NUMBERED.sub('•••', text)}"}]
        shorten(session.chat)
        return reply

    def _understood(self, session: Session, text: str, trace: Trace) -> Reply:
        before = self._before(session, text)
        mood = "none"
        if self.feels and not session.task:
            # First how they feel and what they want, in a short call of its own: behind all the pages the model hears neither well.
            last = [m["content"] for m in session.chat[-2:]] or ["", ""]
            asked = next(iter(re.findall(r"[^።!?\n]+[?？]", last[1])[-1:]), "").strip()
            with trace.step("feel") as d:
                try:
                    mood, aim = self.teller.feel(before, last[0], asked, session.plan is not None, **({"place": place} if (place := self.shopping and self.shopping.open(session)) else {}))
                except FAILED:
                    aim = ""
                d["feeling"], d["wants"] = mood, aim
            if aim == "shop" and self.shopping:
                return self._said(session, before, "shop", self.shopping.reply(session, text, before, trace, mood))
            if aim == "past money":
                return self._look(session, text, before, trace, mood)
            if aim == "plan":
                return self._plan(session, text, before, asked, trace, mood)
        with trace.step("understand") as d:
            try:
                meant = self.mind.understand(session.chat, session.notes.shown(text) + before)
            except FAILED:
                d["result"] = "unavailable"
                return Reply(ReplyKind.UNAVAILABLE, replies.SAY_AGAIN, options=self.start)
            d.update(want=meant.want, details=sorted(meant.details), pages=[p.doc_id for p in meant.pages])
        if meant.want in KINDS and session.task and not self._answers(session, text, meant):
            # Nothing in it for the open request, which then only stands in the way: the same words once more, as if nothing were open.
            with trace.step("understand") as d:
                try:
                    other = self.mind.understand(session.chat, session.notes.shown(text) + re.sub(OPEN, "", before))
                    meant = meant if other.want in (*KINDS, "yes", "no") else other
                except FAILED:
                    pass
                d.update(want=meant.want, details=sorted(meant.details), pages=[p.doc_id for p in meant.pages])
        if meant.want == "shop" and self.shopping:
            reply = self.shopping.reply(session, text, re.sub(OPEN, "", before), trace, mood)
            reply.options = (*reply.options, replies.RESUME) if session.task else reply.options
            return self._said(session, before, "shop", reply)
        if meant.want == "look":
            return self._look(session, text, before, trace, mood)
        was_closed, session.closed = session.closed, False
        for key, value in meant.facts:
            said = re.sub(OPEN, "", before)
            if value == "?" or self._true(value, said):
                session.notes.put(key, value, said)
        reply = self._act(session, text, meant, trace, was_closed)
        if session.task and meant.want in ("talk", "ask", "again", "balance", "advice", "person", "block"):
            reply.options = (*reply.options, replies.RESUME)
        return self._said(session, before, meant.line, reply)

    def _answers(self, session: Session, text: str, meant: Meant) -> bool:
        """Does this message bring the open request any further?"""
        task, kind = session.task, KINDS[meant.want]
        if task.kind != kind or task.asked == "check" and "wrong" not in meant.details and self._agrees(text) or meant.details.get("number") == "before" and session.numbers:
            return True
        reading, gone = self._details(session, text, meant.details, task, kind)
        return bool(gone or reading.unclear or any(task.details.get(k) != v for k, v in reading.details.items()))

    def _act(self, session: Session, text: str, meant: Meant, trace: Trace, was_closed: bool) -> Reply:
        want, task = meant.want, session.task
        if want in KINDS and was_closed and self._agrees(text):  # a bare yes never brings back what was cancelled
            return Reply(ReplyKind.CHAT, replies.NOTHING_OPEN, options=self.start)
        if want in KINDS and task and task.asked == "check" and "wrong" not in meant.details and self._agrees(text):  # yes to the number that was read back; the card comes next
            return self._checked_number(session, True, trace)
        if want in KINDS:
            return self._request(session, text, meant, trace)
        if want == "cancel":
            session.task, session.closed = None, True
            with trace.step("task", asked="cancelled"):
                return Reply(ReplyKind.CHAT, replies.CANCELLED, options=self.start)
        if want in ("yes", "no"):
            if task and task.asked == "check":  # the card with this number still comes after it, and waits for its own yes
                return self._checked_number(session, want == "yes" and not self._says_no(text), trace)
            if task and task.asked == flows.REVIEW and want == "yes" and self._agrees(text):
                return self._confirmed(session, trace)
            if task:  # the same question or card again
                again = self._step(session, {}, trace)
                again.text = f"{again.text} {replies.SAY_YES}" if task.asked == flows.REVIEW else again.text
                return again
            return Reply(ReplyKind.CHAT, replies.NOTHING_OPEN if want == "yes" or was_closed else replies.CANCELLED, options=self.start)
        if want == "balance":
            return self._balance(session, text, meant, trace)
        if want == "block":
            return self._base._later(session, text, Route.CARD, trace) if not self._base.lost_card else Reply(
                ReplyKind.LATER, f"{replies.LATER[Route.CARD]} {self._base.lost_card.text}", source=self._base.lost_card)
        if want == "person":
            return Reply(ReplyKind.HANDOFF, replies.HANDOFF)
        if want == "advice":
            advice = self._base._adviser and self._base._advice(session, text, trace)
            return advice or Reply(ReplyKind.UNSURE, replies.NO_ADVICE)
        return self._speak(session, text, meant, trace)

    # ---------- the model's own words, checked ----------

    def _speak(self, session: Session, text: str, meant: Meant, trace: Trace) -> Reply:
        history = [*session.chat, {"role": "user", "content": text}]
        told = " . ".join([text, *(m["content"] for m in session.chat if m["role"] == "user")])
        if meant.pages:
            meant = replace(meant, pages=self.mind.sources(meant.reply, meant.pages))
        with trace.step("check") as d:
            d["pages"] = [p.doc_id for p in meant.pages]
            reply, why = self._checked(history, meant, told)
            d["found"] = why
            if not reply or reply != meant.reply:
                d["refused"] = mask(meant.reply)  # what the customer did not see, so that the check itself can be judged
        if reply:
            session.offered = meant.pages[:3]
            shown = tuple(Option(p.title, p.title) for p in session.offered)
            kind = ReplyKind.ANSWER if meant.pages else ReplyKind.UNSURE if meant.want == "again" else ReplyKind.CHAT
            return Reply(kind, reply, source=meant.pages[0] if meant.pages else None, options=shown)
        if meant.pages:  # the bank's own words
            session.offered = meant.pages[1:3]
            return Reply(ReplyKind.ANSWER, meant.pages[0].text, source=meant.pages[0], options=tuple(Option(p.title, p.title) for p in session.offered))
        return Reply(ReplyKind.UNSURE, self.no_answer if meant.want == "ask" else replies.SAY_AGAIN, options=self.start)

    def _checked(self, history: list[dict[str, str]], meant: Meant, told: str) -> tuple[str | None, str]:
        reply = meant.reply
        if len(reply) < 2 or not re.search(r"[ሀ-ፚ]", reply):
            return None, "nothing written"
        if CLAIMS.search(reply):
            return self.who, "said that it is a person"
        if DONE.search(reply):
            return replies.NOTHING_SENT, "said that something was done"
        if (instead := self.talker.allowed(history, reply)) and not self.talker.only_talk(instead, reply):
            return instead, "not allowed to say that"
        if meant.want != "ask":
            new = self.talker.numbers(reply) - self.talker.numbers(told + " . ".join(m["content"] for m in history)) - {1, 2}
            return (None, "a number that nobody said") if new else (reply, "small talk")
        try:
            holds, sure = self.mind.holds(reply, meant.pages, told)
        except FAILED:
            return None, "failed"
        if holds:
            return reply, sure
        first = m[0] if (m := NOT_THERE.match(reply)) else ""
        if first and not self.talker.numbers(first):
            return f"{first}።", f"{sure}, so only that it is not there"
        return None, sure

    # ---------- transfers, bills and airtime: the steps in flows.py ----------

    def _request(self, session: Session, text: str, meant: Meant, trace: Trace) -> Reply:
        kind, said, task = KINDS[meant.want], meant.details, session.task
        same = task and task.kind == kind
        fresh = not same or "to" in said and "amount" in said and "recipient" in task.details and "amount" in task.details and (
            fold(task.details["recipient"]) != fold(self._person(said["to"])))
        with trace.step("read") as d:
            reading, gone = self._details(session, text, said, None if fresh else task, kind)
            d["found"], d["again"] = sorted(reading.details), gone
        new = fresh and task and task.details
        if fresh:
            task = session.task = flows.Task(kind)
        if "number" in reading.details:
            session.numbers = [*session.numbers, reading.details["number"]][-5:]
        elif said.get("number") == "before" and "number" not in task.details and session.numbers:
            # "The one I gave you": the last number of this chat. It is read back, because it was given for something else since.
            reading = flows.Reading(kind, {**reading.details, "number": session.numbers[-1], "spelled": "yes"}, unclear=reading.unclear)
        if (old := task.details.get("recipient")) and "recipient" in reading.details and "number" in task.details and _one_letter(old, reading.details["recipient"]):
            task.details["recipient"] = reading.details.pop("recipient")  # the name was only misheard, so the number stays; the card shows both
        moved = None
        if old and reading.details.get("recipient", old) != old and "number" in task.details and "number" not in reading.details and reading.details.get(
                "way", task.details.get("way")) == task.details.get("way"):
            moved = task.details["number"]  # another name for the same transfer: the number is read back with it, never dropped or moved silently
        for name in gone:  # "that is wrong" or "I do not know it"
            for n in {"number": ("number", "spelled", "sure"), "way": ("way", "bank", "wallet", "number", "spelled")}.get(name, (name,)):
                task.details.pop(n, None)
        task.said = [*task.said, hide(text)][-4:]
        if moved and "number" not in gone and not reading.unclear:
            reading = flows.Reading(kind, {**reading.details, "number": moved, "spelled": "yes"})
        reply = self._step(session, reading.details, trace, reading.unclear)
        if moved and task.asked == "check":
            reply.text = f"{replies.NOW_TO.format(name=task.details['recipient'])} {reply.text}"
        if new:
            reply.text = f"{replies.NEW_TRANSFER} {reply.text}"
        if "number" in gone and task.asked == "number" and task.kind == "transfer":
            if task.details.get("way") in (flows.OWN, flows.OTHER):
                reply.text, reply.options = replies.NO_NUMBER, (replies.WAYS[2], *reply.options)
        return reply

    @staticmethod
    def _person(name: str) -> str:
        return flows.SELF if name.strip().lower() in ("self", "ራሴ", "ለራሴ", "እኔ") else name.strip(" ።፣,.")

    def _details(self, session: Session, text: str, said: dict[str, str], task, kind: str) -> tuple[flows.Reading, list[str]]:
        """Every detail the model names must be in the customer's own words. Amounts and numbers are read by code."""
        found, unclear = {}, None
        gone = [{"to": "recipient"}.get(said["wrong"], said["wrong"])] if "wrong" in said else []
        # "Wrong" or "I do not know it" counts only for what we just asked or read back.
        now = {task.asked} | ({"number"} if task.asked == "check" else set(task.details) if task.asked == flows.REVIEW else set()) if task else set()
        gone = [g for g in gone if g in now]
        told = fold(" ".join([text, *(m["content"] for m in session.chat if m["role"] == "user")]))
        asked = task.asked if task else None
        number, rest, spelled, muddled = self.talker.number_in(text, asked == "number")
        if "to" in said:
            person = self._person(said["to"])
            if person == flows.SELF or self._heard(person, told):
                found["recipient"] = person
        if "amount" in said:
            amounts, here = self.talker.amounts_in(said["amount"]), self.talker.amounts_in(rest)
            if len(amounts) == 1 and amounts <= here and (asked == "amount" or "ብር" in rest or not self.talker.amount_cut(rest)):
                found["amount"] = str(amounts.pop())
        if "bill" in said and self._heard(said["bill"], told):
            found["bill"] = said["bill"]
        if kind == "transfer":
            for name in ("bank", "wallet"):
                if name in said and self._heard(said[name], told):
                    found[name] = self._base.banks.usual(said[name]) if self._base.banks else said[name]
            # The way decides where the money goes: only from words that say it. Anything else is asked again.
            ways = {w for w, words in WAYS_SAID if words.search(text)}
            way = WAYS.get(said.get("way", "")) or (next(iter(ways)) if len(ways) == 1 else None)  # said, but left out by the model
            if way in ways:
                found["way"] = way
                held = (task.details if task else {}).get("number")
                if way == flows.PHONE and held and not number and not self.talker.is_phone(held):
                    del found["way"]  # an account number never turns into a phone number
            if "bank" in found and self._base.names and re.search(r"ዚሁ|ይህ", self._base.names.usual(found["bank"])):  # the customer's own bank by its name
                del found["bank"]
                found["way"] = flows.OWN
            if "bank" in found and found.get("way", flows.OTHER) != flows.OTHER or self._banks_named(text) > 1 or (
                    "bank" in found and any(w == flows.OWN and words.search(text) for w, words in WAYS_SAID)):
                unclear = flows.WAY  # two places for one sum: never chosen here
            elif "bank" in found:
                found["way"] = flows.OTHER
            elif "wallet" in found:
                found["way"] = flows.WALLET
        if number:
            reading = self._numbered(found, number, spelled, text, task)
        else:
            if muddled and "number" not in gone:
                unclear = unclear or flows.NUMBER
            reading = flows.Reading(kind, found, unclear=unclear)
        if kind == "transfer" and not (number and unclear is None):
            reading = self.talker.checked(flows.Reading(kind, dict(reading.details), unclear=unclear or reading.unclear), text, task)
        return reading, gone

    def _numbered(self, found: dict[str, str], number: str, spelled: bool, text: str, task) -> flows.Reading:
        found = {**found, "number": number, **({"spelled": "yes"} if spelled else {})}
        if number.startswith("1000") and len(number) >= 10 and "way" not in found and not (task and task.details.get("way")):
            found["way"] = flows.OWN
        if task and task.kind != "transfer":
            return flows.Reading(task.kind, found)
        return self.talker.checked(flows.Reading("transfer", found), text, task)

    def _banks_named(self, text: str) -> int:
        return self._base.banks.count(text) if self._base.banks else 0

    @staticmethod
    def _heard(value: str, told: str) -> bool:
        """Was it said? The first word must be there, with any one-letter "to" or "of" and any ending."""
        words = fold(value).split()
        return bool(words) and all(any(w[:-1] in t if len(w) > 2 else w in t for t in told.split()) for w in words)

    def _step(self, session: Session, details: dict[str, str], trace: Trace, unclear: str | None = None) -> Reply:
        if unclear == flows.WAY:
            details = {k: v for k, v in details.items() if k not in ("way", "bank", "wallet")}
        return self._base._step(session, details, trace, unclear=unclear)

    # ---------- the balance, from the bank and never from the model ----------

    def _balance(self, session: Session, text: str, meant: Meant, trace: Trace) -> Reply:
        with trace.step("bank: accounts") as d:
            try:
                held = self._base._bank.accounts(session.customer_id)
            except BankUnavailable:
                d["result"] = "unavailable"
                return Reply(ReplyKind.UNAVAILABLE, replies.NO_ACCOUNT_DATA)
            d["result"] = f"{len(held)} accounts"
        kind = meant.details.get("account")
        if kind != (balances.account_kind(text) or ("",))[0]:  # one account alone only when the customer named it
            kind = None
        shown = [a for a in held if a.kind == kind] or held
        taken = self.talker.amounts_in(meant.details.get("minus", "")) & self.talker.amounts_in(text)
        if len(taken) == 1:
            return Reply(ReplyKind.CHAT, replies.left(shown, taken.pop()), accounts=tuple(shown))
        if not held:
            return Reply(ReplyKind.BALANCE, replies.NO_ACCOUNTS)
        said = replies.balance(shown) if not kind or shown != held or len(held) == 1 else replies.account_not_held("ይህ ሂሳብ")
        return Reply(ReplyKind.BALANCE, said, accounts=tuple(shown))


    # ---------- transactions and spending: code looks up and adds, the model explains ----------

    def _plan(self, session: Session, text: str, before: str, asked: str, trace: Trace, mood: str) -> Reply:
        plan = session.plan or planning.Plan()
        with trace.step("read plan") as d:
            try:
                added = self.teller.plan(before, plan.shown(), asked)
            except FAILED:
                added = []
            for name, words in added:
                amounts = self.talker.amounts_in(words) & self.talker.amounts_in(before)
                amount = Decimal(amounts.pop()) if len(amounts) == 1 else None
                if name == "days":
                    plan.days = int(words) if int(words) in self.talker.numbers(before) else plan.days
                elif name == "money":
                    plan.sum = amount or plan.sum
                else:
                    name = next((k for k in plan.goals if _one_letter(k.removeprefix("የ"), name.removeprefix("የ"))), name.removeprefix("የ"))
                    plan.goals[name] = amount or planning.share(words, plan, name) or plan.goals.get(name)
            d["found"] = f"{len(plan.goals)} goals"
        session.plan = plan
        with trace.step("bank: transactions") as d:
            try:
                rows, available = self._rows(session)
            except BankUnavailable:
                d["result"] = "unavailable"
                return self._said(session, before, "talk", Reply(ReplyKind.UNAVAILABLE, replies.NO_ACCOUNT_DATA))
            facts = planning.facts(plan, rows, self._today(), available)
            d["result"] = f"{len(facts)} facts"
        return self._said(session, before, "talk", Reply(ReplyKind.CHAT, self._in_words(session, before, spending.Found(facts), trace, mood)))

    def _today(self) -> date:
        return getattr(self._base._bank, "today", None) or date.today()

    def _rows(self, session: Session):
        bank = self._base._bank
        return bank.transactions(session.customer_id), next((a.available for a in bank.accounts(session.customer_id) if a.status == "active"), None)

    def _in_words(self, session: Session, asked: str, found: spending.Found, trace: Trace, mood: str, about: str = "", parties: tuple[str, ...] = ()) -> str:
        """The facts in the model's words, or as code wrote them if those words do not pass the check."""
        session.figures = True
        with trace.step("explain") as d:
            try:
                written = self.teller.explain(asked, found.facts, mood)
                d["found"] = self._figures_wrong(asked, found, written)
                if not d["found"] and named.broken(written, parties):
                    d["found"] = "a registered name that is not whole"
                if not d["found"]:
                    told = [asked, *(m["content"] for m in session.chat if m["role"] == "user"), *(f"{f.key} {f.value}" for f in session.notes.now.values())]
                    d["found"] = named.wrong(self.teller.names(written), (*found.facts, *spending.KINDS.values()), found.rows, " ".join(told), about, parties)
            except FAILED:
                written, d["found"] = "", "failed"
            if d["found"]:
                d["refused"] = mask(written)
                written = re.sub(r" \([^)]*\)", "", "። ".join([f for f in found.facts if not f.startswith("ገና ያልተነገረ")][:5]) + "።")
        # What a payment was for is known to nobody but the customer, so it has to be asked.
        return written if not found.ask or re.search(r"[?？]", written) else f"{written} ለ{found.ask} የተከፈለው ለምን ነበር?"

    def _look(self, session: Session, text: str, before: str, trace: Trace, mood: str) -> Reply:
        asked = re.sub(OPEN, "", before)
        known = session.known = session.known or spending.Known()
        asking, session.asking = session.asking, ""
        last_who = session.talked or (details(session.looked[1]).get("who", "") if session.looked else "")
        with trace.step("read") as d:
            try:
                line = self.teller.read(asked, session.looked, asking)
            except FAILED:
                d["result"] = "unavailable"
                return Reply(ReplyKind.UNAVAILABLE, replies.SAY_AGAIN, options=self.start)
            said = details(line)
            if "who" in said and not self._heard(said["who"], fold(" ".join([text, *(m["content"] for m in session.chat if m["role"] == "user")]))):
                del said["who"]  # a name that nobody said
            if "about" in said and not self._heard(said["about"], fold(" ".join([asked, details(session.looked[1]).get("about", "") if session.looked else ""]))):
                del said["about"]  # a purpose that nobody said
            amounts = self.talker.amounts_in(f"{said.get('amount', '')} ብር") & self.talker.amounts_in(f"{asked} ብር")
            said.pop("amount", None)
            if len(amounts) == 1:
                said["amount"] = str(amounts.pop())
            d["look"] = " ".join(v for k, v in said.items() if k not in ("who", "amount", "about"))
        session.looked = (asked, line)
        with trace.step("bank: transactions") as d:
            try:
                rows, available = self._rows(session)
                told = spending.note(known, rows, said, asking, last_who) if said["what"] == "note" else ()
                found = spending.look_up(spending.Look(**said), rows, self._today(), available, known)
                found = replace(found, facts=(*told, *found.facts))
                if found.ask:
                    session.asking = found.ask
                    known.asked.add(found.ask)
            except BankUnavailable:
                d["result"] = "unavailable"
                return self._said(session, before, "look", Reply(ReplyKind.UNAVAILABLE, replies.NO_ACCOUNT_DATA))
            d["result"] = f"{len(found.facts)} facts, {len(found.rows)} rows"
        if found.facts == (spending.NO_LOANS,):
            return self._said(session, before, "look", Reply(ReplyKind.CHAT, spending.NO_LOANS))
        written = self._in_words(session, asked, found, trace, mood, said.get("who", ""), tuple({t.party for t in rows if t.party}))
        session.talked = spending.only_name(written, rows)
        return self._said(session, before, "look", Reply(ReplyKind.CHAT, written, transactions=found.rows,
                                                        balances=said["what"] == "balance", options=(replies.RESUME,) if session.task else ()))

    def _figures_wrong(self, asked: str, found: spending.Found, reply: str) -> str:
        """Why these words may not be shown, or "". Every number must be in the facts or the question, and more must not become less."""
        facts = found.facts
        if len(reply) < 2 or not re.search(r"[ሀ-ፚ]", reply):
            return "nothing written"
        if re.search(r"[^\W\d_a-zA-Zሀ-᎟ⶀ-ⷞ]", reply):
            return "letters of another script"
        if CLAIMS.search(reply):
            return "said that it is a person"
        if self.talker.numbers(reply) - self.talker.numbers(f"{' . '.join(facts)} . {asked}") - {1, 2}:
            return "a number that is not in the facts"
        if found.main and not any(re.search(rf"(?<![\d,.]){re.escape(n)}(?![\d]|[,.]\d)", reply) for n in found.main):
            return "the sum that was asked for is missing"  # the largest single payment was once given as the whole
        true = dict(_ways(" ".join(facts)))
        saved = set(re.findall(r"([\d,.]+) ብር ይተርፋል", " ".join(facts)))  # what going back to last month's amount would save
        if any(true.get(n) != way and not (way == "less" and n in saved) for n, way in _ways(reply)):
            return "a difference that is not in the facts"
        return ""


def _ways(text: str) -> list[tuple[str, str]]:
    """(amount, more or less) for each "it fell by 700 birr"."""
    return [(m[1], "more" if "ጨ" in m[2] else "less") for m in re.finditer(r"በ([\d,.]+) ብር (መ?ጨም|መ?ቀ[ንነ][ሷሰስ])", text)]


def _one_letter(a: str, b: str) -> bool:
    """The same name but for one letter or one vowel, as speech recognition mishears it."""
    a, b = fold(a), fold(b)
    if a == b or abs(len(a) - len(b)) > 1 or min(len(a), len(b)) < 3:
        return a == b
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return a[i + 1:] == b[i + 1:] or a[i + 1:] == b[i:] or a[i:] == b[i + 1:]
