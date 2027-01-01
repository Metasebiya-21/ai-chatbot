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
import re
import time
from dataclasses import replace

from bank_assistant import balances, flows, replies, scams
from bank_assistant.amharic import counted, fold, heard_dont, hide, mask, tokens
from bank_assistant.assistant import CLAIMS, DONT, MAX_CHARS, NO, STOP, YES, anonymous, numbers
from bank_assistant.models import Document, Option, Reply, ReplyKind, Route, Session, Trace
from bank_assistant.ports import BankUnavailable
from bank_assistant.adapters.gemma import WAYS as WAYS_SAID
from bank_assistant.adapters.mind import Meant, shorten
from bank_assistant.adapters.oracle import NOT_THERE

# "It was sent", "I paid", "it arrived", "the card is blocked": nothing here can do that, so such a sentence is never shown, however sure
# the model is. "Arrived" and "went" are also said of people, so they count only about money or as a yes.
ARRIVED = r"(?:ደር[ሷሶሰ]\w*ል|ደረሰ|ሄዷል|ሄደ|ገብቷል|ገባ)(?!\w|\?)"
DONE = re.compile(r"(?<!\w)(?:ተል[ከኳክኮ]\w*ል|ተላ[ከክ]\w*ል|ተከፍ[ለሏ]\w*ል|ታግ[ደዷ]\w*ል|ተፈ[ጽፅ][ሟመ]\w*ል|ተዛው[ሯረ]\w*ል|ተላል[ፏፈ]\w*ል"
                  r"|(?:ል[ኬከ]|ከፍ[ዬያለ]|አግ[ጄደ])\w*(?:ለሁ|ናል)|እኔ (?:የ)?(?:ላክሁ|ላኩ|ከፈልኩ|ከፈልሁ|አገድኩ|አገድሁ)\w*)(?!\w|\?)"
                  r"|^አዎን?[፣,። ]+(?:[^።?!]* )?" + ARRIVED + r"|(?:ገንዘብ|ገንዘቡ|ብር|ብሩ|ክፍያው)\w* (?:[^።?!]* )?" + ARRIVED)

KINDS = {"send": "transfer", "bill": "bill", "airtime": "airtime"}
WAYS = {"this bank": flows.OWN, "other bank": flows.OTHER, "phone": flows.PHONE, "wallet": flows.WALLET}
SAY_WAY = {v: k for k, v in WAYS.items()}
TAPPED = {o.say: way for o, way in zip(replies.WAYS, (flows.OWN, flows.OTHER, flows.PHONE))}
FAILED = (OSError, RuntimeError, KeyError, ValueError)
# "not", "wrong", "but", "wait": no yes to money when one of these is in it.
AGAINST = re.compile(r"(?:^|\s)(?:አይ|አይደለም|ግን|ቆይ|ቆዪ|ቆዩ|ገና|በኋላ|ብቻ)(?=\W|$)|ስህተት|ተሳስ|ሳይሆን|አይደለ|አልፈልግ|ይቅር|ከሆነ|[?？]|ወይ(?=\W|$)|ወይስ")
SENTENCES = re.compile(r"[^።!?？]+[።!?？]?")
# "You told me that ...": about the chat and not about the bank. Its words still have to be the customer's own.
REMINDS = re.compile(r"ነግረውኛል|ነገሩኝ|ብለውኛል|ብለዋል|ጠቅሰዋል")
OPEN = re.compile(r"^\[open:.*?\] ")
SHORT = 15  # letters; "ሰላም!" may be said twice
LOOK = 80  # earlier messages that are searched
NUMBERED = re.compile(r"\+?\d(?:[\s-]?\d){7,}")


class Understanding:
    def __init__(self, mind, talker, base) -> None:
        """mind: the model's one call. talker: reads digits and knows what may be said. base: the Assistant this replaces,
        for the parts that stay as they were: the bank, the names, the lost card and the advice."""
        self.mind, self.talker, self._base = mind, talker, base
        self.start, self.who, self.expert, self.grader = base.start, base.who, None, base.grader

    def prepare(self, session: Session) -> None:
        """The chat was opened. Nothing to read ahead: the pages are the same for every customer, and the first message loads them (Mind.understand)."""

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
            if self.talker.urgent(text):  # the first net, a list of phrases; the model is the second (want "danger")
                d["found"], session.task = "urgent", None
                return self._said(session, text, "danger", Reply(ReplyKind.HANDOFF, replies.IN_DANGER))
            if scams.story(text) or self.talker.must_warn(text):
                d["found"], session.task = "may be a scam", None
                return self._said(session, text, "talk", Reply(ReplyKind.HANDOFF, replies.MAYBE_FRAUD, options=(replies.SPECIALIST,)))
            tapped = next((doc for doc in session.offered if doc.title == text), None)
            session.offered = ()
        if tapped:
            return self._said(session, text, f"ask | pages: {self.mind.number_of(tapped)}", Reply(ReplyKind.ANSWER, tapped.text, source=tapped))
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
        if numbers and not numbers <= self.talker.numbers(text) | counted(text):
            return False
        return bool(numbers) and re.search(r"\d", value) is not None and (not words or self._heard(words, fold(text))) or self._heard(value, fold(text))

    def _kept(self, session: Session, key: str, value: str, text: str) -> str:
        """What is kept of a fact the model wrote, or nothing. The number must be in this message, or be the saved one plus or
        minus a number in it. A word around the number that the customer never used is left out, so that a true number is not lost for it."""
        if self._true(value, text):
            return value
        new, said = self.talker.numbers(value), self.talker.numbers(text)
        if NUMBERED.search(value) or "«" in value or len(new) != 1:
            return ""
        old = self.talker.numbers(session.notes.get(key))
        if not new <= said | counted(text) and not (len(old) == 1 and said and min(new) in {o + d for o in old for n in said for d in (n, -n)}):
            return ""
        told = fold(" ".join([text, *(m["content"] for m in session.chat if m["role"] == "user")]))
        return " ".join(w for w in value.split() if re.search(r"\d", w) or self._heard(w, told))

    def _said(self, session: Session, before: str, line: str, reply: Reply) -> Reply:
        """The turn joins the conversation. A balance is remembered as shown, never how much."""
        text = replies.BALANCE_SHOWN if reply.kind is ReplyKind.BALANCE or reply.accounts else reply.text
        session.chat += [{"role": "user", "content": before}, {"role": "assistant", "content": f"{line}\n{NUMBERED.sub('•••', text)}"}]
        shorten(session.chat)
        return reply

    def _understood(self, session: Session, text: str, trace: Trace) -> Reply:
        before, shown = self._before(session, text), session.notes.shown(text)
        if earlier := self._earlier(session, text, trace):
            shown = f"[memory: {'; '.join([*filter(None, [shown[len('[memory: '):-len('] ')]]), *(f'ያሉት = {m[:80]}' for m in earlier)])}] "
        with trace.step("understand") as d:
            try:
                meant = self.mind.understand(session.chat, shown + before)
                if meant.want in ("talk", "again") and len(meant.reply) > SHORT and self._same_again(session, meant.reply):
                    meant = self.mind.understand(session.chat, shown + before, other=True)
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
        was_closed, session.closed = session.closed, False
        for key, value in meant.facts:
            said = re.sub(OPEN, "", before)
            if value == "?" or (value := self._kept(session, key, value, said)):
                session.notes.put(key, value, said)
        reply = self._act(session, text, meant, trace, was_closed)
        if session.task and meant.want in ("talk", "ask", "again", "balance", "advice", "person", "block"):
            reply.options = (*reply.options, replies.RESUME)
        return self._said(session, before, meant.line, reply)

    def _earlier(self, session: Session, text: str, trace: Trace) -> list[str]:
        """The customer's own earlier messages that this one asks about. Left to itself the model often says "you have not told me"
        about something that stands a few messages back, so they are put right in front of the question."""
        said = [re.sub(OPEN, "", m["content"]) for m in session.chat if m["role"] == "user"][-LOOK:]
        if not said:
            return []
        with trace.step("look back") as d:
            try:
                found = self.mind.where(text, said[-1], said) if self.mind.asks_back(text, said[-1]) else []
            except FAILED:
                found = []
            d["found"] = len(found)
        return found

    def _same_again(self, session: Session, reply: str) -> bool:
        return any(m["role"] == "assistant" and m["content"].partition("\n")[2].strip() == reply for m in session.chat)

    def _answers(self, session: Session, text: str, meant: Meant) -> bool:
        """Does this message bring the open request any further?"""
        task, kind = session.task, KINDS[meant.want]
        if task.kind != kind or task.asked == "check" and "wrong" not in meant.details and self._agrees(text) or meant.details.get("number") == "before" and session.numbers:
            return True
        reading, gone = self._details(session, text, meant.details, task, kind)
        return bool(gone or reading.unclear or any(task.details.get(k) != v for k, v in reading.details.items()))

    def _act(self, session: Session, text: str, meant: Meant, trace: Trace, was_closed: bool) -> Reply:
        want, task = meant.want, session.task
        if want == "danger":
            session.task = None
            return Reply(ReplyKind.HANDOFF, replies.IN_DANGER)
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
            # For what is theirs in small talk: this message, the facts kept, then what they said, the newest first.
            theirs = " . ".join([text, session.notes.shown(text), *(m["content"] for m in reversed(session.chat) if m["role"] == "user")])
            reply, why = self._checked(history, meant, told, theirs)
            d["found"] = why
            if not reply or reply != meant.reply:
                d["refused"] = mask(meant.reply)  # what the customer did not see, so that the check itself can be judged
        if reply:
            session.offered = meant.pages[:3]
            shown = tuple(Option(p.title, p.title) for p in session.offered)
            if len(meant.pages) == 1 and reply == meant.reply and numbers(meant.pages[0].text) - numbers(reply):
                reply = f"{reply} {replies.MORE_ON_PAGE}"  # it left out a limit or a fee
            kind = ReplyKind.ANSWER if meant.pages else ReplyKind.UNSURE if meant.want == "again" else ReplyKind.CHAT
            return Reply(kind, reply, source=meant.pages[0] if meant.pages else None, options=shown)
        if meant.pages:  # the bank's own words
            session.offered = meant.pages[1:3]
            return Reply(ReplyKind.ANSWER, meant.pages[0].text, source=meant.pages[0], options=tuple(Option(p.title, p.title) for p in session.offered))
        return Reply(ReplyKind.UNSURE, replies.NO_ANSWER if meant.want == "ask" else replies.SAY_AGAIN, options=self.start)

    def _checked(self, history: list[dict[str, str]], meant: Meant, told: str, theirs: str) -> tuple[str | None, str]:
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
            known = self.talker.numbers(told + " . ".join(m["content"] for m in history))
            new = self.talker.numbers(reply) - known - {1, 2} - {a + b for a in known for b in known} - {a - b for a in known for b in known}  # what is left over
            return (None, "a number that nobody said") if new else self._small_talk(reply, history[-1]["content"], theirs)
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

    def _small_talk(self, reply: str, asked: str, theirs: str) -> tuple[str | None, str]:
        """What small talk says about the bank must be known too. A sentence that is not is left out.
        The customer is told "I have no certain information" only when nothing else is left: after a kind word it sounds like a machine,
        and now and then the check takes harmless words for a claim."""
        sentences = [s.strip() for s in SENTENCES.findall(reply) if s.strip()]
        questions = [s for s in sentences if s[-1] in "?？"]
        kept = [s for s in sentences if s not in questions]
        open_, notes, out = [s for s in kept if not NOT_THERE.match(s) and not self._reminds(s, theirs)], [], False
        try:
            while open_ and (found := self.mind.claim(open_, asked)) is not None:  # the strongest claim first, then what is left
                sentence = open_.pop(found)
                stands, sure = self.mind.stands(sentence, asked, theirs)
                notes.append(sure)
                if not stands:
                    kept.remove(sentence)
                    out = True
        except FAILED:
            return None, "failed"
        said = "; ".join(["small talk", *notes])
        left = [*kept, *questions] or [replies.NOT_CERTAIN]
        return (" ".join(left), f"{said}: left out") if out else (reply, said)

    def _reminds(self, sentence: str, theirs: str) -> bool:
        words, told = [w for w in re.findall(r"[ሀ-ፚ]+", sentence) if not REMINDS.search(w)], fold(theirs)
        return bool(REMINDS.search(sentence) and words) and sum(self._heard(w, told) for w in words) * 2 >= len(words)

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


def _one_letter(a: str, b: str) -> bool:
    """The same name but for one letter or one vowel, as speech recognition mishears it."""
    a, b = fold(a), fold(b)
    if a == b or abs(len(a) - len(b)) > 1 or min(len(a), len(b)) < 3:
        return a == b
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return a[i + 1:] == b[i + 1:] or a[i + 1:] == b[i:] or a[i:] == b[i + 1:]
