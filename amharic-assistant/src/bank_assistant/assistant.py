"""The assistant: one message in, one reply out. The box marked X in the design.

    text -> guard -> router -> balance path  -> bank API  -> fixed Amharic sentence
                            -> question path -> documents -> answer in the bank's own words

Release 1 reads and never writes. Requests that change money or cards are recognised and declined.
"""

from __future__ import annotations

import hashlib
import re
import time

from bank_assistant import balances, replies
from bank_assistant.amharic import fold, mask, tokens
from bank_assistant.models import Document, Hit, Option, Reply, ReplyKind, Route, Session, Trace
from bank_assistant.ports import (Adviser, AnswerWriter, AuditLog, BankAccounts, BankUnavailable, Retriever, Router, Talker,
                                  TalkerUnavailable)

MAX_CHARS = 500
# Chosen on data/questions_eval.json "dev" and INJONGO "dev", not on the test splits.
ROUTE_CONFIDENCE = 0.6  # below this the assistant asks instead of acting
ANSWER_SCORE = 0.25     # best document must cover this much of the question
CHOICE_SCORE = 0.1      # below this the documents are not even worth offering
ANSWER_MARGIN = 0.85    # and the runner-up must score below this share of it
MISSES_BEFORE_HANDOFF = 2


class Assistant:
    def __init__(self, router: Router, retriever: Retriever, writer: AnswerWriter,
                 bank: BankAccounts, audit: AuditLog, talker: Talker | None = None,
                 adviser: Adviser | None = None) -> None:
        self._router, self._retriever, self._writer = router, retriever, writer
        self._bank, self._audit, self._talker, self._adviser = bank, audit, talker, adviser
        # Fixed help for a lost card, so a customer in a hurry is not just told "not yet".
        self.lost_card: Document | None = None

    def handle(self, session: Session, text: str) -> Reply:
        start, trace = time.perf_counter(), Trace()
        text = text.strip()
        reply = self._reply(session, text, trace)
        if self._talker:
            reply = self._with_talker(session, text, reply, trace)
        if reply.kind is ReplyKind.UNSURE:
            session.misses += 1
            if session.misses >= MISSES_BEFORE_HANDOFF:
                reply = Reply(ReplyKind.HANDOFF, replies.HANDOFF, options=reply.options)
        elif reply.kind is not ReplyKind.UNAVAILABLE:
            session.misses = 0
        reply.trace = trace.steps
        self._audit.record({
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "session": hashlib.sha256(session.session_id.encode()).hexdigest()[:12],  # the id itself opens the session
            "text": mask(text[:MAX_CHARS]), "reply": reply.kind.value,
            "source": reply.source and f"{reply.source.doc_id}@{reply.source.version}",
            "accounts_shown": [a.masked for a in reply.accounts],  # which accounts, never how much
            "ms": round((time.perf_counter() - start) * 1000, 1), "trace": trace.steps,
        })
        return reply

    # ---------- the chat model, when one is connected ----------

    def _with_talker(self, session: Session, text: str, ruled: Reply, trace: Trace) -> Reply:
        """The rules decide first. The model only takes over where they have no answer of their own.

        Balances, quoted documents, refusals and the handoff to staff always stay as the rules wrote them.
        """
        talking, session.talking = session.talking, False
        if not self._gives_way(session, ruled, talking, text):
            return ruled
        if self._adviser and not talking and ruled.kind is ReplyKind.UNSURE and (advice := self._advice(text, trace)):
            session.offered = ()
            return advice
        with trace.step("chat model") as d:
            try:
                accounts = self._bank.accounts(session.customer_id)
            except BankUnavailable:
                accounts = []
            try:
                said = self._talker.talk(session.session_id, text, accounts)
            except TalkerUnavailable:
                d["result"] = "unavailable, so the fixed reply was used"
                return ruled
            d["result"] = "request filled in" if said.card else "reply written"
            if said.why:
                d["check"] = said.why.split(":")[0]  # what follows can repeat the customer's words
        session.talking, session.offered = True, ()
        if said.card and "ካርድ" in said.card.service:  # the model says the card is being blocked, which is not true
            return self._later(Route.CARD)
        if said.card:
            return Reply(ReplyKind.PREPARED, f"{said.text} {replies.NOTHING_SENT}", card=said.card, options=(replies.CANCEL,))
        return Reply(ReplyKind.CHAT, said.text)

    def _advice(self, text: str, trace: Trace) -> Reply | None:
        with trace.step("advice") as d:
            try:
                found = self._adviser.advise(text)
            except (OSError, RuntimeError, KeyError, ValueError):
                d["result"] = "failed"
                return None
            if found is None:
                d["result"] = "not about money advice"
                return None
            d.update({k: found.get(k) for k in ("entry_id", "grader_a", "grader_b", "used_entry_text")})
        if found["text"] is None:
            return Reply(ReplyKind.UNSURE, replies.NO_ADVICE, options=(replies.SPECIALIST,))
        entry = Document(found["entry_id"], found["title"], found["text"], replies.ADVICE_DRAFT, "public")
        return Reply(ReplyKind.CHAT, found["text"], source=entry)

    @staticmethod
    def _gives_way(session: Session, ruled: Reply, talking: bool, text: str) -> bool:
        if ruled.kind not in (ReplyKind.LATER, ReplyKind.GREETING, ReplyKind.UNSURE, ReplyKind.ANSWER):
            return False
        # "አዋሽ ባንክ" after "which bank?" is an answer to the model, not a new question for the documents.
        if talking and len(tokens(text)) <= 3 and session.last_route is not Route.CARD:
            return True
        # Questions about the bank are for the documents: asked "do you give business loans?", the model said yes
        # with nothing to base it on. So the rules keep a clear question, and any request that a document is near.
        # A lost card keeps the fixed reply, which says that the card is not blocked yet. So does spending, where the
        # fixed reply names the right page and the model only says that it cannot help.
        near = ruled.text == replies.NOT_SURE
        return ruled.kind is not ReplyKind.ANSWER and not near and session.last_route not in (
            Route.QUESTION, Route.CARD, Route.SPENDING)

    # ---------- deciding ----------

    def _reply(self, session: Session, text: str, trace: Trace) -> Reply:
        with trace.step("guard") as d:
            if not tokens(text):
                d["found"] = "empty"
                return Reply(ReplyKind.UNSURE, replies.NOT_UNDERSTOOD, options=replies.START)
            if len(text) > MAX_CHARS:
                d["found"] = "too long"
                return Reply(ReplyKind.REFUSED, replies.TOO_LONG)
            if balances.writes_secret(text):
                d["found"] = "secret in chat"
                return Reply(ReplyKind.REFUSED, replies.PIN_IN_CHAT)
            d["found"] = "nothing"
            tapped = next((doc for doc in session.offered if fold(doc.title) == fold(text)), None)
            session.offered = ()
        if tapped:
            session.last_route = Route.QUESTION
            return self._answer(text, tapped, trace)

        with trace.step("router") as d:
            routing = self._router.route(text)
            route, sure = routing.route, routing.confidence >= ROUTE_CONFIDENCE
            d.update(route=route.value, confidence=round(routing.confidence, 3))
            if self._continues_balance(session, text, route, sure):
                route, sure, d["follow_up"] = Route.BALANCE, True, True

        previous, session.last_route = session.last_route, route if sure else None
        if sure and route is Route.BALANCE:
            return self._balance(session, text, trace)
        if sure and route in replies.LATER:
            return self._later(route)
        if sure and route is Route.HUMAN:
            return Reply(ReplyKind.HANDOFF, replies.HANDOFF)
        if sure and route is Route.GREETING:
            return Reply(ReplyKind.GREETING, replies.GREETING, options=replies.START)

        # Questions, and anything unclear: a document may still answer it, and reading one is harmless.
        found = self._question(session, text, trace)
        if found.kind is ReplyKind.ANSWER:
            session.last_route = Route.QUESTION
            return found
        if sure and route is Route.OTHER:
            return Reply(ReplyKind.UNSURE, replies.OFF_TOPIC, options=replies.START)
        if not sure and routing.route is Route.BALANCE:
            session.last_route = previous
            return Reply(ReplyKind.UNSURE, replies.NOT_UNDERSTOOD, options=replies.START)
        return found

    @staticmethod
    def _continues_balance(session: Session, text: str, route: Route, sure: bool) -> bool:
        """"የቁጠባውስ?" right after a balance: a short message that only names an account."""
        return (session.last_route is Route.BALANCE and len(tokens(text)) <= 3
                and not (sure and route in (*replies.LATER, Route.HUMAN))
                and balances.account_kind(text) is not None
                and not any(w in fold(text) for w in balances.NOT_FOLLOW_UP))

    # ---------- balance path ----------

    def _balance(self, session: Session, text: str, trace: Trace) -> Reply:
        if balances.asks_about_someone_else(text):
            with trace.step("balance check", found="not the customer's own account"):
                return Reply(ReplyKind.REFUSED, replies.OWN_ACCOUNTS_ONLY, options=(replies.SHOW_BALANCE,))
        wanted = balances.account_kind(text)
        with trace.step("bank: accounts", asked_for=wanted[0] if wanted else "all") as d:
            try:
                held = self._bank.accounts(session.customer_id)
            except BankUnavailable:
                d["result"] = "unavailable"
                return Reply(ReplyKind.UNAVAILABLE, replies.NO_ACCOUNT_DATA, options=(replies.SPECIALIST,))
            d["result"] = f"{len(held)} accounts"
        if not held:
            return Reply(ReplyKind.BALANCE, replies.NO_ACCOUNTS, options=(replies.SPECIALIST,))
        shown = [a for a in held if wanted is None or a.kind == wanted[0]]
        if shown:
            said = replies.balance(shown)
        else:
            shown, said = held, replies.account_not_held(wanted[1])
        if balances.names_other_bank(text):
            said = f"{replies.OTHER_BANK} {said}"
        return Reply(ReplyKind.BALANCE, said, accounts=tuple(shown))

    # ---------- question path ----------

    def _question(self, session: Session, text: str, trace: Trace) -> Reply:
        with trace.step("search") as d:
            hits = self._retriever.search(text, 3)
            d["found"] = [f"{h.document.doc_id} {h.score:.2f}" for h in hits]
        if not hits or hits[0].score < CHOICE_SCORE:
            return Reply(ReplyKind.UNSURE, replies.NO_ANSWER, options=(replies.SPECIALIST,))
        with trace.step("grade") as d:
            clear = len(hits) < 2 or hits[1].score <= ANSWER_MARGIN * hits[0].score
            d["verdict"] = verdict = ("too weak" if hits[0].score < ANSWER_SCORE else
                                      "answer" if clear else "two documents too close")
        if verdict != "answer":
            session.offered = tuple(h.document for h in hits)
            return Reply(ReplyKind.UNSURE, replies.NOT_SURE, options=(*_choices(hits), replies.SPECIALIST))
        return self._answer(text, hits[0].document, trace)

    def _answer(self, text: str, document: Document, trace: Trace) -> Reply:
        with trace.step("write and check") as d:
            answer = self._writer.write(text, document)
            invented = numbers(answer) - numbers(document.text)
            d["numbers_not_in_document"] = sorted(invented)
        if invented:
            answer = document.text  # fall back to the bank's own words
        return Reply(ReplyKind.ANSWER, answer, source=document)

    def _later(self, route: Route) -> Reply:
        if route is Route.CARD and self.lost_card:
            return Reply(ReplyKind.LATER, f"{replies.LATER[route]} {self.lost_card.text}", source=self.lost_card)
        return Reply(ReplyKind.LATER, replies.LATER[route])


def _choices(hits: list[Hit]) -> tuple[Option, ...]:
    return tuple(Option(h.document.title, h.document.title) for h in hits)


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.:]\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", text)))
