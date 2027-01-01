"""The assistant: one message in, one reply out. The box marked X in the design.

    text -> guard -> router -> balance path  -> bank API  -> fixed Amharic sentence
                            -> question path -> documents -> answer in the bank's own words

Release 1 reads and never writes. Requests that change money or cards are recognised and declined.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from dataclasses import replace

from bank_assistant import balances, flows, memory, replies, scams
from bank_assistant.amharic import fold, heard_dont, hide, mask, names_secret, spells_number, stem, tokens, usual_words
from bank_assistant.banks import Banks
from bank_assistant.names import Names
from bank_assistant.models import Document, Hit, Option, Reply, ReplyKind, Route, Session, Trace
from bank_assistant.ports import (Adviser, AnswerWriter, AuditLog, BankAccounts, BankUnavailable, DocumentGrader, Expert, Retriever,
                                  Reader, Router, Talker, TalkerUnavailable)

MAX_CHARS = 500
# Chosen on data/questions_eval.json "dev" and INJONGO "dev", not on the test splits.
ROUTE_CONFIDENCE = 0.6  # below this the assistant asks instead of acting
GUESS_CONFIDENCE = 0.7  # the same for the chat model's guess at a message the router could not place
SHORT = 8  # words. A longer message that the router calls something else is a story or a question, not a cut-off request
WHAT_TO_DO = re.compile(r"ምን (?:ላድርግ|ይሻል|ልበል)|ይሻላል|ወይስ")  # asks for advice in so many words, so nothing was cut off
COMPLETE = 6  # words. From here on, a message without an amount or an order is taken as it is: cut-off requests are shorter
ANSWER_SCORE = 0.25     # best document must cover this much of the question
CHOICE_SCORE = 0.1      # below this the documents are not even worth offering
ANSWER_MARGIN = 0.85    # and the runner-up must score below this share of it
FITS = 0.65             # grader A: how likely the chosen document answers the question
UNRELATED = 0.05        # below this the documents have nothing to do with it, whatever words they share
MISSES_BEFORE_HANDOFF = 2
# "send", "pay", "transfer", "I want to". Then the words that make it a question after all.
ORDER = re.compile(r"(?:^|\s)(?:ላክ|ላኪ|ላኩ|ክፈል|ክፈይ|ክፈሉ|አስተላልፍ|አስተላልፊ|አዛውር|አዘዋውር|አስገባ|ሙላ)(?:ልኝ|ልን|ለት|ላት|ው|ት|\b)|እፈልጋለሁ|ልትረዳኝ|እርዳታ|ፈልጌ|እፈልግ")
# An amount as speech recognition writes it: "forty five birr", "six thousand".
SAID_AMOUNT = re.compile(r"(?:^|\s)[የከበለ]?(?:መቶ|ሺህ|ሺ|ሽህ|(?:አንድ|ሁለት|ሶስት|ሦስት|አራት|አምስት|ስድስት|ሰባት|ስምንት|ዘጠኝ|አስር|ሃያ|ሀያ|ሰላሳ|ሠላሳ|አርባ|ሃምሳ|ሀምሳ|ስልሳ|ስድሳ|ሰባ|ሰማንያ|ዘጠና) ብር)(?=\s|$)")
ASKS = re.compile(r"እንዴት|ይቻላል|እችላለሁ|ለምን|ምንድን|ይቆረጣል")

# In the middle of a transfer these start something new; anything else is an answer for the transfer.
NEW_REQUEST = re.compile(r"ቀሪ|ስንት|እንዴት|ምንድን|ለምን|ይቻላል|እችላለሁ|አሳየኝ|አሳዪኝ|ንገረኝ")
# How the model asks for the next detail, and how it says that a request is cancelled or finished.
# Words that point back into the conversation: him, her, this, that, another, "and ...?"
REFERS = re.compile(r"(?:^|\s)(?:[ለከበየስ]?(?:እሱ|እሷ|እርሱ|እርሷ|እነሱ|ሱ|ሷ)|ይሄ|ይህ|ይሄን|ይህን|ያ|ያን|ያኛው|ሌላ|እና|ደግሞ|ቅድም)(?:ም|ን|ስ)?(?=\s|$|[?።፣])|ስ\s*[?？]?\s*$")
# Someone else told the customer to pay. That is a story, often about fraud, and never an order.
TOLD = re.compile(r"የሚል ሰው|የሚሉ ሰዎች|ላክ አለኝ|ላኪ አለኝ|ላክ አሉኝ|ክፈል አሉኝ|ላክ ብሎ|ላክ ብለው|ብሎ ደወለ|ብለው ደወሉ")
DONT = re.compile(r"(?:^|\s)(?:አትላክ|አትላኪ|አትላኩ|እንዳትልክ|እንዳትልኪ|እንዳትልኩ|አትክፈል|አትክፈይ|አትክፈሉ|እንዳትከፍል|እንዳትከፍዪ|እንዳትከፍሉ|አታስተላልፍ|እንዳታስተላልፍ)")
DONE = re.compile(r"(?:^|\s)(?:ላክሁ|ላክኩ|ልኬ\S*|ከፈልኩ\S*|ከፍዬ\S*|ከፍያለሁ|አስተላልፌ\S*|አስተላለፍኩ\S*)(?=\W|$)")
STOP = re.compile(r"(?:^|\s)(?:ተወው|ተወዉ|ይቅር|ይቅርብኝ|ሰርዝ|ሰርዘው|ሰርዢው|ሰርዝልኝ|አልልክም)(?:\W|$)")
# Only "transfer" or "I want to send money", with no detail in it: nothing for the model to read, so the first question is instant.
BARE_TRANSFER = re.compile(r"(?:(?:እባክህ|እባክሽ|እባክዎ|እባክዎን)\s+)?(?:(?:ገንዘብ|ገንዘቤን|ብር)\s+)?(?:አስተላልፍ|አስተላልፊ|ላክ|ላኪ)(?:ልኝ)?"
                           r"|(?:ገንዘብ|ገንዘቤን|ብር)\s+(?:ማስተላለፍ|መላክ)\s+(?:እፈልጋለሁ|ፈልጌ ነበር)|(?:ገንዘብ|ገንዘቤን|ብር)\s+ለ(?:ማስተላለፍ|መላክ)\s+(?:እርዳኝ|እርጂኝ|እርዱኝ)")
YES = re.compile(r"(?:አዎ|እሺ|አረጋግጥ|አረጋግጣለሁ|ላክ|ላከው|ላኪው|ይላክ|ክፈል|ትክክል ነው)(?:[\s፣]+(?:አዎ|እሺ|ላክ|ላከው|ላኪው|ክፈል|ትክክል ነው))?")
NO = re.compile(r"(?:(?:አይ|አይደለም|ትክክል|ስህተት|ልክ|ነው|እንደገና|ተሳስተሃል|ተሳስተሻል|ተሳስተዋል)(?:[\s፣,።.!]+|$))+")
# The same with nothing open: a yes, okay, "send" or "pay" and no other word.
FOR_WHOM = re.compile(r"ለ\S+(?:\s+\S+)?\s+(?:\d[\d,]*|(?:\S+\s+){0,4}\S+)\s*ብር")  # "ለአቤል ሃምሳ ብር", with no verb
EMPTY = {"ባንክ", "ባንኩ", "ስለ", "እና", "ብር", "ነው", "ሂሳብ"}  # says little alone, so it does not make a message clear
BARE_YES = re.compile(r"(?:(?:አዎ|አዎን|እሺ|ኦኬ|በቃ|ላክ|ላኪ|ላኩ|ላከው|ላኪው|ላክልኝ|ላኪልኝ|ይላክ|ክፈል|ክፈይ|ክፈለው|ክፈልልኝ|ይከፈል|አረጋግጥ|አረጋግጣለሁ|ቀጥል|ትክክል ነው)(?:[\s፣,።.!]+|$))+")
# "Send Abebe 150 birr" while the chat model fills in airtime: it names someone else and an amount, so it is a new order.
NEW_ORDER = re.compile(r"(?=.*\d)(?!.*(?:ካርድ|ኤርታይም|የአየር ሰዓት|ለራሴ|ለኔ|ለእኔ))(?=.*(?:^|\s)[ለየ]\S+\s).*(?:^|\s)(?:ላክ|ላኪ|ላኩ|አስተላልፍ|አስተላልፊ|ክፈል|ክፈይ|ክፈሉ)(?:ልኝ|ልን|ለት|ላት)?(?:\W|$)")
# "My uncle asked me to lend him money", "I can't pay the loan this month": a worry about money, not a request to the bank.
PAY = re.compile(r"(?:^|\s)(?:ላክ|ላኪ|ላኩ|ክፈል|ክፈይ|ክፈሉ|አስተላልፍ|አስተላልፊ|አዛውር|አዘዋውር|ሙላ)|\d")
PAYS = re.compile(PAY.pattern + "|መላክ")
WORRY = re.compile(r"(?:^|\s)(?:አበ|አላበ|ላበ|ያበ|ተበ|ልበ|ይበ|አልበ|እበ|ብናበ|ስለተበ)[ደድ][ረርሩራሪሬሮ]|(?:መክፈል|መመለስ|መቆጠብ)\S*\s+(?:አልች|አልቻ|አቃተ|አቅቶ|ከበደ|ከብዶ)")
# "Who are you?", "are you a person?", "what can you do?"
WHO = re.compile(r"(?:^|\s)(?:ማን|ምንድን|ምንድ|ምን|ሰው|ሮቦት|ማሽን)\s?(?:ነህ|ነሽ|ነዎት|ናችሁ)(?:\W|$)|ምን (?:ማድረግ|መ[ስሥ]ራት|ልትረዳኝ|ልትረጂኝ|ሊረዱኝ) (?:ትችላለህ|ትችያለሽ|ይችላሉ|ትችላላችሁ)|ምን ት[ሰሠ]ራለህ|ምን(?:ድን|ድ)?\s?(?:ነው\s)?እየ[ሰሠ]ራ[ህሽ]|የ(?:ትኛው|ማን) ባንክ (?:ነ|ረዳት)|ስም[ህሽዎ]ን? ማን|ማን (?:ነው )?የ?(?:[ሰሠ]ራ|ፈጠረ)[ህሽ](?:\W|$)|የ(?:[ሰሠ]ራ|ፈጠረ)[ህሽ] ማን|መተግበሪያው(?:ን)? (?:ስም|ምንድን ነው|ምን ይባላል)")
# "Tell me about cards", "what is an overdraft?", "how do I ...": asks to have something explained.
EXPLAIN = re.compile(r"(?:^|\s)ስለ\s?\S|ንገረኝ|ንገሪኝ|ንገሩኝ|ይንገሩኝ|አስረዳ|አብራራ|ማወቅ|እንዴት|ምንድን|ምንድነው|ልዩነት|ምን ምን|ምን አላችሁ|ጥያቄ")
TOPIC = re.compile(r"(?:^|\s)ስለ\s?\S|ማወቅ|ምን ምን|ምን አላችሁ|ምን አለ|ጥያቄ|ልዩነት|ኦቨርድራፍት|መተግበሪያ|(?:^|\s)[የበ]?አ[ፑፕ]")  # so clear that the model need not be asked whether it is about the bank
SAVING = re.compile(r"ቁጠባ(?!\s*[ሂሒ]ሳብ)|ቆጥ|ቆጠ|ዕዳ|እዳ")  # how to save or get out of debt is advice, not a page of the app
OWN_MONEY = re.compile(r"ቀሪ|[ሂሒ]ሳቤ|አካውንቴ|ባላንስ|ስንት (?:ብር )?አለኝ")  # the balance path, however it is asked
LOST = re.compile(r"ጠፋ|ጠፍ|ተሰረ|ሰረቁ|ብሎክ|አግድ|እገድ|አሳግድ")
STAFF = re.compile(r"ሰው|ባለሙያ|[ሰሠ]ራተኛ|አገናኝ|ደውል|ስልክ")
MONEY_WORD = re.compile(r"[ሂሒ]ሳብ|አካውንት|ቀሪ|ብር|ባላንስ|ገንዘብ|ስንት")
# The model says that money was sent or a card blocked. Nothing here can do that, so such a reply is never shown.
CARRIED_OUT = re.compile(r"(?<!\w)(?:ተልኳል|ተልኮአል|ተልኮልዎ\w*|ተከፍሏል|ተከፍሎአል|ተከፍሎልዎ\w*|ተላልፏል|ተላልፎአል|ተላልፎልዎ\w*|ተዛውሯል|ተሞልቷል|ተሞልቶልዎ\w*|ታግዷል|ታግዶአል|"
                         r"ተፈ[ጽፅ][ሟማ]ል|ልኬያለሁ|ልኬአለሁ|ልኬልዎ\w*|ከፍያለሁ|ከፍዬአለሁ|ከፍዬልዎ\w*|አስተላልፌ\w*|አግጃለሁ|አግጄ\w*|ሞልቻለሁ|ሞልቼልዎ\w*)(?!\w)")
CLAIMS = re.compile(r"(?:^|\s)ሰው\s?(?:ነኝ|ነን)")  # the chat model once said this of itself
# "I want to correct the account number": that detail is asked for again.
_CORRECT = r"(?=.*(?:ማስተካከ|[ላል]ስተካክ|አስተካክ|መቀየር|ቀይር|ልቀይር|ተሳስ|ተሳሳ|ስህተት|ትክክል አይደለ|ልክ አይደለ))"
CORRECTS = tuple((name, re.compile(_CORRECT + rf".*(?:^|\s)(?:{words})")) for name, words in (
    ("number", r"(?:የ?[ሂሒ]ሳብ |የ?አካውንት |የ?ስልክ )?ቁጥ|አካውንቱን"), ("amount", "መጠኑ|የብሩ|የገንዘቡ"), ("recipient", "ስሙ|የ?ተቀባ"), ("way", "ባንኩ|የባንኩ")))
ACCOUNT = re.compile(r"ቀሪ|[ሂሒ]ሳቤ|አካውንቴ|ስንት|ምን ያህል|አሳየኝ|አሳይኝ|ንገረኝ|ንገሪኝ")
# "Top up 50 birr of airtime": the chat model or its own code makes the card, and the transfer graph has nothing to read.
AIRTIME = re.compile(r"(?=.*(?:ካርድ|የአየር ሰዓት|ኤርታይም)).*(?:^|\s)ሙ[ላይ](?:ልኝ|ልን|ለት|ላት)?(?:\W|$)")
# "My name is ...": a greeting, although the router does not know the name.
MY_NAME = re.compile(r"(?:ሰላም[\s፣,]+)?(?:እኔ\s+)?(?:ስሜ\s+(?!ማን|ምን|ስህተት|የተሳሳተ|ትክክል)\S+(?:\s+\S+)?\s+ነው|(?!ማን|ምን)\S+(?:\s+\S+)?\s+እባላለሁ)[\s።.!]*")
THANKS = r"(?:(?:እሺ|በጣም|ስለ እርዳታዎ|ስለ መልስዎ|ስለ እርዳታህ)[\s፣,]+)*(?:አመሰግናለሁ|አመሰግናለው|እናመሰግናለን|እግዜር ይስጥልኝ|እግዚአብሔር ይስጥልኝ)"
PARTING = r"(?:ደህና (?:ሁን|ሁኑ|ሁኚ|ይሁኑ|ዋል|ዋሉ|እደር|እደሩ)|ቻው(?: ቻው)?|መልካም (?:ቀን|ምሽት|ሌሊት))"
THANKS_OR_BYE = re.compile(rf"(?:{THANKS}|{PARTING})(?:[\s፣,።.!]+(?:{THANKS}|{PARTING}))*[\s።.!]*")
THANKS_FIRST = re.compile(rf"{THANKS}[\s፣,።.!]+(?:(?:ግን|እና|ደግሞ)\s+)?(?=\S)")  # "thank you, but what is the fee?": the question is what counts
NAMED = re.compile(r"^(?:ሰላም[\s፣,]+)?(?:እኔ\s+)?(?:ስሜ\s+)?|\s+(?:ነው|እባላለሁ)[\s።.!]*$")  # what stands around the name in MY_NAME
SUM_WORDS = re.compile(r"(?:ሲ|ቢ)(?:ባዛ|ደመር|ቀነስ|ካፈል)|ሲደመሩ|ቢደመሩ")
WALLETS = re.compile(r"ዋሌት|ወኪል")
CHANGE = re.compile(r"(?:^|\s)አይ(?:\W|$)|ሳይሆን|ተሳስ|ማለቴ|አይደለም|ይሁን|ቀይር")
WAITS = re.compile(r"[?？]|ወይስ|ይንገሩኝ|ያስገቡ")
OVER = re.compile(r"ተሰር[ዟዞዝ]|ሌላ\s+(?:ምን|ነገር|የም)")


class Assistant:
    def __init__(self, router: Router, retriever: Retriever, writer: AnswerWriter,
                 bank: BankAccounts, audit: AuditLog, talker: Talker | None = None,
                 adviser: Adviser | None = None, grader: DocumentGrader | None = None,
                 reader: Reader | None = None) -> None:
        self._router, self._retriever, self._writer = router, retriever, writer
        self._bank, self._audit, self._talker, self._adviser = bank, audit, talker, adviser
        self._grader, self._reader = grader, reader
        self.grader = grader
        self.expert: Expert | None = None  # explains the documents; without it they are only quoted
        self.names: Names | None = None  # what the bank and its app are called
        self.banks: Banks | None = None  # the other banks' names, and how long account numbers usually are
        self.who = replies.who()
        self._known: set[str] | None = None  # every word of the training questions and the documents
        self.about_product: tuple[Document, ...] = ()  # the only documents that may answer a question about the bank's other product
        self.start = replies.START  # requests to tap; a document set can bring its own
        # Fixed help for a lost card, so a customer in a hurry is not just told "not yet".
        self.lost_card: Document | None = None

    def prepare(self, session: Session) -> None:
        """The chat was opened. Nothing depends on this: without it, only the first small talk is slower."""
        if self._talker:
            try:
                self._talker.prepare(self._bank.accounts(session.customer_id))
            except (BankUnavailable, OSError):
                pass

    def handle(self, session: Session, text: str) -> Reply:
        start, trace = time.perf_counter(), Trace()
        text = self.names.usual(text.strip()) if self.names else text.strip()
        text = self.banks.usual(text) if self.banks else text
        text = usual_words(text) if self._reader else text
        if self._reader and not THANKS_OR_BYE.fullmatch(text):
            text = THANKS_FIRST.sub("", text, count=1) if THANKS_FIRST.match(text) else text
        if self._talker and self._talker.urgent(text):
            reply = self._talk(session, text, Reply(ReplyKind.HANDOFF, replies.HANDOFF), trace)
        else:
            if self._unheard(session, text):
                with trace.step("cut off or misheard") as d:
                    d["found"] = "no word that it knows"
                return self._done(session, text, Reply(ReplyKind.CHAT, replies.SAY_AGAIN, options=self.start), trace, start)
            warn = scams.story(text)  # these words go to the rules as they are
            meant = text if warn or session.closed and BARE_YES.fullmatch(text) else self._meant(session, text, trace)
            recalled = None if warn else self._recall(session, text, trace) or self._nothing_open(session, text, trace)
            reply = recalled or self._reply(session, meant, trace)
            if recalled:
                self._remember(session, text, reply, trace)
            elif self._talker:
                reply = self._with_talker(session, meant, reply, trace)
            about_product = any(s["step"] == "the other product" for s in trace.steps) and not TOPIC.search(text)
            if reply.kind is ReplyKind.UNSURE and not about_product and not any(s["step"] == "explain" for s in trace.steps):
                # The fixed "I am not sure" is the last resort. It is what customers met most when they just talked.
                # "How do I register for the wallet?" keeps "no approved information": a fact beside the question would hide that.
                reply = self._explain(session, text, trace) or reply
            if self._talker and not recalled:
                self._remember(session, text, reply, trace)
        if (not reply.source and not reply.card and CARRIED_OUT.search(reply.text)
                and any(s["step"] in ("chat model", "memory", "explain") for s in trace.steps)):
            with trace.step("check") as d:
                d["found"] = "the model said that it was carried out"
            reply = Reply(ReplyKind.CHAT, replies.NOTHING_SENT, options=self.start)
            self._remember(session, text, Reply(ReplyKind.CHAT, replies.NOTHING_SENT), Trace())  # or it would repeat the claim
        session.explaining = self.expert is not None and reply.text == self.who or any(s["step"] == "explain" and s.get("found") != "nothing" for s in trace.steps)
        session.closed = reply.text in (replies.CANCELLED, replies.CONFIRMED, replies.NOTHING_OPEN) or bool(
            STOP.search(text)) and not (session.task or session.open_request)  # the chat model cancels in its own words
        if reply.kind is ReplyKind.UNSURE:
            session.misses += 1
            if session.misses >= MISSES_BEFORE_HANDOFF and not session.offered:  # titles to tap are better than "ask someone"
                reply = Reply(ReplyKind.HANDOFF, replies.HANDOFF, options=reply.options)
        elif reply.kind is not ReplyKind.UNAVAILABLE:
            session.misses = 0
        return self._done(session, text, reply, trace, start)

    def _done(self, session: Session, text: str, reply: Reply, trace: Trace, start: float) -> Reply:
        reply.trace = trace.steps
        self._audit.record({
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "session": hashlib.sha256(session.session_id.encode()).hexdigest()[:12],  # the id itself opens the session
            "reply": reply.kind.value,
            "source": reply.source and f"{reply.source.doc_id}@{reply.source.version}",
            "accounts_shown": len(reply.accounts), "ms": round((time.perf_counter() - start) * 1000, 1), **anonymous(text, trace.steps),
        })
        return reply

    # ---------- the chat model, when one is connected ----------

    def _meant(self, session: Session, text: str, trace: Trace) -> str:
        """What a follow-up such as "and the fee?" means in this conversation. Bank facts still come from the documents."""
        if not self._talker or not session.turns or len(text) > MAX_CHARS or names_secret(text) or balances.writes_secret(text):
            return text
        if session.task and not session.task.paused or session.open_request or text in {o.say for o in (replies.RESUME, *replies.WAYS)}:
            return text  # the open question already says what the answer is about
        if self._goes_on(session, text) or self.expert and TOPIC.search(text):
            return text  # the expert sees the whole conversation itself
        words = tokens(text)
        if not words or self._points_back(session, text) in (memory.SAID, memory.OWN_LIFE, memory.NEW_WORD) or not (len(words) <= 4 or REFERS.search(text)):
            return text
        if self.names and (self.names.about_product(text) or self.names.explain(text)):
            return text  # it says itself what it is about
        if self._reader and (MY_NAME.fullmatch(text) or THANKS_OR_BYE.fullmatch(text) or AIRTIME.search(text) or WHO.search(text)):
            return text
        if any(fold(d.title) == fold(text) for d in session.offered) or self._grader and self._grader.named(text):
            return text
        routing = self._router.route(text)
        sure = routing.confidence >= ROUTE_CONFIDENCE
        if (sure and routing.route in (Route.GREETING, Route.HUMAN, Route.CARD)
                or sure and len(words) == 4 and not REFERS.search(text)
                or balances.account_kind(text) and session.last_route is Route.BALANCE):
            return text
        with trace.step("memory") as d:
            try:
                meant = self._talker.resolve(session.session_id, text)
            except (OSError, RuntimeError, KeyError, ValueError):
                meant = text
            d["read_as"] = mask(meant) if meant != text else "as written"
        return meant

    def _unheard(self, session: Session, text: str) -> bool:
        """Nothing to go on: "ስለ ሲ" (cut off by the microphone), or a bank that does not exist and no other known word. Asking again
        takes no time, and the chat model would make something of it. A single unknown word may be small talk, so that goes on."""
        words = [w for w in tokens(text) if w not in EMPTY and len(w) > 1]
        if (not self._reader or session.explaining or session.task or session.open_request or BARE_YES.fullmatch(text) or not 0 < len(tokens(text)) <= 4
                or re.search(r"[\d?？]", text) or spells_number(text) or MY_NAME.fullmatch(text) or self._points_back(session, text)):
            return False
        if self._known is None:
            self._known = self._router.words | {stem(w) for w in (*self._router.words, *self._retriever.words)}
        return not words or tokens(text)[-1] == "ባንክ" and not any(w in self._known or stem(w) in self._known for w in words)

    def _points_back(self, session: Session, text: str) -> str:
        if not self._talker or not session.turns:
            return ""
        way = memory.asks(text, self._talker.told(session.session_id), self._retriever.words)
        busy = session.open_request or session.task and not session.task.paused  # then a word in common proves nothing
        return "" if busy and way not in (memory.SAID, memory.OWN_LIFE) else way

    def _recall(self, session: Session, text: str, trace: Trace,
                ways: tuple[str, ...] = (memory.SAID, memory.OWN_LIFE, memory.NEW_WORD)) -> Reply | None:
        way = self._points_back(session, text)
        if way not in ways or len(text) > MAX_CHARS or names_secret(text):
            return None
        with trace.step("memory") as d:
            try:
                said = self._talker.recall(session.session_id, text, way in (memory.SAID, memory.OWN_LIFE))
                said = said or (replies.NOT_TOLD if way == memory.OWN_LIFE else None)
            except (OSError, RuntimeError, KeyError, ValueError):
                said = None
            d["found"] = "answered from the conversation" if said else "nothing"
        return Reply(ReplyKind.CHAT, said) if said else None

    @staticmethod
    def _nothing_open(session: Session, text: str, trace: Trace) -> Reply | None:
        """"Yes" or "send" right after a cancel. The chat model would take it as an order and bring the old request back."""
        if not session.closed or session.task or not BARE_YES.fullmatch(text):
            return None
        with trace.step("task", asked="nothing open"):
            return Reply(ReplyKind.CHAT, replies.NOTHING_OPEN, options=replies.START)

    def _remember(self, session: Session, text: str, reply: Reply, trace: Trace) -> None:
        """Every turn is remembered except one that was refused, which can hold a PIN. A balance is never remembered."""
        if reply.kind is ReplyKind.REFUSED:
            return
        session.turns += 1
        if any(s["step"] == "chat model" for s in trace.steps):
            return  # the model keeps its own turns
        said = replies.BALANCE_SHOWN if reply.kind is ReplyKind.BALANCE else reply.text
        if reply.card:
            said = f"{said} " + "፣ ".join(f"{k} {v}" for k, v in reply.card.rows)
        explained = any(s["step"] == "explain" for s in trace.steps)
        self._talker.remember(session.session_id, text, f"{reply.source.title}፦ {said}" if reply.source and not explained else said)

    def _with_talker(self, session: Session, text: str, ruled: Reply, trace: Trace) -> Reply:
        if any(s["step"] == "task" and "asked" in s for s in trace.steps):  # the graph wrote this reply
            session.talking = session.open_request = False
            return ruled
        reply = self._with_model(session, text, ruled, trace)
        if session.task and reply.kind is not ReplyKind.REFUSED:  # answered something else half way: offer the way back
            session.task.paused = True
            reply.options = (*reply.options, replies.RESUME)
        return reply

    def _with_model(self, session: Session, text: str, ruled: Reply, trace: Trace) -> Reply:
        """The rules decide first. The model only takes over where they have no answer of their own.

        Balances, quoted documents, refusals and the handoff to staff always stay as the rules wrote them.
        """
        talking, session.talking = self._model_asked(session), False
        was_open, session.open_request = session.open_request, False
        if was_open and any(s.get("follow_up") == "an answer for the open request" for s in trace.steps):
            return self._talk(session, text, ruled, trace, open_request=True)
        if any(s["step"] == "the other product" for s in trace.steps):
            return ruled
        if any(s.get("found") == "not in the document" for s in trace.steps):
            # A worry about money can bring up a page of the app that has no answer to it. The approved advice may have one.
            # A question about the bank ends here: neither general advice nor the model's own words replace the bank's answer.
            if (self._adviser and not talking and not self._about_service(text, trace)
                    and (advice := self._advice(session, text, trace)) and advice.kind is ReplyKind.CHAT):
                session.last_route, session.offered = None, ()
                return advice
            return ruled
        if ruled.kind is ReplyKind.UNSURE and any(s["step"] == "explain" for s in trace.steps):
            return ruled  # what the documents do not hold is not left to the model's own knowledge
        if ruled.kind is ReplyKind.UNSURE and (recalled := self._recall(session, text, trace, (memory.SAME_WORD,))):
            return recalled  # no document answers it, but the customer said something about it before
        if ruled.kind is ReplyKind.UNSURE and not (talking and len(tokens(text)) <= 3) and self._about_service(text, trace):
            return ruled  # titles to tap, or "no answer in the bank's documents": never the model's own knowledge
        gives_way = self._gives_way(session, ruled, talking, text)
        if (self._adviser and not talking and ruled.kind is ReplyKind.UNSURE and session.last_route is not Route.QUESTION
                and not self._talker.works_out(text) and not self._fitting(trace) and (advice := self._advice(session, text, trace))
                and (gives_way or advice.kind is ReplyKind.CHAT)):  # titles to tap are better than "no advice"
            # The closest documents stay one tap away, in case the question was about the bank after all.
            meant = {i for s in trace.steps for i in s.get("picked", ())}  # chosen by meaning, not for sharing a word
            session.offered = tuple(o for o in session.offered if o.doc_id in meant)[:2] if advice.kind is ReplyKind.CHAT else ()
            advice.options = (*_choices(session.offered), *advice.options)
            return advice
        if (gives_way and ruled.kind is ReplyKind.UNSURE and self._checks_answer(session) and not talking
                and not self._talker.works_out(text) and any(s.get("picked") for s in trace.steps)):
            return ruled  # with the check on, a message that a bank document is near never gets the model's own words
        if gives_way and any(s["step"] == "memory" and s.get("found") == "nothing" for s in trace.steps):
            # It asks for something from this chat that nobody said. The chat model made up a name here.
            return Reply(ReplyKind.CHAT, replies.NOT_TOLD)
        return self._talk(session, text, ruled, trace) if gives_way else ruled

    def _checks_answer(self, session: Session) -> bool:
        return bool(self._grader) and (self._grader.checks_answer if session.check_answer is None else session.check_answer)

    def _model_asked(self, session: Session) -> bool:
        """A short message now is an answer for the model. With memory only an open request counts: after "hello, how can
        I help?" the next message is a new one, and a follow-up is read with the conversation instead."""
        return session.open_request if self._reader else session.talking

    def _about_service(self, text: str, trace: Trace) -> bool:
        if not self._grader or not self._talker or self._talker.works_out(text):
            return False
        if asked := next((s for s in trace.steps if s["step"] == "about"), None):  # once for each message
            return asked["found"] == "a question about the bank"
        if any(s["step"] == "tells something" and s["found"] == "worry" for s in trace.steps):
            return False
        with trace.step("about") as d:
            try:
                service = self._grader.about_service(text)
            except (OSError, RuntimeError, KeyError, ValueError):
                service = False
            d["found"] = "a question about the bank" if service else "something else"
        return service

    @staticmethod
    def _fitting(trace: Trace) -> bool:
        """Grader A found a bank document that fits, so its title is offered rather than general advice."""
        return any(s.get("fits", 0) >= FITS for s in trace.steps)

    def _talk(self, session: Session, text: str, ruled: Reply, trace: Trace, open_request: bool = False) -> Reply:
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
        if not said.card and CLAIMS.search(said.text):
            d["check"] = "said that it is a person"
            return Reply(ReplyKind.CHAT, self.who, options=self.start)
        session.talking, session.offered = True, ()
        paying = open_request or any(s.get("route") in (Route.TRANSFER.value, Route.BILL.value) for s in trace.steps)
        session.card_shown = bool(said.card)
        session.open_request = bool(said.card) or paying and bool(WAITS.search(said.text)) and not OVER.search(said.text)
        if said.card and "ካርድ" in said.card.service:  # the model says the card is being blocked, which is not true
            return self._later(session, text, Route.CARD, trace)
        if said.card:
            return Reply(ReplyKind.PREPARED, f"{said.text} {replies.NOTHING_SENT}", card=said.card, options=(replies.CANCEL,))
        return Reply(ReplyKind.CHAT, said.text)

    def _advice(self, session: Session, text: str, trace: Trace) -> Reply | None:
        if (asked := next((s for s in trace.steps if s["step"] == "advice"), None)):  # once for each message, and it had none
            return Reply(ReplyKind.UNSURE, replies.NO_ADVICE, options=(replies.SPECIALIST,)) if "result" not in asked else None
        with trace.step("advice") as d:
            try:
                found = self._adviser.advise(text, session.grade_advice)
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
                return Reply(ReplyKind.UNSURE, replies.NOT_UNDERSTOOD, options=self.start)
            if len(text) > MAX_CHARS:
                d["found"] = "too long"
                return Reply(ReplyKind.REFUSED, replies.TOO_LONG)
            if balances.writes_secret(text):
                d["found"] = "secret in chat"
                return Reply(ReplyKind.REFUSED, replies.PIN_IN_CHAT)
            if scams.story(text):
                d["found"] = "may be a scam"
                session.task, session.offered, session.last_route = None, (), Route.CARD  # like a lost card, the fixed words stay
                return Reply(ReplyKind.HANDOFF, replies.MAYBE_FRAUD, options=(replies.SPECIALIST,))
            d["found"] = "nothing"
            tapped = next((doc for doc in session.offered if fold(doc.title) == fold(text)), None)
            session.offered = ()
        if session.task and (step := self._continue_task(session, text, trace)):
            return step
        if session.closed and session.finished and not session.task:  # "that number was wrong", right after the last yes
            session.task = session.finished
            if step := self._corrects(session, text, trace):
                return step
            session.task = None
        session.finished = None
        if self._reader and session.open_request:
            # The model once took "leave it" for a name, and then said that the airtime was sent. So it never sees these.
            if STOP.search(text) or _dont(text):
                return Reply(ReplyKind.CHAT, replies.CANCELLED, options=self.start)
            if session.card_shown and BARE_YES.fullmatch(text):
                return Reply(ReplyKind.CHAT, replies.CONFIRMED)
        if tapped:
            session.last_route = Route.QUESTION
            return self._answer(text, tapped, trace)
        if self.names and (said := self.names.explain(text)):
            session.last_route = Route.QUESTION
            return Reply(ReplyKind.CHAT, said, options=self.start)
        if self._talker and WHO.search(text) and len(tokens(text)) <= 9 and not _orders(text):  # the model said that it can open an account
            session.last_route = None
            return Reply(ReplyKind.CHAT, self.who, options=self.start)

        if self._grader and (named := self._grader.named(text)):
            session.last_route = Route.QUESTION
            return self._answer(text, named, trace)

        with trace.step("router") as d:
            routing = self._router.route(text)
            route, sure = routing.route, routing.confidence >= ROUTE_CONFIDENCE
            d.update(route=route.value, confidence=round(routing.confidence, 3))
            if self._reader and (route in (Route.TRANSFER, Route.BILL) or not sure and _orders(text)) and TOLD.search(text):
                d["found"] = "someone else told the customer to pay"
                session.last_route = Route.CARD  # like a lost card, the fixed words stay
                return Reply(ReplyKind.HANDOFF, replies.MAYBE_FRAUD, options=(replies.SPECIALIST,))
            if self._reader and _dont(text) and not ASKS.search(text):
                d["found"] = "told not to send"  # whatever the router made of it
                session.last_route = None
                return Reply(ReplyKind.CHAT, replies.CANCELLED, options=self.start)
            if self._reader and route in (Route.TRANSFER, Route.BILL) and DONE.search(text):
                sure, route, d["found"] = False, Route.OTHER, "already sent"  # news about the past, not an order
            if (route in (Route.BALANCE, Route.SPENDING, Route.BILL) and WORRY.search(text)
                    and not ACCOUNT.search(text) and not ORDER.search(text)):
                sure, route, d["found"] = False, Route.OTHER, "a worry, not a request"
            if self._reader and session.open_request and NEW_ORDER.search(text):
                session.open_request, d["found"] = False, "a new order"
            if self._answers(session, text, route, sure):
                d["follow_up"] = "an answer for the open request"
                return Reply(ReplyKind.UNSURE, replies.NOT_UNDERSTOOD, options=self.start)
            if self._continues_balance(session, text, route, sure):
                route, sure, d["follow_up"] = Route.BALANCE, True, True
        if self.names and self.names.about_product(text) and (not _orders(text) or not PAYS.search(text)) and not (sure and route in (Route.CARD, Route.HUMAN)):
            session.last_route = Route.QUESTION
            return self._about_product(session, text, trace)
        goes_on = self._goes_on(session, text)
        if (goes_on or self._asks_to_explain(text, route, sure, trace)) and (
                said := (not goes_on and self._one_page(session, text, trace)) or self._explain(session, text, trace)):
            session.last_route = Route.QUESTION
            return said
        airtime = self._reader and AIRTIME.search(text) and not ASKS.search(text) and not DONE.search(text)
        if airtime:
            route, sure, d["found"] = Route.BILL, True, "airtime"
        elif self._reader and MY_NAME.fullmatch(text):
            # Written here, because the model misspells names it does not know.
            d["found"] = "a name"
            name = NAMED.sub("", text).strip(" ።.!፣,")
            return Reply(ReplyKind.CHAT, replies.NICE_TO_MEET.format(name=name))
        elif self._reader and THANKS_OR_BYE.fullmatch(text):
            route, sure, d["found"] = Route.GREETING, True, "thanks or goodbye"
        unclear = ((not sure or route is Route.OTHER and len(tokens(text)) <= SHORT)
                   and (len(tokens(text)) < COMPLETE or _orders(text)) and not WHAT_TO_DO.search(text))
        if (self._reader and not self._model_asked(session) and memory.may_tell(text) and not ORDER.search(text) and not TOLD.search(text)
                and not DONE.search(text) and not (sure and route in (Route.BALANCE, Route.CARD, Route.HUMAN, Route.GREETING))):
            kind = "tells" if memory.corrects(text, self._told(session)) else self._kind(text, trace)
            if kind == "tells":
                session.last_route = None
                return Reply(ReplyKind.CHAT, replies.NOTED, options=self.start)
            if (kind == "worry" and self._adviser and not (sure and route in (Route.TRANSFER, Route.BILL))
                    and (advice := self._advice(session, text, trace)) and advice.kind is ReplyKind.CHAT):
                session.last_route = None  # the advice comes before the documents: a page that shares a word is no help
                return advice
            unclear = unclear and kind != "worry"  # understood, so no word was cut off
        if (self._reader and unclear and not any(p.search(text) for p in (DONE, TOLD, ASKS)) and not self._model_asked(session)
                and (guess := self._guess(text, trace))):
            route, sure = guess, True

        previous, session.last_route = session.last_route, route if sure else None
        if sure and route is Route.BALANCE:
            return self._balance(session, text, trace)
        if sure and self._grader and route in (Route.TRANSFER, Route.BILL) and not _orders(text) and not self._model_asked(session):
            found, near = self._second_look(session, text, self._retriever.search(text, 3), trace)
            if found:  # "can I pay for electricity here?" is a question, not a payment
                session.last_route = Route.QUESTION
                return self._answer_or_not_found(session, text, found, trace)
            if near:
                session.offered = near
                return Reply(ReplyKind.UNSURE, replies.NOT_SURE, options=(*_choices(near), replies.SPECIALIST))
        if (self._reader and not airtime and not DONE.search(text) and route in (Route.TRANSFER, Route.BILL) and (sure or _orders(text)) and not session.open_request
                and (step := self._start_task(session, text, trace))):
            return step
        if sure and route in replies.LATER:
            return self._later(session, text, route, trace)
        if sure and route is Route.HUMAN:
            return Reply(ReplyKind.HANDOFF, replies.HANDOFF)
        if sure and route is Route.GREETING:
            return Reply(ReplyKind.GREETING, replies.GREETING, options=self.start)

        # Questions, and anything unclear: a document may still answer it, and reading one is harmless.
        found = self._question(session, text, trace)
        if found.kind is ReplyKind.ANSWER:
            session.last_route = Route.QUESTION
            return found
        if (sure and route is Route.OTHER and not (self._grades(session) and found.text == replies.NOT_SURE)
                and not self._about_service(text, trace)):
            return Reply(ReplyKind.UNSURE, replies.OFF_TOPIC, options=self.start)
        if not sure and routing.route is Route.BALANCE:
            session.last_route = previous
            return Reply(ReplyKind.UNSURE, replies.NOT_UNDERSTOOD, options=self.start)
        return found

    @staticmethod
    def _answers(session: Session, text: str, route: Route, sure: bool) -> bool:
        """"በዚሁ ባንክ ሂሳብ" after "which bank?": it names an account, but it is no balance request."""
        return (session.open_request and not NEW_REQUEST.search(text)
                and not (sure and route in (Route.CARD, Route.HUMAN)))

    @staticmethod
    def _continues_balance(session: Session, text: str, route: Route, sure: bool) -> bool:
        """"የቁጠባውስ?" right after a balance: a short message that only names an account."""
        return (session.last_route is Route.BALANCE and len(tokens(text)) <= 3
                and not (sure and route in (*replies.LATER, Route.HUMAN))
                and balances.account_kind(text) is not None
                and not any(w in fold(text) for w in balances.NOT_FOLLOW_UP))

    def _told(self, session: Session) -> list[str]:
        return self._talker.told(session.session_id) if self._talker else []

    def _kind(self, text: str, trace: Trace) -> str:
        """Whether a sentence about the customer's own life only tells something, is a worry about money, or wants something."""
        with trace.step("tells something") as d:
            try:
                d["found"] = self._reader.kind(text)
            except (OSError, RuntimeError, KeyError, ValueError):
                d["found"] = "failed"
        return d["found"]

    def _guess(self, text: str, trace: Trace) -> Route | None:
        """What a message with a cut-off or misheard word asks for. It only picks the path: names and amounts are always
        read from the customer's own words, and the graph asks for whatever is missing."""
        with trace.step("cut off or misheard") as d:
            try:
                route, sure = self._reader.guess(text)
            except (OSError, RuntimeError, KeyError, ValueError):
                d["guess"] = "failed"
                return None
            d["guess"] = f"{route.value} {sure:.2f}" if route else "nothing"
        if self.expert and any(route is r and not words.search(text) for r, words in ((Route.HUMAN, STAFF), (Route.BALANCE, MONEY_WORD), (Route.CARD, LOST))):
            return None  # "help", "I have a question", "a limit on my card": to be talked about, not sent away
        return route if route and sure >= GUESS_CONFIDENCE else None

    # ---------- the expert on the knowledge base ----------

    def _goes_on(self, session: Session, text: str) -> bool:
        """After an explanation: "the second one", "and to another bank?", "tell me more"."""
        return bool(self.expert and session.explaining and not session.task and not session.open_request
                    and (len(tokens(text)) <= 4 or REFERS.search(text)) and not _commands(text) and not OWN_MONEY.search(text)
                    and not any(p.search(text) for p in (LOST, AIRTIME, TOLD, WHO, WORRY)) and not MY_NAME.fullmatch(text) and not THANKS_OR_BYE.fullmatch(text))

    def _is_sum(self, text: str) -> bool:
        return bool(SUM_WORDS.search(text) and self._talker and self._talker.works_out(text))

    def _asks_to_explain(self, text: str, route: Route, sure: bool, trace: Trace) -> bool:
        """"Tell me about loans" or "what is an overdraft?", whichever service the router hears in it."""
        return bool(self.expert and (EXPLAIN.search(text) or TOPIC.search(text)) and not self._is_sum(text) and not _commands(text) and not OWN_MONEY.search(text)
                    and not any(p.search(text) for p in (LOST, TOLD, DONE, WORRY))
                    and not (sure and route in (Route.HUMAN, Route.GREETING))
                    and (TOPIC.search(text) and not SAVING.search(text) or self._about_service(text, trace)))

    def _holds_answer(self, text: str, document: Document) -> bool:
        try:
            return self._grader is None or self._grader.answers(text, document)
        except (OSError, RuntimeError, KeyError, ValueError):
            return False

    def _one_page(self, session: Session, text: str, trace: Trace) -> Reply | None:
        """A question that one page clearly answers gets that page: at once, with every step and limit, and often recorded.
        "Tell me about ..." and "what can the app do?" are for the expert."""
        if not self._grader or TOPIC.search(text) or balances.writes_secret(text) or self._is_sum(text):
            return None
        found, _ = self._second_look(session, text, self._retriever.search(text, 3), trace)
        if not found or not self._holds_answer(text, found):
            return None
        return self._answer(text, found, trace)

    def _explain(self, session: Session, text: str, trace: Trace) -> Reply | None:
        """The model's own words about the bank's documents. If they do not hold, the document itself is quoted instead."""
        if self._is_sum(text):  # a sum, for the talker's own code
            return None
        if not self.expert or balances.writes_secret(text) or any(s["step"] == "explain" for s in trace.steps):  # once for each message
            return None
        with trace.step("explain") as d:
            try:
                said = self.expert.explain(session.session_id, text)
            except (OSError, RuntimeError, KeyError, ValueError):
                said = None
            if said is None or not said.holds and not said.pages:
                d["found"], d["check"] = "nothing", said.check if said else "no answer"
                return None
            d.update(found="explained" if said.holds else "quoted instead", pages=[p.doc_id for p in said.pages], check=said.check)
            fits = said.holds or self._holds_answer(text, said.pages[0])
            if not fits:
                d["found"] = "nothing"
                return None
        session.offered = said.pages[:3]
        if not said.holds:
            session.offered = said.pages[1:3]
            return Reply(ReplyKind.ANSWER, said.pages[0].text, source=said.pages[0], options=_choices(session.offered))
        if not said.pages:
            return Reply(ReplyKind.CHAT, said.text)
        left_out = len(said.pages) == 1 and numbers(said.pages[0].text) - numbers(said.text)  # a limit or a fee
        return Reply(ReplyKind.ANSWER, f"{said.text} {replies.MORE_ON_PAGE}" if left_out else said.text, source=said.pages[0],
                     options=_choices(session.offered))

    # ---------- transfers and bills: the graph in flows.py ----------

    def _start_task(self, session: Session, text: str, trace: Trace) -> Reply | None:
        bare = BARE_TRANSFER.fullmatch(text.strip(" ።.!"))
        reading = flows.Reading("transfer", whole=True) if bare else self._read(text, None, trace)
        if reading is None or reading.kind is None:
            return None
        session.task = flows.Task(reading.kind, said=[hide(text)])
        return self._step(session, reading.details, trace, unclear=reading.unclear)

    def _corrects(self, session: Session, text: str, trace: Trace) -> Reply | None:
        name = next((name for name, words in CORRECTS if words.search(text)), None)
        task = session.task
        if name not in task.details or re.search(r"\d", text) or SAID_AMOUNT.search(text) or spells_number(text):
            return None  # the new value is already in the message, so it is read like any other
        for gone in {"number": ("number", "spelled"), "way": ("way", "bank", "wallet", "number", "spelled")}.get(name, (name,)):
            task.details.pop(gone, None)
        return self._step(session, {}, trace)

    def _continue_task(self, session: Session, text: str, trace: Trace) -> Reply | None:
        """The open task sees a message before the router does. None: the message is about something else."""
        task = session.task
        if STOP.search(text) or _dont(text):
            session.task = None
            with trace.step("task", kind=task.kind, asked="cancelled"):
                return Reply(ReplyKind.CHAT, replies.CANCELLED, options=self.start)
        if corrected := self._corrects(session, text, trace):
            return corrected
        if text == replies.RESUME.say:
            return self._step(session, {}, trace)
        if task.asked == flows.REVIEW and not task.paused and YES.fullmatch(text.strip(" ።.!")):
            session.task, session.finished = None, task
            with trace.step("task", kind=task.kind, asked="confirmed, nothing sent"):
                return Reply(ReplyKind.CHAT, replies.CONFIRMED)
        if task.asked == "check" and not task.paused and (YES.fullmatch(text.strip(" ።.!")) or NO.fullmatch(text.strip(" ።.!"))):
            task.details.pop("spelled", None)  # the number that was read back is right, or it is asked for again
            if YES.fullmatch(text.strip(" ።.!")):
                task.details["sure"] = task.details["number"]
                return self._step(session, {}, trace)
            del task.details["number"]
            return self._step(session, {}, trace, unclear=flows.NUMBER)
        routing = self._router.route(text)
        sure = routing.confidence >= ROUTE_CONFIDENCE
        if NEW_REQUEST.search(text) or DONE.search(text) or sure and routing.route in (Route.CARD, Route.HUMAN):
            return None
        if "phone_said" in task.details and task.asked == "number" and YES.fullmatch(text.strip(" ።.!")):
            return self._step(session, {"way": flows.PHONE}, trace)  # "or shall I send it by phone number?"
        reading = self._read(text, task, trace)
        if reading is None:
            return None
        if (ORDER.search(text) or FOR_WHOM.fullmatch(text.strip(" ።.!"))) and not CHANGE.search(text) and reading.kind and (
                reading.kind != task.kind or task.details.get("recipient", reading.details.get("recipient")) != reading.details.get("recipient")
                or "bill" in reading.details and "bill" in task.details):
            new = "recipient" in task.details or reading.kind != task.kind
            session.task = flows.Task(reading.kind, said=[text])  # "send Sara 200" in the middle of another one
            reply = self._step(session, reading.details, trace, unclear=reading.unclear)
            reply.text = f"{replies.NEW_TRANSFER} {reply.text}" if new else reply.text  # nothing changes without a word
            return reply
        if task.paused and not reading.details and not reading.unclear:
            return None
        task.said = [*task.said, hide(text)][-4:]
        return self._step(session, reading.details, trace, bool(reading.details or reading.unclear), reading.unclear)

    def _read(self, text: str, task: flows.Task | None, trace: Trace) -> flows.Reading | None:
        with trace.step("read") as d:
            try:
                reading = self._reader.read(text, task)
            except (OSError, RuntimeError, KeyError, ValueError):
                d["result"] = "failed"
                return None
            if reading and self.names and self.names.about_product(text):  # the wallet, not a bank of that name
                kept = {k: v for k, v in reading.details.items() if k != "bank"}
                reading = replace(reading, details={**kept, "way": flows.WALLET, "wallet": self.names.product},
                                  unclear=None if reading.unclear == flows.WAY else reading.unclear)
            d["found"] = sorted(reading.details) if reading else "not for the graph"  # names of details, not their values
        return reading

    def _step(self, session: Session, details: dict[str, str], trace: Trace, caught: bool = True,
              unclear: str | None = None) -> Reply:
        task = session.task
        way = task.details.get("way")
        flows.ask_again(task, unclear)
        flows.update(task, details)
        try:
            held = self._bank.accounts(session.customer_id)
            balance = max((a.available for a in held if a.status == "active" and a.currency == "ETB"), default=None)
        except BankUnavailable:
            balance = None
        there = task.details.get("way")
        usual = self.banks.digits(task.details.get("bank") if there == flows.OTHER else None) if self.banks and there in (flows.OWN, flows.OTHER) else ()
        with trace.step("task", kind=task.kind) as d:
            reply = flows.reply(task, balance, unclear, usual)
            d["known"], d["asked"] = sorted(task.details), task.asked
            if unclear:
                d["unclear"] = unclear
        if way and (now := task.details.get("way")) and now != way:  # never changed without saying so
            reply.text = f"እሺ፣ {replies.SERVICE[now]}። {reply.text}"
        session.last_route = None
        if not caught:
            reply.text = f"{replies.NOT_CAUGHT} {reply.text}"
        return reply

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
        if self.expert and self._about_service(text, trace) and (said := self._one_page(session, text, trace) or self._explain(session, text, trace)):
            return said
        if self.expert and not any(s["step"] == "explain" for s in trace.steps):  # not about the bank, or a page after all
            if (self._grader and self._second_look(session, text, self._retriever.search(text, 3), trace)[0]
                    and (said := self._explain(session, text, trace))):
                return said
            return Reply(ReplyKind.UNSURE, replies.NO_ANSWER, options=(replies.SPECIALIST,))
        with trace.step("search") as d:
            hits = self._retriever.search(text, 3)
            d["found"] = [f"{h.document.doc_id} {h.score:.2f}" for h in hits]
        if self._grader and not (self._model_asked(session) and len(tokens(text)) <= 3):  # a short answer is for the model
            found, near = self._second_look(session, text, hits, trace)
            if found and self.expert and not self._holds_answer(text, found):
                found, near = None, (found,)  # the expert found no answer, so this page is offered and not quoted
            if found:
                return self._answer_or_not_found(session, text, found, trace)
            if near:
                session.offered = near
                return Reply(ReplyKind.UNSURE, replies.NOT_SURE, options=(*_choices(near), replies.SPECIALIST))
            return Reply(ReplyKind.UNSURE, replies.NO_ANSWER, options=(replies.SPECIALIST,))
        if not hits or hits[0].score < CHOICE_SCORE:
            return Reply(ReplyKind.UNSURE, replies.NO_ANSWER, options=(replies.SPECIALIST,))
        with trace.step("grade") as d:
            clear = len(hits) < 2 or hits[1].score <= ANSWER_MARGIN * hits[0].score
            d["verdict"] = verdict = ("too weak" if hits[0].score < ANSWER_SCORE else
                                      "answer" if clear else "two documents too close")
        if verdict != "answer":
            session.offered = tuple(h.document for h in hits)
            return Reply(ReplyKind.UNSURE, replies.NOT_SURE, options=(*_choices(session.offered), replies.SPECIALIST))
        return self._answer(text, hits[0].document, trace)

    def _about_product(self, session: Session, text: str, trace: Trace) -> Reply:
        """A product that is not the app: only documents that name it count, and only one that holds the answer is quoted."""
        with trace.step("the other product") as d:
            order = [h.document for h in self._retriever.search(text, 20)
                     if h.document in self.about_product and self.names.may_answer(h.document.title, text)]
            found = None
            if self._grader:
                try:
                    found = next((doc for doc in order[:3] if self._grader.answers(text, doc)), None)
                except (OSError, RuntimeError, KeyError, ValueError):
                    d["result"] = "failed"
            d["found"] = found.doc_id if found else "no document answers it"
        if found:
            return self._answer(text, found, trace)
        session.offered = tuple(order[:2])
        return Reply(ReplyKind.UNSURE, replies.NOTHING_ABOUT.format(name=self.names.product), options=(*_choices(session.offered), replies.SPECIALIST))

    def _grades(self, session: Session) -> bool:
        if not self._grader:
            return False
        return self._grader.grades if session.grade_documents is None else session.grade_documents

    def _second_look(self, session: Session, text: str, hits: list[Hit], trace: Trace,
                     prefer: Document | None = None) -> tuple[Document | None, tuple[Document, ...]]:
        """The document to quote, or the ones worth offering.

        Quoted only when the word search and the model agree on it and grader A, if it is on, says that it fits.
        """
        graded = self._grades(session)
        others = () if WALLETS.search(text) or not self.names or self.names.about_product(text) else self.about_product
        hits = [h for h in hits if h.document not in others]  # a question about the app never gets the other product's page
        with trace.step("grader A" if graded else "search by meaning") as d:
            try:
                picked = [doc for doc in self._grader.find(text) if doc not in others][:2]
                fit = self._grader.fits(text, picked[0]) if picked and graded else 0.0
            except (OSError, RuntimeError, KeyError, ValueError):
                d["result"] = "failed"
                picked, fit = [], 0.0
            d["picked"] = [p.doc_id for p in picked]
            if graded:
                d["fits"] = round(fit, 2)
            fitting = bool(picked) and (fit >= FITS or not graded)
            if prefer in picked:  # how to block a card comes before how to replace it
                d["verdict"] = "answer"
                return prefer, ()
            by_words = [h.document for h in hits if h.score >= CHOICE_SCORE]
            if fitting and picked[0] in [h.document for h in hits]:
                d["verdict"] = "answer"
                return picked[0], ()
            near = tuple(dict.fromkeys((*(picked if fitting else ()), *by_words)))[:4] if fit >= UNRELATED or not graded else ()
            d["verdict"] = "offer" if near else "nothing fits"
            return None, near

    def _answer_or_not_found(self, session: Session, text: str, document: Document, trace: Trace) -> Reply:
        """With this check on, a document is quoted only if the model finds the answer in it. The bank's own words are shown."""
        if self._checks_answer(session):
            with trace.step("answer or not found") as d:
                try:
                    found = self._grader.answers(text, document)
                    d["found"] = "the answer is in the document" if found else "not in the document"
                except (OSError, RuntimeError, KeyError, ValueError):
                    found, d["found"] = True, "failed, so the document is quoted"
            if not found:
                session.offered = (document,)
                return Reply(ReplyKind.UNSURE, replies.NO_ANSWER, options=(*_choices(session.offered), replies.SPECIALIST))
        return self._answer(text, document, trace)

    def _answer(self, text: str, document: Document, trace: Trace) -> Reply:
        with trace.step("write and check") as d:
            answer = self._writer.write(text, document)
            invented = numbers(answer) - numbers(document.text)
            d["numbers_not_in_document"] = sorted(invented)
        if invented:
            answer = document.text  # fall back to the bank's own words
        return Reply(ReplyKind.ANSWER, answer, source=document)

    def _later(self, session: Session, text: str, route: Route, trace: Trace) -> Reply:
        help_ = self.lost_card if route is Route.CARD else None
        if self._grader and route in (Route.CARD, Route.SPENDING):
            found, _ = self._second_look(session, text, self._retriever.search(text, 3), trace, prefer=help_)
            help_ = found or help_
        if help_ and route is Route.CARD:  # always starts by saying that the card is not blocked
            return Reply(ReplyKind.LATER, f"{replies.LATER[route]} {help_.text}", source=help_)
        if help_:
            return Reply(ReplyKind.ANSWER, help_.text, source=help_)
        return Reply(ReplyKind.LATER, replies.LATER[route])


def _orders(text: str) -> bool:
    """The customer tells the assistant to pay or send, rather than asking how or whether it can be done."""
    return bool(re.search(r"\d", text) or SAID_AMOUNT.search(text) or ORDER.search(text)) and not ASKS.search(text)


def _commands(text: str) -> bool:
    """The same, but "I want to know about loans" is no order."""
    return _orders(text) and (not TOPIC.search(text) or bool(PAY.search(text)))


def _dont(text: str) -> bool:
    return bool(DONT.search(text)) or heard_dont(text)


def _choices(documents: tuple[Document, ...]) -> tuple[Option, ...]:
    return tuple(Option(d.title, d.title) for d in documents)


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.:]\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", text)))


# What may be logged of a step. A new detail is not logged until it is named here, and never one with somebody's words, a name or a sum in it.
LOGGED = frozenset(("step", "ms", "want", "details", "pages", "kind", "asked", "asked_for", "again", "known", "unclear", "found", "result", "route", "guess",
                    "confidence", "verdict", "picked", "check", "follow_up", "entry_id", "grader_a", "grader_b", "used_entry_text"))


def anonymous(text: str, steps: list[dict]) -> dict:
    """What the log keeps of a message: what was decided and how long it took, never the customer's or the model's words, a name or a sum.
    ASSISTANT_AUDIT_WORDS=on keeps the masked words as well: only for tests with made-up customers."""
    if os.getenv("ASSISTANT_AUDIT_WORDS", "off").strip().lower() == "on":
        return {"text": mask(text[:MAX_CHARS]), "trace": steps}
    return {"trace": [{k: v for k, v in s.items() if k in LOGGED and not re.search(r"[ሀ-፿]", str(v))} for s in steps]}
