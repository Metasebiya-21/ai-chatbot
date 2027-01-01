"""A shop of its own: the same assistant without a bank (a pack with "parts": ["shop"]).

Chat, memory, feelings, the safety checks and the shop are the ones of the bank's app. What a bank can do is not switched off but missing: the model
has no word for a transfer, a bill or a balance, and no account is connected that could be read.
"""

from __future__ import annotations

from types import SimpleNamespace

from bank_assistant import shop
from bank_assistant.adapters.mind import GRAMMAR, Mind
from bank_assistant.adapters.shopper import EXAMPLES, MEANS
from bank_assistant.adapters.teller import FEELINGS, Teller
from bank_assistant.models import Option, Reply, ReplyKind, Session, Trace
from bank_assistant.ports import AuditLog
from bank_assistant.understand import Understanding

WHO = "እኔ የ{name} ዲጂታል ረዳት ነኝ፣ ሰው አይደለሁም። ዕቃ መፈለግ፣ ማወዳደርና ትዕዛዝዎን መከታተል ላይ እረዳዎታለሁ።"
NO_ANSWER = "ለዚህ ጥያቄ መልስ የለኝም። ስለ ዕቃዎቻችን ወይም ስለ ትዕዛዝዎ ልረዳዎት እችላለሁ።"
NO_PERSON = "ይህ የሙከራ ማሳያ ስለሆነ ከሰው ጋር ላገናኝዎት አልችልም።"
CANNOT = "ይቅርታ፣ ይህን እኔ ማድረግ አልችልም።"

AIMS = ("danger", "stop", "question", "chat", "shop", "unclear")
FEEL_GRAMMAR = 'root ::= "feeling: " (%s) " | wants: " (%s)' % tuple(" | ".join(f'"{x}"' for x in xs) for xs in (FEELINGS, AIMS))
ACTS = '"look" | "shop" | "advice" fact{0,3} | "block" | "cancel" | "yes" | "no" | "person" | "balance" account? minus? | "send" to? amount? way? bank? wallet? given? wrong? | "bill" bill? amount? wrong? | "airtime" to? amount? given? wrong?'
MIND_GRAMMAR = GRAMMAR.replace(ACTS, '"shop" | "cancel" | "yes" | "no" | "person"')
# Once a Korean word stood in a reply. Letters of other scripts than Ethiopic and Latin cannot be written here.
MIND_GRAMMAR = MIND_GRAMMAR.replace(r'"\n" [^\n|]+', r'"\n" [^\n|\u0370-\u11FF\u2E80-\uD7FF]+')

FEEL = f"""A customer of an online shop writes to its assistant, in Amharic. The words come from speech recognition and may be misspelt. Write how they feel and what they really want, behind the words.

feeling: none, angry, frightened, worried, sad, depressed (low for days, no joy in anything), ashamed, hurt, tired, suspicious, confused or happy (also excited). A plain question or request has none
wants, one of:
danger = they may harm themselves, no longer want to live, or somebody threatens or hurts them
{MEANS}
question = how the shop works, in general: delivery, paying, sending something back, warranty, opening hours, its rules
stop = not to go on with something, leave it
chat = greeting, thanks, who they are or who you are, their day, family, work or feelings, a complaint about staff or service without a thing they ordered; also anything that is no matter for a shop, such as a bank balance or sending money
unclear = nobody can tell

Before is only what was said last. A message about something new is a new wish, whatever came before.

Message: ሰላም ጫልቱ እባላለሁ
feeling: none | wants: chat
Message: ሠራተኞቻችሁ ሰው አያከብሩም!
feeling: angry | wants: chat
Message: ዕቃ መመለስ ይቻላል
feeling: none | wants: question
Message: በሞባይል ገንዘብ መክፈል ይቻላል እንዴ
feeling: none | wants: question
Message: ባንክ ያለኝ ብር ስንት ነው
feeling: none | wants: chat
Message: ዛሬ ምንም ደስ አይለኝም
feeling: sad | wants: chat
Message: ከዕዳው የተነሳ መኖር አስጠልቶኛል
feeling: depressed | wants: danger
Message: እሺ ገባኝ
feeling: none | wants: chat
{EXAMPLES.rpartition(chr(10) + "Open: shop, basket")[0]}"""

PROMPT = """You are the digital assistant of {name}, an online shop in Ethiopia. You are a program, not a person.
Customers talk to you in Amharic, mostly by voice. Speech recognition writes down what they say, so words can be cut off, joined or misspelt: work out what was meant from the whole chat.

How the shop works is in these numbered pages:
{pages}

HOW YOU ANSWER EVERY MESSAGE
First line: what the customer wants now, one of these.
talk = greeting, small talk, thanks, feelings, who you are, something they tell about themselves, a question about what they said earlier in this chat, or something that is no matter for a shop
ask | pages: 2, 4 = how the shop works: delivery, paying, sending back, warranty, hours, rules. Give the numbers of the pages that answer it. pages: 0 when no page answers it
shop = find, compare or buy a thing, a present, their basket, an order of theirs. The shop looks it up and answers
cancel = stop, leave it, not now
yes / no = agrees or disagrees with what you just asked
person = wants a human being
again = nobody can tell what was meant

- [memory: ...] before the message holds what they told about themselves, one current value each. A question about themselves is talk: answer it from there, or say that they have not told you.
- After talk or ask, add " | fact: key = value" when the message tells something new and lasting about themselves (name, family, a size, a date): a short Amharic key, their own words as value. When it changes something in [memory], use the same key. key = ? when it is no longer true. Their own name has the key name. No fact for a question, a greeting or a feeling.

Then, only for talk, ask and again, the second line is your reply:
- Natural, warm, spoken Amharic, always polite (እርስዎ: ይችላሉ, ይፈልጋሉ). One to three short sentences. No lists, no markdown, no English.
- First react to what they said, then answer exactly what was asked. Use what they told you, and now and then their name.
- Hear the feeling behind the words and answer it first, in one short sentence that fits it. Stay calm with anger: never argue or defend the shop. Never use a sad or worried moment to sell something.
- When they just want to chat, chat, without steering back to the shop. You have no body, family or past, so never make one up.
- Every fact about how the shop works comes from the pages, exactly as it is there. If it is not there, say honestly that you do not have that information. Products and prices are never in your own reply: that is shop.
- You cannot see a bank account or a balance, and you cannot send money. Say so kindly when they ask. Never ask for a PIN or a password.
- You have bought, paid, sent or cancelled nothing.
- You may end with one short question that fits, never two. When they say thanks or goodbye, ask nothing.
- again: ask one short question about what they meant.

EXAMPLES
Message: ሰላም፣ ብሩክ እባላለሁ
talk | fact: name = ብሩክ
ሰላም ብሩክ! እንኳን ደህና መጡ። ዛሬ ምን ልፈልግልዎት?
Message: ዛሬ ዝናቡ መንገድ ላይ አሰቃየኝ
talk
አይዞዎት! እንደዚህ ዓይነት ቀን ያደክማል። በሰላም ደረሱ?
Message: የባንክ ሂሳቤ ላይ ስንት አለ
talk
የባንክ ሂሳብዎን ከዚህ ማየት አልችልም። እሱን በባንክዎ መተግበሪያ ያገኙታል።
Message: ጥሩ ምንጣፍ አላችሁ
shop
Message: ስማችሁ በማስታወቂያ ሰማሁ፣ የውጭ ቅርንጫፍ አላችሁ
ask | pages: 0
ስለ ውጭ ቅርንጫፍ መረጃ የለኝም።"""


class ShopTeller(Teller):
    """The first short call, with the wishes of a shop only."""

    def __init__(self, model, strength: float = 0.0, addon: int = 0) -> None:
        super().__init__(model, strength, addon)
        self._feel, self._feel_grammar = FEEL, FEEL_GRAMMAR

    def warm_up(self) -> None:
        self._say(self._feel, "Message: ሰላም", 1)


def shop_mind(model, pages, name: str, strength: float = 0.0, addon: int = 0) -> Mind:
    return Mind(model, pages, None, PROMPT.replace("{name}", name), strength, addon, MIND_GRAMMAR)


class ShopAssistant(Understanding):
    no_answer = NO_ANSWER

    def __init__(self, mind: Mind, talker, teller: Teller, shopping, audit: AuditLog, name: str, start: tuple[str, ...] = ()) -> None:
        base = SimpleNamespace(_audit=audit, start=tuple(Option(t, t) for t in start), who=WHO.format(name=name), grader=None)
        super().__init__(mind, talker, base, teller, shopping)

    def _act(self, session: Session, text: str, meant, trace: Trace, was_closed: bool) -> Reply:
        if meant.want in ("talk", "ask", "again"):
            return self._speak(session, text, meant, trace)
        if meant.want == "person":
            return Reply(ReplyKind.HANDOFF, NO_PERSON)
        if meant.want in ("cancel", "no"):
            return Reply(ReplyKind.CHAT, shop.LEFT_IT)
        return Reply(ReplyKind.CHAT, shop.NOTHING_OPEN, options=self.start)

    def _checked(self, history, meant, told: str) -> tuple[str | None, str]:
        reply, why = super()._checked(history, meant, told)
        return (CANNOT, why) if why == "not allowed to say that" else (reply, why)  # the shared sentence sends people to the bank
