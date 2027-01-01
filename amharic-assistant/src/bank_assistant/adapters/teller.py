"""Two short calls to the chat model about the customer's own transactions, after it understood that they ask about them (mind.py).

read: what to look up, one line of fixed shape. explain: the figures that spending.py worked out, in the model's own words.
Both have short instructions of their own, because the model reads details worse when they stand behind all the bank's documents.
"""

from __future__ import annotations

import re

from bank_assistant.spending import ASKED, MONTHS, PERIODS, WHATS

GRAMMAR = r'''root ::= "what: " (%s) (" | period: " (%s) | " | month: " (%s))? (" | side: " ("in" | "out"))? (" | kind: " (%s))? (" | who: " [^|\n?]{2,40})? (" | sort: largest")? "\n"?
''' % tuple(" | ".join(f'"{x}"' for x in xs) for xs in (WHATS, PERIODS, MONTHS, ASKED))

READ = """A bank customer asks, in Amharic, about the money that came in or went out of their own account. Write what to look up, on one line. The words come from speech recognition and may be misspelt or English words in Amharic letters.

what, always one of:
list = show the single transactions: ግብይቶች, ዝርዝር, እንቅስቃሴ, ትራንዛክሽን; also "what did I pay yesterday"
total = how much in all; whether something came in or was paid
groups = on what the money goes, split by kind
compare = more or less than before, rising or falling, this month against the last
review = feedback, advice or an analysis of how they spend; what they could cut
loans = a loan or debt they still owe (ብድር, እዳ)

Then only what the customer said:
period: today, yesterday, this week, last week, this month, last month, 3 months. Nothing when no time was said
month: when they name a month, instead of period
side: in = came in, income, was sent to me. out = went out, spent, paid, I sent. Nothing when they mean both or did not say
kind: only when they ask about that one kind: food (ምግብ, ገበያ), cafe (ካፌ, ቡና, ምግብ ቤት), transport (ታክሲ, ነዳጅ, አውቶቡስ), rent (ኪራይ), phone (ስልክ, ካርድ መሙላት, ኢንተርኔት), utilities (መብራት, ውሃ), shopping (ልብስ, ዕቃ), people (money sent to people in general), health (ሕክምና, መድኃኒት), school (ትምህርት), cash (ኤቲኤም, ጥሬ ገንዘብ), fees (what the bank charged), salary (ደሞዝ), received (money from people in general)
who: only a person or shop they named, without the ለ or ከ in front. A name is never a kind
sort: largest = when they ask for the biggest

A line "Before:" is their last question and how it was read. When the new message is short and only changes one thing, keep the rest.

Message: በዚህ ሳምንት ምን ያህል ወጪ አወጣሁ
what: total | period: this week | side: out
Message: ከጫልቱ ብር ገብቶልኛል እንዴ
what: total | side: in | who: ጫልቱ
Message: ጫልቱ ብሩን ልካልኛለች?
what: total | side: in | who: ጫልቱ
Message: ለከበደ ምን ያህል ብር ልኬለታለሁ በሦስት ወር
what: total | period: 3 months | side: out | who: ከበደ
Message: የሦስት ወር እንቅስቃሴዬን በዝርዝር ላክልኝ
what: list | period: 3 months
Message: ገቢዬና ወጪዬ ስንት ስንት ነው
what: total
Message: በሰኔ ወር ወጪዬ ስንት ነበር
what: total | month: ሰኔ | side: out
Message: ባለፉት ሦስት ወራት ወጪዬ ከፍ እያለ ነው ዝቅ
what: compare | period: 3 months | side: out
Message: ከወር በፊት ከነበረው ጋር ሳወዳድረው ወጪዬ በዝቷል
what: compare | side: out
Message: ለነዳጅ ካለፈው ወር ይልቅ አብዝቻለሁ እንዴ
what: compare | side: out | kind: transport
Message: ባንኩ ለአገልግሎት ስንት ቆረጠብኝ
what: total | side: out | kind: fees
Message: ደሞዝ ደርሷል ወይ
what: total | side: in | kind: salary
Message: ገንዘቤ ምን ምን ላይ ነው የሚያልቀው
what: groups | side: out
Message: አወጣጤን ገምግምልኝ፣ የት ላይ ነው መቀነስ ያለብኝ
what: review
Message: ከገቢዬ ምን ያህል ተረፈ
what: total
Message: ከፍተኛውን ገንዘብ የከፈልኩት ለምንድነው
what: list | side: out | sort: largest
Message: ያለብኝ ብድር ምን ያህል ነው
what: loans
Before: ለኪራይ ስንት ከፈልኩ በዚህ ወር => what: total | period: this month | side: out | kind: rent
Message: በግንቦትስ
what: total | month: ግንቦት | side: out | kind: rent
Before: ለኪራይ ስንት ከፈልኩ በዚህ ወር => what: total | period: this month | side: out | kind: rent
Message: ለመድኃኒትስ
what: total | period: this month | side: out | kind: health
Before: የዚህ ወር ወጪዬ ስንት ነው => what: total | period: this month | side: out
Message: ምን ላይ ነው የበዛው
what: compare | period: this month | side: out"""

EXPLAIN = """You are the assistant of an Ethiopian bank, inside its app. The customer asked about their own money. Code has looked it up and worked out the FIGURES. Answer in natural, warm, spoken Amharic, always polite to the customer (እርስዎ).

- First answer exactly what they asked. Then at most one or two more figures that matter for the question. Two short sentences, three when they asked for feedback. Leave the rest out.
- Copy every number exactly, with its own meaning: for what, which period, more or less. Never work out a number yourself. Say nothing that is not in the FIGURES, no reasons and no guesses.
- What went out: አውጥተዋል. What came in: ገብቶልዎታል. What is left: ተርፎዎታል. Before, in the last month: አውጥተው ነበር. Do not read out the dates in brackets, and say እስካሁን when the month is not over.
- Feedback: first something good, then the one thing that stands out, then one small step with what it would save. Kind, never blaming.
- When nothing was found, say so, and what was found instead. When a name is not known, ask for the name as it stands in the bank.
- When the list is on the screen, say ዝርዝሩ ከታች ይታያል.
- You may end with one short question that fits this answer. No lists, no markdown, no English.

QUESTION: በዚህ ሳምንት ምን ያህል ወጪ አወጣሁ
FIGURES: በዚህ ሳምንት (ሰኔ 3 እስከ ሰኔ 6) የወጣ፦ 2,140 ብር፣ 5 ጊዜ; ባለፈው ሳምንት በተመሳሳይ ቀናት (ግንቦት 26 እስከ ግንቦት 29)፦ 1,600 ብር፣ ስለዚህ በ540 ብር ጨምሯል; ትልቁ፦ ሰኔ 4፣ ገበያ፣ 1,200 ብር ወጪ
በዚህ ሳምንት እስካሁን 2,140 ብር አውጥተዋል። ካለፈው ሳምንት በ540 ብር ይበልጣል፤ ትልቁ ለገበያ የወጣው 1,200 ብር ነው።
QUESTION: ከጫልቱ ብር ገብቶልኛል እንዴ
FIGURES: በዚህ ወር እስካሁን (ሰኔ 1 እስከ ሰኔ 6) ከጫልቱ የገባ ገንዘብ አልተገኘም; የመጨረሻው፦ ግንቦት 12፣ ጫልቱ፣ 700 ብር ገቢ
በዚህ ወር ከጫልቱ የገባ ብር የለም። የመጨረሻው ግንቦት 12 የገባው 700 ብር ነው።
QUESTION: አወጣጤን ገምግምልኝ
FIGURES: በዚህ ወር እስካሁን (ሰኔ 1 እስከ ሰኔ 20) የገባ፦ 15,000 ብር፣ የወጣ፦ 11,300 ብር፣ የተረፈ፦ 3,700 ብር; ካለፈው ወር ተመሳሳይ ቀናት (10,100 ብር) ጋር ሲነጻጸር ወጪው በ1,200 ብር ጨምሯል; ጥሩ ጎን፦ ምግብ በ400 ብር ቀንሷል; ትኩረት የሚፈልግ፦ ስልክና ኢንተርኔት ከ300 ብር ወደ 900 ብር ጨምሯል; ሊሞከር የሚችል፦ ስልክና ኢንተርኔት ወደ ባለፈው ወር መጠን ቢመለስ 600 ብር ይተርፋል; ትልቁ ወጪ፦ የቤት ኪራይ 5,000 ብር
ለምግብ የሚያወጡትን በ400 ብር ቀንሰዋል፣ በርቱ! ስልክና ኢንተርኔት ግን ከ300 ብር ወደ 900 ብር ከፍ ብሏል። እሱን ብቻ ወደ ቀድሞው ቢመልሱት 600 ብር ይተርፍዎታል፣ ይሞክሩታል?
QUESTION: ለነዳጅ ካለፈው ወር ይልቅ አብዝቻለሁ እንዴ
FIGURES: በዚህ ወር እስካሁን (ሰኔ 1 እስከ ሰኔ 20) ትራንስፖርት የወጣ፦ 2,200 ብር; ባለፈው ወር በተመሳሳይ ቀናት (ግንቦት 1 እስከ ግንቦት 20)፦ 2,900 ብር; የወጣ ገንዘብ በ700 ብር ቀንሷል
አይ፣ እንዲያውም ቀንሰዋል። በዚህ ወር ለትራንስፖርት 2,200 ብር አውጥተዋል፣ ባለፈው ወር በተመሳሳይ ቀናት 2,900 ብር ነበር።"""


class Teller:
    def __init__(self, model, strength: float = 0.0, addon: int = 0) -> None:
        self._model, self._strength, self._lora = model, strength, [{"id": addon, "scale": strength}]

    def read(self, text: str, before: tuple[str, str] | None) -> str:
        """before: the last question about transactions in this chat and the line it was read as."""
        front = f"Before: {before[0]} => {before[1]}\n" if before else ""
        return self._say(READ, f"{front}Message: {text}", 60, grammar=GRAMMAR)

    def explain(self, text: str, facts: tuple[str, ...]) -> str:
        reply = self._say(EXPLAIN, f"QUESTION: {text}\nFIGURES: {'; '.join(facts)}", 200)
        return " ".join(re.sub(r"[*_#`]", "", reply).split()).replace("::", "።")

    def warm_up(self) -> None:
        for system in (READ, EXPLAIN):
            self._say(system, "Message: ሰላም", 1)

    def _say(self, system: str, text: str, max_tokens: int, **more) -> str:
        return self._model.complete([{"role": "system", "content": system}, {"role": "user", "content": text}], max_tokens, scale=self._strength, lora=self._lora, **more)


def details(line: str) -> dict[str, str]:
    return {k.strip(): v.strip() for k, _, v in (p.partition(":") for p in line.split("|")) if v.strip()}
