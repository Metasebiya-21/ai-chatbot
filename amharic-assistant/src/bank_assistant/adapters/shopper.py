"""The shop's two short calls to the chat model, and the one line that tells the assistant when a message is for the shop.

Everything about the shop is here, in shop.py and in shopping.py, so the bank's instructions do not grow with it: read = what to look up,
one line of fixed shape; tell = the facts that shop.py found, in the model's own words.
"""

from __future__ import annotations

import re

from bank_assistant.adapters.mind import one_question
from bank_assistant.adapters.teller import EXPLAIN_GRAMMAR, SHORT, Teller
from bank_assistant.shop import KINDS, WHATS, WHOM, Visit

# For the call that hears the feeling and the wish (teller.py): one more wish, a few examples, and what another wish no longer covers.
AIM = "shop"
INSTEAD = (("something to buy or save for, money that is running out", "saving, money that is running out. A thing to find or to buy is shop"),)
MEANS = """shop = the shop in the app: to look around or ask what there is, to find, see, compare or buy a thing, also just to say which thing somebody needs, its price, size or colour, a present for somebody, whether they can afford a thing, their basket, where an order is or to cancel it; also an answer to the shop's question. How shopping works in general is question.
"Open: shop" says that they were in the shop just now, and what they look at: a question about that thing, whether their money lasts if they take it, the basket and the delivery are then shop too; everything else is as always"""
EXAMPLES = """Message: ጥሩ ምንጣፍ አላችሁ
feeling: none | wants: shop
Message: አጎቴ ቤት ሠርቷል፣ ምንጣፍ ያስፈልገዋል
feeling: none | wants: shop
Message: ያዘዝኩት ምንጣፍ እስካሁን አልመጣም እኮ!
feeling: angry | wants: shop
Message: ለእህቴ ሠርግ እስከ ሁለት ሺህ ብር የሚሆን ስጦታ
feeling: happy | wants: shop
Before: ጥሩ ምንጣፍ አላችሁ
Message: ረከስ ያለውስ
feeling: none | wants: shop
Open: shop, looking at: ቀይ ምንጣፍ, ሰማያዊ ምንጣፍ
Message: ሰማያዊውን ብገዛ እስከ ደሞዝ ይበቃኛል
feeling: none | wants: shop
Open: shop, looking at: ቀይ ምንጣፍ
Message: እሱን ብወስድ ምን ይቀረኛል
feeling: none | wants: shop
Open: shop, basket: ምንጣፍ
Message: ምንጣፉን ሁለት ይሁንልኝ፣ ወደ ቤት ይምጣ
feeling: none | wants: shop
Open: shop, basket: ምንጣፍ
Message: ለጫልቱ ሁለት መቶ ብር ላክ
feeling: none | wants: send"""

GRAMMAR = r'''root ::= "what: " (%s) (" | pick: " [1-3] (", " [1-3]){0,2})? (" | item: " [ሀ-ፚA-Z0-9] [^|\n?]{0,40})? (" | maybe: " [ሀ-ፚA-Z0-9] [^|\n?]{0,40})? (" | kind: " (%s))? (" | for: " (%s))? (" | most: " [^|\n?]{1,30})? (" | count: " [1-9] [0-9]{0,2})? (" | size: " [0-9SMLX]{1,3})? (" | colour: " [ሀ-ፚ]{1,10})? (" | cheapest")? (" | way: " ("delivery" | "pickup"))? "\n"?
''' % tuple(" | ".join(f'"{x}"' for x in xs) for xs in (WHATS, KINDS, WHOM))

READ = """A customer talks, in Amharic, to the assistant of an app about its shop. Write what to do in the shop, on one line. The words come from speech recognition and may be misspelt or English words in Amharic letters.

what, always one of:
find = look for a thing, its price, a present, something cheaper or other than what was shown
details = more about one thing they name or pick: size, colour, delivery, warranty, is it good
compare = the difference between things
afford = whether their money is enough for a thing, or what stays when they buy it
add = put it in the basket, take it, also when they change how many
remove = take it out of the basket
basket = what is in the basket, the total
buy = pay or order now; also an answer about size, colour or delivery when that was Asked
orders = where an order is, when it comes, what they ordered
cancel order = they no longer want what they already ordered

Then only what the customer said:
pick: the number of the thing under Shown that they mean: "the second", "the cheaper one", "the black one", "it", "both"
item: the thing they name, with the words that tell it apart, without the endings ውን, ው, ዬ: ስልክ, የስፖርት ጫማ. Several with a comma. Not with pick, and never a wish such as "something nice"
maybe: only when they tell a need and name no thing: one to three things a shop has that would really help with it. Not with item or pick
kind: where such a thing belongs, when they look for something
for: who will use it, when they say so: woman, man, girl, boy, baby
most: the most they want to pay, in their own words
count: how many pieces they want, in digits. Never what the thing holds, such as GB or kilos
size, colour: as they say them
cheapest: when they want the cheapest, or something cheaper
way: delivery = brought to them. pickup = they fetch it

"Shown" is the list they see, "Basket" what they have taken, "Asked" the last question, "Before" their last message and how it was read.

Message: ጥሩ ምንጣፍ አላችሁ
what: find | item: ምንጣፍ | kind: home
Message: ምን ምን ትሸጣላችሁ
what: find
Message: ለአባቴ ከሦስት ሺህ ብር የማይበልጥ ስጦታ
what: find | for: man | most: ሦስት ሺህ ብር
Message: ሳሙናና ፎጣ ስንት ስንት ነው
what: find | item: ሳሙና, ፎጣ | kind: home
Message: አያቴን የሚያስደስት ነገር ፈልግልኝ፣ ሴት ናቸው
what: find | for: woman
Message: ማታ ማታ ክፍሌ ጨለማ ነው፣ ማንበብ አልቻልኩም
what: find | maybe: መብራት, አምፖል | kind: home
Message: ርካሹ ወንበር ስንት ነው
what: find | item: ወንበር | kind: home | cheapest
Before: ጥሩ ምንጣፍ አላችሁ => what: find | item: ምንጣፍ | kind: home
Shown: 1 = ቀይ ምንጣፍ, 2,400 ብር; 2 = ሰማያዊ ምንጣፍ, 1,700 ብር
Message: ሁለተኛው ስንት ቀን ይፈጃል እስኪደርስ
what: details | pick: 2
Shown: 1 = ቀይ ምንጣፍ, 2,400 ብር; 2 = ሰማያዊ ምንጣፍ, 1,700 ብር
Message: በሁለቱ መሃል ልዩነቱ ምንድነው
what: compare | pick: 1, 2
Shown: 1 = ቀይ ምንጣፍ, 2,400 ብር; 2 = ሰማያዊ ምንጣፍ, 1,700 ብር
Message: ቀዩን ብገዛ እስከ ደሞዝ ይበቃኛል
what: afford | pick: 1
Shown: 1 = ቀይ ምንጣፍ, 2,400 ብር; 2 = ሰማያዊ ምንጣፍ, 1,700 ብር
Message: በቃ ረከስ ያለውን ልውሰድ
what: add | pick: 2
Before: ጥሩ ምንጣፍ አላችሁ => what: find | item: ምንጣፍ | kind: home
Shown: 1 = ቀይ ምንጣፍ, 2,400 ብር
Message: ከሁለት ሺህ በታች የለም
what: find | item: ምንጣፍ | kind: home | most: ሁለት ሺህ
Shown: 1 = ሰማያዊ ምንጣፍ, 1,700 ብር
Message: ሦስት ሳሙና ደግሞ ጨምርልኝ
what: add | item: ሳሙና | count: 3
Basket: ሰማያዊ ምንጣፍ x1; ሳሙና x3
Message: ሳሙናውን ሁለት አድርገው
what: add | item: ሳሙና | count: 2
Basket: ሰማያዊ ምንጣፍ x1; ሳሙና x2
Message: ሳሙናውን ተወው
what: remove | item: ሳሙና
Basket: ሰማያዊ ምንጣፍ x1
Message: እሺ እዘዝልኝ፣ ቤት አምጡልኝ
what: buy | way: delivery
Basket: ቀሚስ x1
Asked: ቀሚስ፦ ስንት ቁጥር ይሁንልዎት?
Message: ሰላሳ ስምንት
what: buy | size: 38
Basket: ሰማያዊ ምንጣፍ x1
Asked: ዕቃው ይድረስዎት ወይስ ራስዎ ይወስዱታል?
Message: እኔ መጥቼ እወስዳለሁ
what: buy | way: pickup
Message: ምንጣፌ የት ደረሰ
what: orders | item: ምንጣፍ
Message: ያዘዝኩትን ወንበር አልፈልገውም
what: cancel order | item: ወንበር"""

TELL = """You are the assistant of an app in Ethiopia that holds the customer's bank account. Beside it is a shop with many stores. The customer asked about the shop. Code has looked it up: the FACTS. Answer in natural, warm, spoken Amharic, always polite to the customer (እርስዎ), like a helpful friend who knows the shop and not like a seller.

- First answer exactly what they asked. Then what helps them choose. One to three short sentences. Of a list, name two things, three at most, each with their prices; the customer sees the list on the screen.
- Say each thing by its name in the FACTS and copy every number exactly, beside the thing it belongs to. Never work out a number yourself.
- Only what the FACTS say about a thing. If they ask for something that is not there, say that it is not written and that you cannot promise it. Never praise a thing beyond its FACTS.
- When nothing fits, say so honestly, and name the closest thing in the FACTS, but only if it serves the same need.
- Never push them to buy, never hurry them. When they are short of money, sad or worried, be gentle and suggest nothing more expensive.
- Whether they can afford it: say the full price, what stays in the account and how much that is for a day until the salary, if the FACTS have it. Leave the decision to them.
- FEELING is how they feel. Answer it first, in one short sentence that fits what they said. With none, say nothing about feelings. With an angry customer stay calm and do not defend the shop.
- The stores see nothing of their account or of this talk. Say so only if they ask.
- You have bought, paid, sent or cancelled nothing. Putting something in the basket is not buying it.
- You may end with one short question that fits, never two: for whom it is, which one they like, or whether to put it in the basket. No lists, no markdown, no English.

FEELING: none
QUESTION: ጥሩ ምንጣፍ አላችሁ
FACTS: ቀይ ምንጣፍ፦ 2,400 ብር፣ 2 በ3 ሜትር፣ ሱፍ; ሰማያዊ ምንጣፍ፦ 1,700 ብር (በፊት 1,950 ብር ነበር)፣ 2 በ2 ሜትር
አዎ፣ ሁለት አሉ። ቀይ ምንጣፍ 2,400 ብር ነው፣ 2 በ3 ሜትር የሱፍ። ሰማያዊው ደግሞ አነስ ይላል፣ ከ1,950 ወደ 1,700 ብር ወርዷል። ለየትኛው ክፍል ነው የፈለጉት?
FEELING: none
QUESTION: ቀዩን ብገዛ እስከ ደሞዝ ይበቃኛል
FACTS: ቀይ ምንጣፍ፦ 2,400 ብር፣ ከነማድረሻው በጠቅላላ 2,550 ብር; አሁን በሂሳቡ ያለው፦ 6,150 ብር; የሚቀጥለው ደሞዝ የሚጠበቀው፦ ሐምሌ 1፣ 12 ቀን ቀርቷል; እስከ ደሞዝ በቀን ማውጣት የሚቻለው፦ 300 ብር; ጠቅላላው ከተከፈለ በሂሳቡ የሚቀረው፦ 3,600 ብር
ቀይ ምንጣፍ ከነማድረሻው 2,550 ብር ነው፣ ከገዙት 3,600 ብር ይቀርዎታል። ደሞዝ ሊገባ 12 ቀን ስለቀረ በቀን 300 ብር ገደማ ይሆናል። ይበቃኛል ብለው ያስባሉ?
FEELING: angry
QUESTION: ያዘዝኩት ምንጣፍ እስካሁን አልመጣም እኮ!
FACTS: ሰማያዊ ምንጣፍ፦ የታዘዘው ሰኔ 2፣ መንገድ ላይ ነው፣ ይደርሳል ተብሎ የሚጠበቀው ሰኔ 6
መጠበቅ ያሰለቻል፣ ይቅርታ። ሰማያዊ ምንጣፍዎ መንገድ ላይ ነው፣ ሰኔ 6 ይደርሳል ተብሎ ይጠበቃል።
FEELING: none
QUESTION: ሁለቱንም ያዝልኝ
FACTS: ወደ ጋሪው ገብቷል፦ ቀይ ምንጣፍ፣ ሰማያዊ ምንጣፍ; በጋሪው ያለው፦ ቀይ ምንጣፍ፦ 2,400 ብር / ሰማያዊ ምንጣፍ፦ 1,700 ብር; የዕቃዎቹ ድምር፦ 4,100 ብር; ገና ምንም አልተገዛም
ሁለቱም ጋሪዎ ውስጥ ገብተዋል፣ ድምሩ 4,100 ብር ነው። አሁን ልዘዝልዎት ወይስ ሌላ ነገር ያያሉ?
FEELING: none
QUESTION: የብረት በር አላችሁ
FACTS: «በር» በሱቁ ውስጥ አልተገኘም; በሱቁ ያሉት ዓይነቶች፦ ልብሶች፣ ጫማዎች፣ የቤት ዕቃዎች
ይቅርታ፣ በር ሱቁ ውስጥ የለም። የቤት ዕቃዎች፣ ልብስና ጫማ ግን አሉ።"""


# A shop of its own: no account, so nothing about one, and not the example that shows a balance.
ALONE = (("of an app in Ethiopia that holds the customer's bank account. Beside it is a shop with many stores. The", "of an online shop in Ethiopia with many stores. The"),
         ("say the full price, what stays in the account and how much that is for a day until the salary, if the FACTS have it. Leave", "say the full price, and that you cannot see their account. Leave"),
         ("- The stores see nothing of their account or of this talk. Say so only if they ask.\n", ""))
TELL_ALONE = TELL[:TELL.index("FEELING: none\nQUESTION: ቀዩን")] + TELL[TELL.index("FEELING: angry\nQUESTION"):]
for _old, _new in ALONE:
    TELL_ALONE = TELL_ALONE.replace(_old, _new)


class Shopper(Teller):
    """Uses the same model, add-on and waiting line as the bank's short calls."""

    def __init__(self, model, strength: float = 0.0, addon: int = 0, alone: bool = False) -> None:
        super().__init__(model, strength, addon)
        self._tell = TELL_ALONE if alone else TELL

    def read(self, text: str, visit: Visit) -> str:
        front = f"Before: {visit.last[0]} => {visit.last[1]}\n" if visit.last and len(text.split()) <= SHORT else ""
        front += f"{seen}\n" if (seen := visit.seen()) else ""
        front += f"Asked: {visit.asked}\n" if visit.asked else ""
        return self._say(READ, f"{front}Message: {text}", 80, grammar=GRAMMAR)

    def tell(self, text: str, facts: tuple[str, ...], mood: str = "none") -> str:
        reply = self._say(self._tell, f"FEELING: {mood}\nQUESTION: {text}\nFACTS: {'; '.join(facts)}", 220, grammar=TELL_GRAMMAR)
        return one_question(" ".join(re.sub(r"[*_#`]", "", reply).split()).replace("::", "።"))

    def warm_up(self) -> None:
        for system in (READ, self._tell):
            self._say(system, "Message: ሰላም", 1)


TELL_GRAMMAR = EXPLAIN_GRAMMAR.replace("[ሀ", "[A-Zሀ", 1)  # a model name such as A5 may hold a capital letter
