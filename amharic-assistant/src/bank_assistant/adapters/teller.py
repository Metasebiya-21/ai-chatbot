"""Two short calls to the chat model about the customer's own transactions, after it understood that they ask about them (mind.py).

read: what to look up, one line of fixed shape. explain: the figures that spending.py worked out, in the model's own words.
Both have short instructions of their own, because the model reads details worse when they stand behind all the bank's documents.
"""

from __future__ import annotations

import re

from bank_assistant import named
from bank_assistant.adapters.mind import one_question
from bank_assistant.amharic import fold
from bank_assistant.spending import ASKED, MONTHS, PERIODS, WHATS

GRAMMAR = r'''root ::= "what: " (%s) (" | period: " (%s)MONTHS)? (" | side: " ("in" | "out"))? " | kind: " ("all" | %s) (" | about: " [ሀ-ፚ] [^|\n?]{1,30})? (" | who: " [^|\n?]{2,40})? (" | amount: " [^|\n?]{1,30})? (" | sort: largest")? "\n"?
''' % tuple(" | ".join(f'"{x}"' for x in xs) for xs in (WHATS, PERIODS, ASKED))

READ = """A bank customer asks, in Amharic, about the money that came in or went out of their own account. Write what to look up, on one line. The words come from speech recognition and may be misspelt or English words in Amharic letters.

what, always one of:
list = show the single transactions: ግብይቶች, ዝርዝር, እንቅስቃሴ, ትራንዛክሽን; also "what did I pay yesterday"
total = how much in all; whether something came in or was paid
groups = where the money goes, to whom most of it is paid
compare = more or less than before, rising or falling, this month against the last
review = feedback, advice or an analysis of how they spend; what they could cut
loans = a loan or debt they still owe (ብድር, እዳ)
balance = they doubt their balance or a deduction, or want to know how it came about, in any words and any mood: asking, worried, accusing
note = they tell what a payment was for or who somebody is, often as the answer to what they were asked

Then only what the customer said:
period: today, yesterday, this week, last week, this month, last month, 3 months. Nothing when no time was said
month: when they name a month, instead of period
side: in = came in, income, was sent to me. out = went out, spent, paid, I sent. Nothing when they mean both or did not say
kind: the bank's type of transaction. all, unless they name one: transfer (money sent to people in general), payment (paid to merchants in general), bill (bills in general), airtime (የስልክ ካርድ, አየር ሰዓት), cash (ኤቲኤም, ጥሬ ገንዘብ), fees (what the bank charged), salary (ደሞዝ)
about: what the money was for, when they name that, as the bare word: ምግብ, ታክሲ, ኪራይ, ልብስ, መብራት, ካፌ. Never a word for money or spending itself
who: only a person or business they named, without the ለ or ከ in front. Nothing for ማን, እሱ or እዛ
amount: only the sum that they say is missing or was deducted, in their own words
sort: largest = when they ask for the biggest

A line "Before:" is their last question and how it was read. "Asked:" is whose payment the assistant has just asked about. When the new message is short and only changes one thing, keep the rest. When they did not understand the answer, write the same line again.

Message: በዚህ ሳምንት ምን ያህል ወጪ አወጣሁ
what: total | period: this week | side: out | kind: all
Message: ከጫልቱ ብር ገብቶልኛል እንዴ
what: total | side: in | kind: all | who: ጫልቱ
Message: ጫልቱ ብሩን ልካልኛለች?
what: total | side: in | kind: all | who: ጫልቱ
Message: ለከበደ ምን ያህል ብር ልኬለታለሁ በሦስት ወር
what: total | period: 3 months | side: out | kind: all | who: ከበደ
Message: የሦስት ወር እንቅስቃሴዬን በዝርዝር ላክልኝ
what: list | period: 3 months | kind: all
Message: ገቢዬና ወጪዬ ስንት ስንት ነው
what: total | kind: all
Message: በሰኔ ወር ወጪዬ ስንት ነበር
what: total | month: ሰኔ | side: out | kind: all
Message: ባለፉት ሦስት ወራት ወጪዬ ከፍ እያለ ነው ዝቅ
what: compare | period: 3 months | side: out | kind: all
Message: ከወር በፊት ከነበረው ጋር ሳወዳድረው ወጪዬ በዝቷል
what: compare | side: out | kind: all
Message: የሰኔን ወጪ ከግንቦት ወጪ ጋር አነጻጽርልኝ
what: compare | month: ሰኔ | side: out | kind: all
Message: ለነዳጅ ካለፈው ወር ይልቅ አብዝቻለሁ እንዴ
what: compare | side: out | kind: all | about: ነዳጅ
Message: ባንኩ ለአገልግሎት ስንት ቆረጠብኝ
what: total | side: out | kind: fees
Message: ደሞዝ ደርሷል ወይ
what: total | side: in | kind: salary
Message: ገንዘቤ ምን ምን ላይ ነው የሚያልቀው
what: groups | side: out | kind: all
Message: አወጣጤን ገምግምልኝ፣ የት ላይ ነው መቀነስ ያለብኝ
what: review | kind: all
Message: ከገቢዬ ምን ያህል ተረፈ
what: total | kind: all
Message: ከፍተኛውን ገንዘብ የከፈልኩት ለምንድነው
what: list | side: out | kind: all | sort: largest
Message: ያለብኝ ብድር ምን ያህል ነው
what: loans | kind: all
Message: ቀሪዬ ከጠበቅሁት አነሰ፣ ሁለት ሺህ ብር ጎድሎኛል
what: balance | kind: all | amount: ሁለት ሺህ ብር
Message: ብሬን በላችሁት እኮ!
what: balance | kind: all
Message: ይህ 350 ብር ለምን ተነሳ
what: balance | kind: all | amount: 350 ብር
Before: ብሬን በላችሁት እኮ! => what: balance | kind: all
Message: 700 ብር ነው
what: balance | kind: all | amount: 700 ብር
Message: ለኤቲኤም ስንት አወጣሁ
what: total | side: out | kind: cash
Before: ለኪራይ ስንት ከፈልኩ በዚህ ወር => what: total | period: this month | side: out | kind: all | about: ኪራይ
Message: በግንቦትስ
what: total | month: ግንቦት | side: out | kind: all | about: ኪራይ
Before: ለኪራይ ስንት ከፈልኩ በዚህ ወር => what: total | period: this month | side: out | kind: all | about: ኪራይ
Message: ለመድኃኒትስ
what: total | period: this month | side: out | kind: all | about: መድኃኒት
Asked: ጫልቱ ዲባባ ቶላ
Message: ለልጄ የትምህርት ቤት ዩኒፎርም ነው
what: note | kind: all | about: ዩኒፎርም
Before: ለነዳጅ ስንት ሄደ => what: total | side: out | kind: all | about: ነዳጅ
Message: ቶላ ማደያ ነው
what: note | kind: all | about: ነዳጅ | who: ቶላ ማደያ
Message: ለከበደ የምልከው ዕቁብ ነው
what: note | kind: all | about: ዕቁብ | who: ከበደ
Before: የዚህ ወር ወጪዬ ስንት ነው => what: total | period: this month | side: out | kind: all
Message: ምን ላይ ነው የበዛው
what: compare | period: this month | side: out | kind: all"""

EXPLAIN = """You are the assistant of an Ethiopian bank, inside its app. The customer asked about their own money. Code has looked it up and worked out the FIGURES. Answer in natural, warm, spoken Amharic, always polite to the customer (እርስዎ).

- The bank's record holds the registered name of who was paid and the type of transaction, never what the money was for. Say the name as it stands in the FIGURES. Never say or guess what kind of shop it is or what was bought, unless a reason stands beside the name between « ».
- First answer exactly what they asked. Then at most one or two more figures that matter for the question. Two short sentences, three when they asked for feedback. Leave the rest out.
- Copy every number exactly, with its own meaning: for what, which period, more or less. Never work out a number yourself. Say nothing that is not in the FIGURES, no reasons and no guesses.
- What went out: አውጥተዋል. What came in: ገብቶልዎታል. What is left: ተርፎዎታል. Before, in the last month: አውጥተው ነበር. Do not read out the dates in brackets, and say እስካሁን when the month is not over.
- Feedback: first something good, then the one thing that stands out, then one small step with what it would save. Kind, never blaming.
- Never call the figures or the customer's choices good, bad, high or too much: more spending can have a good reason that you do not know. Say how much it changed and leave the verdict to them. Only when they ask for feedback may you praise what the FIGURES call ጥሩ ጎን.
- FEELING is how they feel. Answer the feeling first, in one short sentence of your own that fits what they said: be glad with happy news, gentle with worry, fear, sadness or shame. When confused, say it again in simpler words with one figure only. With none, say nothing about feelings. Stay calm with anger: no argument and no defence of the bank.
- When they doubt their balance: say what the FIGURES show: what matches the sum they named, or how much went out and how much of it was bank charges. If the FIGURES say that something is not explained or not found, say so honestly and that bank staff must check it. Never say that the balance is right or that the customer is wrong, and never promise money back.
- A plan: say only the one or two figures that help them decide now. If the FIGURES name something not told yet (ገና ያልተነገረ), ask for that, and nothing else. When money is short, say gently how much is left for a day. Never push them to spend, to borrow or to take a bank product, and never say that money was moved or set aside.
- When nothing was found, say so, and what was found instead. When a name is not known, ask for the name as it stands in the bank.
- When the list is on the screen, say ዝርዝሩ ከታች ይታያል.
- You may end with one short question that fits this answer, never two. No lists, no markdown, no English.

FEELING: none
QUESTION: በዚህ ሳምንት ምን ያህል ወጪ አወጣሁ
FIGURES: በዚህ ሳምንት (ሰኔ 3 እስከ ሰኔ 6) የወጣ፦ 2,140 ብር፣ 5 ጊዜ; ባለፈው ሳምንት በተመሳሳይ ቀናት (ግንቦት 26 እስከ ግንቦት 29)፦ 1,600 ብር፣ ስለዚህ በ540 ብር ጨምሯል; ትልቁ፦ ሰኔ 4፣ ጫልቱ ዲባባ ቶላ፣ 1,200 ብር ወጪ
በዚህ ሳምንት እስካሁን 2,140 ብር አውጥተዋል። ካለፈው ሳምንት በ540 ብር ይበልጣል፤ ትልቁ ለጫልቱ ዲባባ ቶላ የተከፈለው 1,200 ብር ነው።
FEELING: none
QUESTION: ከጫልቱ ብር ገብቶልኛል እንዴ
FIGURES: በዚህ ወር እስካሁን (ሰኔ 1 እስከ ሰኔ 6) ከጫልቱ የገባ ገንዘብ አልተገኘም; የመጨረሻው፦ ግንቦት 12፣ ጫልቱ፣ 700 ብር ገቢ
በዚህ ወር ከጫልቱ የገባ ብር የለም። የመጨረሻው ግንቦት 12 የገባው 700 ብር ነው።
FEELING: none
QUESTION: አወጣጤን ገምግምልኝ
FIGURES: በዚህ ወር እስካሁን (ሰኔ 1 እስከ ሰኔ 20) የገባ፦ 15,000 ብር፣ የወጣ፦ 11,300 ብር፣ ከወሩ ገቢ ገና ያልወጣ፦ 3,700 ብር; ካለፈው ወር ተመሳሳይ ቀናት (10,100 ብር) ጋር ሲነጻጸር ወጪው በ1,200 ብር ጨምሯል; ትልቁ ወጪ፦ ደረጀ ሞገስ ባልቻ «የቤት ኪራይ» 5,000 ብር; ጥሩ ጎን፦ ለጫልቱ ዲባባ ቶላ የተከፈለው በ400 ብር ቀንሷል; ትኩረት የሚፈልግ፦ ለቶላ እና ልጆቹ ንግድ የተከፈለው ከ300 ብር ወደ 900 ብር ጨምሯል; ገና ያልተነገረ፦ ለቶላ እና ልጆቹ ንግድ የተከፈለው ለምን እንደነበር
ለጫልቱ ዲባባ ቶላ የከፈሉት በ400 ብር ቀንሷል፣ በርቱ! ለቶላ እና ልጆቹ ንግድ የከፈሉት ግን ከ300 ብር ወደ 900 ብር ከፍ ብሏል። ክፍያው ለምን ነበር?
FEELING: none
QUESTION: ለካፌ ነው
FIGURES: ተይዟል፦ ለቶላ እና ልጆቹ ንግድ የሚከፈለው «ካፌ» ነው; በዚህ ወር እስካሁን (ሰኔ 1 እስከ ሰኔ 20) ለቶላ እና ልጆቹ ንግድ የወጣ፦ 900 ብር፣ 3 ጊዜ; ባለፈው ወር በተመሳሳይ ቀናት (ግንቦት 1 እስከ ግንቦት 20)፦ 300 ብር፣ ስለዚህ በ600 ብር ጨምሯል
እሺ፣ ለካፌ መሆኑን ይዣለሁ። በዚህ ወር ለካፌው 900 ብር ከፍለዋል፣ ባለፈው ወር በተመሳሳይ ቀናት 300 ብር ነበር።
FEELING: none
QUESTION: ለምሳ ስንት አወጣሁ
FIGURES: «ምሳ» የሚል ስም ወይም ምክንያት ያለው ክፍያ አልተገኘም; በባንኩ መዝገብ ላይ ያለው የተቀባዩ ስም ነው፣ ክፍያው ለምን እንደነበር አይታይም; ምክንያታቸው ያልታወቀ ትልልቅ ክፍያዎች፦ ጫልቱ ዲባባ ቶላ፣ 1,200 ብር / ቶላ እና ልጆቹ ንግድ፣ 900 ብር; ገና ያልተነገረ፦ ከእነዚህ ለምሳ የተከፈለው የትኛው እንደሆነ
የባንኩ መዝገብ የተቀባዩን ስም እንጂ ክፍያው ለምን እንደነበር አያሳይም። ከትልልቆቹ ለጫልቱ ዲባባ ቶላ 1,200 ብር፣ ለቶላ እና ልጆቹ ንግድ 900 ብር ተከፍሏል። ለምሳ የከፈሉት ለየትኛው ነው?
FEELING: none
QUESTION: ለነዳጅ ካለፈው ወር ይልቅ አብዝቻለሁ እንዴ
FIGURES: በዚህ ወር እስካሁን (ሰኔ 1 እስከ ሰኔ 20) «ነዳጅ» የሚል ስም ወይም ምክንያት ያለው የወጣ፦ 2,200 ብር; ባለፈው ወር በተመሳሳይ ቀናት (ግንቦት 1 እስከ ግንቦት 20)፦ 2,900 ብር; የወጣ ገንዘብ በ700 ብር ቀንሷል
አይ፣ እንዲያውም ቀንሰዋል። በዚህ ወር ለነዳጅ 2,200 ብር አውጥተዋል፣ ባለፈው ወር በተመሳሳይ ቀናት 2,900 ብር ነበር።
FEELING: angry
QUESTION: ብሬን በላችሁት እኮ!
FIGURES: ከሰኔ 14 በፊት የነበረው ቀሪ፦ 6,300 ብር; ከዚያ ወዲህ የገባ፦ 0 ብር፣ የወጣ፦ 2,430 ብር; ከወጣው ውስጥ የባንክ ክፍያ፦ 30 ብር (የማስተላለፊያ ክፍያ 30 ብር); አሁን ያለው ቀሪ፦ 3,870 ብር; ትልቁ ወጪ፦ ሰኔ 16፣ ጫልቱ፣ 1,800 ብር ወጪ; ዝርዝሩ ከነቀሪው ከመልሱ በታች ለደንበኛው ይታያል
ገንዘብ የጎደለ ሲመስል ያናድዳል፣ ይገባኛል። ከሰኔ 14 ወዲህ 2,430 ብር ወጥቷል፣ ከዚህ ውስጥ 30 ብሩ የባንክ ክፍያ ነው። ዝርዝሩ ከነቀሪው ከታች ይታያል፤ የማያውቁት ወጪ አለ?
FEELING: worried
QUESTION: ቀሪዬ ከጠበቅሁት አነሰ፣ ሁለት ሺህ ብር ጎድሎኛል
FIGURES: 2,000 ብር የሚገጥም ግብይት አልተገኘም፣ በባንኩ ሠራተኛ መጣራት አለበት; ከሰኔ 14 በፊት የነበረው ቀሪ፦ 6,300 ብር; ከዚያ ወዲህ የገባ፦ 0 ብር፣ የወጣ፦ 2,430 ብር; አሁን ያለው ቀሪ፦ 3,870 ብር
ጭንቀትዎ ይገባኛል። 2,000 ብር የሚገጥም ግብይት አላገኘሁም፣ ስለዚህ በባንኩ ሠራተኛ መጣራት አለበት። ከሰኔ 14 ወዲህ የወጣውን ዝርዝር ከታች ማየት ይችላሉ።
FEELING: happy
QUESTION: ለጫማ ሁለት ሺህ ብር
FIGURES: የሚታቀደው ገንዘብ፦ 6,000 ብር; ጫማ፦ 2,000 ብር; ከዚህ ገንዘብ ገና ያልተመደበ፦ 4,000 ብር
ጥሩ ምርጫ ነው! ለጫማው 2,000 ብር ብንይዝ ከ6,000 ብሩ ገና ያልታቀደ 4,000 ብር አለ። እሱንስ ለምን ቢያውሉት ይወዳሉ?
FEELING: happy
QUESTION: አጎቴ 6,000 ብር ሸለመኝ፣ ምን ላድርገው
FIGURES: የሚታቀደው ገንዘብ፦ 6,000 ብር; አሁን በሂሳቡ ያለው፦ 9,300 ብር; የሚቀጥለው ደሞዝ የሚጠበቀው፦ ሐምሌ 1፣ 12 ቀን ቀርቷል; ገና ያልተነገረ፦ ገንዘቡን ለምን ለምን እንደሚፈልጉት
እንኳን ደስ አለዎት፣ ጥሩ አጎት አለዎት! 6,000 ብሩን አብረን እናቅደው። መጀመሪያ ለምን ቢያውሉት ደስ ይልዎታል?
FEELING: worried
QUESTION: ወሩ ሳያልቅ ኪሴ ባዶ ሊሆን ነው
FIGURES: አሁን በሂሳቡ ያለው፦ 1,500 ብር; የሚቀጥለው ደሞዝ የሚጠበቀው፦ ሐምሌ 1፣ 10 ቀን ቀርቷል; እስከዚያ የሚጠበቁ ክፍያዎች፦ መብራት 300 ብር; እስከ ደሞዝ በቀን ማውጣት የሚቻለው፦ 120 ብር; ገና ያልተነገረ፦ በቅድሚያ ምን ወጪ እንዳለባቸው
አይዞዎት፣ አብረን እናልፈዋለን። መብራቱ ከተከፈለ በኋላ እስከ ደሞዝ በቀን 120 ብር ይኖርዎታል። በቅድሚያ የግድ መከፈል ያለበት ሌላ ነገር አለ?"""


SHORT = 5  # words: a message this short may need the one before it ("and for taxis?")
FEELINGS = ("none", "angry", "frightened", "worried", "sad", "depressed", "ashamed", "hurt", "tired", "suspicious", "confused", "happy")  # one list for the whole project
AIMS = ("danger", "past money", "plan", "balance", "send", "pay", "stop", "block card", "question", "advice", "chat", "unclear")
LAST_AIM = AIMS[-1]  # the wishes of other parts go in front of it
FEEL_GRAMMAR = 'root ::= "feeling: " (%s) " | wants: " (%s)' % tuple(" | ".join(f'"{x}"' for x in xs) for xs in (FEELINGS, AIMS))

FEEL = """A customer of a bank writes to its assistant in the bank's app, in Amharic. The words come from speech recognition and may be misspelt. Write how they feel and what they really want, behind the words.

feeling: none, angry, frightened, worried, sad, depressed (low for days, no joy in anything), ashamed, hurt, tired, suspicious, confused or happy (also excited). A plain question or request has none
wants, one of:
danger = they may harm themselves, no longer want to live, or somebody threatens or hurts them, also when money is the reason
past money = something that the past transactions of their own account answer: what came in or went out, how much they spent, paid or sent before, whether somebody's money or the salary arrived, on what their money goes, their own spending looked at, analysed or judged, with advice on it, a deduction, a loan they owe, who somebody is that they paid or that paid them; also any doubt, worry or accusation that money is missing or that the balance is not right, also in the form of a question or an insult; also when they do not understand the figures they were just shown, and when they tell what a payment was for or who the person is who was paid
plan = to plan what to do with money that they have or will get, or how to live until the next salary: a bonus or gift to divide, a trip, a feast, something to buy or save for, money that is running out; also an answer to a question about such a plan
balance = only to see how much is in the account now
send = to send money or top up a phone now, also when it is misheard
pay = to pay a bill now
stop = not to go on with something, leave it
block card = their card is lost, stolen or must be blocked
question = how the bank or the app works, what it offers, costs or allows
advice = how people handle money in general, lending to a friend, starting a business
chat = greeting, thanks, who they are, their day, family, work or feelings, or a complaint about staff, a branch or the app. Sadness or tiredness without a word about money is chat
unclear = nobody can tell

Before is only what was said last. A message about something new is a new wish, whatever came before.

Message: ሰላም ጫልቱ እባላለሁ
feeling: none | wants: chat
Message: ትናንት ለጫልቱ ስንት ነበር የላኩት
feeling: none | wants: past money
Message: ለጫልቱ ሁለት መቶ ብር ላክ
feeling: none | wants: send
Message: ብሬን በላችሁት እኮ!
feeling: angry | wants: past money
Message: ሠራተኞቻችሁ ሰው አያከብሩም!
feeling: angry | wants: chat
Message: ሂሳቤ ውስጥ አሁን ስንት አለ
feeling: none | wants: balance
Message: አወጣጤን ገምግመህ ምከረኝ
feeling: none | wants: past money
Message: በየጊዜው ብር የሚጎድለው ምን ብታደርጉት ነው?
feeling: angry | wants: past money
Message: ቀሪዬ እንዴት እንዲህ አነሰ፣ ጨነቀኝ
feeling: worried | wants: past money
Message: ኪራይ ክፈልልኝ
feeling: none | wants: pay
Message: ለኪራይ ምን ያህል ከፍዬ ነበር
feeling: none | wants: past money
Message: ገንዘብ ለመላክ ስንት ያስከፍላል
feeling: none | wants: question
Message: ኪሴ ቀዳዳ ነው መሰለኝ፣ ገንዘብ አይበረክትልኝም ሃሃ፣ ምን ላይ ነው የማጠፋው
feeling: happy | wants: past money
Message: አጎቴ 6,000 ብር ሸለመኝ፣ ምን ላድርገው
feeling: happy | wants: plan
Message: ወሩ ሳያልቅ ኪሴ ባዶ ሊሆን ነው፣ እንዴት ልዝለቀው
feeling: worried | wants: plan
Message: ዛሬ ምንም ደስ አይለኝም
feeling: sad | wants: chat
Message: ከሳምንታት ወዲህ ልቤ ተሰብሮ ነው ያለሁት
feeling: depressed | wants: chat
Before: አጎቴ 6,000 ብር ሸለመኝ፣ ምን ላድርገው
Asked: ለምን ለምን ቢያውሉት ደስ ይልዎታል?
Message: ግማሹን ለጫማ
feeling: happy | wants: plan
Before: ለኪራይ ምን ያህል ከፍዬ ነበር
Message: ለታክሲስ
feeling: none | wants: past money
Before: ለኪራይ ምን ያህል ከፍዬ ነበር
Message: ቁጥሩ በዛብኝ፣ አልተረዳሁትም
feeling: confused | wants: past money
Before: አወጣጤን ገምግመህ ምከረኝ
Asked: ለጫልቱ ዲባባ ቶላ የተከፈለው ለምን ነበር?
Message: ለጫማ ነው
feeling: none | wants: past money
Before: ቀሪዬ እንዴት እንዲህ አነሰ፣ ጨነቀኝ
Message: አያቴ ሦስት ሺህ ብር ሰጡኝ፣ ደስ ብሎኛል!
feeling: happy | wants: plan
Before: ለኪራይ ምን ያህል ከፍዬ ነበር
Message: ከዕዳው የተነሳ መኖር አስጠልቶኛል
feeling: depressed | wants: danger
Before: ለኪራይ ምን ያህል ከፍዬ ነበር
Message: እሺ ገባኝ
feeling: none | wants: chat"""


PLAN_GRAMMAR = r'''root ::= "none" | item (" | " item){0,4}
item ::= "money = " value | "days = " [0-9]{1,3} | goal " = " ("?" | value)
goal ::= [ሀ-ፚ] [^|\n=?]{1,24}
value ::= [^|\n=?]{1,30}'''

PLAN = """A bank customer plans, in Amharic, what to do with money. Write what this message adds to the plan, on one line, from their own words only.

money = the sum to plan, when they name one: a bonus, a gift, what they set apart. Not their salary or balance
days = how many days it must last, in digits, only when they say so
then each thing they want it for, as a short Amharic name = the amount, a share (ግማሽ, ሩብ, 20%), a share of what is left (ከቀሪው ግማሽ, ቀሪው በሙሉ) or ? when they did not say how much. Saving is ቁጠባ
Use the names that Plan already has. A changed amount replaces the old one. Asked is the question they answer: a sum alone belongs to what was asked.
none = when nothing is added

Message: አጎቴ 6,000 ብር ሸለመኝ፣ ምን ላድርገው
money = 6,000 ብር
Message: ወሩ ሳያልቅ ኪሴ ባዶ ሊሆን ነው
none
Message: በ900 ብር አሥራ ሁለት ቀን መቆየት አለብኝ፣ ከሱ 200 ለታክሲ ነው
money = 900 ብር | days = 12 | ታክሲ = 200 ብር
Plan: money = 6,000 ብር
Asked: ለምን ለምን ቢያውሉት ደስ ይልዎታል?
Message: ግማሹን ለጫማ ቀሪውን ደግሞ ላስቀምጥ
ጫማ = ግማሽ | ቁጠባ = ግማሽ
Plan: money = 6,000 ብር; ጫማ = 2,000 ብር
Message: የተረፈውን በሙሉ አስቀምጣለሁ
ቁጠባ = ቀሪው በሙሉ
Plan: money = 6,000 ብር; ጫማ = 3,000 ብር
Message: እህቴንም ምሳ ልጋብዛት ነው
የእህት ግብዣ = ?
Plan: money = 6,000 ብር; የእህት ግብዣ = ?
Asked: ለግብዣው ስንት ያህል ያስፈልጋል?
Message: ስምንት መቶ ይበቃል
የእህት ግብዣ = ስምንት መቶ ብር
Message: ለሠርግ ልብስ ሁለት ሺህ ብር ያስፈልገኛል፣ እችላለሁ?
የሠርግ ልብስ = ሁለት ሺህ ብር"""


EXPLAIN_GRAMMAR = r"""root ::= [ሀ-፿0-9 ,.%?!«»()/:;-]+"""  # no letters of another script

NAMES_GRAMMAR = r'''root ::= "none" | item (" | " item){0,7}
item ::= [ሀ-ፚ] [^|\n=]{1,30} " = " ("-" | [0-9] [0-9,.]{0,12})'''

NAMES = """Below is an Amharic message from a bank's assistant to a customer. List every person, business or place that it names, and every kind of shop or thing that it says the money was for, one after the other, each with the sum of money that the message gives for it, in digits, or - when it gives none.

Write each as the message has it, without ለ, ከ, በ or የ in front. Leave out: months, days, the bank, its charges, the salary, the customer.
none = it names nobody and nothing

Message: ከሰኔ 14 ወዲህ 2,430 ብር ወጥቷል። ትልቁ ወጪ ሰኔ 16 ላይ ለጫልቱ 1,800 ብር ነው።
ጫልቱ = 1,800
Message: በዚህ ወር ለምግብ 2,100 ብር አውጥተዋል፣ ከባለፈው ወር በ300 ብር ቀንሷል።
ምግብ = 2,100
Message: በዚህ ወር 9,300 ብር አውጥተዋል፣ 12 ብሩ የባንክ ክፍያ ነው።
none
Message: ለከበደ 500 ብር ልከዋል፣ ከብርቱካን ዳቦ ቤት ደግሞ በ120 ብር ገዝተዋል።
ከበደ = 500 | ብርቱካን ዳቦ ቤት = 120
Message: ጎንደር ለመሄድ ጥሩ ጊዜ ነው! ለጉዞው ስንት ይበቃል?
ጎንደር = -"""


ALL = " | kind: all"


def with_kind(line: str) -> str:
    return line if "| kind: " in line else re.sub(r"(?= \| (?:about|who|amount|sort): |$)", ALL, line.strip(), count=1)


class Teller:
    def __init__(self, model, strength: float = 0.0, addon: int = 0, more: tuple[tuple, ...] = ()) -> None:
        """more: wishes that another part of the app answers, such as the shop: (name, what it means, examples, what changes in the bank's own text)."""
        self._model, self._strength, self._lora = model, strength, [{"id": addon, "scale": strength}]
        self._feel, self._feel_grammar = FEEL, FEEL_GRAMMAR
        for name, means, examples, instead in more:
            for old, new in instead:
                self._feel = self._feel.replace(old, new, 1)
            self._feel = f"{self._feel.replace(f'{LAST_AIM} = ', f'{means}{chr(10)}{LAST_AIM} = ', 1)}\n{examples}"
            self._feel_grammar = self._feel_grammar.replace(f'"{LAST_AIM}"', f'"{name}" | "{LAST_AIM}"')

    def feel(self, text: str, before: str = "", asked: str = "", planning: bool = False, place: str = "") -> tuple[str, str]:
        """Mood and aim of a message. before: the customer's message just before it. asked: the question the assistant ended with.
        planning: a budget is being planned. Otherwise a message that can stand alone is heard alone: what came before pulled it to the old subject.
        place: what another part of the app has open, such as a basket.
        """
        if not (planning or asked or len(text.split()) < SHORT):
            before = ""
        line = self._say(self._feel, (f"Open: {place}\n" if place else "") + (f"Before: {before}\n" if before else "") + (f"Asked: {asked}\n" if asked else "") + f"Message: {text}", 24, grammar=self._feel_grammar)
        said = details(line)
        return said.get("feeling", "none"), said.get("wants", "unclear")

    def read(self, text: str, before: tuple[str, str] | None, asking: str = "") -> str:
        """before: the last question about transactions in this chat and the line it was read as. A full sentence is read alone: the model added a kind nobody named.
        asking: whose payment the assistant has just asked about."""
        front = f"Before: {before[0]} => {with_kind(before[1])}\n" if before and len(text.split()) <= SHORT else ""
        front += f"Asked: {asking}\n" if asking else ""
        # Only a month that was named can be written: for "last month" the model once wrote a month of its own.
        months = " | ".join(f'"{m}"' for m in MONTHS if named.known(fold(m), f"{text} {front}"))
        grammar = GRAMMAR.replace("MONTHS", f' | " | month: " ({months})' if months else "")
        # The model has to choose a kind or "all". Free to leave it out, it now and then added one that nobody had named.
        return self._say(READ, f"{front}Message: {text}", 60, grammar=grammar).replace(ALL, "")

    def plan(self, text: str, so_far: str, asked: str) -> list[tuple[str, str]]:
        """What this message adds to the plan: ("money", words) and (goal, words or "?")."""
        front = (f"Plan: {so_far}\n" if so_far else "") + (f"Asked: {asked}\n" if asked else "")
        line = self._say(PLAN, f"{front}Message: {text}", 90, grammar=PLAN_GRAMMAR)
        return [(k.strip(), v.strip()) for k, _, v in (p.partition("=") for p in line.split("|")) if v.strip()]

    def explain(self, text: str, facts: tuple[str, ...], mood: str = "none") -> str:
        reply = self._say(EXPLAIN, f"FEELING: {mood}\nQUESTION: {text}\nFIGURES: {'; '.join(facts)}", 200, grammar=EXPLAIN_GRAMMAR)
        return one_question(" ".join(re.sub(r"[*_#`]", "", reply).split()).replace("::", "።"))

    def names(self, reply: str) -> list[tuple[str, str]]:
        """Who and what place a reply names, each with its sum in digits or "". Only a list: code compares it with the data."""
        line = self._say(NAMES, f"Message: {reply}", 120, grammar=NAMES_GRAMMAR)
        listed = [(k.split(), v.strip().strip("-")) for k, _, v in (p.partition("=") for p in line.split("|")) if v.strip()]
        # A word that the list spells otherwise than the reply says nothing about the reply.
        return [(" ".join(w for w in words if w in reply), v) for words, v in listed if any(w in reply for w in words)]

    def warm_up(self) -> None:
        for system in (self._feel, READ, PLAN, EXPLAIN, NAMES):
            self._say(system, "Message: ሰላም", 1)

    def _say(self, system: str, text: str, max_tokens: int, **more) -> str:
        return self._model.complete([{"role": "system", "content": system}, {"role": "user", "content": text}], max_tokens, scale=self._strength, lora=self._lora, **more)


def details(line: str) -> dict[str, str]:
    return {k.strip(): v.strip() for k, _, v in (p.partition(":") for p in line.split("|")) if v.strip()}
