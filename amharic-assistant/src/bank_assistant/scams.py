"""Scam stories in the customer's own words: someone met online, or a stranger, wants money first.

For customs, a parcel, a prize, a visa or a job. Plain rules, checked before the memory, the documents and the chat model,
because a story full of words such as gift and customs otherwise finds the document on sending gifts. Wrongly warning
costs a customer one more tap; missing it can cost their savings. demo/engine.js holds a copy.
"""

from __future__ import annotations

import re

from bank_assistant.amharic import fold


def _any(words: str) -> str:
    return "(?:" + "|".join(fold(w) for w in words.split()) + ")"


_PAY = _any("ክፈል ክፈይ ክፈሉ ላክ ላኪ ላኩ አስገባ አስገቢ አስገቡ አስተላልፍ አስተላልፊ ስጠኝ ስጪኝ")
_SAID = _any("አለኝ አለችኝ አሉኝ አለን አሉን ብሎ ብላ ብለው ብሎኛል ብላኛለች ብለውኛል ይለኛል ትለኛለች ይሉኛል ይላል ትላለች ይላሉ እያለ እያለኝ ተብዬ ተብሎ ተባልኩ ተብያለሁ")
_THAT = _any("እንድከፍል እንድልክ እንዳስገባ እንዳስተላልፍ እንድሰጠ")
_ASKS = _any("ጠየቀኝ ጠየቀችኝ ጠየቁኝ ጠይቆኛል ጠይቃኛለች ጠይቀውኛል ይጠይቀኛል ትጠይቀኛለች ይጠይቁኛል እየጠየቀኝ እየጠየቀችኝ እየጠየቁኝ ተጠየቅኩ ተጠየቅሁ")
_MONEY = _any("ብር ገንዘብ ክፍያ ዶላር")
# Somebody else wants the customer to pay: "pay, he said", "so that I send", "asked me for money".
WANTED = re.compile(rf"(?:^|\s){_PAY}\S*\s+(?:\S+\s+)?{_SAID}|(?:^|\s){_THAT}|{_MONEY}.*\s\S*{_ASKS}")
STRANGER = re.compile(_any("ፌስቡክ ፌስቡክ facebook ቴሌግራም telegram ኢንስታግራም instagram ዋትስአፕ ዋትሳፕ whatsapp ቲክቶክ tiktok ኦንላይን online ኢንተርኔት ድረገጽ ድረ-ገጽ "
                      "የማላውቀው የማላውቃት የማላውቃቸው የማላውቅ የማናውቀው የማይታወቅ ያልታወቀ ያላየሁት ያላየኋት ያላገኘሁት የተዋወቅኩት የተዋወቅኳት የተዋወቅሁት ያገኘሁት ያገኘኋት እጮኛ"))
BAIT = re.compile(_any("ጉምሩክ ካስተም እሽግ ፓርስል ፖስታ ካርጎ ሎተሪ ሎቶሪ ሽልማት ሽልማቱ እድለኛ ዕድለኛ አሸንፈሃል አሸንፈሻል አሸንፈዋል ቪዛ ውርስ ሥራ ስራ ቅጥር ቀጣሪ"))
# People the customer knows can ask for money for a visa or a parcel. Met online still counts first.
KNOWN = re.compile(rf"(?:^|\s)[ለከየበ]?{_any('እናቴ አባቴ ወንድሜ እህቴ ባለቤቴ ባሌ ሚስቴ ልጄ ልጄን አጎቴ አክስቴ ጓደኛዬ ጓደኛየ አለቃዬ አለቃየ አሠሪዬ')}")

# The same story told without "pay, he said": "my fiancé from Facebook needs 15,000 birr for customs".
_PERSON = _any("ሰው ሰውዬ ልጅ ሴት ወንድ ጓደኛ ጓደኛዬ እጮኛ እጮኛዬ ፍቅረኛ ፍቅረኛዬ ወዳጄ ነጋዴ")
_NET = _any("ፌስቡክ facebook ቴሌግራም telegram ኢንስታግራም instagram ዋትስአፕ ዋትሳፕ whatsapp ቲክቶክ tiktok ኦንላይን online ኢንተርኔት")
MET = re.compile(rf"{_NET}.*\s\S*{_PERSON}|{_any('የተዋወቅኩት የተዋወቅኳት የተዋወቅሁት የማላውቀው የማላውቃት ያላየሁት ያላየኋት')}|{_any('ያገኘሁት ያገኘኋት')}\s\S*{_PERSON}")
FIANCE = re.compile(_any("እጮኛ ፍቅረኛ"))
PARCEL = re.compile(_any("ጉምሩክ ካስተም እሽግ ፓርስል ካርጎ"))
SUM = re.compile(_MONEY)
NEED = re.compile(_any("ያስፈልጋል ያስፈልገዋል ያስፈልጋታል ያስፈልጋቸዋል ያስፈልገኛል ይፈልጋል ትፈልጋለች ይፈልጋሉ ልላክለት ልላክላት ልላክላቸው ልክፈልለት ልክፈልላት ቸገረው ቸገራት ቸግሮታል ቸግሯታል"))
# Somebody wants the customer's PIN or code: "tell me the code, he said", "a bank employee called and asked for my PIN".
_CODE = _any("ኮድ ኮዱ ኮዴ ፒን ፒኑ ፒኔ otp ኦቲፒ የይለፍ የሚስጥር ሚስጥር ምስጢር የምስጢር")
_TELL = _any("ንገረኝ ንገሪኝ ንገሩኝ ላክልኝ ላኪልኝ ላኩልኝ ስጠኝ ስጪኝ ስጡኝ አሳየኝ አሳዪኝ")
_CALLER = _any("ደውሎ ደውላ ደውለው ደወለ ደወሉ ሰው ሰውዬ ሴትዮ ሠራተኛ ሰራተኛ ሠራተኞች ኤጀንት ወኪል")
CODE = re.compile(rf"(?:^|\s)\S?{_CODE}.*\s{_TELL}\s+(?:\S+\s+)?{_SAID}|{_CALLER}.*\s\S?{_CODE}.*{_ASKS}")


def story(text: str) -> bool:
    said = fold(text)
    if CODE.search(said):
        return True
    if WANTED.search(said) and (STRANGER.search(said) or BAIT.search(said) and not KNOWN.search(said)):
        return True
    return bool(SUM.search(said) and (MET.search(said) and (BAIT.search(said) or NEED.search(said))
                                      or FIANCE.search(said) and PARCEL.search(said)))
