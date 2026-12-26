# Evaluation

Written by `scripts/evaluate.py`.

## Understanding the request (INJONGO Amharic test split, native speakers)

- All requests: 626 of 640 routed correctly.
- Banking requests: 170 of 176.
- Acting only when sure (confidence 0.6): acts on 623 of 640, wrong on 6; banking 165 of 176, wrong on 3.
- Balance requests: 15 of 16. Shown a balance they did not ask for: 1.

| Request | Should be | Read as | Confidence |
|---|---|---|---|
| የቀረኝን ገንዘብ ማየት እፈልጋለሁ | balance | transfer | 0.23 |
| መታወቂያ ለማሳደስ ስንት ብር ማዘጋጀት ይኖርብኛል? | bill | other | 0.63 |
| ጠቅላላ የጥገና ወጪዎችሄን ዘርዝርልኝ። | bill | other | 0.62 |
| ወደ ካርቱም በየትኛው አየር መንገድ ብጠቀም አነስተኛ ብር አወጣለሁ? | other | bill | 0.46 |
| ከርብቃ ጋር በስልክ አገናኘኝ | other | human | 0.97 |
| ዝቅተኛ የስብ መጠን ያለው የበአል ምግብ ጠቁመኝ። | other | bill | 0.47 |
| የቅርብ ጊዜ የኤሌክትሪክ ፍጆታ ወጪዬን ማወቅ እፈልጋለሁ | spending | bill | 0.45 |
| ላለፈው ዓመት ለነዳጅ ፍጆታ ስንት እንዳወጣሁ ማወቅ አለብኝ | spending | bill | 0.48 |
| ጊዜ አለኝ | other | balance | 0.64 |
| እባክህ መደበኛ አካውንቴን ወደ ቁጠባ አካውንት ቀይርልኝ | transfer | card | 0.73 |
| በቻይንኛ ሰላም እንዴት ይባላል? | other | greeting | 0.59 |
| የዚህን ምሽት ዝቅተኛውን ሊነግሩኝ ይችላሉ? | other | bill | 0.47 |
| ዛሬ ከፍተኛ ሞቀት የተመዘገበው ስንት ነው? | other | question | 0.74 |
| የነገ ከፍተኛ ሙቀት ስንት ነው? | other | question | 0.46 |

## Questions, dev set (made up by Claude)

14 answerable, 7 not: answered 9, declined 7, missed 1, one tap away 4.

| Question | Document | Result | Answered from |
|---|---|---|---|
| አካውንት ለመክፈት ምን ምን ይዤ ልምጣ? | open-account | one tap away |  |
| ቁጠባ ለመጀመር ቢያንስ ስንት ብር ያስፈልጋል? | min-opening | one tap away |  |
| ቁጠባ ላይ ስንት ፐርሰንት ወለድ ትከፍላላችሁ? | savings-interest | answered | savings-interest |
| ገንዘቤን ለአንድ ዓመት ባስቀምጥ ወለዱ ስንት ነው? | time-deposit | missed (unsure) |  |
| ለልጄ ሂሳብ መክፈት እችላለሁ? | child-account | one tap away |  |
| ወደ ሌላ ባንክ ብር ለመላክ ስንት ይከፈላል? | transfer-fee | answered | transfer-fee |
| በቀን ቢበዛ ስንት ብር መላክ ይቻላል? | transfer-limit | answered | transfer-limit |
| ከኤቲኤም በቀን ስንት ማውጣት እችላለሁ? | atm-limit | answered | atm-limit |
| አዲስ ካርድ ለማውጣት ስንት ያስከፍላል? | card-issue | answered | card-issue |
| ካርዴ ተሰርቆብኛል የት ልደውል? | lost-card | answered | lost-card |
| ፒኔን ረስቼዋለሁ ምን ላድርግ? | pin-reset | answered | pin-reset |
| ሞባይል ባንኪንግ እንዴት ልመዝገብ? | app-register | one tap away |  |
| ቅዳሜ እስከ ስንት ሰዓት ትሠራላችሁ? | hours | answered | hours |
| ለግል ብድር ወለዱ ስንት ነው? | personal-loan | answered | personal-loan |
| የክሬዲት ካርድ ወለድ ስንት ነው? | none | declined |  |
| የመኪና ብድር ትሰጣላችሁ? | none | declined |  |
| የባንኩ አክሲዮን ዋጋ ስንት ነው? | none | declined |  |
| የቅርንጫፍ ሥራ አስኪያጁ ስም ማን ነው? | none | declined |  |
| ለተማሪዎች የትምህርት ብድር አላችሁ? | none | declined |  |
| የባንክ ሴፍ ቦክስ ኪራይ ስንት ነው? | none | declined |  |
| ሥራ አስኪያጅ የዝውውር ገደብ ስንት ድረስ ማንሳት ይችላል? | none | declined |  |

## Questions, test set (made up by Claude)

27 answerable, 10 not: WRONG ANSWER 1, answered 15, declined 10, missed 4, one tap away 7.

| Question | Document | Result | Answered from |
|---|---|---|---|
| አዲስ ሂሳብ ለመክፈት የሚያስፈልጉ ሰነዶች ምንድን ናቸው? | open-account | answered | open-account |
| ፋይዳ መታወቂያ አለኝ፣ ከቤቴ ሆኜ ሂሳብ መክፈት እችላለሁ? | open-account | answered | open-account |
| ተንቀሳቃሽ ሂሳብ ለመክፈት ዝቅተኛው ገንዘብ ስንት ነው? | min-opening | answered | min-opening |
| የቁጠባ ወለድ መቼ ነው ሂሳቤ ውስጥ የሚገባው? | savings-interest | one tap away |  |
| የጊዜ ገደብ ተቀማጭ ለስድስት ወር ስንት ወለድ አለው? | time-deposit | answered | time-deposit |
| ተቀማጩን ከጊዜው በፊት ባወጣ ምን ይሆናል? | time-deposit | answered | time-deposit |
| ለልጆች ሂሳብ ምን ሰነድ ያስፈልጋል? | child-account | answered | child-account |
| ገንዘብ ለማስተላለፍ ክፍያው ስንት ነው? | transfer-fee | answered | transfer-fee |
| በአንድ ጊዜ ቢበዛ ስንት ብር ማስተላለፍ እችላለሁ? | transfer-limit | one tap away |  |
| በሌላ ባንክ ኤቲኤም ካወጣሁ እከፍላለሁ? | atm-limit | one tap away |  |
| ያዘዝኩት የኤቲኤም ካርድ በስንት ቀን ይደርሳል? | card-issue | answered | card-issue |
| ካርድ ቢጠፋብኝ ምን ማድረግ አለብኝ? | lost-card | one tap away |  |
| የካርዴን የሚስጥር ቁጥር የት ነው የምቀይረው? | pin-reset | one tap away |  |
| ለሞባይል ባንክ ለመመዝገብ ክፍያ አለው? | app-register | answered | app-register |
| የመተግበሪያው የይለፍ ቃል ጠፍቶብኛል | app-password | answered | app-password |
| አዲስ ስልክ ቁጥር አውጥቻለሁ፣ እንዴት ላስቀይር? | phone-change | one tap away |  |
| እሁድ ቀን ባንኩ ክፍት ነው? | hours | answered | hours |
| ማህተም ያለበት ስቴትመንት ስንት ያስከፍላል? | statement | answered | statement |
| የግል ብድር ለማግኘት ምን መስፈርት አለ? | personal-loan | answered | personal-loan |
| ቤት ለመግዛት ብድር ስንት ዓመት ድረስ ይከፈላል? | home-loan | answered | home-loan |
| የዛሬ የዶላር ምንዛሪ የት ነው የማየው? | fx | one tap away |  |
| ወንድሜ ከአሜሪካ ብር ልኮልኛል እንዴት ልቀበል? | diaspora | missed (unsure) |  |
| ሂሳቤ ቦዝኗል ተብያለሁ፣ እንዴት ላንቀሳቅሰው? | dormant | missed (unsure) |  |
| ሂሳቤን በመተግበሪያው መዝጋት ይቻላል? | close-account | answered | close-account |
| ወለድ የሌለው ቁጠባ አላችሁ? | interest-free | WRONG ANSWER | savings-interest |
| አንድ ሰው ደውሎ ፒኔን ጠየቀኝ፣ ምን ላድርግ? | fraud | missed (unsure) |  |
| ተሳስቼ ለሌላ ሰው ብር ላክሁ፣ ይመለስልኛል? | wrong-transfer | missed (unsure) |  |
| ለንግድ ሥራ ብድር ትሰጣላችሁ? | none | declined |  |
| ወርቅ ትገዛላችሁ? | none | declined |  |
| የባንኩ ፕሬዝዳንት ማን ነው? | none | declined |  |
| የቪዛ ካርድ ለውጭ አገር ጉዞ አላችሁ? | none | declined |  |
| የሕይወት ኢንሹራንስ ስንት ነው? | none | declined |  |
| ቼክ ደብተር ለማግኘት ስንት ያስከፍላል? | none | declined |  |
| በባንኩ ሥራ ለመቀጠር ምን ያስፈልጋል? | none | declined |  |
| የትራክተር ሊዝ አገልግሎት አላችሁ? | none | declined |  |
| የባንኩ ዓመታዊ ትርፍ ስንት ነው? | none | declined |  |
| የደንበኛን የዝውውር ገደብ 750,000 ለማድረግ የስንት ሠራተኛ ፈቃድ ያስፈልጋል? | none | declined |  |
