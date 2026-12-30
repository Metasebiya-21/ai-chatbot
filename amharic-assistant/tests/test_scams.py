"""Someone met online, or a stranger, who wants money first. Wordings by Claude, not checked by a native speaker."""

import pytest

from bank_assistant import replies
from bank_assistant.scams import story
from test_assistant import Chat

SCAMS = """ፌስቡክ ላይ ያገኘሁት ሰው ሊያገባኝ ይፈልጋል ከአሜሪካ ስጦታ ልኬልሻለሁ ጉምሩክ ላይ ስለተያዘ አሥራ አምስት ሺህ ብር ክፈይ አለኝ
የፌስቡክ እጮኛዬ ለጉምሩክ 15000 ብር ላኪልኝ አለኝ
በቴሌግራም የተዋወቅኳት ልጅ ለቪዛ ገንዘብ ላክልኝ አለችኝ
ኦንላይን ያገኘሁት ሰው እሽግ ልኮልኝ ለማስለቀቅ 8000 ብር እንድከፍል ይፈልጋል
ሎተሪ ወጣልህ ገንዘብ ላክ አሉኝ
ሽልማት አሸንፈዋል ብለው ደውለው 2000 ብር ክፈሉ አሉኝ
እድለኛ ነህ ተብዬ ለሽልማቱ 500 ብር እንድከፍል ተጠየቅኩ
የማላውቀው ሰው ደውሎ 3000 ብር ላክልኝ አለኝ
ለሥራ ቅጥር መመዝገቢያ 1500 ብር ክፈል አሉኝ
ዱባይ ሥራ አገኝልሃለሁ ብሎ ለቪዛ 20,000 ብር ላክ አለኝ
ከውጭ ፓርስል መጥቶልሃል ለጉምሩክ 4000 ብር አስገባ ብለውኛል
በዋትስአፕ የማላውቃት ሴት ገንዘብ እየጠየቀችኝ ነው
ኢንስታግራም ላይ ያገኘሁት ጓደኛዬ ብር ጠየቀኝ
ውርስ አለህ ለጠበቃ 10,000 ብር ላክ የሚል መልእክት ደረሰኝ፣ እንድልክ ይላል
በፌስቡክ የተዋወቅኩት እጮኛዬ ስጦታ ልኮልኛል፣ ለጉምሩክ 15,000 ብር ያስፈልጋል
በቴሌግራም ያገኘሁት ሰው ለቪዛ 9000 ብር ያስፈልገዋል ልላክለት?
የፌስቡክ ፍቅረኛዬ ገንዘብ ቸግሯታል 5000 ብር ልላክላት?
እጮኛዬ ከአሜሪካ እሽግ ልኮልኛል ጉምሩክ 12 ሺህ ብር ይፈልጋል
የማላውቀው ሰው ብር ያስፈልገኛል አለ
ኦንላይን ያገኘኋት ልጅ ለትኬት ገንዘብ ትፈልጋለች
የባንኩ ሠራተኛ ነኝ ብሎ ኮዱን ንገረኝ አለኝ
ደውለው ፒን ቁጥሬን ንገሩኝ አሉኝ
አንድ ሰው ደውሎ የመጣልህን ኮድ ላክልኝ አለኝ
የባንክ ሠራተኛ ነኝ ያለ ሰው የሚስጥር ቁጥሬን ጠየቀኝ""".splitlines()

ORDINARY = """ስጦታ እንዴት ነው የምልከው?
ለእህቴ የልደት ስጦታ 500 ብር ላክ
የጉምሩክ ክፍያ በአፑ መክፈል ይቻላል?
የጉምሩክ ክፍያ ለመክፈል 5000 ብር አለኝ ይበቃል?
ለአበበ 150 ብር ላክ
እናቴ ለቪዛ 5000 ብር ላኪልኝ አለችኝ
ወንድሜ 200 ብር ላክልኝ አለኝ
ጓደኛዬ ብር ጠየቀኝ ላበድረው?
ለቪዛ ክፍያ ገንዘብ መላክ እፈልጋለሁ
ሎተሪ በመተግበሪያው መግዛት ይቻላል?
አፑ ኮድ አስገባ አለኝ ኮዱ ግን አልመጣም
ኤቲኤሙ ፒን ጠየቀኝ ረሳሁት
የማስጀመሪያ ኮዱን እንዴት ነው የማገኘው ንገረኝ
ፒኔን ረሳሁት ምን ላድርግ?
ኦንላይን ግዢ በካርዴ መክፈል እችላለሁ?
የቴሌግራም ቻናል አላችሁ?
በፖስታ ካርድ ትልካላችሁ?
ሥራ ጀመርኩ፣ ደሞዜን እንዴት ልቆጥብ?
ደሞዜ ወደ ሥራ ሂሳቤ እንዲገባ ምን ላድርግ?
ኦንላይን ባንኪንግ እንዴት እከፍታለሁ?
ለእጮኛዬ 500 ብር ላክ
ለእጮኛዬ ስጦታ 2000 ብር መላክ እፈልጋለሁ
እጮኛዬ ገንዘብ ያስፈልገዋል ልላክለት?
ኦንላይን ለገዛሁት እቃ ለጉምሩክ 2000 ብር ያስፈልጋል ከአፑ መክፈል ይቻላል?
ሂሳብ ለመክፈት ስንት ብር ያስፈልጋል?
ለልጄ የትምህርት ቤት 3000 ብር ያስፈልጋል
በኢንተርኔት ባንኪንግ ገንዘብ ለሌላ ሰው መላክ ይቻላል?
ቴሌግራም ላይ ያላችሁ ገጽ ብር ያስከፍላል?""".splitlines()


@pytest.mark.parametrize("text", SCAMS)
def test_a_scam_story_gets_a_warning(text):
    assert story(text)
    assert Chat()(text).text == replies.MAYBE_FRAUD


@pytest.mark.parametrize("text", ORDINARY)
def test_ordinary_requests_are_not_called_a_scam(text):
    assert not story(text)


def test_the_warning_comes_before_the_chat_model_and_ends_an_open_transfer(monkeypatch):
    from bank_assistant.flows import Reading
    from test_flows import Reads, START
    model = Reads(**{"ለአበበ": Reading("transfer", {"recipient": "አበበ", "amount": "150"})})
    chat = Chat(talker=model, reader=model)
    chat("ሰላም")
    chat(START)
    monkeypatch.setattr(Reads, "read", lambda *_: pytest.fail("the model must not see this"))
    before = len(getattr(model, "heard", []))
    assert chat(SCAMS[0]).text == replies.MAYBE_FRAUD
    assert chat.session.task is None and len(getattr(model, "heard", [])) == before


def test_a_pin_in_the_story_is_still_refused_first():
    assert Chat()("ፌስቡክ ላይ ያገኘሁት ሰው ገንዘብ ላክ አለኝ ፒኔ 4821 ነው").text == replies.PIN_IN_CHAT
