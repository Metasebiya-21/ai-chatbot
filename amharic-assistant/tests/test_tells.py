"""A customer who only tells something gets a short answer, and a question about their own life is for the memory."""
import pytest

from bank_assistant import memory, replies
from test_assistant import Chat
from test_flows import Reads

RENT = "የሱቄ ኪራይ 5 ሺ ብር ነው"


@pytest.mark.parametrize("text", [RENT, "ሱቄ መርካቶ ውስጥ ነው", "ልጄ ሳራ አስር ዓመቷ ነው", "ለእህቴ 1000 መለስኩላት"])
def test_a_sentence_about_oneself_may_only_tell(text):
    assert memory.may_tell(text)


@pytest.mark.parametrize("text", ["የሱቄ ኪራይ ስንት ነው?", "ለልጄ እንዴት ልቆጥብ", "ሂሳብ መክፈት እፈልጋለሁ", "ልበደር ወይስ ልጠብቅ ሱቄን", "ሰላም",
                                  "የካርዴን ሙሉ ቁጥር ማየት", "የልጄን ገንዘብ በየወሩ መላክ"])
def test_questions_and_wishes_do_more_than_tell(text):
    assert not memory.may_tell(text)


@pytest.mark.parametrize("text, own", [
    ("የእናቴ ስም ማን ነው?", True), ("የሱቄ ኪራይ ስንት ነው?", True), ("ልጄ ስንት ዓመቷ ነው?", True),
    ("የልጄ ሂሳብ ስንት ነው?", False), ("ለልጄ ስንት ልቆጥብ?", False), ("የባንኩ ኃላፊ ማን ነው?", False), ("ለእናቴ የላክሁት ብር የት ነው?", False),
])
def test_only_questions_about_ones_own_life_go_straight_to_the_memory(text, own):
    assert (memory.asks(text, [], set()) == memory.OWN_LIFE) is own


def test_the_same_thing_with_a_new_number_is_a_correction():
    assert memory.corrects("የሱቄ ኪራይ ጨምሮ 7 ሺ ሆነ", [RENT])
    assert not memory.corrects("የሱቄ ኪራይ ጨምሮ 7 ሺ ሆነ", ["ሱቄ መርካቶ ውስጥ ነው"])
    assert not memory.corrects("የሱቄ ኪራይ 7 ሺ ሆኖ በዛብኝ", [RENT])


class Sorts(Reads):
    def __init__(self, kind):
        super().__init__()
        self.answer, self.asked = kind, []

    def kind(self, text):
        self.asked.append(text)
        return self.answer


def test_a_told_fact_is_noted_and_a_request_is_not_sorted():
    model = Sorts("tells")
    chat = Chat(talker=model, reader=model)
    assert chat(RENT).text == replies.NOTED
    asked = len(model.asked)
    assert chat("ቀሪ ሂሳቤ ስንት ነው?").kind.value == "balance" and len(model.asked) == asked


def test_other_kinds_are_not_noted():
    for kind in ("worry", "something else"):
        model = Sorts(kind)
        assert Chat(talker=model, reader=model)(RENT).text != replies.NOTED


def test_a_worry_gets_the_advice_before_any_page_and_the_adviser_is_asked_once():
    asked = []

    class Adviser:
        def advise(self, text, grade=None):
            asked.append(text)
            return {"text": "ከአከራይዎ ጋር ይነጋገሩ።", "entry_id": "rent", "title": "ኪራይ"} if "ኪራይ" in text else None

    chat = Chat(talker=(model := Sorts("worry")), reader=model, adviser=Adviser())
    assert chat("የሱቄ ኪራይ በጣም ጨመረ").text == "ከአከራይዎ ጋር ይነጋገሩ።" and len(asked) == 1
    chat("ሱቄ ላይ ሰው የለም")
    assert len(asked) == 2
