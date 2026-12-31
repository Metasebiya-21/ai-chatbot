"""The expert explains the documents in its own words. Uses a stand-in for the model."""

import threading
import time

import pytest

from bank_assistant import replies, turns
from bank_assistant.adapters.oracle import Explained, Oracle, _split
from bank_assistant.models import Document, Hit, ReplyKind
from test_assistant import Chat
from test_talker import StandIn

K = ReplyKind
CARD = Document("card", "ካርድ ማገድ", "ካርዱን በመተግበሪያው ማገድ ይችላሉ። እስከ 3 ቀን ይወስዳል።", "1", "public")
ATM = Document("atm", "ከኤቲኤም ማውጣት", "በቀን እስከ 6,000 ብር ማውጣት ይችላሉ።", "1", "public")
SECRET = Document("staff", "ለሠራተኞች", "የውስጥ መመሪያ", "1", "internal")


class Model:
    model_id = "m"
    empty = 0  # how many tries leave an empty copy

    def __init__(self, said, sure=0.9, chat=()):
        self.said, self.sure, self.chat, self.asked, self.slots = list(said), sure, list(chat), [], []

    def conversation(self, session_id):
        return list(self.chat)

    def complete(self, messages, max_tokens, scale, slot):
        self.asked.append(messages)
        assert slot == 1 and scale == 0
        return self.said.pop(0)

    def judge(self, prompt):
        self.checked = prompt
        return {"yes": self.sure, "no": 1 - self.sure}

    def numbers(self, text):
        import re
        return {int(n) for n in re.findall(r"\d+", text.replace(",", ""))}

    def slot(self, slot, action, name, at_least):
        self.slots.append((action, name))
        assert at_least > 100
        return action == "save" and len(self.slots) > self.empty


def explain(said, text="?", **more):
    model = Model([said] if isinstance(said, str) else said, **more)
    return Oracle(model, [CARD, SECRET, ATM]).explain("s", text), model


def test_it_knows_every_public_document_and_no_other():
    said, model = explain("[2]\nበቀን እስከ 6,000 ብር ማውጣት ይችላሉ።")
    assert CARD.text in model.asked[0][0]["content"] and ATM.text in model.asked[0][0]["content"]
    assert SECRET.text not in model.asked[0][0]["content"]
    assert said.pages == (ATM,) and said.holds


def test_a_number_that_the_named_documents_do_not_hold_is_not_shown():
    assert not explain("[1]\nእስከ 6000 ብር ይችላሉ።")[0].holds
    assert not explain("[0]\n24 ሰዓት ክፍት ነን።")[0].holds
    assert explain("[1]\nእስከ 3 ቀን ይወስዳል።")[0].holds
    assert explain("[1]\n500 ብር ብለዋል፣ እስከ 3 ቀን ነው።", "500 ብር")[0].holds  # the customer said it


def test_an_addition_is_not_shown():
    said, model = explain("[1]\nካርዱን ማገድ ነፃ ነው።", sure=0.2)
    assert not said.holds and CARD.text in model.checked and ATM.text not in model.checked


def test_saying_that_it_is_not_there_is_always_allowed_but_nothing_after_it():
    said, _ = explain("[1]\nስለ ወለድ መረጃ የለኝም። ግን ካርዱ ነፃ ነው።", sure=0.1)
    assert said.holds and said.text == "ስለ ወለድ መረጃ የለኝም።" and not said.pages
    assert explain("[0]\nስለ ወለድ መረጃ የለኝም ግን ካርዱ ነፃ ነው።", sure=0.1)[0].text == "ስለ ወለድ መረጃ የለኝም።"


def test_an_overview_is_checked_against_the_titles():
    said, model = explain("[0]\nካርድ ማገድ ይችላሉ። ስለ የትኛው ልንገርዎት?")
    assert said.holds and not said.pages and ATM.title in model.checked


def test_it_never_says_the_same_sentences_twice():
    chat = [{"role": "user", "content": "ሰላም"}, {"role": "assistant", "content": "ምን ልርዳዎት?"}]
    said, model = explain(["[0]\nምን ልርዳዎት?", "[0]\nስለ ካርድ ነው?"], chat=chat)
    assert said.text == "ስለ ካርድ ነው?" and len(model.asked) == 2


def test_reading_the_documents_is_kept_for_the_next_start():
    model = Model(["x", "x"])
    Oracle(model, [CARD]).warm_up()
    assert len(model.asked[0]) == 1  # the add-on is off in the slot before anything is loaded into it
    assert [a for a, _ in model.slots] == ["restore", "save"] and model.slots[0][1] == model.slots[1][1]


def test_an_empty_copy_is_kept_again(monkeypatch):
    monkeypatch.setattr("bank_assistant.adapters.oracle.time.sleep", lambda s: None)
    model = Model(["x"] * 3)
    model.empty = 2
    Oracle(model, [CARD]).warm_up()
    assert [a for a, _ in model.slots] == ["restore", "save", "save"]


def test_another_chat_starts_from_the_kept_copy_and_the_same_chat_goes_on():
    model = Model(["x", "x", "[1]\nአንድ።", "[1]\nሁለት።", "[1]\nሦስት።"])
    oracle = Oracle(model, [CARD])
    oracle.warm_up()
    model.slots.clear()
    oracle.explain("a", "ካርድ")
    model.chat = [{"role": "user", "content": "ካርድ"}, {"role": "assistant", "content": "አንድ።"}]
    oracle.explain("a", "እና?")
    assert len(model.slots) == 1  # only when the first chat began
    model.chat = []
    oracle.explain("b", "ካርድ")
    assert [a for a, _ in model.slots] == ["restore", "restore"]


@pytest.mark.parametrize("said, numbers, reply", [
    ("[1, 2]\nሰላም።", [1, 2], "ሰላም።"), ("ሰላም።", [], "ሰላም።"), ("[0] **ሰላም** [3]", [0], "ሰላም")])
def test_the_line_with_pages_is_never_shown(said, numbers, reply):
    assert _split(said) == (numbers, reply)


class Expert:
    def __init__(self, *said):
        self.said, self.asked = list(said), []

    def explain(self, session_id, text):
        self.asked.append(text)
        return self.said.pop(0) if self.said else None


def talk(*said, talker=None):
    chat = Chat(talker=talker or StandIn())
    chat.assistant.expert = Expert(*said)
    return chat


OVERVIEW = Explained("ሂሳብ፣ ካርድ እና ብድር አለ። ስለ የትኛው ልንገርዎት?", (), True, "0.9")


def test_a_broad_question_gets_an_overview_and_a_short_reply_goes_on_with_it():
    chat = talk(OVERVIEW, Explained("ካርዱን ማገድ ይችላሉ።", (CARD, ATM), True, "0.9"))
    assert chat("ስለ ሁሉም አገልግሎቶች ማወቅ የፈለኩት").text == OVERVIEW.text
    reply = chat("ሁለተኛው")
    assert reply.kind is K.ANSWER and reply.source is CARD and chat.assistant.expert.asked[-1] == "ሁለተኛው"
    assert ATM.title in [o.label for o in reply.options]


def test_what_does_not_hold_is_replaced_by_the_documents_own_words():
    reply = talk(Explained("ነፃ ነው።", (CARD,), False, "0.1"))("ስለ ካርድ ንገረኝ")
    assert reply.text == CARD.text and reply.source is CARD


class Agrees:
    """Finds the page about blocking a card and agrees that it holds the answer."""
    grades = False

    def __init__(self, holds=True):
        self.holds = holds

    def named(self, text): return None
    def about_service(self, text): return True
    def find(self, text): return [CARD]
    def answers(self, text, document): return self.holds


def test_a_question_that_one_page_answers_gets_that_page_and_not_an_explanation():
    chat = talk(OVERVIEW)
    chat.assistant._grader = Agrees()
    chat.assistant._retriever.search = lambda text, k: [Hit(CARD, 0.5)]
    reply = chat("ካርድ ለማገድ ምን ያስፈልጋል?")
    assert reply.text == CARD.text and reply.source is CARD and not chat.assistant.expert.asked
    assert chat("ስለ ካርድ ንገረኝ").text == OVERVIEW.text  # a subject, so it is explained


def test_a_page_without_the_answer_is_not_quoted():
    chat = talk(OVERVIEW)
    chat.assistant._grader = Agrees(holds=False)
    chat.assistant._retriever.search = lambda text, k: [Hit(CARD, 0.5)]
    assert chat("ካርድ ለማገድ ምን ያስፈልጋል?").text == OVERVIEW.text


def test_an_explanation_says_so_when_it_leaves_out_a_limit():
    chat = talk(Explained("ያለ ካርድ ብር ማውጣት ይችላሉ።", (ATM,), True, "0.9"))
    reply = chat("ስለ ኤቲኤም ንገረኝ")
    assert reply.text.endswith(replies.MORE_ON_PAGE) and ATM.title in [o.label for o in reply.options]


def test_an_overview_that_does_not_hold_is_never_shown():
    reply = talk(Explained("ወርቅ እንሰጣለን።", (), False, "0.1"))("ስለ ሁሉም አገልግሎቶች ንገረኝ")
    assert "ወርቅ" not in reply.text


def test_the_model_does_not_answer_what_the_expert_could_not():
    model = StandIn()
    chat = talk(OVERVIEW, talker=model)
    chat("ስለ ሁሉም አገልግሎቶች ንገረኝ")
    assert chat("ጥሩ ነው ትላለህ?").kind is K.UNSURE and not model.heard
    assert len(chat.assistant.expert.asked) == 2  # asked once for each message


@pytest.mark.parametrize("text, kind", [
    ("ቀሪ ሂሳቤ ስንት ነው?", K.BALANCE), ("ካርዴ ጠፍቷል፣ ቶሎ አግደው", K.LATER), ("የካርዴን ፒን ወደ 1234 ቀይርልኝ", K.REFUSED)])
def test_the_rules_keep_balances_lost_cards_and_pins(text, kind):
    chat = talk(OVERVIEW)
    chat("ስለ ሁሉም አገልግሎቶች ንገረኝ")
    assert chat(text).kind is kind and len(chat.assistant.expert.asked) == 1


def test_new_speech_waits_until_the_customer_has_stopped_writing(monkeypatch):
    monkeypatch.setattr(turns, "QUIET", 0.2)
    with turns.answering():
        pass
    start = time.monotonic()
    with turns.speaking(turns.Speech()):
        turns.wait_for_quiet()
    assert time.monotonic() - start >= 0.15
    speech = turns.Speech()
    with turns.answering():
        pass
    threading.Timer(0.05, speech.stop.set).start()
    with turns.speaking(speech), pytest.raises(turns.Stopped):
        turns.wait_for_quiet()
