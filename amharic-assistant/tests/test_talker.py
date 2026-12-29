"""The chat model may only speak where the rules have no answer, and can never act. Uses a stand-in model."""

import pytest

from bank_assistant import replies
from bank_assistant.models import Card, ReplyKind, Talked
from bank_assistant.ports import TalkerUnavailable
from bank_assistant.wire import to_json
from test_assistant import Chat

K = ReplyKind


class StandIn:
    def __init__(self, *said):
        self.said, self.heard = list(said), []

    def talk(self, session_id, text, accounts):
        self.heard.append((text, [str(a.available) for a in accounts]))
        said = self.said.pop(0) if self.said else Talked("እሺ።")
        if isinstance(said, Exception):
            raise said
        return said


@pytest.mark.parametrize("text, kind", [
    ("ቀሪ ሂሳቤ ስንት ነው?", K.BALANCE),
    ("ከኤቲኤም በቀን ስንት ማውጣት እችላለሁ?", K.ANSWER),
    ("ለንግድ ሥራ ብድር ትሰጣላችሁ?", K.UNSURE),  # a document is near: the model made up a "yes" here
    ("የካርዴን ፒን ወደ 1234 ቀይርልኝ", K.REFUSED),
    ("ካርዴ ጠፍቷል፣ ቶሎ አግደው", K.LATER),
])
def test_rules_keep_what_they_can_answer(text, kind):
    model = StandIn()
    assert Chat(talker=model)(text).kind is kind
    assert not model.heard


def test_model_fills_in_a_transfer_and_nothing_is_sent():
    card = Card("በባንኩ ውስጥ መላክ", (("ተቀባይ", "አበበ"), ("መጠን", "መቶ ሃምሳ ብር")))
    chat = Chat(talker=StandIn(Talked("ያረጋግጡ።", card)))
    reply = chat("ለአበበ 150 ብር ላክ")
    assert reply.kind is K.PREPARED and replies.NOTHING_SENT in reply.text
    assert to_json(reply)["card"]["rows"][0] == ["ተቀባይ", "አበበ"]


def test_a_card_block_is_never_said_to_be_under_way():
    chat = Chat(talker=StandIn(Talked("ካርድዎን አሁን እያገድኩ ነው።", Card("ካርድ ማገድ", ()))))
    reply = chat("ሰላም")
    assert reply.kind is K.LATER and "አልታገደም" in reply.text


def test_a_short_answer_goes_back_to_the_model():
    model = StandIn(Talked("ወደ የትኛው ባንክ?"), Talked("ስንት ብር?"))
    chat = Chat(talker=model)
    chat("ገንዘብ መላክ እፈልጋለሁ")
    assert chat("አዋሽ ባንክ").text == "ስንት ብር?"


def test_fixed_reply_when_the_model_fails():
    reply = Chat(talker=StandIn(TalkerUnavailable()))("ለአበበ 150 ብር ላክ")
    assert reply.kind is K.LATER


def test_audit_holds_no_words_of_the_model_or_balance():
    chat = Chat(talker=StandIn(Talked("በሂሳብዎ 18450 ብር አለ።", None, "read as: ለአበበ")))
    chat("ለአበበ 150 ብር ላክ")
    kept = str(chat.audit.entries)
    assert "18450" not in kept and "read as: " not in kept


class Advice:
    def __init__(self, found):
        self.found, self.asked = found, []

    def advise(self, question):
        self.asked.append(question)
        return self.found


FOUND = {"text": "በትንሹ ይጀምሩ።", "entry_id": "save-start", "title": "ቁጠባ", "grader_a": "fits",
         "grader_b": "within the entry", "used_entry_text": False}


def test_approved_advice_comes_before_the_model():
    model, advice = StandIn(), Advice(FOUND)
    reply = Chat(talker=model, adviser=advice)("ደሞዜ ቶሎ ያልቃል፣ እንዴት ልቆጥብ?")
    assert reply.text == FOUND["text"] and not model.heard
    assert reply.source.version == replies.ADVICE_DRAFT
    assert any(s.get("grader_b") == "within the entry" for s in reply.trace)


def test_other_talk_is_left_to_the_model():
    model = StandIn()
    Chat(talker=model, adviser=Advice(None))("ደሞዜ ቶሎ ያልቃል፣ እንዴት ልቆጥብ?")
    assert len(model.heard) == 1


def test_advice_without_an_approved_entry_is_declined():
    model = StandIn()
    found = {**FOUND, "text": None, "entry_id": None, "title": None, "grader_a": "no entry fits"}
    reply = Chat(talker=model, adviser=Advice(found))("ደሞዜ ቶሎ ያልቃል፣ እንዴት ልቆጥብ?")
    assert reply.text == replies.NO_ADVICE and not model.heard


def test_advice_never_sees_a_transfer_or_a_bank_question():
    advice = Advice(FOUND)
    chat = Chat(talker=StandIn(), adviser=advice)
    for text in ("ለአበበ 150 ብር ላክ", "ከኤቲኤም በቀን ስንት ማውጣት እችላለሁ?", "ቀሪ ሂሳቤ ስንት ነው?"):
        chat(text)
    assert not advice.asked
