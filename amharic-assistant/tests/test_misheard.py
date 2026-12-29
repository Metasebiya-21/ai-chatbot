"""Requests that the microphone cut off or misheard. The texts marked "heard" are real output of Addis Scribe."""
from pathlib import Path

import pytest

from bank_assistant import replies
from bank_assistant.adapters.gemma import _amount_cut
from bank_assistant.amharic import heard_dont, usual_words
from bank_assistant.flows import Reading
from bank_assistant.models import ReplyKind, Route
from bank_assistant.router import LinearRouter
from test_assistant import Chat
from test_flows import Reads

ROUTER = LinearRouter.load(Path(__file__).resolve().parents[1] / "data" / "router.json")


@pytest.mark.parametrize("text, route", [
    ("ቀሪ ሂሳቤ", "balance"), ("ቀሪ ሂሳ", "balance"), ("ሪ ሂሳቤ ስንት ነው", "balance"), ("ብር አስተላልፍልኝ", "transfer"), ("ብር አስተላል", "transfer"),
    ("ገንዘብ ማስተላ", "transfer"), ("ካርጊን አግድሊን", "card"), ("የመብራት ክፍያ", "bill"),
])
def test_a_cut_off_request_reaches_its_path(text, route):
    found = ROUTER.route(usual_words(text))
    assert found.route.value == route and found.confidence >= 0.6


@pytest.mark.parametrize("heard", ["ከይ በአተላክ", "አተላክ", "ለአበበ ብር አተላ", "ገንዘቡን አታስተማ", "ገንዘቡን አታስተላልፍ", "ክፍያውን አትክፍል"])
def test_do_not_survives_a_wrong_letter_or_a_lost_ending(heard):
    assert heard_dont(heard)
    model = Reads(**{heard.split()[0]: Reading("transfer", {"amount": "100"})})
    chat = Chat(talker=model, reader=model)
    assert chat(heard).text == replies.CANCELLED and chat.session.task is None


@pytest.mark.parametrize("text", ["ለአበበ 150 ብር ላክ", "ገንዘብ አስተላልፍልኝ", "ገንዘብ እንድትልክልኝ እፈልጋለሁ", "የአትክልት ክፍያ ክፈል", "ለአቶ ልዑል ላክ", "አትሌት ነኝ"])
def test_other_words_are_not_taken_for_do_not(text):
    assert not heard_dont(text)


class Money:
    same = staticmethod(lambda w: w)
    WORD = {w: 1 for w in "መቶ ሃምሳ ሺህ ሶስት ስድስት ሁለት".split()}


@pytest.mark.parametrize("text, cut", [
    ("ለአበበ መቶ", True), ("ለፋጡማ ስድስት ሺህ ሶስት", True), ("ሃምሳ ብር ላክ", True),  # were 150, 6,300 and 150
    ("ለአበበ መቶ ሃምሳ ብር", False), ("መቶ ብር ለአበበ ላክ", False), ("ለአበበ 150", False), ("150 ብር ላክ", False), ("", False),
])
def test_an_amount_that_may_be_cut_off_is_noticed(text, cut):
    assert _amount_cut(text, Money) is cut


class Guesses(Reads):
    def __init__(self, route, sure, **readings):
        super().__init__(**readings)
        self.answer, self.asked = (route, sure), []

    def guess(self, text):
        self.asked.append(text)
        return self.answer


UNCLEAR = "ለአበበ ቤት መሳ"


def test_the_guess_only_picks_the_path_and_details_come_from_the_words():
    assert ROUTER.route(UNCLEAR).route is Route.OTHER
    model = Guesses(Route.TRANSFER, 0.9, **{"ለአበበ": Reading("transfer", {"recipient": "አበበ"})})
    chat = Chat(talker=model, reader=model)
    assert chat(UNCLEAR).text == replies.ASK["amount"] and chat.session.task.details == {"recipient": "አበበ"}


@pytest.mark.parametrize("answer", [(Route.TRANSFER, 0.5), (None, 0.95)])
def test_an_unsure_guess_starts_nothing(answer):
    model = Guesses(*answer, **{"ለአበበ": Reading("transfer", {"recipient": "አበበ"})})
    chat = Chat(talker=model, reader=model)
    chat(UNCLEAR)
    assert model.asked == [UNCLEAR] and chat.session.task is None


def test_a_clear_request_never_waits_for_the_guess():
    model = Guesses(Route.CARD, 1.0)
    chat = Chat(talker=model, reader=model)
    assert chat("ቀሪ ሂሳቤ").kind is ReplyKind.BALANCE and not model.asked


@pytest.mark.parametrize("text, order", [("ለዳዊት አርባ አምስት ብር", True), ("ለፋጡማ ስድስት ሺህ ሶስት", True), ("በቀን እስከ ሁለት ሺህ ብር መላክ እችላለሁ", False), ("ስንት ብር ነው", False)])
def test_an_amount_in_words_counts_as_an_order(text, order):
    from bank_assistant.assistant import _orders
    assert _orders(text) is order


def test_amounts_in_words_are_understood_as_well_as_digits():
    for text in ("ለዮናስ አስራ ሁለት ሺህ ብር ላክለት", "ለፋጡማ ስድስት ሺህ ሶስት መቶ ብር ላክ", "አምስት መቶ ብር ለከበደ መላክ እፈልጋለሁ"):
        found = ROUTER.route(text)
        assert found.route is Route.TRANSFER and found.confidence >= 0.6


@pytest.mark.parametrize("heard, whole", [
    ("ብር አስተላል", "ብር አስተላልፍልኝ"), ("ብር አስተላልፍሊ", "ብር አስተላልፍልኝ"), ("ለአበበ 150 ብር አስተላ", "ለአበበ 150 ብር አስተላልፍልኝ"),
    ("ገንዘብ ማስተላ", "ገንዘብ ማስተላለፍ እፈልጋለሁ"),
    *((t, t) for t in ("ብር አስተላልፍ", "ብር አስተላለፍኩ", "ብር አታስተላል", "አስተዳደር", "ገንዘብ ማስተላለፍ", "ማስተላለፊያ ክፍያ ስንት ነው", "")),
])
def test_a_cut_off_transfer_word_is_finished(heard, whole):
    assert usual_words(heard) == whole


def test_a_cut_off_transfer_asks_for_whom():
    model = Reads()
    chat = Chat(talker=model, reader=model)
    assert chat("ብር አስተላል").text == replies.ASK["recipient"]


@pytest.mark.parametrize("text", ["ዘመዴ ብር አበድረኝ እያለ ይለምነኛል", "ብድሩን በጊዜው መክፈል አቃተኝ", "ብዙ ሰው ጋር ተበድሬያለሁ"])
def test_a_worry_about_money_is_no_request(text):
    reply = Chat()(text)
    assert reply.kind is not ReplyKind.REFUSED and reply.kind is not ReplyKind.BALANCE and reply.kind is not ReplyKind.LATER


@pytest.mark.parametrize("text", ["የብድር አካውንቴ ላይ ያለብኝ ቀሪ ሂሳብ ስንት ነው", "ያለብኝን ብድር መክፈል እፈልጋለሁ"])
def test_a_real_request_about_a_loan_still_is_one(text):
    trace = Chat()(text).trace
    assert not any(s.get("found") == "a worry, not a request" for s in trace)


@pytest.mark.parametrize("text, asked", [("የእህቴን ሰርግ በገንዘብ ልርዳ ወይስ ለራሴ ላስቀምጥ", False), ("አባክ ለትዕግስት ሰባት መቶ ሃምሳ ብር አስላ", True), (UNCLEAR, True)])
def test_a_complete_sentence_is_not_checked_for_damage(text, asked):
    model = Guesses(None, 0.0)
    Chat(talker=model, reader=model)(text)
    assert bool(model.asked) is asked
