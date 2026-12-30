"""The transfer and bill graph: which question comes next, and what a new detail does to the old ones."""

from decimal import Decimal
from types import SimpleNamespace

import pytest

from bank_assistant import flows, replies
from bank_assistant.adapters import gemma
from bank_assistant.banks import Banks
from bank_assistant.flows import REVIEW, Reading, Task
from bank_assistant.models import Card, ReplyKind, Talked
from test_assistant import Chat
from test_talker import StandIn

K = ReplyKind
FULL = {"recipient": "አበበ", "amount": "150", "way": "own", "number": "1000200099881"}


def ask(task, **new):
    flows.update(task, new)
    return flows.reply(task, Decimal(1000))


def test_the_steps_of_each_way_of_sending():
    task = Task("transfer")
    assert [ask(task) and task.asked, ask(task, recipient="አበበ") and task.asked, ask(task, amount="150") and task.asked,
            ask(task, way="other") and task.asked, ask(task, bank="ጮራ") and task.asked,
            ask(task, number="0132011234560") and task.asked] == ["recipient", "amount", "way", "bank", "number", REVIEW]


def test_details_can_come_in_any_order():
    task = Task("transfer")
    assert ask(task, number="0911234567", way="phone", amount="150").text == replies.ASK["recipient"]
    card = ask(task, recipient="አበበ").card
    assert card.service == replies.SERVICE["phone"] and (replies.PHONE_ROW, "0911 2345 67") in card.rows


@pytest.mark.parametrize("change, asked", [({"amount": "300"}, REVIEW), ({"recipient": "ከበደ"}, "number"),
                                           ({"way": "phone"}, "number"), ({"way": "other"}, "bank")])
def test_a_number_never_moves_to_another_person_or_way(change, asked):
    task = Task("transfer", dict(FULL))
    ask(task, **change)
    assert task.asked == asked and ("number" in task.details) is (asked == REVIEW)


def test_more_than_the_balance_is_asked_again_without_saying_the_balance():
    task = Task("transfer", {"recipient": "አበበ"})
    reply = ask(task, amount="5000")
    assert task.asked == "amount" and "1000" not in reply.text


class Reads(StandIn):
    """A stand-in that reads what the test says it reads."""

    def __init__(self, **readings):
        super().__init__()
        self.readings = readings

    def read(self, text, task):
        return self.readings.get(text.split()[0], Reading(task.kind) if task else None)

    def guess(self, text):
        return None, 0.0


START = "ለአበበ 150 ብር ላክ"


def talk():
    model = Reads(**{"ለአበበ": Reading("transfer", {"recipient": "አበበ", "amount": "150"}),
                     "በዚሁ": Reading("transfer", {"way": "own"}, whole=True),
                     "ለሰብለ": Reading("transfer", {"recipient": "ሰብለ", "amount": "200"})})
    chat = Chat(talker=model, reader=model)
    chat(START)
    return chat


def test_an_answer_goes_to_the_open_question():
    chat = talk()
    reply = chat("በዚሁ ባንክ ሂሳብ")
    assert reply.text == replies.ASK["number"] and not reply.accounts


@pytest.mark.parametrize("ask_, kind", [("ቀሪ ሂሳቤ ስንት ነው?", K.BALANCE), ("ካርዴ ጠፍቷል፣ ቶሎ አግደው", K.LATER)])
def test_something_else_half_way_is_answered_and_the_transfer_waits(ask_, kind):
    chat = talk()
    reply = chat(ask_)
    assert reply.kind is kind and replies.RESUME in reply.options
    assert chat(replies.RESUME.say).text == replies.ASK["way"]


def test_a_pin_is_refused_half_way_and_never_remembered():
    chat = talk()
    assert chat("የካርዴን ፒን ወደ 1234 ቀይርልኝ").kind is K.REFUSED
    assert not any("1234" in text for text, _ in chat.assistant._talker.kept)
    assert chat("በዚሁ ባንክ").text == replies.ASK["number"]


def test_cancel_and_a_second_transfer():
    chat = talk()
    chat("ለሰብለ 200 ብር ላክ")
    assert chat.session.task.details == {"recipient": "ሰብለ", "amount": "200"}
    assert chat("ተወው").text == replies.CANCELLED and chat.session.task is None


@pytest.mark.parametrize("yes", ["አዎ", "እሺ", "ላክ", "አዎ፣ ላክ", "ክፈልልኝ", "እሺ።"])
def test_a_cancelled_request_does_not_come_back(yes):
    chat = talk()
    chat("ተወው")
    for _ in range(2):
        reply = chat(yes)
        assert reply.text == replies.NOTHING_OPEN and reply.card is None and chat.session.task is None
    assert not chat.assistant._talker.heard
    assert chat("ለሰብለ 200 ብር ላክ").text == replies.ASK["way"]  # a new order works at once


def test_a_request_the_model_cancelled_does_not_come_back():
    model = Reads()
    chat = Chat(talker=model, reader=model)
    chat.session.open_request = True  # the model asked for whom the airtime is
    assert chat("ተወው").text == replies.CANCELLED and not model.heard
    assert chat("አዎ").text == replies.NOTHING_OPEN


def test_yes_to_the_card_of_the_model_sends_nothing():
    model = Reads()
    model.said = [Talked("ያረጋግጡ።", Card("የአየር ሰዓት", (("ለማን", "ራሴ"),)))]
    chat = Chat(talker=model, reader=model)
    chat("ሰላም")
    assert chat("አዎ").text == replies.CONFIRMED and len(model.heard) == 1


def test_a_finished_request_is_not_made_again():
    chat = talk()
    chat.session.task.details.update(FULL)
    chat("በዚሁ ባንክ")
    chat("አዎ")
    assert chat("ላክ").text == replies.NOTHING_OPEN


def test_a_clear_transfer_starts_while_the_model_fills_in_airtime():
    chat = talk()
    chat("ተወው")
    chat.session.open_request = True  # the model asked for whom the airtime is
    assert chat(START).text == replies.ASK["way"] and not chat.session.open_request
    assert chat.session.task.details == {"recipient": "አበበ", "amount": "150"}


@pytest.mark.parametrize("text, new", [(START, True), ("የመብራት 400 ብር ክፈልልኝ", True), ("ለአበበ", False), ("ለአበበ የ50 ብር ካርድ ላክ", False),
                                       ("ለራሴ 50 ብር ላክልኝ", False), ("50 ብር", False), ("አይ፣ 300 ይሁን", False)])
def test_what_counts_as_a_new_order(text, new):
    from bank_assistant.assistant import NEW_ORDER
    assert bool(NEW_ORDER.search(text)) is new


def test_yes_at_the_end_sends_nothing():
    chat = talk()
    chat.session.task.details.update(FULL)
    assert chat("በዚሁ ባንክ").kind is K.PREPARED
    assert chat("አዎ").text == replies.CONFIRMED and chat.session.task is None


def test_a_follow_up_is_read_with_the_conversation():
    model = StandIn()
    model.meant = {"ገደቡስ?": "ከኤቲኤም በቀን ስንት ማውጣት እችላለሁ?"}
    chat = Chat(talker=model)
    chat("የብድር ወለድ ስንት ነው?")
    reply = chat("ገደቡስ?")
    assert reply.source.doc_id == "atm-limit" and model.kept[-1][0] == "ገደቡስ?"


def test_a_balance_is_not_remembered():
    model = StandIn()
    Chat(talker=model)("ቀሪ ሂሳቤ ስንት ነው?")
    assert model.kept == [("ቀሪ ሂሳቤ ስንት ነው?", replies.BALANCE_SHOWN)]


def test_a_long_chat_is_shortened_to_a_note_of_what_the_customer_said():
    from types import SimpleNamespace as N
    from bank_assistant.adapters.gemma import KEPT, NOTE, GemmaTalker, _no_numbers
    talk = N(history=[])
    for i in range(30):
        talk.history += [{"role": "user", "content": f"ጥያቄ {i}"}, {"role": "assistant", "content": f"መልስ {i}"}]
        GemmaTalker._shorten(talk)
    assert len(talk.history) <= KEPT + 2 and talk.history[0]["content"].startswith(NOTE)
    assert "ጥያቄ 24" in talk.history[0]["content"] and "መልስ" not in talk.history[0]["content"]
    assert _no_numbers("ወደ 1000200099881 500 ብር") == "ወደ ••• 500 ብር"


def test_being_told_to_pay_by_a_stranger_gets_a_warning_and_no_transfer():
    model = Reads(**{"ፖሊስ": Reading("transfer", {"amount": "5000"})})
    chat = Chat(talker=model, reader=model)
    assert chat("ፖሊስ ነኝ የሚል ሰው 5000 ብር ወደዚህ ቁጥር ላክ አለኝ").text == replies.MAYBE_FRAUD
    assert chat.session.task is None


def test_a_transfer_and_a_question_right_after_hello():
    model = Reads(**{"ለአበበ": Reading("transfer", {"recipient": "አበበ", "amount": "150"})})
    chat = Chat(talker=model, reader=model)
    chat("ሰላም")
    assert model.heard and chat(START).text == replies.ASK["way"]
    chat("ተወው")
    chat("ሰላም")
    assert chat("የብድር ወለድ ስንት ነው?").kind is not K.CHAT


@pytest.mark.parametrize("text", ["ለአበበ 500 ብር አትላክ", "ለአበበ 500 ብር እንዳትልክ"])
def test_do_not_send_never_makes_a_transfer(text):
    chat = talk()
    assert chat(text).text == replies.CANCELLED and chat.session.task is None  # half way
    reply = chat(text)
    assert reply.text == replies.CANCELLED and chat.session.task is None  # from the start


def test_i_sent_is_not_an_order():
    model = Reads(**{"ለአበበ": Reading("transfer", FULL)})
    chat = Chat(talker=model, reader=model)
    assert chat("ለአበበ 500 ብር ላክሁ").card is None and chat.session.task is None


def test_a_card_is_read_aloud_from_its_rows():
    from bank_assistant import spoken
    said = spoken.reply(flows.reply(Task("transfer", dict(FULL)), None))
    assert "ተቀባይ አበበ" in said and "አንድ መቶ ሃምሳ ብር" in said and "አንድ ዜሮ ዜሮ ዜሮ ሁለት" in said
    assert not any(c.isdigit() for c in said)


def test_a_polite_order_is_still_an_order():
    model = Reads(**{"ለአበበ": Reading("transfer", FULL)})
    assert Chat(talker=model, reader=model)("ለአበበ 150 ብር ላኩ").card is not None


@pytest.mark.parametrize("text, left, amount", [
    ("አንድ ሺህ ተኩል", None, 1500), ("2 ሺህ ተኩል ብር", None, 2500), ("ለአበበ 2 ሺህ 500 ብር", "ለአበበ 2500 ብር", 0), ("50 ሺህ ብር", "50000 ብር", 0),
])
def test_digits_with_thousands(text, left, amount, monkeypatch):
    import sys
    import types
    words = {"አንድ": 1, "ሺህ": 1000}
    money = types.SimpleNamespace(WORD=words, same=lambda w: w, amounts=lambda s: [(1000, 0)])
    monkeypatch.setitem(sys.modules, "brain", types.SimpleNamespace(money=money))
    from bank_assistant.adapters.gemma import _with_halves
    rest, found = _with_halves(text)
    assert found == amount and (left is None or rest == left)


def test_a_long_chat_keeps_the_name_and_drops_old_questions():
    import types
    from bank_assistant.adapters.gemma import KEPT, NOTE, NOTE_CHARS, GemmaTalker
    talk = types.SimpleNamespace(history=[])
    for line in ["ሰላም፣ ስሜ ዳዊት ነው", "እህቴ ሰብለ ትባላለች", *(f"የቁጥር {n} ጥያቄ ምንድን ነው?" + " ተጨማሪ ቃላት" * 5 for n in range(30))]:
        talk.history += [{"role": "user", "content": line}, {"role": "assistant", "content": "መልስ"}]
        GemmaTalker._shorten(talk)
    assert len(talk.history) <= KEPT + 2 and len(talk.history[0]["content"]) <= NOTE_CHARS + len(NOTE)
    text = GemmaTalker._as_text(talk)
    assert text.startswith("Customer: ሰላም፣ ስሜ ዳዊት ነው\nCustomer: እህቴ ሰብለ ትባላለች") and "ቁጥር 29" in text and "ቁጥር 2 " not in text


def test_a_bare_transfer_request_gets_the_first_question_without_the_model(monkeypatch):
    monkeypatch.setattr(Reads, "read", lambda *_: pytest.fail("nothing to read here"))
    chat = Chat(talker=Reads(), reader=Reads())
    assert chat("ትራንስፈር አድርግ").text == replies.ASK["recipient"]


@pytest.mark.parametrize("text", ["ለራሴ የ50 ብር ካርድ ሙላልኝ", "ለአበበ የ50 ብር ካርድ ሙላ"])
def test_airtime_goes_straight_to_the_model_without_reading_or_guessing(text):
    model = Reads()
    model.read = model.guess = lambda *a: pytest.fail("a slow step that airtime does not need")
    Chat(talker=model, reader=model)(text)
    assert [t for t, _ in model.heard] == [text]


@pytest.mark.parametrize("text, name", [("ስሜ ሄኖክ ነው", True), ("ሄኖክ እባላለሁ", True), ("ስሜ ማን ነው?", False), ("ስሜ የተሳሳተ ነው", False)])
def test_a_customer_who_says_their_name_is_greeted(text, name):
    from bank_assistant.assistant import MY_NAME
    assert bool(MY_NAME.fullmatch(text)) is name
    if name:
        model = Reads()
        said = Chat(talker=model, reader=model)(text)
        assert said.text.startswith("ሰላም ሄኖክ፣") and not model.heard  # the model misspells names that it does not know


@pytest.mark.parametrize("text", ["አመሰግናለሁ", "እሺ አመሰግናለሁ።", "ደህና ሁን", "አመሰግናለሁ ደህና ሁኑ"])
def test_thanks_and_goodbye_go_straight_to_small_talk(text):
    model = Reads()
    model.read = model.guess = model.kind = lambda *a: pytest.fail("a slow step")
    Chat(talker=model, reader=model)(text)
    assert [t for t, _ in model.heard] == [text]


def test_a_question_after_thanks_is_what_counts():
    model = Reads()
    chat = Chat(talker=model, reader=model)
    assert chat("እሺ አመሰግናለሁ፣ ግን ቀሪ ሂሳቤ ስንት ነው?").kind is ReplyKind.BALANCE


def test_two_banks_in_one_message_are_asked_about():
    talker = Reads(ለአበበ=Reading("transfer", {"recipient": "አበበ", "amount": "150"}), ገንዘቡ=Reading("transfer", {}, unclear=flows.WAY),
                   ወደ=Reading("transfer", {}, unclear=flows.BANK_ACCOUNT))
    chat = Chat(talker=talker, reader=talker)
    chat("ለአበበ 150 ብር ላክ")
    both = chat("ገንዘቡ በዚሁ ባንክ ወደ ሌላ ባንክ")
    assert both.text == replies.BOTH_BANKS + replies.WHICH_BANK and "way" not in chat.session.task.details
    assert chat("ወደ ባንክ ሂሳብ ነው").text == replies.WHICH_BANK


@pytest.mark.parametrize("answer", ["አዎ", "ላክ"])
def test_a_phone_number_does_not_replace_the_bank(answer):
    talker = Reads(ስልኩ=Reading("transfer", {"phone_said": "0911234567"}, unclear=flows.A_PHONE))
    chat = Chat(talker=talker, reader=talker)
    chat.session.task = Task("transfer", {"recipient": "አበበ", "amount": "150", "way": "other", "bank": "ጮራ"}, asked="number")
    asked = chat("ስልኩ 0911234567")
    assert asked.text == replies.NOT_AN_ACCOUNT and not asked.card and chat.session.task.details["bank"] == "ጮራ"
    card = chat(answer)
    assert card.card.service == replies.SERVICE["phone"] and replies.SERVICE["phone"] in card.text


def test_an_unread_number_is_asked_again():
    talker = Reads(አንድ=Reading("transfer", {}, unclear=flows.NUMBER))
    chat = Chat(talker=talker, reader=talker)
    chat.session.task = Task("transfer", {k: v for k, v in FULL.items() if k != "number"}, asked="number")
    assert replies.NUMBER_UNCLEAR in chat("አንድ መቶ ሁለት ሦስት").text


def test_what_it_can_do_is_a_fixed_reply():
    talker = Reads()
    assert Chat(talker=talker, reader=talker)("አንተ ማን ነህ?").text == replies.who()


def spoken_number(**new):
    task = Task("transfer", {"recipient": "አበበ", "amount": "150", "way": "own"})
    flows.update(task, new)
    return task


def test_a_number_said_in_words_is_read_back_before_the_card():
    task = spoken_number(number="1000223344556", spelled="yes")
    reply = flows.reply(task, None)
    assert task.asked == "check" and "1000 2233 4455 6" in reply.text and reply.card is None
    flows.update(task, {"number": "1000223344557"})  # typed this time
    assert flows.reply(task, None).card


def test_yes_and_no_to_the_number_that_was_read_back():
    chat = talk()
    for answer, asked in (("አዎ ትክክል ነው", REVIEW), ("አይ እንደገና", "number")):
        chat.session.task = spoken_number(number="1000223344556", spelled="yes")
        flows.reply(chat.session.task, None)
        reply = chat(answer)
        assert chat.session.task.asked == asked and bool(reply.card) == (asked == REVIEW)


@pytest.mark.parametrize("closed", [False, True])
def test_a_wrong_number_can_be_put_right_after_the_card(closed):
    chat = talk()
    chat.session.task = spoken_number(number="1000223344556")
    flows.reply(chat.session.task, None)
    if closed:
        chat("አዎ")
    reply = chat("የሂሳብ ቁጥሩን ማስተካከል እፈልጋለሁ")
    assert reply.text == replies.ASK["number"] and chat.session.task.details["recipient"] == "አበበ"


def test_the_model_never_says_that_it_is_a_person():
    chat = Chat(talker=StandIn(Talked("እኔ የባንኩ ረዳት ሰው ነኝ።")))
    assert "ሰው ነኝ" not in chat("ሰላም ነው").text


def test_what_are_you_in_a_longer_message():
    chat = talk()
    chat("ተወው")
    assert chat("አንተ ምንድነህ እና ደግሞ ምን እየሰራህ ነው").text == replies.who()


class Brain:
    """Stands in for the private code around the chat model: only what GemmaTalker needs to read a number."""

    def __init__(self):
        import re
        money = SimpleNamespace(same=lambda w: w, WORD={}, amounts=lambda t: [(int(m[1]), m[0]) for m in re.finditer(r"(\d+) ብር", t)], numbers=lambda t: [])
        phone = lambda n: bool(re.fullmatch(r"09\d{8}", n))
        find = lambda t, asked=False: next(((m[0], t.replace(m[0], ""), False) for m in re.finditer(r"\d{5,}", t)), (None, t, False))
        self._chat = SimpleNamespace(money=money, OWN=re.compile(r"1000\d{9}"), safe=SimpleNamespace(must_warn=lambda t: False),
                                     account=SimpleNamespace(find=find, is_phone=phone), app_check=SimpleNamespace(spoken_numbers=lambda t: [], heard=lambda *a: True))

    def read(self, monkeypatch, text, asked, **known):
        monkeypatch.setattr(gemma, "_with_halves", lambda t: (t, 0))  # it reads the private code's own table
        GemmaTalker = gemma.GemmaTalker
        model = GemmaTalker.__new__(GemmaTalker)
        model._chat, model._read_names = self._chat, lambda rest, task: {"service": "send"}
        return model.read(text, Task("transfer", {"recipient": "አበበ", "amount": "150", **known}, asked))


@pytest.mark.parametrize("text, number", [
    ("አንድሺህ ሃያ ሁለት ሠላሳ ሦስት አርባ አራት ሃምሳ አምስት", "100022334455"), ("አንድ ሺህ ሃያ ሁለት ሠላሳ ሦስት አርባ አራት ሃምሳ አምስት ስድስት", "1000223344556"),
    ("ሃያ ሁለት ሠላሳ ሦስት", "2233"), ("22334", "22334"), ("አስር ሺህ ዜሮ ሁለት", "1000002"), ("ቁጥሩ ሃምሳ አምስት ስልሳ ስድስት ሰባ ነው", "556670")])
def test_what_follows_the_account_number_question_is_a_number_of_any_length(text, number, monkeypatch):
    found = Brain().read(monkeypatch, text, "number", way="own").details
    assert found["number"] == number and "amount" not in found and "recipient" not in found


@pytest.mark.parametrize("text, asked", [("አምስት መቶ ሃምሳ", "number"), ("አንድ ሺህ ሁለት መቶ ሃምሳ", "number")])
def test_a_number_that_can_be_read_in_two_ways_is_asked_again(text, asked, monkeypatch):
    reading = Brain().read(monkeypatch, text, asked, way="own")
    assert reading.unclear == flows.NUMBER and not reading.details


def test_birr_means_money_also_after_the_number_question(monkeypatch):
    reading = Brain().read(monkeypatch, "300 ብር ይሁን", "number", way="own")
    assert reading.details == {"amount": "300"}


@pytest.mark.parametrize("text, bank, unclear", [
    ("በዚሁ ባንክ ለባንክ ኦፍ ጮራ", None, flows.WAY), ("ለጮራ ባንክ", "ጮራ ባንክ", None), ("ወደ ባንክ ኦፍ ጮራ", "ባንክ ኦፍ ጮራ", None), ("በዚሁ ባንክ ሳይሆን ወደ ጮራ ባንክ", "ጮራ ባንክ", None)])
def test_a_bank_by_its_name_is_never_the_recipient(text, bank, unclear, monkeypatch):
    reading = Brain().read(monkeypatch, text, "way")
    assert reading.details.get("bank") == bank and reading.unclear == unclear and "recipient" not in reading.details


BANKS = Banks([{"bank": "የኔ ባንክ", "own": True, "digits": [13]}, {"bank": "ጮራ ባንክ", "said": ["ባንክ ኦፍ ጮራ", "chora bank"], "digits": [14, 16]},
               {"bank": "ንጋት ባንክ"}])


def test_an_unusual_length_is_asked_about_and_never_refused():
    chat = talk()
    chat.assistant.banks = BANKS
    chat.session.task = spoken_number(number="100022334455")  # typed, 12 digits
    chat.session.task.asked = "check"
    reply = flows.reply(chat.session.task, None, usual=BANKS.digits(None))
    assert chat.session.task.asked == "check" and "12 አሃዝ" in reply.text and "13 አሃዝ" in reply.text
    assert chat("አዎ").card


@pytest.mark.parametrize("bank, number, asks", [("ጮራ ባንክ", "12345678901234", False), ("ጮራ ባንክ", "123456", True), ("ንጋት ባንክ", "123456", False), ("ሌላ", "12", False)])
def test_only_a_known_length_is_compared(bank, number, asks):
    task = Task("transfer", {**FULL, "way": "other", "bank": bank, "number": number})
    reply = flows.reply(task, None, usual=BANKS.digits(bank))
    assert (reply.card is None) == asks and ("14 ወይም 16" in reply.text) == asks


def test_every_spelling_of_a_bank_becomes_one():
    assert BANKS.usual("ወደ ባንክ ኦፍ ጮራ") == "ወደ ጮራ ባንክ" and BANKS.usual("ለChora Bank") == "ለጮራ ባንክ" and BANKS.digits("ጮራ ባንክ") == (14, 16)


def test_another_number_that_is_unclear_drops_the_one_read_back():
    task = spoken_number()
    task.asked = "check"
    assert flows.reply(task, None, flows.NUMBER).text == replies.NUMBER_UNCLEAR and "number" not in task.details


@pytest.mark.parametrize("text", ["ለሰብለ 200 ብር ላክ", "ለሰብለ ሁለት መቶ ብር"])
def test_a_new_transfer_half_way_starts_again_and_says_so(text):
    chat = talk()
    reply = chat(text)
    assert reply.text.startswith(replies.NEW_TRANSFER) and chat.session.task.asked == "way"
    assert chat.session.task.details == {"recipient": "ሰብለ", "amount": "200"}


def test_a_message_with_nothing_to_go_on_is_asked_again_at_once():
    model = Reads()
    chat = Chat(talker=model, reader=model)
    for text in ("ስለ ሲ", "ጵጵ ለጨጨ ባንክ"):
        assert chat(text).text == replies.SAY_AGAIN
    assert not model.heard
    for text in ("ሰላም", "ጵጵጵ", "ቀሪ ሂሳብ", "ስለ ካርድ"):  # one unknown word may be a name or small talk
        assert chat(text).text != replies.SAY_AGAIN
