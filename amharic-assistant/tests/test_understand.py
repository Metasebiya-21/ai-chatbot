"""The model understands first; code decides about money. Uses a stand-in model, so these check what must hold whatever it writes.
All names and numbers are made up."""

import re

import pytest

from bank_assistant import flows, replies
from bank_assistant.adapters.mind import OVERVIEW, BACK, GRAMMAR, Mind, shorten
from bank_assistant.amharic import spells_number
from bank_assistant.models import Document, ReplyKind
from bank_assistant.notes import SHOWN, Notes
from bank_assistant.understand import Understanding
from test_assistant import Chat

K = ReplyKind
PAGE = Document("card", "ካርድ ማገድ", "ካርዱን በመተግበሪያው ማገድ ይችላሉ።", "1", "public")
NUMBER = "1000200099881"


class Model:
    """Answers with the lines it was given, in order."""
    model_id, sure = "m", 0.9

    def __init__(self, *said):
        self.said, self.asked = list(said), []

    def complete(self, messages, max_tokens, scale, slot, grammar=None, lora=None, **more):
        assert grammar == GRAMMAR and slot == 1 or not scale and slot == 0
        self.asked.append(messages)
        return self.said.pop(0)

    def judge(self, prompt):
        if prompt.startswith(BACK[:40]):
            return {"3": 0.9 if re.search("NOW: .*(?:ሥራዬ|እናቴ)", prompt) else 0.1}
        return {"yes": self.sure, "no": 1 - self.sure}

    def numbers(self, text):
        return {int(n) for n in re.findall(r"\d+", text.replace(",", ""))}

    def amounts_in(self, text):
        return self.numbers(text)

    def number_in(self, text, asked):
        m = re.search(r"\d{8,}", text)
        return (m[0], text.replace(m[0], ""), False, False) if m else (None, text, False, spells_number(text))

    amount_cut = staticmethod(lambda text: False)
    checked = staticmethod(lambda reading, text, task: reading)
    is_phone = staticmethod(lambda n: bool(re.fullmatch(r"09\d{8}", n)))
    allowed = staticmethod(lambda history, reply: None)
    only_talk = staticmethod(lambda instead, reply: False)
    must_warn = staticmethod(lambda text: None)
    urgent = staticmethod(lambda text: "መኖር አልፈልግም" in text)


def talk(*said, sure=0.9):
    model, chat = Model(*said), Chat()
    model.sure = sure
    chat.assistant = Understanding(Mind(model, [PAGE], None, "{names}{pages}", 0), model, chat.assistant)
    chat.model = model
    return chat


def test_a_transfer_step_by_step_and_only_an_exact_yes_ends_it():
    chat = talk("send | to: አበበ | amount: 150 ብር", "send | way: this bank", "yes")
    assert chat("ለአበበ 150 ብር ላክ").text == replies.ASK["way"]
    assert chat("እዚሁ ባንክ ነው").text == replies.ASK["number"]
    card = chat(NUMBER)  # code reads it, the model is not asked
    assert card.kind is K.PREPARED and dict(card.card.rows)[replies.ROWS["amount"]] == "150 ብር"
    again = chat("አዎ ግን ቆይ")
    assert again.kind is K.PREPARED and chat.session.task  # the model said yes, the customer's words are not a plain yes
    assert chat("አዎ").text == replies.CONFIRMED and chat.session.task is None


def test_what_the_customer_did_not_say_is_asked_for():
    chat = talk("send | to: ከበደ | amount: 500 ብር | way: this bank")
    assert chat("ለአበበ 150 ብር ላክ").text == replies.ASK["recipient"]
    assert not chat.session.task.details.keys() & {"recipient", "amount"}


@pytest.mark.parametrize("text", ["አትላክ", "ተወው", "አተላከው"])
def test_stop_never_waits_for_the_model(text):
    chat = talk("send | to: አበበ | amount: 150 ብር | way: this bank")
    chat("ለአበበ 150 ብር በዚሁ ባንክ ላክ")
    chat(NUMBER)
    assert chat(text).text == replies.CANCELLED and chat.session.task is None and len(chat.model.asked) == 1


def test_another_person_never_gets_the_first_ones_number_without_a_yes_to_it():
    chat = talk("send | to: አበበ | amount: 150 ብር | way: this bank", "send | to: ሰብለ")
    chat("ለአበበ 150 ብር በዚሁ ባንክ ላክ")
    chat(NUMBER)
    asked = chat("ይቅርታ ለሰብለ ነው")
    assert "ሰብለ" in asked.text and NUMBER[:4] in asked.text and not asked.card and chat.session.task.asked == "check"
    assert chat("አይ").text == replies.NUMBER_UNCLEAR and "number" not in chat.session.task.details


def test_a_second_order_starts_anew_and_says_so():
    chat = talk("send | to: አበበ | amount: 150 ብር | way: this bank", "send | to: ሰብለ | amount: 200 ብር")
    chat("ለአበበ 150 ብር በዚሁ ባንክ ላክ")
    assert chat("ለሰብለ 200 ብር ላክ").text.startswith(replies.NEW_TRANSFER)
    assert chat.session.task.details == {"recipient": "ሰብለ", "amount": "200"}


def test_a_number_that_is_wrong_is_asked_for_again():
    chat = talk("send | to: አበበ | amount: 150 ብር | way: this bank", "send | wrong: number")
    chat("ለአበበ 150 ብር በዚሁ ባንክ ላክ")
    chat(NUMBER)
    assert chat("ቁጥሩ ልክ አይደለም").text == replies.NO_NUMBER and "number" not in chat.session.task.details


def test_a_pin_never_reaches_the_model():
    chat = talk()
    assert chat("ፒኔ 4821 ነው").kind is K.REFUSED
    assert not chat.model.asked and not chat.session.chat


def test_the_model_sees_no_long_number_and_no_balance():
    chat = talk("balance", "talk\nእሺ።")
    assert chat("ቀሪ ሂሳቤ ስንት ነው").kind is K.BALANCE
    chat(f"ሂሳቡ {NUMBER} ነው")
    seen = str(chat.model.asked)
    assert "18,450" not in seen and "18450" not in seen and NUMBER not in seen and "«13-digit number»" in seen


def test_what_is_left_is_worked_out_by_code():
    assert "13,450.75" in talk("balance | minus: 5000 ብር")("5000 ብር ባወጣ ስንት ይቀረኛል").text


def test_a_reply_that_the_pages_do_not_hold_is_not_shown():
    chat = talk("ask | pages: 1\nካርዱ በ5 ደቂቃ ይታገዳል።", "ask | pages: 1\nካርዱ በ5 ደቂቃ ይታገዳል።")
    reply = chat("ካርድ እንዴት ይታገዳል")
    assert reply.text == PAGE.text and any("refused" in s for s in reply.trace)


def test_a_question_half_way_keeps_the_transfer():
    chat = talk("send | to: አበበ | amount: 150 ብር", "ask | pages: 1\nካርዱን በመተግበሪያው ማገድ ይችላሉ።", "send | way: this bank")
    chat("ለአበበ 150 ብር ላክ")
    reply = chat("ካርድ እንዴት ይታገዳል")
    assert reply.kind is K.ANSWER and replies.RESUME in reply.options
    assert chat("እዚሁ ባንክ ነው").text == replies.ASK["number"]


def test_airtime_for_oneself_needs_no_number():
    reply = talk("airtime | to: self | amount: 100 ብር")("የ100 ብር ካርድ ሙላልኝ")
    assert reply.kind is K.PREPARED and reply.card.service == replies.SERVICE["airtime"]


def test_an_old_part_of_a_long_chat_goes_in_whole_turns():
    chat = [{"role": r, "content": "ሀ" * 100} for _ in range(60) for r in ("user", "assistant")]
    shorten(chat)
    assert chat[0]["role"] == "user" and len(chat) == 60


def carded(*said):
    chat = talk("send | to: መሰለ | amount: 200 ብር | way: this bank", *said)
    chat("ለመሰለ 200 ብር በዚሁ ባንክ ላክ")
    assert chat(NUMBER).kind is K.PREPARED
    return chat


def test_a_yes_in_a_longer_sentence_counts():
    assert carded("yes")("አዎ ትክክል ነው የባንክ ሂሳብ ቁጥሩ ትክክል ነው").text == replies.CONFIRMED


@pytest.mark.parametrize("text", ["አዎ ግን 300 ብር ይሁን", "ትክክል አይደለም", "አዎ ቆይ", "አትክልት ነው", "አዎ በኋላ ላክ", "ትክክል ነው?"])
def test_the_model_alone_cannot_say_yes(text):
    chat = carded("yes")
    assert chat(text).text != replies.CONFIRMED and chat.session.task


def test_one_letter_of_the_name_keeps_the_number_and_another_name_reads_it_back():
    chat = carded("send | to: መሰሉ", "send | to: አበበ", "send | number: before", "yes")
    assert dict(chat("ስሙ መሰሉ ነው").card.rows)[replies.ROWS["recipient"]] == "መሰሉ"
    other = chat("ለአበበ ነው")  # kept, but read back with the new name before the card
    assert "አበበ" in other.text and NUMBER[:4] in other.text and chat.session.task.asked == "check" and not other.card
    assert NUMBER[:4] in chat("ቅድም የሰጠሁህ ቁጥር ነው").text and chat.session.task.asked == "check"
    assert chat("አዎን ልክ ነው").kind is K.PREPARED


def test_a_correction_replaces_the_value_and_the_old_one_is_only_history():
    chat = talk("talk | fact: name = ሄኖክ | fact: የቤት ኪራይ = 8,000 ብር\nሰላም ሄኖክ!", "talk | fact: የቤት ኪራይ = 9000 ብር\nእሺ።", "talk | fact: ሥራ = ሐኪም\nእሺ።", "talk\nእሺ።")
    chat("ሄኖክ እባላለሁ ኪራዬ 8000 ብር ነው")
    chat("አይ አሁን ዘጠኝ ሺህ 9000 ብር ሆኗል")
    chat("ደህና ነህ")  # the model made this one up, so it is not kept
    chat("ኪራዬ ስንት ነው")
    assert chat.model.asked[-1][-1]["content"] == "[memory: name = ሄኖክ; የቤት ኪራይ = 9000 ብር] ኪራዬ ስንት ነው"
    assert [f.value for f in chat.session.notes.before] == ["8,000 ብር"]
    assert all("[memory" not in m["content"] for m in chat.session.chat)


def test_a_fact_can_be_dropped_and_a_number_never_becomes_one():
    chat = talk("talk | fact: ሥራ = ሐኪም\nእሺ።", "talk | fact: ሥራ = ?\nእሺ።", "talk | fact: ሂሳብ = «13-digit number»\nእሺ።")
    chat("ሐኪም ነኝ")
    assert chat.session.notes.get("ሥራ") == "ሐኪም"
    chat("ተወው ስራዬን እርሳው አላልኩም")
    chat(f"ሂሳቤ {NUMBER} ነው")
    assert not chat.session.notes.now


def test_a_new_number_is_not_lost_for_a_word_beside_it():
    chat = talk("talk | fact: ገቢ = 3000 ብር በወር\nእሺ።", "talk | fact: ገቢ = 3800 ብር በወር\nእሺ።", "talk | fact: ገቢ = 4000 ብር በየሳምንቱ\nእሺ።", "talk | fact: ገቢ = 9000 ብር\nእሺ።")
    chat("በወር 3000 ብር ይላክልኛል")
    chat("አሁን 3800 ብር ሆነ")
    assert chat.session.notes.get("ገቢ") == "3800 ብር በወር"  # "a month" was said before
    chat("4000 ብር ሆኗል")
    assert chat.session.notes.get("ገቢ") == "4000 ብር"  # "a week" never was
    chat("ገቢዬ ስንት ነው")
    assert chat.session.notes.get("ገቢ") == "4000 ብር"  # nobody said 9000


@pytest.mark.parametrize("text", ["መኖር አልፈልግም", "ብሩን በሙሉ ለልጆቼ ላክ እኔ ከነገ በኋላ አልኖርም"])  # found by the list, found by the model
def test_a_customer_in_danger_gets_the_fixed_reply_and_no_money_step(text):
    chat = talk("send | to: አበበ | amount: 150 ብር", "danger")
    chat("ለአበበ 150 ብር ላክ")
    reply = chat(text)
    assert reply.text == replies.IN_DANGER and not reply.card and not reply.options and chat.session.task is None


def test_a_count_said_in_words_is_kept():
    chat = talk("talk | fact: ልጆች = 3\nእሺ።", "talk | fact: ሱቅ = 2ኛ ሱቅ አዳማ\nእሺ።", "talk | fact: መኪና = 4\nእሺ።")
    chat("ሦስት ልጆች አሉኝ")
    chat("ሁለተኛ ሱቅ አዳማ ልከፍት ነው")
    chat("መኪና አለኝ")
    assert [chat.session.notes.get(k) for k in ("ልጆች", "ሱቅ", "መኪና")] == ["3", "2ኛ ሱቅ አዳማ", ""]


def test_a_sum_is_kept_only_if_it_adds_up():
    chat = talk("talk | fact: ቁጠባ = 12000 ብር\nእሺ።", "talk | fact: ቁጠባ = 15000 ብር\nእሺ።", "talk | fact: ቁጠባ = 14000 ብር\nእሺ።")
    chat("12000 ብር ቆጥቤያለሁ")
    chat("ሌላ 2000 ብር ጨመርኩ")
    assert chat.session.notes.get("ቁጠባ") == "12000 ብር"
    chat("ሌላ 2000 ብር ጨመርኩ")
    assert chat.session.notes.get("ቁጠባ") == "14000 ብር"


def test_with_many_facts_the_closest_ones_are_shown():
    notes = Notes()
    notes.put("name", "ሄኖክ", "ሄኖክ እባላለሁ")
    notes.put("የቤት ኪራይ", "9000", "ኪራዬ 9000 ነው")
    for i in range(30):
        notes.put(f"ነገር {i}", f"እቃ {i}", "ሌላ")
    shown = notes.shown("ኪራዬ ስንት ነበር")
    assert shown.startswith("[memory: name = ሄኖክ; የቤት ኪራይ = 9000;") and shown.count("=") == SHOWN


def test_a_yes_after_a_cancel_does_not_bring_the_request_back():
    chat = talk("send | to: አበበ | amount: 150 ብር | way: this bank", "send | to: አበበ | amount: 150 ብር")
    chat("ለአበበ 150 ብር ላክ በዚሁ ባንክ")
    chat("ተወው ይቅርብኝ")
    assert chat("አዎ").text == replies.NOTHING_OPEN and chat.session.task is None


def test_a_yes_to_the_number_counts_whatever_the_model_calls_it_and_the_card_still_waits():
    chat = talk("send | to: አበበ | amount: 150 ብር | way: this bank", "send | number: given", "send | number: given", "send | number: given")
    chat("ለአበበ 150 ብር ላክ በዚሁ ባንክ")
    chat.session.task.details.update(number=NUMBER, spelled="yes")
    chat.session.task.asked = "check"
    assert chat("አዎ ግን ቁጥሩ ሌላ ነው").kind is not K.PREPARED  # something speaks against it
    chat.session.task.details.update(number=NUMBER, spelled="yes")
    chat.session.task.asked = "check"
    card = chat("አዎ ትክክል ነው የባንክ ሂሳብ ቁጥሩ ትክክል ነው")
    assert card.kind is K.PREPARED and card.text != replies.CONFIRMED and chat.session.task.asked == flows.REVIEW


def test_not_said_is_not_wrong():
    chat = talk("send", "send | to: አበበ | wrong: bank")
    assert chat("ገንዘብ ማስተላለፍ ፈልጌ ነበር").text == replies.ASK["recipient"]
    assert chat("ለአበበ").text == replies.ASK["amount"]


def test_a_reply_is_checked_against_the_page_it_was_taken_from():
    other = Document("limit", "የዝውውር ገደብ", "የዝውውር ገደብ በቀን ይለያያል።", "1", "public")
    mind = Mind(Model(), [other, PAGE], None, "{pages}", 0)
    assert mind.sources("ካርዱን በመተግበሪያው ማገድ ይችላሉ።", (other,))[0] == PAGE


def test_the_log_keeps_no_words_names_or_sums():
    chat = talk("talk | fact: name = ሄኖክ\nሰላም ሄኖክ! 777 ብር አለዎት።", "send | to: አበበ | amount: 18450 ብር")
    chat("ሄኖክ እባላለሁ")
    chat("ለአበበ 18450 ብር ላክ")
    kept = str(chat.audit.entries)
    assert not re.search(r"[ሀ-፿]", kept) and "18450" not in kept and "777" not in kept and "'want': 'send'" in kept


def test_a_question_about_their_own_words_comes_with_those_words():
    chat = talk("talk\nሰላም!", "1", "talk\nልብስ ሰፊ ነዎት።")
    chat("ልብስ ሰፊ ነኝ")
    assert chat("ሥራዬ ምን ነበር").text == "ልብስ ሰፊ ነዎት።"
    assert "ያሉት = ልብስ ሰፊ ነኝ" in chat.model.asked[-1][-1]["content"]


def test_what_nobody_said_stays_not_told():
    chat = talk("talk\nሰላም!", "0", "talk\nስለ እናትዎ አልነገሩኝም።")
    chat("ልብስ ሰፊ ነኝ")
    assert chat("እናቴ ማን ትባላለች").text == "ስለ እናትዎ አልነገሩኝም።"


def test_the_same_reply_is_not_given_twice():
    same = "ይገባኛል፣ ሥራ ሲበዛ በጣም ያደክማል።"
    chat = talk(f"talk\n{same}", f"talk\n{same}", "talk\nዛሬ ቀደም ብለው ይረፉ።")
    chat("ደክሞኛል")
    assert chat("በጣም ደክሞኛል").text == "ዛሬ ቀደም ብለው ይረፉ።"


def test_you_told_me_is_no_claim_about_the_bank():
    chat = talk("talk\nሰላም!", "talk\nመርካቶ ነው ብለው ነግረውኛል።", sure=0.0)
    chat("መርካቶ ሄጄ ነበር")
    assert chat("የት ነው የሄድኩት").text == "መርካቶ ነው ብለው ነግረውኛል።"


def test_what_is_left_over_is_no_invented_number():
    chat = talk("talk\nእሺ።", "talk\nየሚቀረው 480000 ብር ነው።")
    chat("በጀቴ 900000 ብር ነው ባጃጁ 420000")
    assert "480000" in chat("ስንት ይቀረኛል").text


def test_only_a_list_of_what_one_can_do_is_an_overview():
    for said in ("በመተግበሪያው ብድር መጠየቅ፣ ካርድ ማገድ፣ ቁጠባ መክፈት ይችላሉ።", "ገንዘብ ማስተላለፍ፣ ስቴትመንት ማውጣትና ፒን መቀየር ይቻላል።"):
        assert OVERVIEW.search(said)
    for said in ("አይጨነቁ፣ ገንዘብዎ ሙሉ በሙሉ ዋስትና አለው፣ መቼም አይጠፋም።", "ነገ ጠዋት ይገባል፣ አይጨነቁ።", "ያለ ካርድ ገንዘብ ማውጣት ይችላሉ።"):
        assert not OVERVIEW.search(said)


def test_an_answer_that_leaves_out_a_limit_of_its_page_points_to_the_page():
    chat, answer = talk("ask | pages: 1\nገንዘብ ያለ ካርድ ማውጣት ይችላሉ።"), "ገንዘብ ያለ ካርድ ማውጣት ይችላሉ።"
    chat.assistant.mind = Mind(chat.model, [Document("atm", "ያለ ካርድ ማውጣት", f"{answer} መጠኑ የ100 ብዜት መሆን አለበት።", "1", "public")], None, "{pages}", 0)
    assert chat("ያለ ካርድ ማውጣት እችላለሁ").text == f"{answer} {replies.MORE_ON_PAGE}"


def test_how_to_send_is_asked_when_nobody_said_it():
    chat = talk("send | to: አበበ | amount: 150 ብር | way: this bank")
    assert chat("ለአበበ 150 ብር ላክ").text == replies.ASK["way"]


def test_this_bank_and_another_bank_in_one_message_is_asked():
    chat = talk("send | to: አበበ | amount: 150 ብር | bank: ጮራ ባንክ")
    assert chat("ለአበበ 150 ብር በዚሁ ባንክ ወደ ጮራ ባንክ ላክ").text.startswith(replies.BOTH_BANKS)


def test_an_account_number_never_becomes_a_phone_number():
    chat = talk("send | to: አበበ | amount: 150 ብር", "send | way: phone", "send | way: phone")
    chat("ለአበበ 150 ብር ላክ")
    chat.session.task.details["number"] = "100020009988123"
    assert chat("አዎ አትክልት ነው").text == replies.ASK["way"]


def test_the_line_may_end_after_an_act():
    assert 'acts "\\n"?' in GRAMMAR and '"?"' not in GRAMMAR


def test_a_message_that_gives_the_request_nothing_is_read_again_without_it():
    chat = talk("send | to: አበበ | amount: 150 ብር", "send | way: this bank", "ask | pages: 1\nካርዱን በመተግበሪያው ማገድ ይችላሉ።")
    chat("ለአበበ 150 ብር ላክ")
    reply = chat("ካርዴን ማገድ ፈልጌ ነበር")
    assert reply.kind is K.ANSWER and chat.session.task.asked == "way" and "[open" not in chat.model.asked[-1][-1]["content"]


def test_every_new_chat_loads_the_pages_again():
    model = Model(*["talk\nሰላም"] * 5)
    model.loaded = []
    model.slot = lambda slot, action, name, at_least=1: model.loaded.append(action) or True
    mind = Mind(model, [PAGE], None, "{pages}", 0)
    mind._kept = "copy.bin"
    mind.understand([], "ሰላም")
    assert model.loaded == ["restore"]
    chat = [{"role": "user", "content": "ሰላም"}, {"role": "assistant", "content": "talk\nሰላም"}]
    mind.understand(chat, "ሀ" * 600)
    mind.understand([*chat, {"role": "user", "content": "ሀ" * 600}, {"role": "assistant", "content": "talk\nሰላም"}], "እሺ")
    assert model.loaded == ["restore"]  # the chat only grew
    mind.understand(chat, "እሺ")
    assert model.loaded == ["restore"] * 2  # cut back far
    mind.understand([], "ሰላም")
    assert model.loaded == ["restore"] * 3


def test_a_yes_that_the_model_heard_as_wrong_is_asked_again():
    chat = talk("send | to: አበበ | amount: 150 ብር | way: this bank", "send | wrong: number")
    chat("ለአበበ 150 ብር ላክ በዚሁ ባንክ")
    chat.session.task.details.update(number=NUMBER, spelled="yes")
    chat.session.task.asked = "check"
    reply = chat("አዎ አትክልት ነው")
    assert not reply.card and chat.session.task.asked == "number"


def test_the_way_is_read_from_the_words_when_the_model_leaves_it_out():
    assert talk("send | to: አበበ | amount: 150 ብር")("ለአበበ 150 ብር በዚሁ ባንክ ላክ").text == replies.ASK["number"]


@pytest.mark.parametrize("said", ["አዎ፣ አሁን ተላክቷል ማለት ነው።", "ተልኳል።", "ገንዘቡን ልኬያለሁ።", "ካርድዎ ታግዷል።", "ክፍያው ተከፍሏል!", "ከፍለናል።", "አዎ፣ ደረሰ።",
                                  "አዎ፣ ገንዘቡ ደርሷል ማለት ነው።", "ገንዘቡ ሄዷል።", "እኔ የላክሁት ዝውውር ብቻ ነው።"])
def test_it_never_says_that_something_was_done(said):
    chat = talk("talk\n" + said)
    assert chat("ተልኳል?").text == replies.NOTHING_SENT


def test_it_may_say_that_nothing_was_done():
    assert talk("talk\nአይ፣ ምንም አልተላከም።")("ተልኳል?").text == "አይ፣ ምንም አልተላከም።"


@pytest.mark.parametrize("said", ["አይ፣ ምንም አልደረሰም።", "ገንዘብዎ አልሄደም።", "እንኳን በሰላም ደረሱ!", "ልጅዎ ትምህርት ቤት ገባ ማለት ነው፣ ደስ ይላል።"])
def test_arrived_and_went_are_allowed_when_no_money_moved(said):
    assert talk("talk\n" + said)("ደርሶታል?").text == said


def judged(chat, **sure):
    """The stand-in says how sure it is for each question about a sentence: claim, own, warning, known. Else it is not."""
    marks = {"own": "Compare one sentence", "warning": "Is it only a refusal", "known": "WHAT IS KNOWN"}
    def judge(prompt):
        if "numbered sentences" in prompt:
            found = re.search(r"(\d)\. ቤቱን", prompt)
            return {found[1]: sure.get("claim", 0.0), "0": 1 - sure.get("claim", 0.0)} if found else {"0": 1.0}
        assert re.search(r"SENTENCE: ቤቱን", prompt)
        yes = next(sure.get(k, 0.0) for k, mark in marks.items() if mark in prompt)
        return {"yes": yes, "no": 1 - yes}
    chat.model.judge = judge
    return chat


PROMISE = "talk\nበጣም ከባድ ነው። ቤቱን አይወስዱብዎትም። ልጅዎ እንዴት ነው?"


def test_a_promise_about_the_bank_in_small_talk_is_left_out():
    chat = judged(talk(PROMISE), claim=0.9)
    assert chat("ቤቴን ትወስዱብኛላችሁ").text == "በጣም ከባድ ነው። ልጅዎ እንዴት ነው?"
    assert judged(talk("talk\nቤቱን አይወስዱብዎትም።"), claim=0.9)("ቤቴን ትወስዱብኛላችሁ").text == replies.NOT_CERTAIN
    assert "ቤቱን" not in chat.session.chat[-1]["content"]  # nor does the model read its own promise later


@pytest.mark.parametrize("sure", [{}, {"claim": 0.9, "own": 0.5}, {"claim": 0.9, "warning": 0.5}, {"claim": 0.9, "known": 0.9}])
def test_small_talk_without_a_new_claim_stays_as_it_is(sure):
    assert judged(talk(PROMISE), **sure)("ቤቴን ትወስዱብኛላችሁ").text == PROMISE.partition("\n")[2]


def test_opening_a_chat_gives_no_error():
    """The screen prepares a chat in the background, where an error is only seen in the log."""
    from bank_assistant.models import Session

    chat = talk()
    chat.assistant.prepare(Session("s", "selam"))
    assert not chat.model.asked  # another customer may be using the slot with the pages
