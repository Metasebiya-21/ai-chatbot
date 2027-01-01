"""Sums over the customer's transactions. All made up. The expected figures were added by hand from demo_transactions.py."""

from datetime import date, timedelta
from decimal import Decimal

import pytest

from bank_assistant import named, planning, replies, spending
from bank_assistant.adapters.demo_bank import DemoBank
from bank_assistant.adapters.demo_transactions import made_up
from bank_assistant.adapters.mind import one_question
from bank_assistant.models import Transaction
from bank_assistant.spending import Known, Look, ethiopian, gregorian, look_up, month_of, spans
from bank_assistant.wire import to_json
from test_understand import talk

TODAY = date(2027, 1, 1)  # 23 Tahsas 2019
ROWS = made_up("selam", TODAY, Decimal("18450.75"))


def facts(**look):
    return look_up(Look(**look), ROWS, TODAY).facts


@pytest.mark.parametrize("day, year, month, d", [
    (date(2023, 9, 11), 2015, 13, 6), (date(2023, 9, 12), 2016, 1, 1), (date(2024, 9, 11), 2017, 1, 1), (date(2026, 9, 11), 2019, 1, 1),
    (date(2027, 1, 1), 2019, 4, 23), (date(2027, 1, 7), 2019, 4, 29), (date(2027, 9, 11), 2019, 13, 6), (date(2027, 9, 12), 2020, 1, 1)])
def test_ethiopian_dates(day, year, month, d):
    assert ethiopian(day) == (year, month, d) and gregorian(year, month, d) == day


def test_every_day_belongs_to_one_month():
    for n in range(1500):
        day = date(2024, 1, 1) + timedelta(n)
        first, last = month_of(day)
        assert first <= day <= last and month_of(last + timedelta(1), 1) == (first, last)


def test_an_unfinished_month_is_compared_with_the_same_days():
    span, before = spans(Look(), TODAY)
    assert (span.first, span.last) == (date(2026, 12, 10), TODAY) and (before.first, before.last) == (date(2026, 11, 10), date(2026, 12, 2))


def test_money_in_and_out():
    said = facts(what="total")
    assert "23,901 ብር" in said[0] and "27,500 ብር" in said[1] and "3,599 ብር" in said[2]  # the 1,000 to the own account is in neither


def test_one_type_with_the_month_before():
    said = " ".join(facts(what="total", kind="bill"))
    assert "4,399 ብር" in said and "4,354 ብር" in said and "በ45 ብር ጨምሯል" in said


def test_compare_names_what_rose_and_fell():
    said = " ".join(facts(what="compare"))
    assert "23,901 ብር" in said and "21,156 ብር" in said and "በ2,745 ብር ጨምሯል" in said
    assert "ናርዶስ ኃይሌ ንጉሤ፣ ከ0 ብር ወደ 1,850 ብር" in said and "ፈለቀ ጎዳና ትራንስፖርት አ.ማ፣ ከ1,650 ብር ወደ 630 ብር" in said


CAFE = "ዘነበች እና ልጆቿ ኃ.የተ.የግ.ማ"


def test_feedback_asks_what_it_was_for_before_it_says_what_could_be_saved():
    found = look_up(Look("review"), ROWS, TODAY)
    said = " ".join(found.facts)
    assert "ፈለቀ ጎዳና ትራንስፖርት አ.ማ የተከፈለው በ1,020 ብር ቀንሷል" in said and "ከ780 ብር ወደ 2,070 ብር ጨምሯል" in said and "ይተርፋል" not in said
    assert found.ask == CAFE and CAFE in found.facts[-1]
    told = look_up(Look("review"), ROWS, TODAY, known=Known({CAFE: "ካፌ"}))
    assert not told.ask and f"ለ{CAFE} «ካፌ» የሚከፈለው ወደ ባለፈው ወር መጠን ቢመለስ 1,290 ብር ይተርፋል" in told.facts[-1]


def test_a_purpose_is_never_guessed():
    assert "7,500 ብር" in facts(what="total", about="ኪራይ")[0]  # the customer wrote it as the reason
    unknown = " ".join(facts(what="total", about="ታክሲ"))
    assert "አልተገኘም" in unknown and "የትኛው እንደሆነ" in unknown
    known = Known({"ፈለቀ ጎዳና ትራንስፖርት አ.ማ": "ታክሲ"})
    assert "630 ብር" in look_up(Look("total", about="ታክሲ"), ROWS, TODAY, known=known).facts[0]
    assert all(t.party or t.kind in ("cash", "fees", spending.OWN) for t in ROWS)


def test_what_the_customer_says_about_a_payment_is_kept():
    c = chat("look", "what: compare | side: out", "ለናርዶስ ኃይሌ ንጉሤ 1,850 ብር ከፍለዋል፣ ለምን ነበር? በ2,745 ብር ጨምሯል።",
             "look", "what: note | about: ልብስ", "ለልብስ መሆኑን ይዣለሁ፣ 1,850 ብር ነው።", "look", "what: total | side: out | about: ልብስ", "ለልብስ 1,850 ብር አውጥተዋል።")
    c("ካለፈው ወር ጋር አወዳድርልኝ")
    assert c.session.asking == "ናርዶስ ኃይሌ ንጉሤ"
    c("ለልብስ ነው")
    assert c.session.known.purposes == {"ናርዶስ ኃይሌ ንጉሤ": "ልብስ"} and not c.session.asking
    assert "1,850" in c("ለልብስ ስንት አወጣሁ").text


def test_two_people_with_one_name_are_both_named():
    rows = [*ROWS, Transaction(TODAY, "out", Decimal(70), "transfer", "አበበ ለገሰ ቶላ")]
    assert "አበበ ተስፋዬ ወልዴ / አበበ ለገሰ ቶላ" in look_up(Look("total", who="አበበ"), rows, TODAY).facts[0]


def test_three_months():
    found = look_up(Look("list", "3 months"), ROWS, TODAY)
    assert found.rows[0].day >= found.rows[-1].day > date(2026, 10, 2) and any(t.kind == spending.OWN for t in found.rows)
    assert "በመስከረም" in facts(what="compare", period="3 months")[0]


def test_a_person_by_name_and_nothing_found():
    assert "1,500 ብር፣ 1 ጊዜ" in facts(what="total", period="this month", side="out", who="ለአበበ")[0]
    assert "3,500 ብር፣ 2 ጊዜ" in facts(what="total", side="out", who="ለአበበ")[0]
    said = facts(what="list", side="in", who="አበበ")
    assert "አልተገኘም" in said[0] and "ስም" not in said[0]
    assert "ስም" in facts(what="total", who="እናቴ")[0]  # the bank knows her by her name


def test_every_look_gives_facts_in_every_period():
    for rows in (ROWS, [], [Transaction(TODAY, "out", Decimal("10.50"), "payment", "ቶላ ዲባባ")]):
        for what in spending.WHATS:
            for side in ("", "in", "out"):
                for kind in ("", *spending.KINDS):
                    for look in (*(Look(what, p, side=side, kind=kind) for p in spending.PERIODS), *(Look(what, month=m, side=side, kind=kind) for m in spending.MONTHS)):
                        assert look_up(look, rows, TODAY).facts


def chat(*said):
    c = talk(*said)
    c.assistant._base._bank = bank = DemoBank(__import__("pathlib").Path(__file__).parents[1] / "data" / "demo_bank.json")
    bank.today = TODAY
    return c


def test_the_model_explains_and_a_wrong_number_never_shows():
    c = chat("look", "what: total | side: out | kind: bill", "ለቢል 4,399 ብር ከፍለዋል።", "look", "what: total | side: out | kind: bill", "ለቢል 4,000 ብር ከፍለዋል።")
    assert c("ለቢል ስንት ከፈልኩ").text == "ለቢል 4,399 ብር ከፍለዋል።"
    assert c.session.figures  # so its sound is never kept for other customers
    wrong = c("ለቢልስ").text
    assert "4,000" not in wrong and "4,399 ብር" in wrong


def test_the_list_is_on_the_screen():
    c = chat("look", "what: list | period: 3 months", "ዝርዝሩ ከታች ነው።")
    rows = to_json(c("የሦስት ወር ግብይቶቼን አሳየኝ"))["transactions"]
    assert len(rows) > 50 and rows[0] == {"day": "ታኅሣሥ 22", "party": "ሙሉጌታ አበራ ደምሴ", "type": "የነጋዴ ክፍያ", "reason": "", "side": "out", "amount": "890 ብር", "balance": ""}


def test_the_bank_does_not_answer():
    c = chat("look", "what: total")
    c.session.customer_id = "yonas"
    assert c("ስንት አወጣሁ").text == replies.NO_ACCOUNT_DATA


def test_more_never_becomes_less():
    c = chat("look", "what: compare | side: out | who: ፈለቀ", "ለፈለቀ ጎዳና በ1,020 ብር ጨምሯል።", "look", "what: loans")
    assert "በ1,020 ብር ቀንሷል" in c("ለፈለቀ ካለፈው ወር ጨመርኩ?").text
    c.model.said[:0] = ["look", "what: total | period: this month | side: out | who: ፈለቀ", "ለፈለቀ የወጣው 350 ብር ነው።"]  # the largest single one
    assert "630 ብር" in c("ለፈለቀ ስንት ነው?").text
    c.model.said[:0] = ["look", "what: review", "ለዘነበች የሚከፍሉትን በ780 ብር መቀነስ ይችላሉ።"]  # 780 is what it was, not what could be saved
    assert "በ780 ብር" not in c("ምን ልቀንስ?").text
    assert c("እዳ አለብኝ?").text == spending.NO_LOANS  # the model is not asked


def test_the_balance_is_explained_entry_by_entry():
    found = look_up(Look("balance"), ROWS, TODAY, Decimal("18450.75"))
    said = " ".join(found.facts)
    assert "22,662.75" in said and "4,212 ብር" in said and "22 ብር (የኤቲኤም ክፍያ 10 ብር፣ የማስተላለፊያ ክፍያ 12 ብር)" in said and "ያልተብራራ" not in said
    assert found.rows[0].balance == Decimal("18450.75")
    for newer, older in zip(found.rows, found.rows[1:]):
        assert older.balance + (newer.amount if newer.side == "in" else -newer.amount) == newer.balance


def test_a_difference_that_the_entries_do_not_explain_is_said():
    assert "ያልተብራራ ልዩነት፦ 300 ብር" in look_up(Look("balance"), ROWS, TODAY, Decimal("18150.75")).facts[-1]


def test_a_missing_sum_is_found_alone_or_with_its_charge_or_not_at_all():
    first = lambda amount: look_up(Look("balance", amount=amount), ROWS, TODAY, Decimal("18450.75")).facts[0]
    assert "ሙሉጌታ አበራ ደምሴ" in first("890") and "የማስተላለፊያ ክፍያ 12 ብር" in first("1012") and "አልተገኘም" in first("555")


def test_no_made_up_account_ever_goes_below_zero():
    bank = DemoBank(__import__("pathlib").Path(__file__).parents[1] / "data" / "demo_bank.json")
    for n in range(0, 400, 7):
        bank.today = TODAY + timedelta(n)
        assert all(t.balance >= 0 for c in ("selam", "dawit", "hana") for t in bank.transactions(c)), bank.today


def test_one_question_in_a_reply():
    assert one_question("ይቅርታ። ስንት ነው? መቼ ነው? ዝርዝሩ ከታች ነው።") == "ይቅርታ። ስንት ነው? ዝርዝሩ ከታች ነው።"


def test_a_bonus_is_planned_step_by_step():
    c = chat("feeling: happy | wants: plan", "money = 10,000 ብር", "እንኳን ደስ አለዎት! ለምን ይፈልጉታል?",
             "feeling: happy | wants: plan", "ጉዞ = 4,000 ብር | ቁጠባ = ግማሽ", "ያልተመደበው 1,000 ብር ነው።",
             "feeling: happy | wants: plan", "ስጦታ = ?", "ለስጦታው 700 ብር ይበቃል።")
    c("10,000 ብር ቦነስ አገኘሁ!")
    assert c("ለጉዞ 4,000 ብር፣ ግማሹን ደግሞ ልቆጥብ").text == "ያልተመደበው 1,000 ብር ነው።"
    assert "700" not in c("ስጦታም ልገዛ ነው").text  # a price that nobody said
    assert c.session.plan.goals == {"ጉዞ": 4000, "ቁጠባ": 5000, "ስጦታ": None}


def test_until_the_next_salary():
    rows, now = made_up("dawit", TODAY, Decimal("1042")), Decimal("1042")
    assert planning.next_salary(rows, TODAY) == date(2027, 1, 9)  # 1 Tir, 8 days
    said = " ".join(planning.facts(planning.Plan(), rows, TODAY, now))
    assert "8 ቀን ቀርቷል" in said and "በቀን ማውጣት የሚቻለው፦ 130 ብር" in said
    assert "የሚጎድለው፦ 458 ብር" in " ".join(planning.facts(planning.Plan(goals={"ስጦታ": Decimal(1500)}), rows, TODAY, now))


def test_rent_that_is_still_due_is_kept_aside():
    early = date(2026, 12, 10)  # 1 Tahsas: rent comes on the 2nd
    rows = made_up("selam", early, Decimal("9000"))
    assert ("ከበደ መንግሥቱ አያሌው", Decimal(7500)) in planning.still_due(rows, early, planning.next_salary(rows, early))


def test_a_name_must_be_in_the_data_and_its_sum_must_be_its_own():
    found = look_up(Look("balance", amount="1012"), ROWS, TODAY, Decimal("18450.75"))
    wrong = lambda *names, told="", about="": named.wrong(list(names), found.facts, found.rows, told, about)
    assert not wrong(("አልማዝ", "1,000"), ("ሙሉጌታ አበራ ደምሴ", "890"), ("ሙሉጌታ", ""))
    assert wrong(("ሱቅ", "890"))  # what kind of business it is stands nowhere
    assert wrong(("ጥሩ", "1,000")) == wrong(("አልማዛ", "")) == "a name that is not in the data"
    assert wrong(("አልማዝ", "890")) == wrong(("ዘነበች", "1,000")) == "a sum that is not this name's"
    assert not wrong(("እናትዎ", "500"), told="ለእናቴ 500 ብር") and wrong(("እህትዎ", "500"), told="ለእናቴ 500 ብር")
    parties = tuple(t.party for t in ROWS)
    groups = look_up(Look("groups"), ROWS, TODAY).facts
    assert named.wrong([("በደ መንግሥቱ", "7,500")], groups, (), "", "", parties) and not named.wrong([("ከበደ መንግሥቱ", "7,500")], groups, (), "", "", parties)
    assert named.broken("ለቤት ኪራይ በደ መንግሥቱ አያሌው 7,500 ብር", parties) and not named.broken("ለከበደ መንግሥቱ አያሌው 7,500 ብር፣ ለዘነበች እና ልጆቿ ኃ.የተ.የግ.ማ", parties)
    person = look_up(Look("total", who="አበበ"), ROWS, TODAY)
    assert look_up(Look("total", who="አበበስ"), ROWS, TODAY).main == person.main
    assert not named.wrong([("አበበ", "3,500")], person.facts, (), "", "አበበ")


def test_a_reply_with_a_wrong_name_is_never_shown():
    c = chat("look", "what: balance", "ትልቁ ወጪ ለጥሩ 1,000 ብር ነው።", "names: ጥሩ = 1,000")
    reply = c("ብሬ ቀንሷል፣ ለምን?")
    assert "ጥሩ" not in reply.text and "22,662.75" in reply.text and reply.transactions


def test_a_record_with_only_a_beneficiary_is_enough():
    bare = [Transaction(t.day, t.side, t.amount, "", t.party, t.balance) for t in ROWS]
    assert "ናርዶስ ኃይሌ ንጉሤ፣ ከ0 ብር ወደ 1,850 ብር" in " ".join(look_up(Look("compare"), bare, TODAY).facts)
    assert look_up(Look("review"), bare, TODAY).ask and "22,662.75" in " ".join(look_up(Look("balance"), bare, TODAY, Decimal("18450.75")).facts)
    assert planning.next_salary(bare, TODAY) is None and planning.facts(planning.Plan(), bare, TODAY, Decimal(900))


def test_one_sum_gives_its_beneficiary():
    assert "ናርዶስ ኃይሌ ንጉሤ" in look_up(Look("total", side="in", amount="1850"), ROWS, TODAY, Decimal("18450.75")).facts[0]
    assert "ጮራ ምሕንድስና" in " ".join(facts(what="total", side="in", kind="salary"))


def test_an_answer_belongs_to_the_one_just_talked_about():
    known, said = Known(), {"what": "note", "about": "አትክልት"}
    assert spending.note(known, ROWS, said, "", "ፋጡማ") and known.purposes == {"ፋጡማ አህመድ ሁሴን": "አትክልት"}


def test_a_note_belongs_to_the_only_name_in_the_last_reply():
    c = chat("look", "what: list | side: out | sort: largest", "ትልቁ ወጪ ለናርዶስ ኃይሌ ንጉሤ የተከፈለው 1,850 ብር ነው።", "look", "what: note | about: ልብስ", "ለልብስ 1,850 ብር ከፍለዋል።")
    c("ትልቁ ወጪዬ ምንድነው")
    c("ልብስ ነው")
    assert c.session.known.purposes == {"ናርዶስ ኃይሌ ንጉሤ": "ልብስ"}


def test_a_note_keeps_the_direction_of_the_money():
    for who, side in (("ፋጡማ", "ለፋጡማ አህመድ ሁሴን የወጣ"), ("ሄኖክ", "ከሄኖክ ታደሰ በቀለ የገባ")):
        said = {"what": "note", "about": "ብድር", "who": who}
        spending.note(Known(), ROWS, said, "")
        assert side in look_up(Look(**said), ROWS, TODAY).facts[0]
