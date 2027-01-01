"""Sums over the customer's transactions. All made up. The expected figures were added by hand from demo_transactions.py."""

from datetime import date, timedelta
from decimal import Decimal

import pytest

from bank_assistant import replies, spending
from bank_assistant.adapters.demo_bank import DemoBank
from bank_assistant.adapters.demo_transactions import made_up
from bank_assistant.models import Transaction
from bank_assistant.spending import Look, ethiopian, gregorian, look_up, month_of, spans
from bank_assistant.wire import to_json
from test_understand import talk

TODAY = date(2027, 1, 1)  # 23 Tahsas 2019
ROWS = made_up("selam", TODAY)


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
    assert "23,879 ብር" in said[0] and "27,500 ብር" in said[1] and "3,621 ብር" in said[2]  # the 1,000 to the own account is in neither


def test_one_kind_with_the_month_before():
    said = " ".join(facts(what="total", kind="food"))
    assert "3,250 ብር" in said and "3,370 ብር" in said and "በ120 ብር ቀንሷል" in said


def test_compare_names_what_rose_and_fell():
    said = " ".join(facts(what="compare"))
    assert "23,879 ብር" in said and "21,134 ብር" in said and "በ2,745 ብር ጨምሯል" in said
    assert "ልብስና ዕቃ፣ ከ0 ብር ወደ 1,850 ብር" in said and "ትራንስፖርት፣ ከ1,650 ብር ወደ 630 ብር" in said


def test_feedback_says_what_could_be_saved():
    said = " ".join(facts(what="review"))  # not clothes, which were bought in one month only
    assert "ካፌና ምግብ ቤት ወደ ባለፈው ወር መጠን ቢመለስ 1,550 ብር ይተርፋል" in said and "ትራንስፖርት በ1,020 ብር ቀንሷል" in said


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
    for rows in (ROWS, [], [Transaction(TODAY, "out", Decimal("10.50"), "food", "ሱቅ")]):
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
    c = chat("look", "what: total | side: out | kind: food", "ለምግብ 3,250 ብር አውጥተዋል።", "look", "what: total | side: out | kind: food", "ለምግብ 4,000 ብር አውጥተዋል።")
    assert c("ለምግብ ስንት አወጣሁ").text == "ለምግብ 3,250 ብር አውጥተዋል።"
    assert c.session.figures  # so its sound is never kept for other customers
    wrong = c("ለምግብስ").text
    assert "4,000" not in wrong and "3,250 ብር" in wrong


def test_the_list_is_on_the_screen():
    c = chat("look", "what: list | period: 3 months", "ዝርዝሩ ከታች ነው።")
    rows = to_json(c("የሦስት ወር ግብይቶቼን አሳየኝ"))["transactions"]
    assert len(rows) > 50 and rows[0] == {"day": "ታኅሣሥ 22", "party": "የሰፈር ሱቅ", "side": "out", "amount": "890 ብር"}


def test_the_bank_does_not_answer():
    c = chat("look", "what: total")
    c.session.customer_id = "yonas"
    assert c("ስንት አወጣሁ").text == replies.NO_ACCOUNT_DATA


def test_more_never_becomes_less():
    c = chat("look", "what: compare | kind: transport", "ለታክሲ በ1,020 ብር ጨምሯል።", "look", "what: loans")
    assert "በ1,020 ብር ቀንሷል" in c("ለታክሲ ካለፈው ወር ጨመርኩ?").text
    c.model.said[:0] = ["look", "what: total | kind: transport", "ለታክሲ የወጣው 350 ብር ነው።"]  # the largest single one
    assert "630 ብር" in c("ታክሲው ስንት ነው?").text
    c.model.said[:0] = ["look", "what: review", "ለካፌ የሚያወጡትን በ1,000 ብር መቀነስ ይችላሉ።"]  # 1,000 is what it was, not what could be saved
    assert "በ1,000 ብር" not in c("ምን ልቀንስ?").text
    assert c("እዳ አለብኝ?").text == spending.NO_LOANS  # the model is not asked
