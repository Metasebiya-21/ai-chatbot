"""PINs and long numbers said in words. All numbers are made up; wordings by Claude, not checked by a native speaker."""

import re

import pytest

from bank_assistant import balances, facts, memory
from bank_assistant.amharic import hide, mask, names_secret, said_number, spaced_numbers, spells_number, writes_secret


@pytest.mark.parametrize("text", [
    "ፒኔ ሰባት አንድ ሦስት ዘጠኝ ነው", "የፒን ቁጥሬ ሰባ አንድ ሠላሳ ዘጠኝ ነው", "ፒኔ 7139 ነው", "ሚስጥር ቁጥሬ ሰባት አንድ ሦስት ዘጠኝ",
    "ስልኬ ዜሮ ዘጠኝ አስራ አንድ ሃያ ሦስት አርባ አምስት ስልሳ ሰባት ነው"])
def test_never_kept(text):
    assert "•••" in hide(text) and facts.secret(text) and not memory.may_tell(text)
    assert facts.apply([], f"+ {text}") == []


@pytest.mark.parametrize("text", [
    "የሱቄ ኪራይ አስራ ሁለት ሺህ አምስት መቶ ሃምሳ ብር ነው", "ሁለት ልጆች አሉኝ", "ኮፒዬን እፈልጋለሁ", "ከአስር ሺህ ሦስት መቶ ሃያ አምስት ብር ተበደርኩ"])
def test_amounts_are_kept(text):
    assert hide(text) == text and not facts.secret(text) and not names_secret(text)


@pytest.mark.parametrize("said", [
    "አንድ ሺህ ሃያ ሁለት ሠላሳ ሦስት አርባ አራት ሃምሳ አምስት ስድስት", "አንድሺህ ሃያሁለት ሠላሳሦስት አርባአራት ሃምሳአምስት ስድስት",  # pairs, joined or not
    "ሺህ ሃያ ሁለት ሠላሳ ሦስት አርባ አራት ሃምሳ አምስት ስድስት", "1 ሺህ 22 33 44 55 6",
    "አንድ ሺህ ሁለት ሁለት ሦስት ሦስት አራት አራት አምስት አምስት ስድስት", "አንድ ሦስት ዜሮ ሁለት ሃያ ሦስት ሠላሳ አራት አርባ አምስት ሃምሳ ስድስት",
    "አንድ ሺህ ሁለት መቶ ሃያ ሦስት ሦስት መቶ አርባ አራት አምስት መቶ ሃምሳ ስድስት"])
def test_one_account_number_in_many_groupings(said):
    readings, rest = said_number(spaced_numbers(f"አካውንቱ {said} ነው"))
    assert [n for n in readings if len(n) == 13] == ["1000223344556"] and rest.split() == ["አካውንቱ", "ነው"]


def test_a_missing_digit_stays_missing():
    assert said_number("አንድ ሺህ ሃያ ሁለት ሠላሳ ሦስት አርባ አራት ሃምሳ አምስት")[0] == {"100022334455"}


@pytest.mark.parametrize("text", ["አንድ ሺህ ሁለት መቶ ሃምሳ", "አንድ ሺህ ብር ላክ", "አንድ ሺህ አምስት መቶ ሰማንያ ሁለት ብር", "አስራ ሁለት ሺህ አምስት መቶ"])
def test_an_amount_is_no_account_number(text):
    assert said_number(text)[0] == set()


def test_joined_number_words_get_their_space_back():
    assert spaced_numbers("አንድሺህ ሃያሁለት ሰላሳሶስትን") == "አንድ ሺህ ሃያ ሁለት ሰላሳ ሶስትን"
    assert spaced_numbers("ሰባት ሁለት ልጆች አንድነት") == "ሰባት ሁለት ልጆች አንድነት"
    assert spaced_numbers("አምድሺ አስራ ሁለት") == "አንድ ሺህ አስራ ሁለት" and spaced_numbers("አምድ ላይ") == "አምድ ላይ"  # misheard
    assert writes_secret("ፒኔ ሰባትአንድሦስትዘጠኝ ነው")


def test_an_amount_is_no_number_to_read():
    assert not spells_number("መቶ ሃምሳ ሺህ ሁለት መቶ ሃያ አምስት ብር")
    assert spells_number("ዜሮ ዘጠኝ አስራ አንድ ሃያ ሦስት")


@pytest.mark.parametrize("text", ["ፒኔ ሰባት አንድ ሦስት ዘጠኝ ነው", "የፒን ቁጥሬ ሰባ አንድ ሠላሳ ዘጠኝ ነው", "ሚስጥር ቁጥሬ ሰባት ሺህ አንድ መቶ ሠላሳ ዘጠኝ"])
def test_a_pin_in_words_is_refused_and_not_logged(text):
    assert balances.writes_secret(text) and "ሰባ" not in mask(text)


@pytest.mark.parametrize("text", ["ፒኔን ሦስት ጊዜ ተሳሳትኩ", "ፒን ለመቀየር ሃያ አራት ሰዓት ይፈጃል?", "ፒኔን ረሳሁት", "ያለ ፒን አንድ ሺህ አምስት መቶ ብር ማውጣት እችላለሁ?"])
def test_a_question_about_the_pin_is_not_refused(text):
    assert not balances.writes_secret(text)


def test_the_log_keeps_amounts_and_hides_a_phone_number():
    assert mask("ለአበበ መቶ ሃምሳ ብር ላክ") == "ለአበበ መቶ ሃምሳ ብር ላክ"
    assert mask("ዜሮ ዘጠኝ አስራ አንድ ሃያ ሦስት አርባ አምስት ስልሳ ሰባት").strip("•") == ""


@pytest.mark.parametrize("said, number", [
    ("አስር ሺህ ሁለት ሃያ ሦስት ሠላሳ አራት አርባ አምስት ስድስት", "1000022334456"), ("መቶ ሺህ ሁለት ሃያ ሦስት ሠላሳ አራት አርባ አምስት", "1000002233445"),
    ("አንድ ሚሊዮን ሃያ ሁለት ሠላሳ ሦስት አርባ አራት", "1000000223344"), ("አንድ ሺህ ዜሮ ዜሮ ዜሮ ሃያ ሁለት ሠላሳ ሦስት አርባ አራት", "1000000223344")])
def test_more_zeros_after_one_thousand(said, number):
    assert [n for n in said_number(said)[0] if re.fullmatch(r"1000\d{9}", n)] == [number]


@pytest.mark.parametrize("text", ["አንድ ሚሊዮን ሁለት መቶ ሃምሳ አምስት", "አስር ሺህ አምስት መቶ ሃያ አንድ", "አንድ መቶ ሺህ"])
def test_a_large_amount_is_no_account_number(text):
    assert said_number(text)[0] == set()
