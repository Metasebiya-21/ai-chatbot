"""PINs and long numbers said in words. All numbers are made up; wordings by Claude, not checked by a native speaker."""

import pytest

from bank_assistant import balances, facts, memory
from bank_assistant.amharic import hide, mask, names_secret, said_number, spells_number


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


def test_an_account_number_that_starts_with_one_thousand():
    number, rest = said_number("አካውንቱ አንድ ሺህ ሃያ ሁለት ሠላሳ ሦስት አርባ አራት ሃምሳ አምስት ስድስት ነው")
    assert number == "1000223344556" and rest.split() == ["አካውንቱ", "ነው"]
    assert said_number("አንድ ሺህ ሁለት መቶ ሃያ ሦስት አርባ አምስት")[0] == ""  # with "hundred" nobody can be sure
    assert said_number("አንድ ሺህ ብር ላክ")[0] == ""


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
