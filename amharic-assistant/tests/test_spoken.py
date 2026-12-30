"""Amounts read aloud must be exact, so number words are read back to digits and compared."""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from bank_assistant import spoken
from bank_assistant.adapters.audit import MemoryAudit
from bank_assistant.adapters.demo_bank import DemoBank
from bank_assistant.build import build_assistant
from bank_assistant.models import Session

DATA = Path(__file__).resolve().parents[1] / "data"
VALUE = {w: i for i, w in enumerate(spoken._UNITS)} | {w: i * 10 for i, w in enumerate(spoken._TENS) if w} | {"አስራ": 10}
SCALE = {"መቶ": 100, "ሺህ": 1000, "ሚሊዮን": 10**6, "ቢሊዮን": 10**9}


def value(said):
    total = group = 0
    for w in said.split():
        if w in VALUE:
            group += VALUE[w]
        elif w == "መቶ":
            group *= 100
        else:
            total, group = total + group * SCALE[w], 0
    return total + group


@pytest.mark.parametrize("numbers", [range(0, 20_001), range(99_900, 100_120), (999_999, 1_000_000, 2_500_001, 750_000_000)])
def test_words_read_back_to_the_same_number(numbers):
    assert all(value(spoken.words(n)) == n for n in numbers)


@pytest.mark.parametrize("amount, said", [
    ("18450.75", "አስራ ስምንት ሺህ አራት መቶ ሃምሳ ብር ከሰባ አምስት ሳንቲም"), ("42.00", "አርባ ሁለት ብር"),
    ("0.05", "ዜሮ ብር ከአምስት ሳንቲም"), ("-20.00", "ከዜሮ በታች ሃያ ብር"),
])
def test_money(amount, said):
    assert spoken.money(Decimal(amount)) == said


def test_no_digit_or_mask_is_left_in_any_document_or_reply():
    for d in json.loads((DATA / "documents.json").read_text(encoding="utf-8"))["documents"]:
        assert not any(c.isdigit() for c in spoken.text(d["text"]))
    assistant = build_assistant(DATA, DemoBank(DATA / "demo_bank.json"), MemoryAudit())
    for customer in ("selam", "dawit", "hana", "yonas"):
        for text in ("ቀሪ ሂሳቤ ስንት ነው?", "ተንቀሳቃሽ ሂሳቤ ላይ ስንት አለኝ", "ካርዴን አግድ", "ለልጄ ሂሳብ መክፈት እችላለሁ?"):
            said = spoken.reply(assistant.handle(Session("s", customer), text))
            assert said and "•" not in said and not any(c.isdigit() for c in said)


def test_phone_number_is_read_digit_by_digit():
    assert "ስምንት ዜሮ ዜሮ ዜሮ" in spoken.text("በ8000 ይደውሉ።") and "ስምንት ሺህ ብር" in spoken.text("8,000 ብር")


def test_a_number_in_groups_is_said_digit_by_digit():
    assert spoken.text("ቁጥር 1000 2233 4455 6 ነው።") == "ቁጥር አንድ ዜሮ ዜሮ ዜሮ፣ ሁለት ሁለት ሦስት ሦስት፣ አራት አራት አምስት አምስት፣ ስድስት ነው።"
