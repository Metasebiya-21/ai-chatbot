"""English mixed into Amharic, and names joined to ለ, as people really type and say them."""
from pathlib import Path

import pytest

from bank_assistant.amharic import usual_words
from bank_assistant.router import LinearRouter

ROUTER = LinearRouter.load(Path(__file__).resolve().parents[1] / "data" / "router.json")


@pytest.mark.parametrize("text, route", [
    ("ባንክ አካውንቴን ቼክ አድርግልኝ", "balance"), ("አካውንቴን ቼክ አድርግልኝ", "balance"), ("ባላንሴን አሳየኝ", "balance"),
    ("balance ስንት ነው", "balance"), ("ትራንስፈር አድርግ", "transfer"), ("ለሰብለ 500 ብር ትራንስፈር አድርግልኝ", "transfer"),
    ("ለአበበ 150 birr ላክ", "transfer"), ("ካርዴን ብሎክ አድርግ", "card"), ("አካውንቴን ዝጋው", "card"), ("ቼክ ቡክ ስንት ያስከፍላል", "question"),
])
def test_mixed_words_reach_the_right_route(text, route):
    found = ROUTER.route(usual_words(text))
    assert found.route.value == route and found.confidence >= 0.6


def test_a_joined_name_is_taken_apart_only_when_it_is_known():
    assert usual_words("ላበበ 150 ብር ላክ") == "ለአበበ 150 ብር ላክ"
    assert usual_words("ላልማዝ ላክ") == "ለአልማዝ ላክ"
    for whole in ("ላቀው 300 ብር ላክ", "ለላቀው 300 ብር ላክ", "ላሊበላ የት ነው", "ላክልኝ"):
        assert usual_words(whole) == whole


def test_a_name_is_never_cut_short():
    from bank_assistant.adapters.gemma import _whole
    assert _whole("ማዝ", "ላልማዝ 200 ብር ላክ") == "ላልማዝ"
    assert _whole("አበበ", "ለአበበ 150 ብር ላክ") == "አበበ" and _whole("እህቴ", "ለእህቴ ላክ") == "እህቴ"
    assert _whole("አበበ ከበደ", "ለአበበ ከበደ ላክ") == "አበበ ከበደ"


def test_a_bare_transfer_request_does_not_wait_for_the_model():
    from bank_assistant.assistant import BARE_TRANSFER
    for bare in ("ትራንስፈር አድርግ", "ትራንስፈር አድርግልኝ", "ገንዘቤን ማስተላለፍ እፈልጋለሁ", "ብር መላክ እፈልጋለሁ", "እባክዎ ገንዘብ ላክልኝ"):
        assert BARE_TRANSFER.fullmatch(usual_words(bare))
    for more in ("ለአበበ ላክ", "ብር ላክሁ", "ብር አትላክ", "ብር ማስተላለፍ እችላለሁ", "ብር መላክ አልፈልግም", "200 ብር ላክ"):
        assert not BARE_TRANSFER.fullmatch(usual_words(more))
