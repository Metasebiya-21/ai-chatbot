"""Marks for doubled consonants must never change a word, only say which letter to hold."""

import json
from pathlib import Path

from bank_assistant import gemination

FILE = Path(__file__).resolve().parents[1] / "data" / "gemination.json"
WORDS = gemination.load(FILE)


def test_marking_and_splitting_give_back_the_same_text():
    said = "በቁጠባ ሂሳብ ውስጥ ስድስት ብር ከአምስት ሳንቲም አለ። ብቻ?"
    marked = gemination.mark(said, WORDS)
    plain, held = gemination.split(marked)
    assert plain == said
    assert [plain[i - 1 : i + 1] for i in held] == ["ስድ", "አለ", "ብቻ"]  # ከአምስት is not in the list


def test_only_whole_words_are_marked():
    assert gemination.mark("አለባበስ", WORDS) == "አለባበስ"


def test_every_word_in_the_list_can_be_held():
    words = json.loads(FILE.read_text(encoding="utf-8"))["words"]
    assert len(set(words)) == len(words)
    for word in words:
        plain, held = gemination.split(word)
        assert held and held[0] >= 1, word  # a hold needs a letter before it
