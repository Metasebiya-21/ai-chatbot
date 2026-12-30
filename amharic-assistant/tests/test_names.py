"""The bank's own names, here made-up ones."""

import pytest

from bank_assistant import replies
from bank_assistant.names import Names

NAMES = Names("የፀሐይ ንጋት ባንክ", "ንጋት ስማርት", ["ንጋት ባንክ", "ንጋት", "nbe"], ["nbe smart", "ሱፐር አፕ"], ["ብር"])


@pytest.mark.parametrize("said, usual", [
    ("ንጋት ስማርትን እንዴት ልጫን?", "መተግበሪያውን እንዴት ልጫን?"), ("በNBE Smart ብር ልላክ", "በመተግበሪያው ብር ልላክ"),
    ("ሱፐርአፕ ላይ", "መተግበሪያው ላይ"), ("በንጋት ባንክ", "በዚሁ ባንክ"), ("ወደ ንጋት ባንክ ነው", "ወደዚሁ ባንክ ነው"),
    ("ንጋት ባንክ እሁድ ክፍት ነው?", "ይህ ባንክ እሁድ ክፍት ነው?"), ("የፀሀይ ንጋት ባንክ", "ይህ ባንክ"),
    ("ንጋት ብር ምንድን ነው?", "ንጋት ብር ምንድን ነው?"), ("ንጋቱ ደህና ነው", "ንጋቱ ደህና ነው")])
def test_names_become_the_words_that_the_rules_know(said, usual):
    assert NAMES.usual(said) == usual


def test_it_says_which_bank_it_belongs_to():
    assert "የፀሐይ ንጋት ባንክ" in replies.who(NAMES.bank, NAMES.app) and "ንጋት ስማርት" in replies.who(NAMES.bank, NAMES.app)
    assert "{" not in replies.who()
