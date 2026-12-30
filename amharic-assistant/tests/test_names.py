"""The bank's own names, here made-up ones."""

from types import SimpleNamespace

import pytest

from bank_assistant import replies
from bank_assistant.models import Document
from bank_assistant.names import Names
from bank_assistant.search import Bm25Retriever
from test_assistant import Chat

NAMES = Names("የፀሐይ ንጋት ባንክ", "ንጋት ስማርት", ["ንጋት ባንክ", "ንጋት", "nbe"], ["nbe smart", "ሱፐር አፕ"], ["ብር"],
              "ንጋት ብር", ["nbe birr"], {"bank": "ባንኩ።", "app": "መተግበሪያ።", "product": "ሌላ አገልግሎት።"}, ["ወኪል"])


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


@pytest.mark.parametrize("said, answer", [
    ("NBE ምንድን ነው?", "ባንኩ።"), ("ንጋት ስማርት ምንድን ነው?", "መተግበሪያ።"), ("NBE Birr ምንድን ነው?", "ሌላ አገልግሎት።"),
    ("ንጋት ስማርት እና ንጋት ብር ልዩነታቸው ምንድን ነው?", "መተግበሪያ። ሌላ አገልግሎት።"), ("NBE Smart እና NBE Birr አንድ ናቸው?", "መተግበሪያ። ሌላ አገልግሎት።"),
    ("ስለ ንጋት ባንክ ንገረኝ", "ባንኩ።"), ("ስለ NBE እስቲ ንገሪኝ", "ባንኩ።"), ("ስለ ንጋት ስማርት ንገረኝ", "መተግበሪያ።"),
    ("ንጋት ብር ላይ ገደቡ ምንድን ነው?", ""), ("በንጋት ባንክ ብር ላክ", "")])
def test_the_bank_the_app_and_the_other_product_are_three_things(said, answer):
    assert NAMES.explain(NAMES.usual(said)) == answer


def test_the_other_product_keeps_its_name():
    assert NAMES.usual("በNBE Birrን") == "በንጋት ብርን" and NAMES.about_product("በንጋት ብር ላይ") and not NAMES.about_product("ይህ ባንክ")


@pytest.mark.parametrize("holds, kind", [(True, "answer"), (False, "unsure")])
def test_a_question_about_the_other_product_is_never_answered_with_the_apps_facts(holds, kind):
    wallet = Document("w", "ወደ ንጋት ብር መላክ", "ከሂሳብዎ ወደ ንጋት ብር መላክ ይችላሉ።", "1", "public")
    app = Document("a", "ገደብ", "በመተግበሪያው የቀን ገደብ አለ።", "1", "public")
    chat = Chat()
    a = chat.assistant
    a.names, a.about_product, a._retriever = NAMES, (wallet,), Bm25Retriever([wallet, app])
    a._grader = SimpleNamespace(answers=lambda q, d: holds, named=lambda q: None, grades=False, checks_answer=False)
    asked = []
    a.expert = SimpleNamespace(explain=lambda session, text: asked.append(text))
    reply = chat("NBE Birr ላይ የቀን ገደብ አለ?")
    assert not asked  # an explanation beside the question would hide that there is no approved information
    assert reply.kind.value == kind and (reply.source == wallet if holds else "ንጋት ብር" in reply.text and reply.source is None)


def test_a_page_for_agents_needs_the_word_agent():
    assert NAMES.may_answer("ወደ ወኪል መላክ", "ወኪል ነኝ") and not NAMES.may_answer("ወደ ወኪል መላክ", "ገንዘብ ማስገባት") and NAMES.may_answer("ገደብ", "ገደብ")
