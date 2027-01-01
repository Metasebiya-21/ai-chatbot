"""One pack for each company, and a shop of its own that has no bank. Stand-in model; made-up data."""

import json
from pathlib import Path

import pytest

from bank_assistant import shop, shop_only
from bank_assistant.adapters.audit import MemoryAudit
from bank_assistant.adapters.demo_shop import DemoShop
from bank_assistant.adapters.shopper import TELL_ALONE
from bank_assistant.models import ReplyKind, Session
from bank_assistant.packs import Pack
from bank_assistant.search import load_documents
from bank_assistant.shopping import Shopping
from bank_assistant.store_door import StoreDoor
from test_shop import Words
from test_understand import Model

DEMO = Path(__file__).parents[1] / "data" / "packs" / "demo_shop"


class Lines(Model):
    def complete(self, messages, max_tokens, scale, slot=0, grammar=None, lora=None):
        self.grammar = grammar
        return self.said.pop(0)


def alone(*said, shop_says=(), **model):
    pack = Pack.load(DEMO)
    talker = Lines(*said)
    for k, v in model.items():
        setattr(talker, k, v)
    shopping = Shopping(StoreDoor(goods := DemoShop(pack.files["shop"]), goods.placed, goods.contact), Words(*shop_says), talker, None)
    mind = shop_only.shop_mind(talker, load_documents(pack.files["pages"]), pack.name)
    return shop_only.ShopAssistant(mind, talker, shop_only.ShopTeller(talker), shopping, MemoryAudit(), pack.name, pack.start), Session("s", "K-3081")


def test_the_shop_has_no_word_for_banking():
    acts = next(x for x in shop_only.MIND_GRAMMAR.split("\n") if x.startswith("acts"))
    assert not any(w in acts for w in ("send", "bill", "airtime", "balance", "look", "block", "advice")) and '"shop"' in acts and "uD7FF" in shop_only.MIND_GRAMMAR
    assert not {"send", "pay", "balance", "past money", "plan", "block card"} & set(shop_only.AIMS)
    assert "bank account" not in TELL_ALONE and "6,150" not in TELL_ALONE
    assert pack_name() not in shop_only.PROMPT  # a company's name comes from its pack only


def pack_name():
    return Pack.load(DEMO).name


def test_a_question_about_the_shop_is_answered_from_its_pages():
    bot, s = alone("feeling: none | wants: question", "ask | pages: 4\nበ7 ቀን ውስጥ መመለስ ይችላሉ።")
    reply = bot.handle(s, "ዕቃ መመለስ ይቻላል")
    assert reply.kind is ReplyKind.ANSWER and reply.source.doc_id == "returns"


def test_can_i_afford_it_says_that_no_account_is_seen():
    facts = []
    bot, s = alone("feeling: none | wants: shop", shop_says=["what: afford | item: ሻርፕ"])
    bot.shopping._shopper.tell = lambda asked, found, mood="none": facts.extend(found) or "ሻርፕ 750 ብር ነው።"
    bot.handle(s, "ሻርፕ ብገዛ ይበቃኛል")
    assert "870 ብር" in facts[0] and "አያይም" in facts[1]


def test_the_card_has_no_line_about_an_account():
    bot, s = alone("feeling: none | wants: shop", shop_says=["what: buy | item: ሻርፕ | way: pickup"])
    assert "ሱቁ የሚያገኘው" not in dict(bot.handle(s, "ሻርፕ ግዛልኝ").card.rows)
    assert bot.handle(s, "አዎ").text == shop.BOUGHT


def test_fixed_sentences_do_not_send_anybody_to_a_bank():
    bot, s = alone("feeling: none | wants: chat", "talk\nእረዳዎታለሁ።", allowed=lambda history, reply: "ወደ ባንኩ ይደውሉ")
    assert bot.handle(s, "ላክልኝ").text == shop_only.CANNOT
    bot, s = alone("feeling: none | wants: question", "ask | pages: 0\nአዎ፣ በነፃ ነው።", sure=0.1)
    assert bot.handle(s, "ቅርንጫፍ አላችሁ").text == shop_only.NO_ANSWER
    assert not any("ባንክ" in x for x in (shop_only.WHO, shop_only.NO_ANSWER, shop_only.NO_PERSON, shop.NOTHING_OPEN, shop.LEFT_IT, shop.BOUGHT))


def made(tmp_path, **d):
    for f in ("p.json", "s.json"):
        (tmp_path / f).write_text("{}")
    (tmp_path / "pack.json").write_text(json.dumps(d))
    return tmp_path


def test_a_banks_pack_sets_what_the_bank_needs(tmp_path):
    pack = Pack.load(made(tmp_path, parts=["bank", "shop"], pages="p.json", shop="s.json"))
    assert pack.settings() == {"ASSISTANT_DOCUMENTS": str(tmp_path / "p.json"), "ASSISTANT_SHOP_FILE": str(tmp_path / "s.json"), "ASSISTANT_SHOP": "on"}


@pytest.mark.parametrize("d", [{"parts": ["shop"], "shop": "s.json"}, {"parts": ["bank", "shop"], "pages": "p.json"}, {"parts": ["cards"]}, {"parts": ["shop"], "pages": "none.json", "shop": "s.json"}])
def test_a_pack_that_cannot_work_is_refused(tmp_path, d):
    with pytest.raises((ValueError, FileNotFoundError)):
        Pack.load(made(tmp_path, **d))
