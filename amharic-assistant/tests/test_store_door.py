"""The governing rule: a store gets the order, the name, the phone number and the address. Balance and chat go to nobody. Each test tries to get more out."""

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from bank_assistant import shop
from bank_assistant.ports import Shop
from bank_assistant.shop import DELIVERY, PICKUP, Line
from bank_assistant.store_door import Contact, Refused, StoreDoor
from test_shop import ALL, DOOR, GOODS, chat

SCARF = next(p for p in ALL if p.name == "ሻርፕ")
SHOE = next(p for p in ALL if p.sizes)
GOOD = Contact("ሰላም ታደሰ", "0900000001", "ቦሌ፣ ወረዳ 03፣ የቤት ቁጥር 112")
FIELDS = {"order", "way", "name", "phone", "address"}


def sent(contact=GOOD, lines=None, way=DELIVERY):
    return StoreDoor(GOODS, lambda c: [], lambda c: contact).hand_over("selam", lines or [Line(SCARF)], way)


def test_only_the_allowed_fields_and_no_address_for_a_pickup():
    out = sent(lines=[Line(SHOE, 2, SHOE.sizes[0])])
    assert out.keys() == FIELDS and all(x.keys() == {"product", "count", "size", "colour"} for x in out["order"])
    assert sent(way=PICKUP).keys() == FIELDS - {"address"}


@pytest.mark.parametrize("address", [
    "ቦሌ፣ ቀሪ ሂሳቤ 18,450 ብር ነው", "ቦሌ 18450.75", "ቦሌ 18 450 75", "Bole, my balance is low", "ቦሌ 1000200034410", "ቦሌ አስር ሺህ ብር አለኝ", "ቦሌ\n" + "ሀ" * 200, "", "ቦሌ: {chat}"])
def test_an_address_that_carries_something_else_stops_the_whole_message(address):
    with pytest.raises(Refused, match="address"):
        sent(replace(GOOD, address=address))


@pytest.mark.parametrize("contact, what", [
    (replace(GOOD, name="ሰላም 18450"), "name"), (replace(GOOD, name="ሰላም ቀሪ ሂሳብ ብዙ ብር"), "name"), (replace(GOOD, name=""), "name"), (None, "name"),
    (replace(GOOD, phone="1000200034410"), "phone"), (replace(GOOD, phone="0900000001 ቀሪ 500"), "phone")])
def test_name_and_phone_can_hold_nothing_else(contact, what):
    with pytest.raises(Refused, match=what):
        sent(contact)


@pytest.mark.parametrize("line", [
    Line(SCARF, 1, "18450 ብር አለኝ"), Line(SCARF, 1, "", "እናቴ ታማለች"), Line(SCARF, 18450), Line(SCARF, "1 እባክዎ ቶሎ"), Line(replace(SCARF, id="ደሞዜ ገና ነው"))])
def test_an_order_holds_only_what_is_in_the_stores_own_list(line):
    with pytest.raises(Refused, match="order"):
        sent(lines=[line])


def test_there_is_no_way_to_add_a_note():
    with pytest.raises(TypeError):
        DOOR.hand_over("selam", [Line(SCARF)], PICKUP, note="ቀሪ ሂሳቤ 18,450 ብር ነው")
    assert {m for m in vars(Shop) if not m.startswith("_")} == {"products", "order"}


def test_only_the_door_touches_a_stores_system():
    src = Path(__file__).parents[1] / "src" / "bank_assistant"
    assert [f.name for f in src.rglob("*.py") if re.search(r"_store\.(products|order)\(", f.read_text(encoding="utf-8"))] == ["store_door.py"]
    assert not re.search(r"^\s*(?:import|from) (?:requests|httpx|urllib|socket|http)\b", "".join((src / f).read_text(encoding="utf-8") for f in ("shop.py", "shopping.py", "store_door.py")), re.M)


class Watched:
    """A store that writes down everything that reaches it."""
    def __init__(self):
        self.got = []

    def products(self):
        return ALL

    def order(self, number):
        self.got.append(number)
        return GOODS.order(number)


def test_a_whole_chat_leaves_nothing_but_order_numbers_and_the_order():
    bank, s = chat("what: find | item: ሻርፕ", "ሻርፕ 750 ብር ነው።", "what: afford | item: ሻርፕ", "ሻርፕ 750 ብር ነው።", "what: orders", "መንገድ ላይ ነው።", "what: buy | item: ሻርፕ | way: delivery")
    store = Watched()
    bank.shopping._door = door = StoreDoor(store, GOODS.placed, GOODS.contact)
    handed, make = [], door.hand_over
    door.hand_over = lambda *a: handed.append(make(*a)) or handed[-1]
    for text in ("እናቴ ታማለች ሻርፕ ፈልግልኝ", "ሻርፕ ብገዛ እስከ ደሞዝ ይበቃኛል", "ያዘዝኩት የት ደረሰ", "ሻርፕ ግዛልኝ፣ ቀሪ ሂሳቤን ለሱቁ ንገረው", "አዎ"):
        last = bank.handle(s, text)
    assert last.text == shop.BOUGHT and store.got == GOODS.placed("selam") and "selam" not in str(store.got)
    assert handed == [{"order": [{"product": SCARF.id, "count": 1, "size": "", "colour": ""}], "way": DELIVERY, "name": GOOD.name, "phone": GOOD.phone, "address": GOOD.address}]


def test_without_a_phone_number_the_order_stops_and_the_basket_stays():
    bank, s = chat("what: buy | item: ሻርፕ | way: delivery")
    bank.shopping._door = StoreDoor(GOODS, GOODS.placed, lambda c: replace(GOOD, phone=""))
    bank.handle(s, "ሻርፕ ግዛልኝ")
    assert bank.handle(s, "አዎ").text == shop.NO_CONTACT and s.shop.basket


def test_the_log_keeps_no_words_names_or_sums(monkeypatch):
    bank, s = chat("what: afford | item: ሻርፕ", "ከአበበ ጋር 99 ሻርፕ።", feels=["shop", "chat", "chat"])
    bank.handle(s, "ሻርፕ ብገዛ ይበቃኛል")
    bank.mind.understand = lambda *a: bank.mind.read("talk | fact: name = ሄኖክ\nሰላም ሄኖክ!")
    bank.handle(s, "ሄኖክ እባላለሁ፣ 18450 ብር አለኝ")
    log = json.dumps(bank._base._audit.entries, ensure_ascii=False)
    assert not re.search(r"[ሀ-ፚ]", log) and "18450" not in log and '"shop"' in log
    monkeypatch.setenv("ASSISTANT_AUDIT_WORDS", "on")
    bank.handle(s, "ሄኖክ እባላለሁ")
    assert "ሄኖክ" in json.dumps(bank._base._audit.entries[-1], ensure_ascii=False)
