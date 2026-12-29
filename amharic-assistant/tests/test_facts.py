"""The list of facts from the current conversation. The chat model is replaced by a stand-in."""
import threading
import time
from collections import OrderedDict
from types import SimpleNamespace

from bank_assistant import facts
from bank_assistant.adapters import gemma


def test_changes_are_applied_and_secrets_never_kept():
    known = ["የቤት ኪራይ: 4 ሺ ብር", "ወንድም: ካሳ"]
    changes = "1 = የቤት ኪራይ: 6 ሺ ብር\n+ ልጅ: ሳራ\n+ ፒን: 4821\n+ ሂሳብ: 1000200099881\n+ ስልክ: 0911 23 45 67\n9 = ምንም\nሌላ ነገር"
    assert facts.apply(known, changes) == ["የቤት ኪራይ: 6 ሺ ብር", "ወንድም: ካሳ", "ልጅ: ሳራ"]
    assert facts.apply(known, "-") == known


def test_the_closest_messages_come_from_this_chat_in_their_order():
    said = ["የሱቁ ኪራይ 5 ሺ ብር ነው", *(f"ኤቲኤም ቁጥር {i} የት ነው" for i in range(8)), "የሱቁ ኪራይ 7 ሺ ሆነ"]
    assert facts.closest("የሱቁ ኪራይ ስንት ነው?", said, 2) == [said[0], said[-1]]
    chat = [*said, *(f"ሰላም ሰላም {i}" for i in range(5))]
    assert said[0] in facts.question([], chat, "የሱቁ ኪራይ ስንት ነው?")[1]["content"]
    assert facts.question([], chat, "የሱቁ ኪራይ ስንት ነው?", search=False)[1]["content"] == "የሱቁ ኪራይ ስንት ነው?"


def _talker(answers):
    model = gemma.GemmaTalker.__new__(gemma.GemmaTalker)
    model._chat = SimpleNamespace(Talk=lambda: SimpleNamespace(history=[]), money=SimpleNamespace(numbers=lambda t: set()))
    model._memory, model._talks, model._search_chat = threading.Lock(), OrderedDict(), True
    model._news, model._newest, model.asked = threading.Event(), 0.0, []
    model.complete = lambda messages, *a, **k: (model.asked.append(messages), answers(messages))[1]
    return model


def test_the_list_is_updated_after_the_reply_and_only_for_its_own_chat(monkeypatch):
    monkeypatch.setattr(gemma, "PAUSE", 0)
    model = _talker(lambda messages: "+ ሥራ: ሱቅ" if "ሱቅ" in messages[-1]["content"].partition("NEW")[2] else "-")
    model.remember("a", "ጂማ ውስጥ ሱቅ አለኝ", "እሺ።")
    model.remember("b", "ኤቲኤም የት አለ", "እሺ።")
    model.remember("a", "ፒን ቁጥሬ 4821 ነው", "እሺ።")
    threading.Thread(target=model._compact, daemon=True).start()
    for _ in range(100):
        if getattr(model._talks["a"], "facts", None):
            break
        time.sleep(0.02)
    assert model._talks["a"].facts == ["ሥራ: ሱቅ"] and model._talks["b"].facts == []
    assert model.told("a") == ["ጂማ ውስጥ ሱቅ አለኝ", "ሥራ: ሱቅ"] and model.told("nobody") == []
    assert not any("4821" in m["content"] for asked in model.asked for m in asked)


def test_a_question_about_the_chat_sees_the_facts_and_drops_not_told_when_unsure():
    model = _talker(lambda messages: "ይህን አልነገሩኝም።")
    model.remember("a", "ጂማ ውስጥ ሱቅ አለኝ", "እሺ።")
    model._talks["a"].facts = ["ሥራ: ሱቅ"]
    assert model.recall("a", "ሥራዬ ምንድን ነው?", sure=True) == "ይህን አልነገሩኝም።"
    assert model.recall("a", "ሥራዬ ምንድን ነው?", sure=False) is None
    assert "- ሥራ: ሱቅ" in model.asked[0][0]["content"] and model.recall("b", "ስሜ ማን ነው?") is None


def test_thousands_with_digits_are_whole_numbers():
    assert gemma._whole_thousands("12 ሺ ብር፣ 8 ሺ 250 ብር፣ 9ሺህ") == "12000 ብር፣ 8250 ብር፣ 9000"


def test_a_number_nobody_said_is_asked_again_from_the_facts_alone():
    import re
    model = _talker(lambda messages: "ሞተሩ 300 ብር ነው።" if "earlier messages" in messages[-1]["content"] else "ሞተሩ 30 ብር ነው።")
    model._chat.money.numbers = lambda text: {int(n) for n in re.findall(r"\d+", text)}
    for line in ("ሞተሩ 30 ብር ነው", *["ሰላም ሰላም"] * 6):
        model.remember("a", line, "እሺ።")
    assert model.recall("a", "ሞተሩ ስንት ነው?") == "ሞተሩ 30 ብር ነው።"


def test_what_is_my_work_is_about_the_chat_and_what_is_an_overdraft_is_not():
    from bank_assistant import memory
    said = ["ሥራ: ልብስ ስፌት", "ኦቨርድራፍት ሰማሁ"]
    assert memory.asks("ሥራዬ ምንድን ነው?", said, set()) and memory.asks("የእህቴ ሥራ ምንድን ነው?", said, set())
    assert not memory.asks("ኦቨርድራፍት ምንድን ነው?", said, set())
