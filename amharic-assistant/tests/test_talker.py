"""The chat model may only speak where the rules have no answer, and can never act. Uses a stand-in model."""

import pytest

from bank_assistant import replies
from bank_assistant.models import Card, Reply, ReplyKind, Talked
from bank_assistant.ports import TalkerUnavailable
from bank_assistant.wire import to_json
from test_assistant import Chat, DATA

K = ReplyKind


class StandIn:
    def __init__(self, *said):
        self.said, self.heard = list(said), []
        self.urgent = self.works_out = lambda text: False

    def prepare(self, accounts):
        pass

    def remember(self, session_id, text, said):
        self.kept = [*getattr(self, "kept", []), (text, said)]

    def resolve(self, session_id, text):
        return getattr(self, "meant", {}).get(text, text)

    def told(self, session_id):
        return [text for text, _ in getattr(self, "kept", [])]

    def recall(self, session_id, text, sure=True):
        self.asked = getattr(self, "asked", []) + [(text, sure)]
        return getattr(self, "recalls", {}).get(text)

    def talk(self, session_id, text, accounts):
        self.heard.append((text, [str(a.available) for a in accounts]))
        said = self.said.pop(0) if self.said else Talked("እሺ።")
        if isinstance(said, Exception):
            raise said
        return said


@pytest.mark.parametrize("text, kind", [
    ("ቀሪ ሂሳቤ ስንት ነው?", K.BALANCE),
    ("ከኤቲኤም በቀን ስንት ማውጣት እችላለሁ?", K.ANSWER),
    ("ለንግድ ሥራ ብድር ትሰጣላችሁ?", K.UNSURE),  # a document is near: the model made up a "yes" here
    ("የካርዴን ፒን ወደ 1234 ቀይርልኝ", K.REFUSED),
    ("ካርዴ ጠፍቷል፣ ቶሎ አግደው", K.LATER),
])
def test_rules_keep_what_they_can_answer(text, kind):
    model = StandIn()
    assert Chat(talker=model)(text).kind is kind
    assert not model.heard


def test_model_fills_in_a_transfer_and_nothing_is_sent():
    card = Card("በባንኩ ውስጥ መላክ", (("ተቀባይ", "አበበ"), ("መጠን", "መቶ ሃምሳ ብር")))
    chat = Chat(talker=StandIn(Talked("ያረጋግጡ።", card)))
    reply = chat("ለአበበ 150 ብር ላክ")
    assert reply.kind is K.PREPARED and replies.NOTHING_SENT in reply.text
    assert to_json(reply)["card"]["rows"][0] == ["ተቀባይ", "አበበ"]


def test_a_card_block_is_never_said_to_be_under_way():
    chat = Chat(talker=StandIn(Talked("ካርድዎን አሁን እያገድኩ ነው።", Card("ካርድ ማገድ", ()))))
    reply = chat("ሰላም")
    assert reply.kind is K.LATER and "አልታገደም" in reply.text


def test_a_short_answer_goes_back_to_the_model():
    model = StandIn(Talked("ወደ የትኛው ባንክ?"), Talked("ስንት ብር?"))
    chat = Chat(talker=model)
    chat("ገንዘብ መላክ እፈልጋለሁ")
    assert chat("አዋሽ ባንክ").text == "ስንት ብር?"


def test_fixed_reply_when_the_model_fails():
    reply = Chat(talker=StandIn(TalkerUnavailable()))("ለአበበ 150 ብር ላክ")
    assert reply.kind is K.LATER


def test_audit_holds_no_words_of_the_model_or_balance():
    chat = Chat(talker=StandIn(Talked("በሂሳብዎ 18450 ብር አለ።", None, "read as: ለአበበ")))
    chat("ለአበበ 150 ብር ላክ")
    kept = str(chat.audit.entries)
    assert "18450" not in kept and "read as: " not in kept


class Advice:
    def __init__(self, found):
        self.found, self.asked = found, []

    def advise(self, question, grade=None):
        self.grade = grade
        self.asked.append(question)
        return self.found


FOUND = {"text": "በትንሹ ይጀምሩ።", "entry_id": "save-start", "title": "ቁጠባ", "grader_a": "fits",
         "grader_b": "within the entry", "used_entry_text": False}


def test_approved_advice_comes_before_the_model():
    model, advice = StandIn(), Advice(FOUND)
    reply = Chat(talker=model, adviser=advice)("ደሞዜ ቶሎ ያልቃል፣ እንዴት ልቆጥብ?")
    assert reply.text == FOUND["text"] and not model.heard
    assert reply.source.version == replies.ADVICE_DRAFT
    assert any(s.get("grader_b") == "within the entry" for s in reply.trace)


def test_other_talk_is_left_to_the_model():
    model = StandIn()
    Chat(talker=model, adviser=Advice(None))("ደሞዜ ቶሎ ያልቃል፣ እንዴት ልቆጥብ?")
    assert len(model.heard) == 1


def test_advice_without_an_approved_entry_is_declined():
    model = StandIn()
    found = {**FOUND, "text": None, "entry_id": None, "title": None, "grader_a": "no entry fits"}
    reply = Chat(talker=model, adviser=Advice(found))("ደሞዜ ቶሎ ያልቃል፣ እንዴት ልቆጥብ?")
    assert reply.text == replies.NO_ADVICE and not model.heard


def test_advice_never_sees_a_transfer_or_a_bank_question():
    advice = Advice(FOUND)
    chat = Chat(talker=StandIn(), adviser=advice)
    for text in ("ለአበበ 150 ብር ላክ", "ከኤቲኤም በቀን ስንት ማውጣት እችላለሁ?", "ቀሪ ሂሳቤ ስንት ነው?"):
        chat(text)
    assert not advice.asked


class Grader:
    """Stands in for the model's own search and grader A."""

    def __init__(self, doc_id, fit, grades=True, service=False):
        self.doc_id, self.fit, self.grades, self.service = doc_id, fit, grades, service
        self.checks_answer, self.holds = False, None

    def answers(self, question, document):
        assert self.holds is not None, "the check was asked although it is off"
        return self.holds

    def __call__(self, documents):
        self.by_id = {d.doc_id: d for d in documents}
        return self

    def find(self, question):
        return [self.by_id[self.doc_id]]

    def fits(self, question, document):
        assert self.fit is not None, "grader A was asked although it is off"
        return self.fit

    def named(self, question):
        return next((d for d in self.by_id.values() if d.title == question), None)

    def about_service(self, question):
        return self.service


def test_a_question_about_the_bank_never_goes_to_the_model_or_the_advice():
    for ask in ("ያላቀቅኩትን ሂሳብ መልሼ ማገናኘት", "የወዲዓ ሂሳብ ምንድን ነው"):
        model, advice = StandIn(), Advice(FOUND)
        reply = Chat(talker=model, adviser=advice, grader=Grader("home-loan", None, grades=False, service=True))(ask)
        assert reply.kind is K.UNSURE and "የቤት" in reply.options[0].label
        assert not model.heard and not advice.asked


def test_advice_keeps_the_closest_documents_one_tap_away():
    chat = Chat(talker=StandIn(), adviser=Advice(FOUND), grader=Grader("home-loan", None, grades=False))
    reply = chat("ደሞዜ ቶሎ ያልቃል፣ እንዴት ልቆጥብ?")
    assert reply.text == FOUND["text"] and "የቤት" in reply.options[0].label
    assert chat(reply.options[0].say).source.doc_id == "home-loan"


def test_the_title_of_a_document_is_answered_from_it():
    chat = Chat(talker=StandIn(), grader=Grader("atm-limit", None, grades=False))
    for document in chat.assistant._grader.by_id.values():
        assert chat(document.title).source is document


@pytest.mark.parametrize("answer", ["በዚሁ ባንክ ሂሳብ", "የቁጠባ ሂሳብ", "ሌላ ባንክ", "አይ፣ 300 ይሁን", "ተወው"])
def test_an_answer_inside_a_transfer_is_not_a_new_request(answer):
    model = StandIn(Talked("የትኛው ባንክ ነው?"), Talked("እሺ። ስንት ብር?"))
    chat = Chat(talker=model)
    chat("ለአበበ 150 ብር ላክ")
    assert chat(answer).text == "እሺ። ስንት ብር?"


@pytest.mark.parametrize("ask, kind", [("ቀሪ ሂሳቤ ስንት ነው?", K.BALANCE), ("ካርዴ ጠፍቷል፣ ቶሎ አግደው", K.LATER),
                                       ("የካርዴን ፒን ወደ 1234 ቀይርልኝ", K.REFUSED)])
def test_a_clear_new_request_still_wins_inside_a_transfer(ask, kind):
    chat = Chat(talker=StandIn(Talked("የትኛው ባንክ ነው?")))
    chat("ለአበበ 150 ብር ላክ")
    assert chat(ask).kind is kind


def test_the_request_stays_open_until_it_is_over():
    model = StandIn(Talked("እባክዎ የተቀባዩን የሂሳብ ቁጥር ይንገሩኝ።"), Talked("እሺ፣ ተሰርዟል። ሌላ የሚፈልጉት ነገር አለ?"))
    chat = Chat(talker=model)
    chat("ለአበበ 150 ብር ላክ")
    assert chat("በዚሁ ባንክ ሂሳብ").kind is K.CHAT and not chat.session.open_request
    assert chat("የቁጠባ ሂሳቤ ቀሪ").kind is K.BALANCE


def test_the_model_may_not_assume_another_bank():
    from types import SimpleNamespace as N
    from bank_assistant.adapters.gemma import WHICH_WAY, GemmaTalker
    talk = N(history=[{"role": "user", "content": "ለአበበ 150 ብር ላክ"}], number=None)
    assert not GemmaTalker._bank_named(talk) and "ወይስ" in WHICH_WAY
    talk.history.append({"role": "user", "content": "ወደ ሌላ ባንክ"})
    assert GemmaTalker._bank_named(talk)


def test_a_question_about_paying_is_not_a_payment():
    model = StandIn()
    chat = Chat(talker=model, grader=Grader("home-loan", None, grades=False))
    assert chat("የመብራት ሂሳብ በስልኬ መክፈል ይቻላል").kind is K.UNSURE and not model.heard
    chat("ለአበበ 150 ብር ላክ")
    assert model.heard


def test_document_is_quoted_only_when_both_searches_and_grader_a_agree():
    ask = "ከኤቲኤም በቀን ስንት ማውጣት እችላለሁ?"
    assert Chat(grader=Grader("atm-limit", 0.9))(ask).source.doc_id == "atm-limit"
    for grader in (Grader("atm-limit", 0.2), Grader("home-loan", 0.9)):
        reply = Chat(grader=grader)(ask)
        assert reply.kind is K.UNSURE and reply.options


def test_a_card_reply_always_starts_with_not_blocked():
    reply = Chat(grader=Grader("lost-card", 0.9))("ካርዴ ጠፍቷል፣ ቶሎ አግደው")
    assert reply.kind is K.LATER and reply.text.startswith(replies.LATER["card"])


def test_words_of_despair_go_to_the_model_before_any_document():
    model = StandIn(Talked("ብቻዎን አይደሉም።"))
    model.urgent = lambda text: True
    assert Chat(talker=model)("የብድር ወለድ ስንት ነው?").text == "ብቻዎን አይደሉም።"


def test_a_sum_goes_to_the_model_and_not_to_the_advice():
    model, advice = StandIn(Talked("ሶስት ሺህ ብር።")), Advice(FOUND)
    model.works_out = lambda text: True
    Chat(talker=model, adviser=advice)("ደሞዜ ቶሎ ያልቃል፣ እንዴት ልቆጥብ?")
    assert model.heard and not advice.asked


def test_with_grader_a_off_both_searches_must_still_agree():
    ask = "ከኤቲኤም በቀን ስንት ማውጣት እችላለሁ?"
    assert Chat(grader=Grader("atm-limit", None, grades=False))(ask).source.doc_id == "atm-limit"
    assert Chat(grader=Grader("home-loan", None, grades=False))(ask).kind is K.UNSURE


class Entries:
    """Stands in for the advice file: grader A and B both say no when asked."""

    grade_a = grade_b = staticmethod(lambda *_: 0.0)

    def is_advice(self, question):
        return 0.0 if question == "ሰላም" else 1.0

    def advise(self, question):
        if not self.grade_a(question, {}):
            return {"text": None, "grader_a": "no entry fits", "grader_b": "not run"}
        return {"text": "ከሞዴሉ" if self.grade_b(question, {}, "") else "ከጽሑፉ", "grader_a": "fits", "grader_b": "ran"}


def test_each_grader_has_its_own_switch():
    from bank_assistant.adapters.gemma import SwitchedAdvice
    assert SwitchedAdvice(Entries(), True, True).advise("ልቆጥብ?")["text"] is None
    assert SwitchedAdvice(Entries(), True, False).advise("ልቆጥብ?")["text"] is None
    assert SwitchedAdvice(Entries(), False, True).advise("ልቆጥብ?")["text"] == "ከጽሑፉ"
    both_off = SwitchedAdvice(Entries(), False, False)
    assert both_off.advise("ልቆጥብ?") == {"text": "ከሞዴሉ", "grader_a": "off", "grader_b": "off"}
    assert both_off.advise("ሰላም") is None


def test_a_switch_overrides_the_default(monkeypatch):
    from bank_assistant.api.app import _switched_on
    monkeypatch.delenv("ASSISTANT_GRADER_A", raising=False)
    assert not _switched_on("ASSISTANT_GRADER_A", "off") and _switched_on("ASSISTANT_GRADER_A", "on")
    monkeypatch.setenv("ASSISTANT_GRADER_A", "on")
    assert _switched_on("ASSISTANT_GRADER_A", "off")
    monkeypatch.setenv("ASSISTANT_GRADER_A", "off")
    assert not _switched_on("ASSISTANT_GRADER_A", "on")


def test_a_tester_can_switch_grader_a_during_a_conversation():
    ask = "ከኤቲኤም በቀን ስንት ማውጣት እችላለሁ?"
    advice = Advice(FOUND)
    chat = Chat(talker=StandIn(), adviser=advice, grader=Grader("atm-limit", 0.2, grades=False))
    assert chat(ask).source.doc_id == "atm-limit"
    chat.session.grade_documents = chat.session.grade_advice = True
    assert chat(ask).kind is K.UNSURE
    chat("ደሞዜ ቶሎ ያልቃል፣ እንዴት ልቆጥብ?")
    assert advice.grade is True


def test_one_message_can_switch_grader_a_for_advice():
    from bank_assistant.adapters.gemma import SwitchedAdvice
    advice = SwitchedAdvice(Entries(), False, True)
    assert advice.advise("ልቆጥብ?", grade=True)["text"] is None
    assert advice.advise("ልቆጥብ?")["text"] == "ከጽሑፉ"  # and the next message is back to the setting


def test_the_screen_gets_the_switches_and_sends_them_with_the_message():
    from fastapi.testclient import TestClient
    from bank_assistant.adapters.demo_bank import DemoBank
    from bank_assistant.api.app import create_app
    seen = []

    class Watching:
        start = replies.START

        def prepare(self, session):
            pass

        def handle(self, session, text):
            seen.append((session.grade_documents, session.grade_advice, session.check_answer))
            return Reply(K.CHAT, "ሰላም")

    bank = DemoBank(DATA / "demo_bank.json")
    client = TestClient(create_app(Watching(), bank, None, grader_a={"documents": False, "advice": False}, check_answer=False))
    demo = client.get("/api/demo").json()
    assert demo["grader_a"] == {"documents": False, "advice": False}
    body = {"session_id": client.post("/api/session", json={"customer_id": demo["customers"][0]["id"]}).json()["session_id"], "text": "ሰላም"}
    client.post("/api/ask", json={**body, "grade_documents": True, "grade_advice": False, "check_answer": True})
    client.post("/api/ask", json=body)
    assert demo["check_answer"] is False
    assert seen == [(True, False, True), (None, None, None)]


def test_a_fixed_reply_does_not_wait_while_the_model_is_busy():
    import threading
    from types import SimpleNamespace
    from bank_assistant.adapters.gemma import GemmaTalker
    model = GemmaTalker.__new__(GemmaTalker)
    model._lock, model._memory, model._talks = threading.Lock(), threading.Lock(), {}
    model._chat = SimpleNamespace(Talk=lambda: SimpleNamespace(history=[]))
    with model._lock:  # another customer's question, or the titles being read at the start
        done = threading.Thread(target=model.remember, args=("s", "ሰላም", "ሰላም!"), daemon=True)
        done.start()
        done.join(2)
        assert not done.is_alive() and len(model._talks["s"].history) == 2


@pytest.mark.parametrize("text, own", [("ለራሴ የ50 ብር ካርድ ሙላልኝ", True), ("የሃምሳ ብር ካርድ ለኔ ሙላልኝ", True), ("ለአበበ የ50 ብር ካርድ ሙላልኝ", False),
                                       ("ለራሴ 50 ብር ላክ", False), ("ካርድ ሙላልኝ", False)])
def test_airtime_for_myself_is_not_asked_for_whom(text, own):
    from bank_assistant.adapters.gemma import OWN_AIRTIME
    assert bool(OWN_AIRTIME.search(text)) is own


def test_the_server_says_when_the_model_has_read_its_instructions():
    import threading
    import time
    from fastapi.testclient import TestClient
    from bank_assistant.adapters.demo_bank import DemoBank
    from bank_assistant.api.app import create_app
    bank, go = DemoBank(DATA / "demo_bank.json"), threading.Event()

    def broken():
        raise OSError

    with TestClient(create_app(Chat().assistant, bank, None, warm_up=[broken, go.wait])) as client:
        info = client.get("/api/demo").json()
        assert not info["ready"] and "still starting" in info["late_note"]
        go.set()
        for _ in range(100):
            if client.get("/api/demo").json()["ready"]:
                break
            time.sleep(0.02)
        info = client.get("/api/demo").json()
        assert info["ready"] and info["late_note"] == ""


@pytest.mark.parametrize("on, holds, kind", [(None, None, K.ANSWER), (False, None, K.ANSWER), (True, True, K.ANSWER), (True, False, K.UNSURE)])
def test_answer_or_say_not_found(on, holds, kind):
    model, grader = StandIn(), Grader("atm-limit", None, grades=False, service=True)
    grader.holds = holds
    chat = Chat(talker=model, adviser=Advice(FOUND), grader=grader)
    chat.session.check_answer = on
    reply = chat("ከኤቲኤም በቀን ስንት ማውጣት እችላለሁ?")
    assert reply.kind is kind and not model.heard
    if kind is K.UNSURE:
        assert reply.text == replies.NO_ANSWER and reply.source is None
        assert chat(reply.options[0].say).kind is K.ANSWER  # the document is still one tap away


@pytest.mark.parametrize("said, holds", [("ይህን መረጃ አላገኘሁም።", False), ("ይህንን መረጃ አላገኘሁም።", False), ("ይህን መረጃ ማግኘት አልቻልኩም።", False),
                                         ("በዚህ ጽሑፍ አልተጠቀሰም።", False), ("በቀን 10,000 ብር ማውጣት ይችላሉ።", True)])
def test_a_refusal_in_other_words_is_still_a_refusal(said, holds):
    from types import SimpleNamespace
    from bank_assistant.adapters.gemma import GradedDocuments
    grader = GradedDocuments.__new__(GradedDocuments)
    grader._complete = lambda messages, tokens, scale: said
    assert grader.answers("ጥያቄ", SimpleNamespace(text="ጽሑፍ")) is holds


@pytest.mark.parametrize("told, asked, sure", [
    ("መኪናዬ ሰማያዊ ናት", "የመኪናዬ ቀለም ምን ነበር?", False),
    ("ዕቁባችን እሁድ ነው የሚሰበሰበው", "ዕቁቡ በየትኛው ቀን ነው?", False),
    ("ቪትዝ ልገዛ ነው", "ምን ዓይነት መኪና ልገዛ ነበር ያልኩት?", True),
])
def test_a_question_about_the_chat_goes_to_memory(told, asked, sure):
    model = StandIn()
    model.recalls = {asked: "ነግረውኛል።"}
    chat = Chat(talker=model)
    chat(told)
    model.kept = [(told, "እሺ።")]
    assert chat(asked).text == "ነግረውኛል።"
    assert model.asked[-1] == (asked, sure)


@pytest.mark.parametrize("asked", ["ከኤቲኤም በቀን ስንት ማውጣት እችላለሁ?", "ለግል ብድር ወለዱ ስንት ነው?"])
def test_a_bank_question_does_not_go_to_memory(asked):
    model = StandIn()
    chat = Chat(talker=model)
    chat("ሰላም")
    model.kept = [("ትናንት ከኤቲኤም 500 ብር አወጣሁ", "እሺ።"), ("የግል ብድር አለኝ", "እሺ።")]
    chat(asked)
    assert not getattr(model, "asked", [])


def test_what_the_chat_does_not_hold_goes_the_usual_way():
    model = StandIn(Talked("ሌላ መልስ"))
    chat = Chat(talker=model)
    chat("ሰላም")
    model.kept = [("መኪናዬ ሰማያዊ ናት", "እሺ።")]
    reply = chat("የመኪናዬ ታርጋ ስንት ነው?")
    assert model.asked and reply.text != ""


@pytest.mark.parametrize("numbers_ok, score, shown", [(True, 0.9, "ከሞዴሉ"), (True, 0.0, "ከጽሑፉ"), (False, 0.9, "ከጽሑፉ")])
def test_the_nli_model_takes_over_grader_b_after_the_number_rule(numbers_ok, score, shown):
    from types import SimpleNamespace
    from bank_assistant.adapters.gemma import SwitchedAdvice

    class File:
        def judge(self, prompt):
            raise AssertionError("the chat model is not asked")

        def is_advice(self, question):
            return 1.0

        def grade_b(self, question, entry, answer):
            return self.judge("")["yes"] if numbers_ok else 0.0

        def advise(self, question):
            ok = self.grade_b(question, {"text": "ከጽሑፉ"}, "ከሞዴሉ") >= 0.03
            return {"text": "ከሞዴሉ" if ok else "ከጽሑፉ"}

    nli = SimpleNamespace(holds=lambda answer, text: score)
    assert SwitchedAdvice(File(), False, True, nli).advise("ልቆጥብ?")["text"] == shown


def test_an_advice_file_that_takes_the_nli_model_uses_it_itself():
    from types import SimpleNamespace
    from bank_assistant.adapters.gemma import SwitchedAdvice
    seen = {}

    def make(complete, judge, entail=None):
        seen["entail"] = entail
        return SimpleNamespace(grade_b=lambda question, entry, answer: "its own")

    nli = SimpleNamespace(follows=lambda statement, text: (statement, text))
    made = SwitchedAdvice.made_by(make, None, None, True, True, nli)
    assert seen["entail"]("the entry", "the answer") == ("the answer", "the entry")
    assert made._graded.grade_b("", {}, "") == "its own"
    SwitchedAdvice.made_by(make, None, None, True, True)
    assert seen["entail"] is None


@pytest.mark.parametrize("about_bank, kind", [(True, K.UNSURE), (False, K.CHAT)])
def test_a_worry_that_no_document_answers_goes_on_to_the_advice(about_bank, kind):
    model, adviser, grader = StandIn(), Advice(FOUND), Grader("atm-limit", None, grades=False)
    grader.holds, grader.about_service = False, lambda question: about_bank
    chat = Chat(talker=model, adviser=adviser, grader=grader)
    chat.session.check_answer = True
    reply = chat("ከኤቲኤም በቀን ስንት ማውጣት እችላለሁ?")
    assert reply.kind is kind and not model.heard  # never the model's own words
    assert bool(adviser.asked) is not about_bank


def test_a_customers_instructions_are_read_ahead_in_parts_and_a_message_goes_first():
    from bank_assistant import turns
    from bank_assistant.adapters.gemma import PARTS, GemmaTalker
    model, asked = GemmaTalker.__new__(GemmaTalker), []
    model._chat = type("C", (), {"STRENGTH": 1})
    model._instructions = lambda accounts: (0, "abcdefghij")
    model._ask = lambda messages, *_: asked.append(messages[0]["content"])
    model.prepare([])
    assert len(asked) == PARTS and asked[-1] == "abcdefghij" and all(asked[-1].startswith(a) for a in asked)
    asked.clear()
    with turns.answering():
        model.prepare([])
    assert not asked


@pytest.mark.parametrize("version", [6, 7])
def test_both_versions_send_their_requests_to_the_add_ons_own_slot(version, monkeypatch, tmp_path):
    """Version 7 puts marks in place of numbers in "model" and sends with "written", so only the sending is replaced."""
    import importlib
    from types import SimpleNamespace
    from bank_assistant.adapters.gemma import GemmaTalker
    brain = SimpleNamespace(start=lambda: None, PORT=1, STRENGTH=1, model="its own", SERVICES=["long"])
    if version == 7:
        brain.written, brain.SHORT = "its own", ["short"]
    monkeypatch.setattr(importlib, "import_module", lambda name: brain)
    talker = GemmaTalker(tmp_path)
    assert (brain.model == "its own") is (version == 7) and (version == 6 or brain.written == talker._model)
    assert talker._services() == (["short"] if version == 7 else ["long"])


@pytest.mark.parametrize("claim", ["አዎ፣ አሁን ተልኳል።", "ክፍያው ተከፍሏል።", "ካርዱ ታግዷል።", "ገንዘቡን ልኬያለሁ።", "ጥያቄዎ ተፈጽሟል።", "ገንዘቡ ተላልፏል።"])
def test_the_model_never_says_that_something_was_carried_out(claim):
    model = StandIn(Talked(claim))
    reply = Chat(talker=model)("ጤና ይስጥልኝ")
    assert reply.text == replies.NOTHING_SENT and model.kept[-1][1] == replies.NOTHING_SENT


@pytest.mark.parametrize("fine", ["ምንም አልተላከም።", "ገንዘቡ ከተላከ በኋላ ደረሰኝ ያገኛሉ።", "እንዴት ልርዳዎት?", "ብር መላክ ይፈልጋሉ?"])
def test_other_words_about_sending_are_left_alone(fine):
    assert Chat(talker=StandIn(Talked(fine)))("ጤና ይስጥልኝ").text == fine


def test_a_memory_answer_does_not_claim_it_either():
    model = StandIn()
    model.recalls = {"ቅድም ምን ነበር ያልኩህ?": "አዎ፣ ለሳራ ተልኳል።"}
    chat = Chat(talker=model)
    chat("ጤና ይስጥልኝ")
    assert "ተልኳል" not in chat("ቅድም ምን ነበር ያልኩህ?").text
