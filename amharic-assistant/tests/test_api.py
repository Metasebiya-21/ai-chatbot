import pytest
from fastapi.testclient import TestClient

import bank_assistant.api.app as api
from bank_assistant.adapters.audit import MemoryAudit
from bank_assistant.adapters.demo_bank import DemoBank
from bank_assistant.build import build_assistant
from bank_assistant.models import Transcript

DATA = api.ROOT / "data"


class Speech:
    def transcribe(self, wav):
        if not wav.startswith(b"RIFF"):
            raise ValueError
        return Transcript("ቀሪ ሂሳቤ ስንት ነው")


class Voice:
    said = []

    def speak(self, text):
        self.said.append(text)
        return b"RIFFvoice"


def client(speech=None, voice=None):
    bank = DemoBank(DATA / "demo_bank.json")
    return TestClient(api.create_app(build_assistant(DATA, bank, MemoryAudit()), bank, speech, voice))


def login(c, customer="dawit"):
    return c.post("/api/session", json={"customer_id": customer}).json()["session_id"]


def test_ask_uses_the_sessions_customer():
    c = client()
    a, b = login(c, "dawit"), login(c, "selam")
    ask = lambda s: c.post("/api/ask", json={"session_id": s, "text": "ቀሪ ሂሳቤ ስንት ነው?"}).json()
    assert len(ask(a)["accounts"]) == 1 and len(ask(b)["accounts"]) == 3 and len(ask(a)["accounts"]) == 1


def test_no_session_no_answer():
    assert client().post("/api/ask", json={"session_id": "guess", "text": "ቀሪ ሂሳቤ"}).status_code == 401


def test_session_expires(monkeypatch):
    c = client()
    s = login(c)
    monkeypatch.setattr(api, "SESSION_SECONDS", 0)
    assert c.post("/api/ask", json={"session_id": s, "text": "ቀሪ ሂሳቤ"}).status_code == 401


@pytest.mark.parametrize("body, status", [(b"RIFFxxxx", 200), (b"junk", 400), (b"RIFF" + b"x" * 2_000_001, 413)])
def test_transcribe(body, status):
    c = client(Speech())
    assert c.post(f"/api/transcribe?session_id={login(c)}", content=body).status_code == status


def test_transcribe_without_a_model():
    c = client()
    assert c.post(f"/api/transcribe?session_id={login(c)}", content=b"RIFF").status_code == 503


def test_speak_reads_out_a_reply_of_this_session_only():
    Voice.said.clear()
    c = client(voice=Voice())
    mine, other = login(c), login(c, "selam")
    reply = c.post("/api/ask", json={"session_id": mine, "text": "ቀሪ ሂሳቤ ስንት ነው?"}).json()
    heard = c.get("/api/speak", params={"session_id": mine, "reply_id": reply["reply_id"]})
    assert heard.content == b"RIFFvoice" and "አርባ ሁለት ብር" in Voice.said[-1]
    c.get("/api/speak", params={"session_id": mine, "reply_id": reply["reply_id"]})
    assert len(Voice.said) == 2  # a balance is never kept for reuse
    assert c.get("/api/speak", params={"session_id": other, "reply_id": reply["reply_id"]}).status_code == 404


def test_a_shared_answer_is_made_once():
    Voice.said.clear()
    c = client(voice=Voice())
    for customer in ("dawit", "selam"):
        s = login(c, customer)
        reply = c.post("/api/ask", json={"session_id": s, "text": "ከኤቲኤም በቀን ስንት ማውጣት እችላለሁ?"}).json()
        assert c.get("/api/speak", params={"session_id": s, "reply_id": reply["reply_id"]}).status_code == 200
    assert len(Voice.said) == 1


def test_speak_without_a_model():
    c = client()
    s = login(c)
    reply = c.post("/api/ask", json={"session_id": s, "text": "ሰላም"}).json()
    assert c.get("/api/speak", params={"session_id": s, "reply_id": reply["reply_id"]}).status_code == 503


def test_the_chat_starts_while_the_voice_is_still_installing(tmp_path, monkeypatch):
    import time
    from bank_assistant.api.app import LateVoice
    ready, status = tmp_path / "ready", tmp_path / "status"
    status.write_text("42%")
    real = time.sleep
    monkeypatch.setattr(time, "sleep", lambda _: real(0.01))
    late = LateVoice(ready, status, Voice)
    c = client(voice=late)
    info = c.get("/api/demo").json()
    assert info["voice"] is False and "42%" in info["late_note"]
    ready.touch()
    for _ in range(200):
        if not late.waiting:
            break
        real(0.01)
    info = c.get("/api/demo").json()
    assert info["voice"] is True and info["late_note"] == ""


def test_every_element_the_screen_uses_is_on_it():
    import re
    page = client().get("/").text
    assert not set(re.findall(r"\$\('([a-z]+)'\)", page)) - set(re.findall(r'id="([a-z]+)"', page))


def test_the_screen_learns_which_gemma_answers():
    """It goes into the file that a tester saves."""
    bank = DemoBank(DATA / "demo_bank.json")
    app = api.create_app(build_assistant(DATA, bank, MemoryAudit()), bank, None, model="version 7")
    assert TestClient(app).get("/api/demo").json()["model"] == "version 7"
