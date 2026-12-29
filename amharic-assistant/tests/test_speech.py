"""The Addis Scribe adapter with a stand-in for the model, and the microphone arriving while the chat is open."""

import io
import sys
import types
import wave

import pytest

from test_api import Speech, client, login


def recording(seconds=1.0, rate=16_000):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(b"\x00\x10" * int(seconds * rate))
    return out.getvalue()


class Model:
    loaded = 0

    def __init__(self):
        Model.loaded += 1

    @classmethod
    def from_transducer(cls, **_):
        return cls()

    def create_stream(self):
        self.left = 3
        return types.SimpleNamespace(accept_waveform=lambda rate, x: setattr(self, "samples", x), input_finished=lambda: None)

    def is_ready(self, _):
        return self.left > 0

    def decode_stream(self, _):
        self.left -= 1

    def get_result(self, _):
        return " ቀሪ  ሂሳቤ ስንት ነው "


@pytest.fixture
def scribe(monkeypatch, tmp_path):
    pytest.importorskip("numpy")
    monkeypatch.setitem(sys.modules, "sherpa_onnx", types.SimpleNamespace(OnlineRecognizer=Model))
    from bank_assistant.adapters.scribe import ScribeSpeech
    Model.loaded = 0
    return ScribeSpeech(tmp_path, rest=60)


def test_scribe_loads_once_and_pads_the_recording(scribe):
    assert Model.loaded == 0  # nothing in memory before the first recording
    assert scribe.transcribe(recording()).text == "ቀሪ ሂሳቤ ስንት ነው"
    assert len(scribe._model.samples) == 16_000 + 4_800 + 24_000
    scribe.transcribe(recording())
    assert Model.loaded == 1
    scribe._let_go()
    scribe.transcribe(recording())
    assert Model.loaded == 2


def test_scribe_refuses_what_is_not_a_recording(scribe):
    for bad in (b"junk", b"RIFFxxxx", recording(rate=8_000)):
        with pytest.raises(ValueError):
            scribe.transcribe(bad)
    assert scribe.transcribe(recording(0.05)).text == "" and Model.loaded == 0


def test_the_microphone_arrives_while_the_chat_is_open(tmp_path, monkeypatch):
    import time
    from bank_assistant.api.app import LateSpeech
    ready, status = tmp_path / "ready", tmp_path / "status"
    status.write_text("7%")
    real = time.sleep
    monkeypatch.setattr(time, "sleep", lambda _: real(0.01))
    late = LateSpeech(ready, status, Speech)
    c = client(speech=late)
    info = c.get("/api/demo").json()
    assert info["speech"] is False and "microphone" in info["late_note"] and "7%" in info["late_note"]
    assert c.post(f"/api/transcribe?session_id={login(c)}", content=b"RIFF").status_code == 503
    ready.touch()
    for _ in range(200):
        if not late.waiting:
            break
        real(0.01)
    info = c.get("/api/demo").json()
    assert info["speech"] is True and info["late_note"] == ""
    assert c.post(f"/api/transcribe?session_id={login(c)}", content=b"RIFF").json()["text"]
