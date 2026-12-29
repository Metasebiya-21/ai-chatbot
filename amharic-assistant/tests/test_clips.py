"""Sentences recorded in advance: only the exact sentence, in the same voice, plays its clip."""

import io
import json

import pytest

from bank_assistant import clips, spoken
from bank_assistant.models import Option, Reply, ReplyKind

np = pytest.importorskip("numpy")
soundfile = pytest.importorskip("soundfile")


class Model:
    def __init__(self):
        self.made = []

    def speak(self, text):
        self.made.append(text)
        out = io.BytesIO()
        soundfile.write(out, np.full(clips.RATE, 0.5, dtype="float32"), clips.RATE, format="WAV")
        return out.getvalue()


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "index.json").write_text(json.dumps({"voice": "v1"}))
    for s in ("ለማን ልላክ?", "ምንም አልተላከም።"):
        soundfile.write(tmp_path / f"{clips.name(s, {})}.ogg", np.zeros(clips.RATE // 2, dtype="float32"), clips.RATE, format="OGG", subtype="OPUS")
    return tmp_path


def seconds(wav):
    data, rate = soundfile.read(io.BytesIO(wav))
    assert rate == clips.RATE
    return len(data) / rate


def test_a_fixed_reply_needs_no_model(folder):
    model = Model()
    assert seconds(clips.ClipVoice(model, [folder], {}, "v1").speak("ለማን ልላክ?")) == pytest.approx(0.5, abs=0.01)
    assert model.made == []


def test_only_the_new_part_is_made(folder):
    model = Model()
    wav = clips.ClipVoice(model, [folder], {}, "v1").speak("አንድ መቶ ብር። ለአበበ። ምንም አልተላከም።")
    assert model.made == ["አንድ መቶ ብር። ለአበበ።"] and seconds(wav) == pytest.approx(1.65, abs=0.02)


def test_a_changed_sentence_or_another_voice_never_plays_an_old_clip(folder):
    model = Model()
    clips.ClipVoice(model, [folder], {}, "v1").speak("ለማን ልላክ ነው?")
    clips.ClipVoice(model, [folder], {}, "v2").speak("ለማን ልላክ?")
    clips.ClipVoice(model, [folder], {"ልላክ": "ልላክ፟"}, "v1").speak("ለማን ልላክ?")  # said with a longer consonant now
    assert len(model.made) == 3


def test_each_option_is_a_sentence_of_its_own():
    said = spoken.reply(Reply(ReplyKind.UNSURE, "ከእነዚህ አንዱን ነው?", options=(Option("ሀ ለ", "x"), Option("መ?", "y"))))
    assert clips.sentences(said) == ["ከእነዚህ አንዱን ነው?", "ሀ ለ።", "መ።"]
