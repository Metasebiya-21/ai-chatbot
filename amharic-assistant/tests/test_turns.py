"""The voice stands back while an answer is being made, and stops when nobody listens."""

import threading
import time

import pytest

from bank_assistant import turns


def test_the_voice_waits_for_an_answer():
    speech, went = turns.Speech(), []

    def speak():
        with turns.speaking(speech):
            turns.give_way()
            went.append(time.monotonic())

    with turns.answering():
        t = threading.Thread(target=speak)
        t.start()
        time.sleep(0.2)
        assert not went
    t.join(2)
    assert went and speech.waited >= 0.15


def test_it_does_not_wait_for_ever(monkeypatch):
    monkeypatch.setattr(turns, "LONGEST", 0.1)
    with turns.answering(), turns.speaking(turns.Speech()):
        turns.give_way()


def test_it_stops_when_nobody_listens():
    speech = turns.Speech()
    speech.stop.set()
    with turns.speaking(speech), pytest.raises(turns.Stopped):
        turns.give_way()


def test_nothing_waits_while_recording_clips():
    with turns.answering():
        turns.give_way()
