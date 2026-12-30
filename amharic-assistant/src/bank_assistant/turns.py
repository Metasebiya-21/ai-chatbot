"""Who goes first when the voice and the chat model share one processor: the answer does.

Making speech takes a minute without a GPU. Done at the same time as an answer, each slows the other down, and an answer
that takes ten seconds took minutes. So the voice stops between two steps while a customer waits for an answer, and it
gives up when nobody waits for the speech any more.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

QUIET = 2.5  # seconds without a message before new speech is begun: a customer who goes on writing never waits for it
LONGEST = 90.0  # seconds one speech stands back in all, so that a busy server still speaks
_changed = threading.Condition()
_answering, _last = 0, 0.0


class Stopped(Exception):
    """Nobody waits for this speech any more."""


class Speech:
    def __init__(self) -> None:
        self.stop, self.waited = threading.Event(), 0.0


_speech: ContextVar[Speech | None] = ContextVar("speech", default=None)


@contextmanager
def answering() -> Iterator[None]:
    global _answering, _last
    with _changed:
        _answering += 1
    try:
        yield
    finally:
        with _changed:
            _answering -= 1
            _last = time.monotonic()
            _changed.notify_all()


@contextmanager
def speaking(speech: Speech) -> Iterator[None]:
    before = _speech.set(speech)
    try:
        yield
    finally:
        _speech.reset(before)


def busy() -> bool:
    """A customer waits for an answer right now."""
    return _answering > 0


def wait_for_quiet() -> None:
    """Before new speech is begun."""
    if (speech := _speech.get()) is None:
        return
    give_way()
    while (left := _last + QUIET - time.monotonic()) > 0:
        if speech.stop.wait(left):
            raise Stopped
        give_way()


def give_way(*_: object) -> None:
    """Called by the voice before each step. Outside a request, as when recording clips, it does nothing."""
    if (speech := _speech.get()) is None:
        return
    start = time.monotonic()
    before = speech.waited
    with _changed:
        while _answering and not speech.stop.is_set() and speech.waited < LONGEST:
            _changed.wait(0.3)
            speech.waited = before + time.monotonic() - start
    if speech.stop.is_set():
        raise Stopped
