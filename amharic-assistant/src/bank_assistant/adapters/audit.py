"""Audit log as one JSON line per message. What may stand in it is decided by `anonymous` in assistant.py; here it is kept and deleted."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

DAY = 24 * 60 * 60
DAYS, WORDS_DAYS = 30, 7  # how long a line is kept, and one that holds the words of a message (ASSISTANT_AUDIT_WORDS)


class JsonlAudit:
    """Old lines are deleted at the start and then once a day, when the next message is logged."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._tidy()

    def record(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            if time.time() >= self._next:
                self._tidy()
            with open(self._path, "a", encoding="utf-8", opener=_private) as f:
                f.write(line + "\n")

    def _tidy(self) -> None:
        self._next = time.time() + DAY
        path = self._path.resolve()
        if not path.is_file():  # not there yet, or /dev/null
            return
        path.chmod(0o600)
        new = path.with_name(path.name + ".new")
        with path.open(encoding="utf-8", errors="replace") as old, open(new, "w", encoding="utf-8", opener=_private) as f:
            f.writelines(line for line in old if _keep(line))
        os.replace(new, path)


def _private(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def _keep(line: str) -> bool:
    try:
        entry = json.loads(line)
        days = WORDS_DAYS if "text" in entry else DAYS
        return entry["at"] > time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - days * DAY))
    except (ValueError, KeyError, TypeError):  # half a line after a crash: nobody can tell how old it is
        return False


class MemoryAudit:
    """For tests and the browser demo."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []

    def record(self, entry: dict[str, Any]) -> None:
        self.entries.append(entry)
