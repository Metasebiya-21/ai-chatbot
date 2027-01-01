"""The note for the bank's staff about a customer who keeps misusing the assistant.

    python -m bank_assistant.flags logs/misuse.db             who should be looked at
    python -m bank_assistant.flags logs/misuse.db --seen CODE looked at: take the note away

Kept for each time: the day, which kind, and a code in place of the customer. Never their id, name, balance or words, nor which chat it
was: chats are shared with nobody, the bank's staff included. Older than `days` is deleted. Nothing here blocks a customer.
The code is made with a secret key in a file of its own. Without the key nobody can tell whose code it is. With the key and the bank's
list of customers it can be worked out, so keep the key away from those who read the notes. A lost key starts the counting anew.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import os
import secrets
import sqlite3
import threading
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

DAY = 24 * 60 * 60
AFTER, DAYS = 3, 30


class Flags:
    def __init__(self, file: Path | None, after: int = AFTER, days: int = DAYS, key: bytes | None = None) -> None:
        """file: None keeps it in memory. after: how many times within `days` make a note. key: needed to add, not to read the notes."""
        if file:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch(mode=0o600)
        self.after, self._days, self._key, self._lock = after, days, key, threading.Lock()
        self._db = sqlite3.connect(file or ":memory:", check_same_thread=False, isolation_level=None)
        self._db.execute("pragma secure_delete = on")
        self._db.execute("drop table if exists misuse")  # an earlier version kept the customer's id there
        self._db.execute("create table if not exists times (code text, day integer, kind text)")

    def code(self, customer_id: str) -> str:
        if not self._key:
            raise ValueError("a code needs the key")
        return hmac.new(self._key, customer_id.encode(), hashlib.sha256).hexdigest()[:12]

    def add(self, customer_id: str, kind: str) -> int:
        """One more time. Returns how many there are now."""
        code = self.code(customer_id)
        with self._lock:
            self._db.execute("insert into times values (?, ?, ?)", (code, _today(), kind))  # no hour: with it the chat could be found in a log
            return len(self._times(code))

    def flagged(self) -> list[dict]:
        """The latest first."""
        with self._lock:
            found = [(c, t) for (c,) in self._db.execute("select distinct code from times").fetchall() if len(t := self._times(c)) >= self.after]
        return [{"code": c, "times": len(t), "kinds": dict(Counter(kind for _, kind in t)),
                 "last": time.strftime("%Y-%m-%d", time.gmtime(t[-1][0] * DAY))} for c, t in sorted(found, key=lambda f: -f[1][-1][0])]

    def seen(self, code: str) -> bool:
        with self._lock:
            return self._db.execute("delete from times where code = ?", (code,)).rowcount > 0

    def close(self) -> None:
        self._db.close()

    def _times(self, code: str) -> list[tuple]:
        self._db.execute("delete from times where day <= ?", (_today() - self._days,))
        return self._db.execute("select day, kind from times where code = ? order by day, rowid", (code,)).fetchall()


def _today() -> int:
    return int(time.time() // DAY)


def read_key(file: Path) -> bytes:
    """The secret key, made the first time."""
    file.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(file, "x", opener=lambda path, how: os.open(path, how, 0o600)) as f:
            f.write(secrets.token_hex(32))
    except FileExistsError:
        pass
    if len(key := file.read_text().strip()) < 32:
        raise ValueError(f"{file} holds no proper key")
    return key.encode()


def main() -> None:
    args = argparse.ArgumentParser(prog="python -m bank_assistant.flags", description="Customers whose misuse of the assistant somebody at the bank should look at.")
    args.add_argument("file", type=Path)
    args.add_argument("--seen", metavar="CODE", help="looked at: take the note away")
    args.add_argument("--after", type=int, default=AFTER, help="as in the guardrail pages")
    args.add_argument("--days", type=int, default=DAYS, help="as in the guardrail pages")
    given = args.parse_args()
    if not given.file.exists():
        args.error(f"there is no file {given.file}")
    with closing(Flags(given.file, given.after, given.days)) as flags:
        if given.seen:
            print("Taken away." if flags.seen(given.seen) else "There is no note with this code.")
            return
        for f in (found := flags.flagged()):
            print(f"{f['code']}: {f['times']} times, last on {f['last']} ({', '.join(f'{k} {n}' for k, n in f['kinds'].items())})")
        if not found:
            print("Nobody.")


if __name__ == "__main__":
    main()
