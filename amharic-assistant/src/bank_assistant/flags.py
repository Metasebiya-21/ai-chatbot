"""The note for the bank's staff about a customer who keeps misusing the assistant.

    python -m bank_assistant.flags logs/misuse.db             who should be looked at
    python -m bank_assistant.flags logs/misuse.db --seen CODE looked at: take the note away

Kept for each time: the day, which kind, and a code in place of the customer. Never their id, name, balance or words, nor which chat it
was: chats are shared with nobody, the bank's staff included. Older than `days` is deleted. Nothing here blocks a customer.
The code is made with a secret key in a file of its own. Without the key nobody can tell whose code it is. A lost key starts the counting
anew. One named person at the bank keeps the key and may look up a customer who has a note, with a reason that is written down first:

    python -m bank_assistant.flags logs/misuse.db --who CODE --key private/misuse.key --customers IDS.txt --by NAME --reason WHY

IDS.txt: the bank's customer ids, one a line. `--lookups` shows who looked up what and why; these lines are not deleted after `days`.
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
from collections.abc import Iterable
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
        self._db.execute("create table if not exists lookups (day integer, code text, by text, reason text)")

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
                 "last": _date(t[-1][0])} for c, t in sorted(found, key=lambda f: -f[1][-1][0])]

    def who(self, code: str, customers: Iterable[str], by: str, reason: str) -> str | None:
        """The customer behind a note. Only for a code that has one, and written down before the answer is given."""
        if not by.strip() or not reason.strip():
            raise ValueError("a lookup needs a name and a reason")
        if code not in [f["code"] for f in self.flagged()]:
            raise ValueError("there is no note with this code")
        with self._lock:
            self._db.execute("insert into lookups values (?, ?, ?, ?)", (_today(), code, by.strip(), reason.strip()))
        return next((c for c in customers if hmac.compare_digest(self.code(c), code)), None)

    def lookups(self) -> list[tuple]:
        with self._lock:
            return [(_date(day), *rest) for day, *rest in self._db.execute("select day, code, by, reason from lookups order by rowid")]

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


def _date(day: int) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(day * DAY))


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
    args.add_argument("--who", metavar="CODE", help="whose code it is: needs --key, --customers, --by and --reason, and is written down")
    args.add_argument("--key", type=Path, help="the file with the secret key")
    args.add_argument("--customers", type=Path, help="the bank's customer ids, one a line")
    args.add_argument("--by", help="who is looking")
    args.add_argument("--reason", help="why")
    args.add_argument("--lookups", action="store_true", help="who looked up what, and why")
    args.add_argument("--after", type=int, default=AFTER, help="as in the guardrail pages")
    args.add_argument("--days", type=int, default=DAYS, help="as in the guardrail pages")
    given = args.parse_args()
    if not given.file.exists():
        args.error(f"there is no file {given.file}")
    if given.who and not (given.by and given.reason and given.customers and given.key and given.key.exists()):
        args.error("--who needs --key (a file that is there), --customers, --by and --reason")
    with closing(Flags(given.file, given.after, given.days, read_key(given.key) if given.who else None)) as flags:
        if given.who:
            try:
                found = flags.who(given.who, given.customers.read_text(encoding="utf-8").split(), given.by, given.reason)
            except ValueError as e:
                args.error(str(e))
            print(found or "No customer in this list has this code.")
            return
        if given.lookups:
            for line in flags.lookups():
                print(" | ".join(line))
            return
        if given.seen:
            print("Taken away." if flags.seen(given.seen) else "There is no note with this code.")
            return
        for f in (found := flags.flagged()):
            print(f"{f['code']}: {f['times']} times, last on {f['last']} ({', '.join(f'{k} {n}' for k, n in f['kinds'].items())})")
        if not found:
            print("Nobody.")


if __name__ == "__main__":
    main()
