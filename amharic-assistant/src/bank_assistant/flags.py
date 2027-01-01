"""The note for the bank's staff about a customer who keeps misusing the assistant.

    python -m bank_assistant.flags logs/misuse.db             who should be looked at
    python -m bank_assistant.flags logs/misuse.db --seen ID   looked at: take the note away

Kept for each time: when, which kind, and the short mark of the chat in the audit log, where the masked messages are. Never the words
themselves. Older than `days` is deleted. Nothing here blocks a customer: what happens next is for a person at the bank to decide.
"""

from __future__ import annotations

import argparse
import sqlite3
import threading
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

DAY = 24 * 60 * 60
AFTER, DAYS = 3, 30


class Flags:
    def __init__(self, file: Path | None, after: int = AFTER, days: int = DAYS) -> None:
        """file: None keeps it in memory. after: how many times within `days` make a note."""
        if file:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch(mode=0o600)
        self.after, self._days, self._lock = after, days, threading.Lock()
        self._db = sqlite3.connect(file or ":memory:", check_same_thread=False, isolation_level=None)
        self._db.execute("create table if not exists misuse (customer text, at integer, kind text, chat text)")
        self._db.execute("pragma secure_delete = on")

    def add(self, customer_id: str, kind: str, chat: str) -> int:
        """One more time. Returns how many there are now."""
        with self._lock:
            self._db.execute("insert into misuse values (?, ?, ?, ?)", (customer_id, int(time.time()), kind, chat))
            return len(self._times(customer_id))

    def flagged(self) -> list[dict]:
        """The latest first."""
        with self._lock:
            found = [(c, t) for (c,) in self._db.execute("select distinct customer from misuse").fetchall() if len(t := self._times(c)) >= self.after]
        return [{"customer": c, "times": len(t), "kinds": dict(Counter(kind for _, kind, _ in t)), "last": time.strftime("%Y-%m-%d", time.localtime(t[-1][0])),
                 "chats": list(dict.fromkeys(chat for *_, chat in t))} for c, t in sorted(found, key=lambda f: -f[1][-1][0])]

    def seen(self, customer_id: str) -> bool:
        with self._lock:
            return self._db.execute("delete from misuse where customer = ?", (customer_id,)).rowcount > 0

    def close(self) -> None:
        self._db.close()

    def _times(self, customer_id: str) -> list[tuple]:
        self._db.execute("delete from misuse where at <= ?", (time.time() - self._days * DAY,))
        return self._db.execute("select at, kind, chat from misuse where customer = ? order by at, rowid", (customer_id,)).fetchall()


def main() -> None:
    args = argparse.ArgumentParser(prog="python -m bank_assistant.flags", description="Customers whose misuse of the assistant somebody at the bank should look at.")
    args.add_argument("file", type=Path)
    args.add_argument("--seen", metavar="CUSTOMER", help="looked at: take the note away")
    args.add_argument("--after", type=int, default=AFTER, help="as in the guardrail pages")
    args.add_argument("--days", type=int, default=DAYS, help="as in the guardrail pages")
    given = args.parse_args()
    if not given.file.exists():
        args.error(f"there is no file {given.file}")
    with closing(Flags(given.file, given.after, given.days)) as flags:
        if given.seen:
            print("Taken away." if flags.seen(given.seen) else "There is no note about this customer.")
            return
        for f in (found := flags.flagged()):
            print(f"{f['customer']}: {f['times']} times, last on {f['last']} ({', '.join(f'{k} {n}' for k, n in f['kinds'].items())}). Chats in the audit log: {', '.join(f['chats'])}")
        if not found:
            print("Nobody.")


if __name__ == "__main__":
    main()
