"""Transfers and bills as a small state graph, so the assistant always knows what it has just asked.

    transfer: recipient -> amount -> way -> (bank or wallet) -> number -> (check, if it was said in words) -> review
    bill:     bill -> amount -> review

The chat model only reads the customer's words into details. This code owns the open task, decides the next
step and writes every question. Any detail can be given early, late or again: the next step is always the first
one that is still empty. Nothing here can send anything; review shows a card and stops.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal

from bank_assistant import replies
from bank_assistant.models import Card, Reply, ReplyKind

REVIEW = "review"
SELF = "ራስዎ"  # airtime for the customer's own phone
OWN, OTHER, PHONE, WALLET = "own", "other", "phone", "wallet"
WAY, BANK_ACCOUNT, NUMBER, A_PHONE = "way", "bank account", "number", "a phone number"



@dataclass
class Task:
    """One open request: what is known so far and which question was asked last."""

    kind: str  # transfer, bill or airtime
    details: dict[str, str] = field(default_factory=dict)
    asked: str | None = None
    paused: bool = False  # the customer asked something else half way; the details are kept
    said: list[str] = field(default_factory=list)  # the last few messages of this task, for the model to read


@dataclass(frozen=True)
class Reading:
    """What one message says about the task. `whole` means that nothing in the message was left unread."""

    kind: str | None = None  # transfer, bill, or None when it is neither
    details: dict[str, str] = field(default_factory=dict)
    whole: bool = False
    unclear: str | None = None  # what was said but must be asked again: WAY, BANK_ACCOUNT, NUMBER or A_PHONE


def next_step(task: Task) -> str:
    if task.kind == "bill":
        steps = ["bill", "amount"]
    elif task.kind == "airtime":
        steps = ["recipient", "amount", *(["number"] if task.details.get("recipient") != SELF else [])]
    else:
        way = task.details.get("way")
        steps = ["recipient", "amount", "way", *({OTHER: ["bank"], WALLET: ["wallet"]}.get(way, [])), "number"]
        if "spelled" in task.details:  # a number said in words is read back before the card
            steps.append("check")
    return next((s for s in steps if s not in task.details), REVIEW)


def update(task: Task, new: dict[str, str]) -> None:
    """Put new details in. A number belongs to one person and one way of sending, so it never moves to another."""
    old = task.details
    if any(k in new and k in old and new[k] != old[k] for k in ("recipient", "way")):
        old.pop("number", None)
    if "number" in new or new.get("bank", old.get("bank")) != old.get("bank"):
        old.pop("spelled", None)
        old.pop("sure", None)
    if "way" in new and new["way"] != old.get("way"):
        old.pop("bank", None)
        old.pop("wallet", None)
    old.update(new)
    if "number" in new or old.get("way") == PHONE:
        held = old.pop("phone_said", None)
        if held and old.get("way") == PHONE:
            old.setdefault("number", held)


def ask_again(task: Task, unclear: str | None) -> None:
    """Two banks in one message: neither is taken, and the one from before does not count either."""
    if unclear == WAY:
        for name in ("way", "bank", "wallet", "number", "phone_said"):
            task.details.pop(name, None)


def reply(task: Task, balance: Decimal | None, unclear: str | None = None, usual: tuple[int, ...] = ()) -> Reply:
    """Ask for the next detail, or show the finished request."""
    amount = task.details.get("amount")
    before = ""
    if amount and balance is not None and Decimal(amount) > balance:
        del task.details["amount"]
        before = replies.NOT_ENOUGH + " "
    if unclear == NUMBER and task.asked == "check":  # another number was said, so the one that was read back is wrong
        for name in ("number", "spelled", "sure"):
            task.details.pop(name, None)
    if odd := odd_length(task, usual):
        task.details["spelled"] = "yes"
    step = task.asked = next_step(task)
    task.paused = False
    if step != REVIEW:
        ways = replies.WAYS if step == "way" else ()
        if step == "way" and unclear in (WAY, BANK_ACCOUNT):
            return Reply(ReplyKind.CHAT, (replies.BOTH_BANKS if unclear == WAY else "") + replies.WHICH_BANK, options=(*ways[:2], replies.CANCEL))
        if step == "number" and unclear == A_PHONE:
            return Reply(ReplyKind.CHAT, replies.NOT_AN_ACCOUNT, options=(replies.WAYS[2], replies.CANCEL))
        if step == "check":
            number, bank = task.details["number"], task.details.get("bank")
            ask = replies.CHECK_LENGTH if odd else replies.CHECK_NUMBER
            return Reply(ReplyKind.CHAT, before + ask.format(number=grouped(number), heard=len(number), bank=f"የ{bank}" if bank else "የዚህ ባንክ",
                                                             usual=" ወይም ".join(map(str, usual))),
                         options=(*replies.RIGHT_OR_WRONG, replies.CANCEL))
        if unclear == NUMBER and step in ("number", "way"):
            if step == "number":
                return Reply(ReplyKind.CHAT, before + replies.NUMBER_UNCLEAR, options=(replies.CANCEL,))
            before += replies.NUMBER_UNCLEAR.partition("።")[0] + "። "  # the number is asked for right after this question
        ask = replies.ASK_PHONE if step == "number" and (task.kind == "airtime" or task.details["way"] in (PHONE, WALLET)) else replies.ASK[step]
        return Reply(ReplyKind.CHAT, before + ask, options=(*ways, replies.CANCEL))
    text = replies.REVIEW_BILL if task.kind != "transfer" else replies.REVIEW_TRANSFER
    return Reply(ReplyKind.PREPARED, f"{text} {replies.NOTHING_SENT}", card=_card(task), options=(replies.CANCEL,))


def odd_length(task: Task, usual: tuple[int, ...]) -> bool:
    """The number is longer or shorter than this bank's usually are, and the customer has not yet said that it is right."""
    number = task.details.get("number")
    return bool(number and usual and len(number) not in usual and task.details.get("sure") != number)


def grouped(number: str) -> str:
    return " ".join(re.findall(".{1,4}", number))


def _card(task: Task) -> Card:
    d, rows = task.details, []
    for name in ("bill", "recipient", "bank", "wallet", "number", "amount", "from"):
        if name in d:
            label = replies.PHONE_ROW if name == "number" and (task.kind == "airtime" or d.get("way") in (PHONE, WALLET)) else replies.ROWS[name]
            value = f"{Decimal(d[name]):,} ብር" if name == "amount" else grouped(d[name]) if name == "number" else d[name]
            rows.append((label, value))
    return Card(replies.SERVICE[d["way"] if task.kind == "transfer" else task.kind], tuple(rows))


