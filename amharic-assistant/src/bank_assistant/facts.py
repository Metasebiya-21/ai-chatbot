"""What the customer told in this conversation, compacted: a short list of facts, kept up to date by the chat model.

After each message the model writes only what changed, and the code here applies it. A corrected value replaces the old one.
The list alone misses details, so an answer also sees the last messages and the few earlier ones of the SAME
conversation that share the most words with the question (`closest`).
"""

from __future__ import annotations

import math
import re
from collections import Counter

from bank_assistant.amharic import hide, names_secret, tokens

RULES = """You keep a short list of facts about one bank customer. You get the list so far and the customer's new messages in Amharic.
Write only the changes, one on each line:
+ fact     a new fact the customer told about their own life: names, family, work, place, days and dates, prices, savings, equb, debts, plans, trips, health
3 = fact   line 3 of the list has changed: write the whole line again with the new value only
Rules:
- One fact on each line, in short Amharic, with whose it is and the exact number, name or day.
- When a message gives a new price, date, place, person or amount for something in the list, change that line. Never keep the old value.
- A message can hold a question and a fact together: keep the fact. Questions and requests to the bank alone are not facts. Skip them.
- Never write a PIN, password, code, card or account number.
- If nothing is new, write only: -
Example
LIST:
1. የቤት ኪራይ: 4 ሺ ብር በወር
2. ወንድም: ካሳ፣ ጂማ ይኖራል
NEW MESSAGES:
- ኤቲኤም የት አለ?
- ኪራዩ ጨምሮ 6 ሺ ሆነ
- ልጄ ሳራ ሐኪም ናት
- ነሐሴ 10 ፈተና አለብኝ
CHANGES:
1 = የቤት ኪራይ: 6 ሺ ብር በወር
+ ልጅ: ሳራ፣ ሐኪም ናት
+ ፈተና: ነሐሴ 10"""
ASK = """You are an Amharic bank assistant. Below are the facts the customer told you in this chat, kept up to date, and then their last messages. Answer the last question from them in one short Amharic sentence. If it is not there, answer: ይህን አልነገሩኝም።

FACTS:
{facts}

LAST MESSAGES:
{last}"""
NEAR = "These earlier messages may help, oldest first. If the customer corrected something later, only the latest one counts:\n{lines}\n\n"
CHANGE = re.compile(r"^\s*(?:(\d+)\s*=|(\+))\s*(.+?)\s*$")
LONG_NUMBER = re.compile(r"\d(?:[\s-]?\d){6,}")
LAST, NEAREST = 5, 5
MOST = 80  # facts; the oldest go first


def secret(line: str) -> bool:
    """A PIN, a code, or a phone or account number, in digits or in words: never kept, whatever the model writes."""
    return bool(LONG_NUMBER.search(line)) or names_secret(line) or hide(line) != line


def request(facts: list[str], new: list[str]) -> list[dict[str, str]]:
    listed = "\n".join(f"{i}. {f}" for i, f in enumerate(facts, 1)) or "(empty)"
    told = "\n".join(f"- {m}" for m in new)
    return [{"role": "system", "content": RULES}, {"role": "user", "content": f"LIST:\n{listed}\nNEW MESSAGES:\n{told}\nCHANGES:"}]


def apply(facts: list[str], changes: str) -> list[str]:
    out = list(facts)
    for line in changes.split("\n"):
        m = CHANGE.match(line)
        if not m or len(m[3]) > 160 or secret(m[3]):
            continue
        if m[1] and 1 <= int(m[1]) <= len(facts):
            out[int(m[1]) - 1] = m[3]
        elif m[2] and m[3] not in out:
            out.append(m[3])
    return out[-MOST:]


def question(facts: list[str], said: list[str], text: str, search: bool = True) -> list[dict[str, str]]:
    earlier, last = said[:-LAST], said[-LAST:]
    system = ASK.format(facts="\n".join(f"- {f}" for f in facts), last="\n".join(f"Customer: {m}" for m in last))
    near = closest(text, earlier) if search and earlier else []
    before = NEAR.format(lines="\n".join(f"- {m}" for m in near)) if near else ""
    return [{"role": "system", "content": system}, {"role": "user", "content": before + text}]


def _pieces(text: str) -> list[str]:
    return [p for w in tokens(text) for p in (w, *(w[i:i + 3] for i in range(len(w) - 2)))]


def closest(text: str, lines: list[str], k: int = NEAREST) -> list[str]:
    """The k lines that share the most words and letter groups with the text (BM25), oldest first."""
    bags = [Counter(_pieces(line)) for line in lines]
    found_in = Counter(p for bag in bags for p in bag)
    sizes = [sum(bag.values()) for bag in bags]
    usual = sum(sizes) / len(sizes) or 1
    asked = set(_pieces(text))
    scores = [sum(math.log(1 + (len(bags) - found_in[p] + .5) / (found_in[p] + .5)) * bag[p] * 2.2 / (bag[p] + 1.2 * (.25 + .75 * size / usual))
                  for p in asked if bag[p]) for bag, size in zip(bags, sizes)]
    best = sorted(range(len(lines)), key=lambda i: -scores[i])[:k]
    return [lines[i] for i in sorted(best)]
