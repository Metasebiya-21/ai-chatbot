"""Measure the assistant end to end and write results/evaluation.md. Run scripts/get_data.sh first."""
from __future__ import annotations

import json
import sys
from collections import Counter

from routes import ROOT, load

sys.path.insert(0, str(ROOT / "src"))
from bank_assistant.adapters.audit import MemoryAudit
from bank_assistant.adapters.demo_bank import DemoBank
from bank_assistant.assistant import ROUTE_CONFIDENCE
from bank_assistant.build import build_assistant
from bank_assistant.models import ReplyKind, Session

data = ROOT / "data"
assistant = build_assistant(data, DemoBank(data / "demo_bank.json"), MemoryAudit())
ask = lambda text: assistant.handle(Session("eval", "selam"), text)
out = ["# Evaluation", "", "Written by `scripts/evaluate.py`.", ""]

# 1. Routing on requests written by native speakers
rows = load("test")
guess = [(t, y, assistant._router.route(t)) for t, y in rows]
acted = [(t, y, r) for t, y, r in guess if r.confidence >= ROUTE_CONFIDENCE]
right = lambda items: sum(r.route.value == y for _, y, r in items)
bank = [g for g in guess if g[1] != "other"]
bank_acted = [g for g in acted if g[1] != "other"]
bal = [g for g in guess if g[1] == "balance"]
false_bal = [t for t, y, r in acted if r.route.value == "balance" and y != "balance"]
out += ["## Understanding the request (INJONGO Amharic test split, native speakers)", "",
        f"- All requests: {right(guess)} of {len(guess)} routed correctly.",
        f"- Banking requests: {right(bank)} of {len(bank)}.",
        f"- Acting only when sure (confidence {ROUTE_CONFIDENCE}): acts on {len(acted)} of {len(guess)}, wrong on {len(acted) - right(acted)}; "
        f"banking {len(bank_acted)} of {len(bank)}, wrong on {len(bank_acted) - right(bank_acted)}.",
        f"- Balance requests: {right(bal)} of {len(bal)}. Shown a balance they did not ask for: {len(false_bal)}.", "",
        "| Request | Should be | Read as | Confidence |", "|---|---|---|---|"]
out += [f"| {t.strip()} | {y} | {r.route.value} | {r.confidence:.2f} |" for t, y, r in guess if r.route.value != y]

# 2. Whole question path on made-up questions
for split in ("dev", "test"):
    qs = json.loads((data / "questions_eval.json").read_text(encoding="utf-8"))[split]
    n, lines = Counter(), []
    for q in qs:
        r = ask(q["q"])
        titles = {d.doc_id: d.title for d in assistant._retriever._docs}
        if q["doc"]:
            result = ("answered" if r.kind is ReplyKind.ANSWER and r.source.doc_id == q["doc"] and q["has"] in r.text else
                      "WRONG ANSWER" if r.kind in (ReplyKind.ANSWER, ReplyKind.BALANCE) else
                      "one tap away" if any(o.say == titles[q["doc"]] for o in r.options) else f"missed ({r.kind.value})")
        else:
            result = "FALSE ANSWER" if r.kind in (ReplyKind.ANSWER, ReplyKind.BALANCE) else "declined"
        n[result.split(" (")[0]] += 1
        lines.append(f"| {q['q']} | {q['doc'] or 'none'} | {result} | {r.source.doc_id if r.source else ''} |")
    out += ["", f"## Questions, {split} set (made up by Claude)", "",
            f"{sum(bool(q['doc']) for q in qs)} answerable, {sum(not q['doc'] for q in qs)} not: " +
            ", ".join(f"{k} {v}" for k, v in sorted(n.items())) + ".", "",
            "| Question | Document | Result | Answered from |", "|---|---|---|---|", *lines]

text = "\n".join(out) + "\n"
(ROOT / "results" / "evaluation.md").write_text(text, encoding="utf-8")
print(text)
