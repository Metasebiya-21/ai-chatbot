"""Build dist/: the chat screen as a static page with no server. Then run scripts/check_demo.py."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bank_assistant import amharic, assistant, balances, replies, scams, search

DATA, DIST = ROOT / "data", ROOT / "dist"
read = lambda name: json.loads((DATA / name).read_text(encoding="utf-8"))
option = lambda o: {"label": o.label, "say": o.say}
said = {k: v for k, v in vars(replies).items() if k.isupper() and isinstance(v, str)}

core = {
    "fold": {"table": {chr(k): v for k, v in amharic._FOLD.items()}, "prefixes": amharic._PREFIXES, "suffixes": amharic._SUFFIXES},
    "search": {"stop": sorted(search._STOP), "same": search._SAME, "group_weight": search._GROUP_WEIGHT},
    "balances": {"kinds": [{"kind": k, "name": n, "stems": sorted(s)} for k, n, s in balances.KIND_STEMS],
                 "relatives": sorted(balances.RELATIVES), "other_banks": balances.OTHER_BANKS,
                 "secret_words": balances.SECRET_WORDS, "not_follow_up": balances.NOT_FOLLOW_UP},
    "scams": {k: getattr(scams, k).pattern for k in ("WANTED", "STRANGER", "BAIT", "KNOWN", "MET", "FIANCE", "PARCEL", "SUM", "NEED", "CODE")},
    "replies": {**said, "STATUS": replies.STATUS, "LATER": {r.value: t for r, t in replies.LATER.items()},
                "SHOW_BALANCE": option(replies.SHOW_BALANCE), "SPECIALIST": option(replies.SPECIALIST),
                "START": [option(o) for o in replies.START]},
    "limits": {k: getattr(assistant, k) for k in ("MAX_CHARS", "ROUTE_CONFIDENCE", "ANSWER_SCORE", "CHOICE_SCORE", "ANSWER_MARGIN", "MISSES_BEFORE_HANDOFF")},
    # Everyone who opens the page can read its files, so the internal document stays out.
    "documents": [d for d in read("documents.json")["documents"] if d["access"] == "public"],
    "bank": read("demo_bank.json"), "router": read("router.json"),
}
shutil.rmtree(DIST, ignore_errors=True)
DIST.mkdir()
page = (ROOT / "src/bank_assistant/web/index.html").read_text(encoding="utf-8")
switched = page.replace('name="assistant-engine" content="server"', 'name="assistant-engine" content="page"')
assert switched != page
(DIST / "index.html").write_text(switched, encoding="utf-8")
shutil.copy(ROOT / "demo" / "engine.js", DIST)
if (ROOT / "demo" / "voice").exists():
    shutil.copytree(ROOT / "demo" / "voice", DIST / "voice", ignore=shutil.ignore_patterns("report.json"))
(DIST / "core.json").write_text(json.dumps(core, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(*(f"{p.stat().st_size / 1e6:.2f} MB {p.name}" for p in sorted(DIST.rglob("*")) if p.is_file()), sep="\n")
