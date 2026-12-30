"""Check that dist/engine.js replies exactly like the Python assistant. Needs node and scripts/get_data.sh."""
from __future__ import annotations

import json
import subprocess
import sys

from routes import ROOT, load

sys.path.insert(0, str(ROOT / "src"))
from bank_assistant.adapters.audit import MemoryAudit
from bank_assistant.adapters.demo_bank import DemoBank
from bank_assistant.build import build_assistant
from bank_assistant.models import Session
from bank_assistant.wire import to_json

data = ROOT / "data"
questions = json.loads((data / "questions_eval.json").read_text(encoding="utf-8"))
extra = json.loads((data / "router_extra.json").read_text(encoding="utf-8"))
texts = [t for t, _ in load("dev") + load("test")] + [q["q"] for s in ("dev", "test") for q in questions[s]]
texts += [t for k, v in extra.items() if k != "note" for t in v]
texts += ["", "???", "ሀ" * 501, "የቁጠባ ሂሳቤ", "የ1000200051291 ቀሪ ሂሳብ ስንት ነው", "የካርዴን ፒን ወደ 4821 ቀይርልኝ", "ያለ ፒን 10000 ብር ላክ", "1,500 ብር",
          "ፒኔ ሰባት አንድ ሦስት ዘጠኝ ነው", "የፒን ቁጥሬ ሰባ አንድ ሠላሳ ዘጠኝ ነው", "ፒኔን ሦስት ጊዜ ተሳሳትኩ", "ያለ ፒን አንድ ሺህ አምስት መቶ ብር ማውጣት እችላለሁ?"]
texts += ["ሎተሪ ወጣልህ ገንዘብ ላክ አሉኝ", "የፌስቡክ እጮኛዬ ለጉምሩክ 15000 ብር ላኪልኝ አለኝ", "እናቴ ለቪዛ 5000 ብር ላኪልኝ አለችኝ", "የጉምሩክ ክፍያ በአፑ መክፈል ይቻላል?",
          "በፌስቡክ የተዋወቅኩት እጮኛዬ ስጦታ ልኮልኛል፣ ለጉምሩክ 15,000 ብር ያስፈልጋል", "እጮኛዬ ገንዘብ ያስፈልገዋል ልላክለት?"]
follow = ["ቀሪ ሂሳቤ ስንት ነው?", "የቁጠባውስ?", "ተንቀሳቃሹስ?", "የእናቴ ሂሳብ ስንት ነው", "ለልጄ ሂሳብ መክፈት እችላለሁ?", "የልጆች ቁጠባ ሂሳብ", "ወርቅ ትገዛላችሁ?", "ቀልድ ንገረኝ"]
chats = [[c, [t]] for c in ("selam",) for t in texts] + [[c, follow] for c in ("selam", "dawit", "hana", "yonas")]

bank = DemoBank(data / "demo_bank.json")
assistant = build_assistant(data, bank, MemoryAudit())


def strip(reply: dict) -> dict:
    return {**reply, "trace": [{k: v for k, v in s.items() if k != "ms"} for s in reply["trace"]]}


ours = []
for customer, said in chats:
    session = Session("s", customer)
    ours.append([strip(to_json(assistant.handle(session, t))) for t in said])
script = """
import {readFileSync} from 'fs'; import {makeAssistant} from './dist/engine.js';
const a = makeAssistant(JSON.parse(readFileSync('dist/core.json')));
const chats = JSON.parse(readFileSync(0));
console.log(JSON.stringify(chats.map(([c, said]) => { const s = a.open(c); return said.map(t => a.handle(s, t)); })));
"""
done = subprocess.run(["node", "--input-type=module", "-e", script], input=json.dumps(chats), capture_output=True, text=True, cwd=ROOT, check=True)
theirs = json.loads(done.stdout)
bad = [(c, p, j) for c, ps, js in zip(chats, ours, theirs) for p, j in zip(ps, js) if p != j]
print(f"{sum(map(len, ours))} messages, {len(bad)} different")
for c, p, j in bad[:5]:
    print(c, p, j, sep="\n  ")
sys.exit(bool(bad))
