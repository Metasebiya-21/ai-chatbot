"""Train the router and report on INJONGO's test split. Run scripts/get_data.sh first.

ASSISTANT_NAMES must name the private file with the bank's name (names.py). Some public training requests name that bank, and
this repository is public, so what the router learned about the name is left out of data/router.json.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
from pathlib import Path

from routes import ROOT, load

sys.path.insert(0, str(ROOT / "src"))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from bank_assistant import spoken
from bank_assistant.amharic import fold
from bank_assistant.router import LinearRouter, features

SCALE = 0.01
COPIES = 5  # damaged copies of each training request, so that cut-off and misheard words still reach the right path


def damage(text: str, rnd: random.Random) -> str:
    """The request as a microphone may deliver it: up to 30% cut off one end, vowels changed or letters lost."""
    text = (spoken.text(text) if rnd.random() < 0.5 else text).strip(" ?።!")  # it writes 150 as መቶ ሃምሳ
    how, cut = rnd.choice(("end", "start", "letters", "letters", "end+letters")), rnd.randint(1, max(1, round(len(text) * 0.3)))
    if "end" in how:
        text = text[:-cut]
    if how == "start":
        text = text[cut:]
    if "letters" in how:
        text = "".join(("" if rnd.random() < 0.15 else _other_vowel(c, rnd)) if c != " " and rnd.random() < 0.15 else c for c in text)
    return text.strip()


def _other_vowel(ch: str, rnd: random.Random) -> str:
    order = ord(ch) - 0x1200
    return chr(0x1200 + order - order % 8 + rnd.randrange(7)) if 0 <= order < 0x150 and order % 8 < 7 else ch


def without_names(model: dict, names: dict) -> dict:
    """The router without the features that spell the bank's name. In the app the name has become "this bank" before routing."""
    words = [names["bank"], names.get("product", ""), *names["bank_words"], *names.get("product_words", [])]
    said = {part[:-1] if len(part) > 2 else part for w in words if (part := fold(w))}  # an ending changes the last letter
    keep = [f for f in model["idf"] if not any(w in f for w in said)]
    return {**model, **{part: {f: model[part][f] for f in keep} for part in ("idf", "weights")}}


def main() -> None:
    if not (names := os.getenv("ASSISTANT_NAMES")):
        sys.exit("Set ASSISTANT_NAMES to the private names.json first, so that the bank's name stays out of data/router.json.")
    held_out = {fold(t) for s in ("dev", "test") for t, _ in load(s)}
    rows = load("train")
    train = [(t, y) for t, y in rows if fold(t) not in held_out]
    print(f"training on {len(train)} requests ({len(rows) - len(train)} dropped because dev or test repeats them)")
    rnd = random.Random(3)
    train += ([(spoken.text(t), y) for t, y in train if re.search(r"\d", t)]
              + [(d, y) for t, y in train for _ in range(COPIES) if len(d := damage(t, rnd)) > 2])
    print(f"and on {len(train)} with damaged copies")
    vec = TfidfVectorizer(analyzer=features, sublinear_tf=True, min_df=6)
    x = vec.fit_transform([t for t, _ in train])
    clf = LogisticRegression(C=20, max_iter=3000, class_weight="balanced").fit(x, [y for _, y in train])
    model = {
        "routes": list(clf.classes_), "scale": SCALE,
        "bias": [round(float(b), 4) for b in clf.intercept_],
        "idf": {f: round(float(vec.idf_[i]), 3) for f, i in vec.vocabulary_.items()},
        "weights": {f: [round(float(w) / SCALE) for w in clf.coef_[:, i]] for f, i in vec.vocabulary_.items()},
    }
    model = without_names(model, json.loads(Path(names).read_text(encoding="utf-8")))
    out = ROOT / "data" / "router.json"
    out.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{out.name}: {out.stat().st_size / 1e6:.2f} MB, {len(model['idf'])} features")
    router = LinearRouter.load(out)
    for split in ("dev", "test"):
        data = load(split)
        ok = [router.route(t).route.value == y for t, y in data]
        bank = [o for o, (_, y) in zip(ok, data) if y != "other"]
        print(f"{split}: all {sum(ok)}/{len(ok)}, banking requests {sum(bank)}/{len(bank)}")
    data = load("dev")
    for limit in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        r = [(router.route(t), y) for t, y in data]
        sure = [(a, y) for a, y in r if a.confidence >= limit]
        print(f"  dev, act at >= {limit}: acts on {len(sure)}/{len(r)}, wrong {sum(a.route.value != y for a, y in sure)}")


if __name__ == "__main__":
    main()
