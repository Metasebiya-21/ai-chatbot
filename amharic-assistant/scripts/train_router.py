"""Train the router and report on INJONGO's test split. Run scripts/get_data.sh first."""
from __future__ import annotations

import json
import sys

from routes import ROOT, load

sys.path.insert(0, str(ROOT / "src"))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from bank_assistant.amharic import fold
from bank_assistant.router import LinearRouter, features

SCALE = 0.01


def main() -> None:
    held_out = {fold(t) for s in ("dev", "test") for t, _ in load(s)}
    rows = load("train")
    train = [(t, y) for t, y in rows if fold(t) not in held_out]
    print(f"training on {len(train)} requests ({len(rows) - len(train)} dropped because dev or test repeats them)")
    vec = TfidfVectorizer(analyzer=features, sublinear_tf=True, min_df=2)
    x = vec.fit_transform([t for t, _ in train])
    clf = LogisticRegression(C=20, max_iter=3000, class_weight="balanced").fit(x, [y for _, y in train])
    model = {
        "routes": list(clf.classes_), "scale": SCALE,
        "bias": [round(float(b), 4) for b in clf.intercept_],
        "idf": {f: round(float(vec.idf_[i]), 3) for f, i in vec.vocabulary_.items()},
        "weights": {f: [round(float(w) / SCALE) for w in clf.coef_[:, i]] for f, i in vec.vocabulary_.items()},
    }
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
