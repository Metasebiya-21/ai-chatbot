"""The router: a small linear classifier over letter groups and words.

It runs in under a millisecond on any server, with no GPU and nothing sent outside the bank.
Weights come from scripts/train_router.py, which uses `features` below, so training and use
always see the same thing.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from bank_assistant.amharic import tokens
from bank_assistant.models import Route, Routing


def features(text: str) -> list[str]:
    words = tokens(text)
    out = [f"w:{w}" for w in words] + [f"w:{a} {b}" for a, b in zip(words, words[1:])]
    for w in words:
        padded = f" {w} "
        out += [padded[i:i + n] for n in range(2, 5) for i in range(len(padded) - n + 1)]
    return out


class LinearRouter:
    def __init__(self, model: dict) -> None:
        self._routes = [Route(r) for r in model["routes"]]
        self._bias = model["bias"]
        self._idf = model["idf"]
        self._weights = model["weights"]
        self._scale = model["scale"]  # weights are stored as small integers

    @classmethod
    def load(cls, path: Path) -> LinearRouter:
        return cls(json.loads(path.read_text(encoding="utf-8")))

    @property
    def words(self) -> set[str]:
        """The words it was trained on."""
        return {f[2:] for f in self._idf if f.startswith("w:") and " " not in f}

    def route(self, text: str) -> Routing:
        tf = {f: (1 + math.log(n)) * self._idf[f] for f, n in Counter(features(text)).items() if f in self._idf}
        if not tf:
            return Routing(Route.OTHER, 0.0)
        norm = math.sqrt(sum(v * v for v in tf.values()))
        scores = list(self._bias)
        for f, v in tf.items():
            for i, w in enumerate(self._weights[f]):
                scores[i] += v / norm * w * self._scale
        top = max(scores)
        exp = [math.exp(s - top) for s in scores]
        best = max(range(len(exp)), key=exp.__getitem__)
        return Routing(self._routes[best], exp[best] / sum(exp))
