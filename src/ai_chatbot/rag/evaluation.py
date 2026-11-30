"""Metrics: retrieval recall@k, answer EM and token F1, aggregated per question type.

Normalization follows the official HotpotQA eval (SQuAD-style), so numbers are comparable
with published results.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any


def normalize_answer(s: str) -> str:
    """Lowercase, drop punctuation and articles, collapse whitespace: 'The U.S.' -> 'us'."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    """Token-overlap F1. Partial credit for 'Chief of Protocol of the US' vs 'Chief of Protocol'."""
    p, g = normalize_answer(pred), normalize_answer(gold)
    # HotpotQA rule: yes/no answers get no partial credit ("no" vs "yes no" is simply wrong).
    if (p in {"yes", "no", "noanswer"} or g in {"yes", "no", "noanswer"}) and p != g:
        return 0.0
    common = Counter(p.split()) & Counter(g.split())
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision, recall = n_same / len(p.split()), n_same / len(g.split())
    return 2 * precision * recall / (precision + recall)


def recall_at_k(retrieved_titles: list[str], gold_titles: list[str], k: int) -> float:
    """Fraction of gold paragraphs among the first k retrieved. Both are needed in HotpotQA,
    so 0.5 means the system found one of the two hops."""
    return len(set(retrieved_titles[:k]) & set(gold_titles)) / len(gold_titles)


# recall: the first retrieval's top-k. evidence_recall: gold docs that actually reached the LLM
# (after grading, correction and branching), which is what the later layers try to improve.
METRICS = ("recall", "evidence_recall", "em", "f1", "abstained", "llm_calls", "latency_ms")


def summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Mean of each metric overall and per question type. Each row carries METRICS + 'type'."""
    groups: dict[str, list[dict[str, Any]]] = {"all": rows}
    for r in rows:
        groups.setdefault(r["type"], []).append(r)
    out = {}
    for name, g in groups.items():
        answered = [r for r in g if not r["abstained"]]
        out[name] = {"n": len(g), **{m: sum(float(r[m]) for r in g) / len(g) for m in METRICS},
                     # EM on the questions the system chose to answer: what abstention buys
                     "em_answered": sum(r["em"] for r in answered) / max(len(answered), 1)}
    return out


def format_table(summary: dict[str, dict[str, float]]) -> str:
    cols = ("n", *METRICS, "em_answered")
    lines = [f"{'group':<12}" + "".join(f"{c:>16}" for c in cols)]
    for name, s in summary.items():
        lines.append(f"{name:<12}" + "".join(
            f"{s[c]:>16.0f}" if c in ("n", "latency_ms") else f"{s[c]:>16.3f}" for c in cols
        ))
    return "\n".join(lines)


def paired_bootstrap_ci(
    a: list[float], b: list[float], n_resamples: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of (b - a) over the same questions, with a 95% bootstrap confidence interval.

    Paired: each resample draws whole questions, so both systems are always compared on the
    same set. If the interval contains 0, the difference could be luck of the 200-question draw.
    """
    import numpy as np

    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_resamples, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
