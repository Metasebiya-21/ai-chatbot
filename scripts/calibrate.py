"""Choose the grader's lower/upper thresholds from HotpotQA's gold-vs-distractor labels.

    uv run python scripts/calibrate.py [--recall 0.95]

Design (CRAG-style, see docs/architecture.md):
- lower (per doc): docs scoring below it are discarded. Chosen as the highest score that still
  keeps >= `recall` of gold paragraphs. Pairs: each question's 10 HotpotQA context paragraphs
  (2 gold + 8 hard distractors) plus its dense top-10, i.e. what the grader faces at runtime.
- upper (per branch): a retrieval is CORRECT when its best doc scores >= upper. Chosen so that
  `recall` of retrievals whose best doc is gold clear it; the rest go to AMBIGUOUS (one LLM check).

Writes results/calibration.json and results/calibration.png. Copy the two numbers into
config.py defaults (or .env as GRADER_LOWER / GRADER_UPPER).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import _dense  # noqa: E402

from ai_chatbot.config import settings  # noqa: E402
from ai_chatbot.rag.data import load_corpus, load_questions  # noqa: E402
from ai_chatbot.rag.embeddings import doc_text  # noqa: E402
from ai_chatbot.rag.grader import CrossEncoderScorer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recall", type=float, default=0.95)
    args = parser.parse_args()

    docs = load_corpus(settings.data_dir / "corpus.jsonl")
    by_title = {d.title: d for d in docs}
    questions = load_questions(settings.data_dir / "questions.jsonl")
    dense = _dense(docs)
    scorer = CrossEncoderScorer(settings.cross_encoder_model)

    # --- per-doc pairs -> lower
    pairs, labels = [], []
    for q in questions:
        top10 = [d.title for d in dense.retrieve(q["question"], 10)]
        for title in dict.fromkeys([*q["context_titles"], *top10]):
            pairs.append((q["question"], doc_text(by_title[title])))
            labels.append(title in q["gold_titles"])
    scores, y = scorer.score(pairs), np.array(labels)
    lower = float(np.quantile(scores[y], 1 - args.recall))

    # --- per-branch best doc of the dense top-k -> upper
    best, best_is_gold = [], []
    for q in questions:
        top = dense.retrieve(q["question"], settings.top_k)
        s = scorer.score([(q["question"], doc_text(d)) for d in top])
        best.append(s.max())
        best_is_gold.append(top[int(s.argmax())].title in q["gold_titles"])
    best, ok = np.array(best), np.array(best_is_gold)
    upper = float(np.quantile(best[ok], 1 - args.recall))

    correct, incorrect = best >= upper, best < lower
    ambiguous = ~correct & ~incorrect
    report = {
        "model": settings.cross_encoder_model, "recall_target": args.recall,
        "lower": round(lower, 4), "upper": round(upper, 4),
        "doc_level": {
            "n_pairs": len(y), "n_gold": int(y.sum()),
            "gold_kept": float((scores[y] >= lower).mean()),
            "distractors_discarded": float((scores[~y] < lower).mean()),
            "precision_of_kept": float(y[scores >= lower].mean()),
        },
        "branch_level": {
            "best_doc_is_gold": float(ok.mean()),
            "share_correct": float(correct.mean()),
            "share_ambiguous": float(ambiguous.mean()),
            "share_incorrect": float(incorrect.mean()),
            "precision_in_correct": float(ok[correct].mean()),
            # how many retrievals with a non-gold best doc we route to correction
            "failures_caught": float((~correct & ~ok).sum() / max((~ok).sum(), 1)),
            "best_score_quantiles_gold": np.quantile(best[ok], [.05, .25, .5]).round(3).tolist(),
            "best_score_quantiles_not_gold": np.quantile(best[~ok], [.05, .25, .5]).round(3).tolist(),
        },
    }
    print(json.dumps(report, indent=2))
    out = settings.results_dir
    (out / "calibration.json").write_text(json.dumps(report, indent=2))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.linspace(0, 1, 41)
    a1.hist(scores[~y], bins=bins, alpha=0.6, label="non-gold")
    a1.hist(scores[y], bins=bins, alpha=0.6, label="gold")
    a1.axvline(lower, color="k", ls="--", label=f"lower={lower:.3f}")
    a1.set(title="Per doc: (question, paragraph)", xlabel="relevance", yscale="log")
    a1.legend()
    a2.hist(best[~ok], bins=bins, alpha=0.6, label="best doc not gold")
    a2.hist(best[ok], bins=bins, alpha=0.6, label="best doc gold")
    a2.axvline(upper, color="k", ls="--", label=f"upper={upper:.3f}")
    a2.set(title=f"Per branch: best of dense top-{settings.top_k}", xlabel="max relevance",
           yscale="log")
    a2.legend()
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=120)


if __name__ == "__main__":
    main()
