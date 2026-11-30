"""Choose the verifier's entailment threshold from a trace file, using EM as the label.

    uv run python scripts/calibrate_verifier.py [--trace results/traces/branching.jsonl]
                                                [--keep-correct 0.9]

For every answered question in the trace, the LLM restates question + answer as one sentence
and NLI scores it against the evidence (each doc and each pair of docs), exactly as
NLIVerifier does (needs Ollama running). The threshold keeps `keep-correct` of the EM-correct answers; the report
shows how many wrong answers it would reject (send to escalation).

shortcut: traces store titles, not the refiner's kept sentences, so evidence here is the full
paragraph of each kept doc. Upgrade: log kept sentences in the grade step of the trace.
Writes results/verifier_calibration.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from tqdm import tqdm

from ai_chatbot.config import settings
from ai_chatbot.rag.data import load_corpus
from ai_chatbot.rag.generator import OpenAIGenerator
from ai_chatbot.rag.models import Grade, GradedDoc, RAGState
from ai_chatbot.rag.verifier import NLIScorer, NLIVerifier


def evidence_from_trace(trace: list[dict], by_title: dict) -> list[GradedDoc]:
    """Docs the grader kept (any attempt, any hop), with their relevance."""
    kept: dict[str, float] = {}
    for e in trace:
        if e["step"] == "grade":
            for title, (grade, rel) in e["detail"]["grades"].items():
                if grade != Grade.INCORRECT.value:
                    kept[title] = max(rel, kept.get(title, 0.0))
    return [GradedDoc(by_title[t], Grade.CORRECT, r, by_title[t].sentences) for t, r in kept.items()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", default=str(settings.results_dir / "traces" / "branching.jsonl"))
    parser.add_argument("--keep-correct", type=float, default=0.9)
    args = parser.parse_args()

    by_title = {d.title: d for d in load_corpus(settings.data_dir / "corpus.jsonl")}
    rows = [json.loads(line) for line in open(args.trace)]
    rows = [r for r in rows if not r["abstained"]]
    generator = OpenAIGenerator(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    verifier = NLIVerifier(NLIScorer(settings.nli_model), threshold=0.0, restater=generator)

    scores, correct, examples = [], [], []
    for r in tqdm(rows, desc="nli"):
        ev = evidence_from_trace(r["trace"], by_title)
        score, hyp = verifier.groundedness(r["question"], r["pred"], ev,
                                           RAGState(r["question"], llm_budget=1))
        scores.append(score)
        correct.append(r["em"] == 1.0)
        examples.append({"question": r["question"], "pred": r["pred"], "em": r["em"],
                         "statement": hyp, "score": round(score, 4)})
    s, y = np.array(scores), np.array(correct)

    threshold = float(np.quantile(s[y], 1 - args.keep_correct))
    print(f"scored {len(s)} answers ({y.sum()} correct, {(~y).sum()} wrong)")
    print("threshold  correct kept  wrong rejected")
    table = []
    for t in sorted({0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, round(threshold, 4)}):
        kept, rejected = float((s[y] >= t).mean()), float((s[~y] < t).mean())
        table.append({"threshold": t, "correct_kept": kept, "wrong_rejected": rejected})
        print(f"{t:<10.4f}{kept:>13.2f}{rejected:>16.2f}{'   <- chosen' if t == round(threshold, 4) else ''}")
    report = {"trace": args.trace, "model": settings.nli_model, "n": len(s),
              "n_correct": int(y.sum()), "keep_correct": args.keep_correct,
              "threshold": round(threshold, 4), "table": table,
              "median_correct": float(np.median(s[y])), "median_wrong": float(np.median(s[~y]))}
    report["examples"] = examples
    (settings.results_dir / "verifier_calibration.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
