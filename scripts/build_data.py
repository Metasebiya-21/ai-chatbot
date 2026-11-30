"""Build data/corpus.jsonl and data/questions.jsonl from HotpotQA (distractor, validation).

Same logic as notebook/data_exploration.ipynb, plus a `sentences` field: HotpotQA already
splits paragraphs into sentences, and the refiner/NLI verifier need those exact boundaries.

    uv run python scripts/build_data.py [--n 200]
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

OUT = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200, help="number of validation questions")
    args = parser.parse_args()

    sample = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation").select(range(args.n))

    corpus: dict[str, list[str]] = {}  # title -> sentences; first occurrence wins (dedup by title)
    questions = []
    for ex in sample:
        for title, sentences in zip(ex["context"]["title"], ex["context"]["sentences"]):
            corpus.setdefault(title, sentences)
        questions.append({
            "qid": ex["id"],
            "question": ex["question"],
            "answer": ex["answer"],
            "type": ex["type"],
            "level": ex["level"],
            "gold_titles": sorted(set(ex["supporting_facts"]["title"])),
            "context_titles": ex["context"]["title"],  # 2 gold + 8 distractors, for calibration
        })

    assert all(t in corpus for q in questions for t in q["gold_titles"]), "gold paragraph missing"

    OUT.mkdir(exist_ok=True)
    with open(OUT / "corpus.jsonl", "w") as f:
        for doc_id, (title, sentences) in enumerate(corpus.items()):
            text = "".join(sentences)  # HotpotQA sentences carry their own leading spaces
            row = {"doc_id": doc_id, "title": title, "text": text,
                   "sentences": [s.strip() for s in sentences], "n_words": len(text.split())}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(OUT / "questions.jsonl", "w") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    print(f"corpus: {len(corpus)} paragraphs, questions: {len(questions)} -> {OUT}")


if __name__ == "__main__":
    main()
