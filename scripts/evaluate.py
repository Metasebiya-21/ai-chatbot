"""Run a RAG system over data/questions.jsonl and score it.

    uv run python scripts/evaluate.py --system baseline --k 5

Prints the metrics table and writes results/<system>.json and results/traces/<system>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict

from tqdm import tqdm

from ai_chatbot.config import settings
from ai_chatbot.rag.data import load_questions
from ai_chatbot.rag.evaluation import exact_match, f1_score, format_table, recall_at_k, summarize
from ai_chatbot.rag.models import RAGState
from ai_chatbot.systems import SYSTEMS


def retrieved_titles(state: RAGState) -> list[str]:
    """Titles from every branch's FIRST retrieval (attempt 0, top-k each).

    So recall@k means "gold paragraphs in the top-k of each planned query": fair to systems
    that search several queries, and blind to corrective retries (evidence_recall covers those).
    """
    titles = [t for e in state.trace
              if e.step == "retrieve" and e.detail.get("attempt", 0) == 0
              for t in e.detail["titles"]]
    return list(dict.fromkeys(titles))


def run_system(name: str, k: int) -> list[dict]:
    """Run one system over all questions; write its traces and summary; return the rows."""
    system = SYSTEMS[name](k)
    questions = load_questions(settings.data_dir / "questions.jsonl")
    traces_dir = settings.results_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(traces_dir / f"{name}.jsonl", "w") as trace_file:
        for q in tqdm(questions, desc=name):
            start = time.perf_counter()
            state = system.run(q["question"])
            latency_ms = (time.perf_counter() - start) * 1000
            row = {
                "qid": q["qid"], "type": q["type"], "level": q["level"],
                "question": q["question"], "gold": q["answer"], "pred": state.answer or "",
                "recall": recall_at_k(retrieved_titles(state), q["gold_titles"], 10**6),
                "evidence_recall": recall_at_k(
                    [g.doc.title for b in state.branches for g in b.docs], q["gold_titles"], 10**6
                ),
                "em": exact_match(state.answer or "", q["answer"]),
                "f1": f1_score(state.answer or "", q["answer"]),
                "abstained": state.abstained, "llm_calls": state.llm_calls,
                "latency_ms": latency_ms,
            }
            rows.append(row)
            trace = [asdict(e) for e in state.trace]
            trace_file.write(json.dumps({**row, "trace": trace}, default=str) + "\n")

    summary = summarize(rows)
    print(format_table(summary))
    out = {"system": name, "k": k, "llm_model": settings.llm_model,
           "embed_model": settings.embed_model, "summary": summary}
    (settings.results_dir / f"{name}.json").write_text(json.dumps(out, indent=2))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--k", type=int, default=settings.top_k)
    args = parser.parse_args()
    run_system(args.system, args.k)


if __name__ == "__main__":
    main()
