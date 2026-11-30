"""Run a RAG system over data/questions.jsonl and score it.

    uv run python scripts/evaluate.py --system baseline --k 5

Prints the metrics table and writes results/<system>.json and results/traces/<system>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import asdict

from tqdm import tqdm

from ai_chatbot.config import settings
from ai_chatbot.rag.data import load_corpus, load_questions
from ai_chatbot.rag.embeddings import SentenceTransformerEncoder, load_or_build_index
from ai_chatbot.rag.evaluation import exact_match, f1_score, format_table, recall_at_k, summarize
from ai_chatbot.rag.generator import OpenAIGenerator
from ai_chatbot.rag.executor import Executor
from ai_chatbot.rag.grader import CrossEncoderGrader, CrossEncoderScorer, PassThroughGrader
from ai_chatbot.rag.models import Doc, RAGState
from ai_chatbot.rag.pipeline import Orchestrator
from ai_chatbot.rag.planner import GuidedPlanner, TrivialPlanner
from ai_chatbot.rag.ports import Planner
from ai_chatbot.rag.verifier import NLIScorer, NLIVerifier
from ai_chatbot.rag.retriever import BM25Retriever, DenseRetriever, HybridRetriever


def _dense(docs: list[Doc]) -> DenseRetriever:
    encoder = SentenceTransformerEncoder(settings.embed_model, settings.embed_query_instruction)
    emb = load_or_build_index(encoder, settings.embed_model, docs, settings.data_dir / "index")
    return DenseRetriever(docs, emb, encoder)


def _generator() -> OpenAIGenerator:
    return OpenAIGenerator(settings.llm_base_url, settings.llm_api_key, settings.llm_model)


def _orchestrator(
    executor: Executor,
    generator: OpenAIGenerator,
    planner: Planner | None = None,
    verifier: NLIVerifier | None = None,
) -> Orchestrator:
    return Orchestrator(planner or TrivialPlanner(), executor, generator, settings.llm_budget,
                        verifier=verifier, max_hops=settings.max_hops)


def build_baseline(k: int) -> Orchestrator:
    dense = _dense(load_corpus(settings.data_dir / "corpus.jsonl"))
    return _orchestrator(Executor(dense, PassThroughGrader(), k), _generator())


def build_hybrid(k: int) -> Orchestrator:
    docs = load_corpus(settings.data_dir / "corpus.jsonl")
    hybrid = HybridRetriever([_dense(docs), BM25Retriever(docs)])
    return _orchestrator(Executor(hybrid, PassThroughGrader(), k), _generator())


def _corrective_executor(k: int, generator: OpenAIGenerator) -> Executor:
    """Dense first (Phase 3: hybrid did not beat it), BM25 + query rewrite as the fallback."""
    docs = load_corpus(settings.data_dir / "corpus.jsonl")
    grader = CrossEncoderGrader(
        CrossEncoderScorer(settings.cross_encoder_model),
        upper=settings.grader_upper, lower=settings.grader_lower, judge=generator,
    )
    return Executor(_dense(docs), grader, k, fallback=BM25Retriever(docs), llm=generator,
                    max_retries=settings.max_corrective_retries,
                    max_branches=settings.max_branches, max_hops=settings.max_hops)


def build_corrective(k: int) -> Orchestrator:
    generator = _generator()
    return _orchestrator(_corrective_executor(k, generator), generator)


def build_branching(k: int) -> Orchestrator:
    """Corrective + guided planner (heuristic strategy, LLM sub-queries) + branching."""
    generator = _generator()
    planner = GuidedPlanner(generator, settings.max_branches, settings.max_hops)
    return _orchestrator(_corrective_executor(k, generator), generator, planner)


def build_adaptive(k: int) -> Orchestrator:
    """Corrective + guided planner, but planned queries are only retrieved (no branching)."""
    generator = _generator()
    planner = GuidedPlanner(generator, settings.max_branches, settings.max_hops)
    executor = _corrective_executor(k, generator)
    executor.branching = False
    return _orchestrator(executor, generator, planner)


def build_composite(k: int) -> Orchestrator:
    """Everything: guided planner, branching, corrective A, NLI verifier with escalation."""
    generator = _generator()
    planner = GuidedPlanner(generator, settings.max_branches, settings.max_hops)
    verifier = NLIVerifier(NLIScorer(settings.nli_model), settings.verifier_threshold,
                           restater=generator)
    return _orchestrator(_corrective_executor(k, generator), generator, planner, verifier)


SYSTEMS: dict[str, Callable[[int], Orchestrator]] = {
    "baseline": build_baseline,
    "hybrid": build_hybrid,
    "corrective": build_corrective,
    "adaptive": build_adaptive,
    "branching": build_branching,
    "composite": build_composite,
}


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
