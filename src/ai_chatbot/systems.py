"""Composition root: wires concrete adapters (models, retrievers, LLM) into an Orchestrator.

Shared by the evaluation scripts and the API, so both run exactly the same systems. Lives outside
`rag/` because it picks concrete implementations; the RAG core only knows the ports.
"""

from __future__ import annotations

from collections.abc import Callable

from ai_chatbot.config import settings
from ai_chatbot.rag.data import load_corpus
from ai_chatbot.rag.embeddings import SentenceTransformerEncoder, load_or_build_index
from ai_chatbot.rag.executor import Executor
from ai_chatbot.rag.generator import OpenAIGenerator
from ai_chatbot.rag.grader import CrossEncoderGrader, CrossEncoderScorer, PassThroughGrader
from ai_chatbot.rag.models import Doc
from ai_chatbot.rag.pipeline import Orchestrator
from ai_chatbot.rag.planner import GuidedPlanner, TrivialPlanner
from ai_chatbot.rag.ports import Planner
from ai_chatbot.rag.retriever import BM25Retriever, DenseRetriever, HybridRetriever
from ai_chatbot.rag.verifier import NLIScorer, NLIVerifier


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


def build_adaptive(k: int) -> Orchestrator:
    """Corrective + guided planner, but planned queries are only retrieved (no branching)."""
    generator = _generator()
    planner = GuidedPlanner(generator, settings.max_branches, settings.max_hops)
    executor = _corrective_executor(k, generator)
    executor.branching = False
    return _orchestrator(executor, generator, planner)


def build_branching(k: int) -> Orchestrator:
    """Corrective + guided planner (heuristic strategy, LLM sub-queries) + branching."""
    generator = _generator()
    planner = GuidedPlanner(generator, settings.max_branches, settings.max_hops)
    return _orchestrator(_corrective_executor(k, generator), generator, planner)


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
