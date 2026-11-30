"""Baseline components with fakes: no model downloads, no network, no LLM."""

from pathlib import Path

import numpy as np
import pytest

from ai_chatbot.rag.embeddings import load_or_build_index
from ai_chatbot.rag.evaluation import exact_match, f1_score, recall_at_k, summarize
from ai_chatbot.rag.executor import Executor
from ai_chatbot.rag.grader import PassThroughGrader
from ai_chatbot.rag.models import Doc, RAGState
from ai_chatbot.rag.pipeline import IDK, Orchestrator
from ai_chatbot.rag.planner import TrivialPlanner
from ai_chatbot.rag.retriever import DenseRetriever

DOCS = [
    Doc(0, "Shirley Temple", "Shirley Temple was Chief of Protocol.", ("Shirley Temple was Chief of Protocol.",)),
    Doc(1, "Kiss and Tell", "A 1945 film.", ("A 1945 film.",)),
    Doc(2, "Ed Wood", "An American filmmaker.", ("An American filmmaker.",)),
]


class FakeEncoder:
    """Maps each text to a one-hot vector by keyword, so rankings are predictable."""

    def __init__(self) -> None:
        self.doc_calls = 0

    def _vec(self, text: str) -> np.ndarray:
        return np.array([w in text for w in ("Temple", "Kiss", "Wood")], dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self._vec(query)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        self.doc_calls += 1
        return np.stack([self._vec(t) for t in texts])


class FakeGenerator:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, system: str, user: str, state: RAGState) -> str:
        state.charge_llm()
        self.prompts.append(user)
        return self.reply


def test_metrics() -> None:
    assert exact_match("The Chief of Protocol.", "chief of protocol") == 1.0
    assert f1_score("Chief of Protocol of the US", "Chief of Protocol") == pytest.approx(0.75)
    assert f1_score("yes no", "yes") == 0.0  # no partial credit on yes/no
    assert recall_at_k(["A", "B", "C"], ["C", "D"], k=2) == 0.0
    assert recall_at_k(["A", "B", "C"], ["C", "D"], k=3) == 0.5


def test_summarize_groups_by_type() -> None:
    row = {"recall": 1, "evidence_recall": 1, "em": 1, "f1": 1, "abstained": False, "llm_calls": 1, "latency_ms": 10}
    s = summarize([{**row, "type": "bridge"}, {**row, "type": "comparison", "em": 0}])
    assert s["all"]["n"] == 2 and s["all"]["em"] == 0.5 and s["bridge"]["em"] == 1.0


def test_index_cache_reused_and_invalidated(tmp_path: Path) -> None:
    enc = FakeEncoder()
    load_or_build_index(enc, "m", DOCS, tmp_path)
    load_or_build_index(enc, "m", DOCS, tmp_path)
    assert enc.doc_calls == 1  # second call hit the cache
    load_or_build_index(enc, "m", DOCS[:2], tmp_path)
    assert enc.doc_calls == 2  # corpus changed -> re-embedded


def test_dense_retriever_ranks_by_similarity() -> None:
    enc = FakeEncoder()
    r = DenseRetriever(DOCS, enc.encode_docs([d.text + d.title for d in DOCS]), enc)
    assert [d.title for d in r.retrieve("Who is Shirley Temple?", k=1)] == ["Shirley Temple"]


def _orchestrator(gen: FakeGenerator, budget: int = 5) -> Orchestrator:
    enc = FakeEncoder()
    r = DenseRetriever(DOCS, enc.encode_docs([d.title for d in DOCS]), enc)
    return Orchestrator(TrivialPlanner(), Executor(r, PassThroughGrader(), k=2), gen, budget)


def test_orchestrator_single_strategy() -> None:
    gen = FakeGenerator("Chief of Protocol")
    state = _orchestrator(gen).run("What was Shirley Temple?")
    assert state.answer == "Chief of Protocol" and not state.abstained
    assert state.llm_calls == 1
    assert [e.step for e in state.trace] == ["plan", "retrieve", "grade", "generate"]
    assert "[1] Shirley Temple" in gen.prompts[0]


def test_orchestrator_detects_idk_and_budget() -> None:
    assert _orchestrator(FakeGenerator("I don't know.")).run("q").abstained
    state = _orchestrator(FakeGenerator("x"), budget=0).run("q")
    assert state.abstained and state.answer == IDK and state.trace[-1].step == "abstain"


def test_bm25_matches_exact_tokens() -> None:
    from ai_chatbot.rag.retriever import BM25Retriever

    assert BM25Retriever(DOCS).retrieve("filmmaker Ed Wood", k=1)[0].title == "Ed Wood"


class ListRetriever:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids

    def retrieve(self, query: str, k: int) -> list[Doc]:
        return [DOCS[i] for i in self.ids[:k]]


def test_rrf_rewards_agreement() -> None:
    from ai_chatbot.rag.retriever import HybridRetriever

    # doc 1 is found by both retrievers; docs 0 and 2 by only one each
    hybrid = HybridRetriever([ListRetriever([0, 1]), ListRetriever([1, 2])], c=60)
    ranked = hybrid.retrieve("q", k=3)
    assert [d.doc_id for d in ranked] == [1, 0, 2]
    assert ranked[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_paired_bootstrap_ci() -> None:
    from ai_chatbot.rag.evaluation import paired_bootstrap_ci

    mean, lo, hi = paired_bootstrap_ci([0.0] * 100, [1.0] * 50 + [0.0] * 50)
    assert mean == 0.5 and lo < 0.5 < hi and lo > 0.3
    mean, lo, hi = paired_bootstrap_ci([1.0, 0.0] * 50, [0.0, 1.0] * 50)  # same total, swapped
    assert mean == 0.0 and lo < 0 < hi
