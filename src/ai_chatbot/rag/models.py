"""Data contracts shared by every RAG component.

Plain dataclasses only: components exchange these objects, and nothing here knows about
models, HTTP or files. That keeps each component testable with hand-built fakes.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Strategy(str, Enum):
    """How the executor answers a question, weakest to strongest.

    No DIRECT (answer without retrieval): in a closed corpus every answer must come from it.
    """

    SINGLE = "single"      # one query, one retrieval
    PARALLEL = "parallel"  # independent sub-queries run concurrently (comparison questions)
    CHAINED = "chained"    # hop 2's query depends on what hop 1 found (bridge questions)


class Grade(str, Enum):
    """Retrieval grader's verdict on one (query, doc) pair."""

    CORRECT = "correct"      # keep and refine
    AMBIGUOUS = "ambiguous"  # keep, but also re-retrieve
    INCORRECT = "incorrect"  # discard, rewrite the query, retry with the fallback retriever


@dataclass(frozen=True)
class Doc:
    """One corpus paragraph. `score` is the retriever's score for the current query."""

    doc_id: int
    title: str
    text: str
    sentences: tuple[str, ...]
    score: float = 0.0


@dataclass(frozen=True)
class GradedDoc:
    """A doc after the grader. `kept_sentences` is the refiner's output (refining is folded
    into grading because it reuses the same cross-encoder scores)."""

    doc: Doc
    grade: Grade
    relevance: float  # calibrated probability in [0, 1]
    kept_sentences: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plan:
    """The planner's decision, made before any retrieval."""

    strategy: Strategy
    sub_queries: tuple[str, ...]
    reason: str = ""


@dataclass
class Branch:
    """One line of retrieval inside a plan: a sub-query (PARALLEL) or a hop (CHAINED)."""

    query: str
    hop: int = 0
    docs: list[GradedDoc] = field(default_factory=list)
    answer: str | None = None
    retries: int = 0  # corrective retries spent on this branch


@dataclass(frozen=True)
class VerifyResult:
    """Answer verifier's verdict. Failing either check triggers escalation."""

    grounded: bool           # every answer claim is entailed by the evidence (NLI)
    complete: bool           # the answer addresses every part of the question
    groundedness: float      # mean entailment probability, for the trace
    unsupported: tuple[str, ...] = ()  # answer sentences the evidence does not entail
    reason: str = ""                   # why it failed, for the trace

    @property
    def passed(self) -> bool:
        return self.grounded and self.complete


@dataclass(frozen=True)
class TraceEvent:
    step: str
    detail: dict[str, Any]
    ms: float


class BudgetExceeded(Exception):
    """Raised when a question has used its LLM-call budget; the orchestrator then abstains."""


@dataclass
class RAGState:
    """Everything known about one question, passed through the whole pipeline.

    `trace` records every decision, so a wrong answer can be explained after the fact.
    """

    question: str
    llm_budget: int
    plan: Plan | None = None
    branches: list[Branch] = field(default_factory=list)
    answer: str | None = None
    verify: VerifyResult | None = None
    abstained: bool = False
    tried: list[Strategy] = field(default_factory=list)
    llm_calls: int = 0
    trace: list[TraceEvent] = field(default_factory=list)
    # PARALLEL branches share this state from several threads; the lock keeps the budget exact.
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @contextmanager
    def step(self, name: str, **detail: Any) -> Iterator[dict[str, Any]]:
        """Time a step and record it; the caller may add to the yielded `detail` dict."""
        start = time.perf_counter()
        try:
            yield detail
        finally:
            self.trace.append(TraceEvent(name, detail, (time.perf_counter() - start) * 1000))

    def charge_llm(self) -> None:
        """Count one LLM call. Called only by the Generator adapter, so every call is counted
        once, no matter which component (planner, grader, verifier) triggered it."""
        with self._lock:
            if self.llm_calls >= self.llm_budget:
                raise BudgetExceeded(f"LLM budget of {self.llm_budget} calls exhausted")
            self.llm_calls += 1
