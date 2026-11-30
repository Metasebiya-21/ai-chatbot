"""Grader adapters (Corrective A): grade retrieved docs and refine them to their key sentences."""

from __future__ import annotations

from dataclasses import replace
from typing import Protocol

import numpy as np

from ai_chatbot.rag.embeddings import doc_text
from ai_chatbot.rag.models import Doc, Grade, GradedDoc, RAGState
from ai_chatbot.rag.ports import Generator


class PassThroughGrader:
    """Baseline: trust the retriever, keep every doc whole."""

    def grade(self, query: str, docs: list[Doc], state: RAGState) -> list[GradedDoc]:
        return [GradedDoc(d, Grade.CORRECT, d.score, d.sentences) for d in docs]


class Scorer(Protocol):
    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray: ...


class CrossEncoderScorer:
    """(query, text) -> relevance probability in [0, 1]."""

    def __init__(self, model_name: str) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        self._ce = CrossEncoder(model_name)
        # The model's configured activation is Identity (raw logits); calibration assumes [0, 1].
        self._sigmoid = torch.nn.Sigmoid()

    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.zeros(0)
        return np.asarray(self._ce.predict(pairs, batch_size=64, activation_fn=self._sigmoid))


LLM_JUDGE_SYSTEM = (
    "You judge search results. Reply with exactly one word: yes or no.\n"
    "Reply yes if the passages contain information that helps answer the question."
)


def branch_grade(graded: list[GradedDoc]) -> Grade:
    """CRAG's retrieval-level action: CORRECT if any doc is CORRECT, INCORRECT if all are,
    AMBIGUOUS otherwise. Decided per retrieval, because in multi-hop questions a needed doc
    (the second hop) often looks irrelevant to the question on its own."""
    grades = {g.grade for g in graded}
    if Grade.CORRECT in grades:
        return Grade.CORRECT
    if not graded or grades == {Grade.INCORRECT}:
        return Grade.INCORRECT
    return Grade.AMBIGUOUS


class CrossEncoderGrader:
    """Per doc: >= upper CORRECT, < lower INCORRECT (discarded), else AMBIGUOUS (kept).

    If no doc is CORRECT but some are AMBIGUOUS, one LLM call judges the ambiguous docs as a
    group; 'yes' promotes the best of them to CORRECT. The LLM is the expensive judge, so it
    only sees what the cheap cross-encoder could not decide.
    Thresholds come from scripts/calibrate.py.
    """

    def __init__(
        self,
        scorer: Scorer,
        upper: float,
        lower: float,
        judge: Generator | None = None,
        top_sentences: int = 2,
    ) -> None:
        assert 0.0 <= lower <= upper <= 1.0
        self.scorer = scorer
        self.upper = upper
        self.lower = lower
        self.judge = judge
        self.top_sentences = top_sentences

    def _grade_of(self, score: float) -> Grade:
        if score >= self.upper:
            return Grade.CORRECT
        if score < self.lower:
            return Grade.INCORRECT
        return Grade.AMBIGUOUS

    def grade(self, query: str, docs: list[Doc], state: RAGState) -> list[GradedDoc]:
        scores = self.scorer.score([(query, doc_text(d)) for d in docs])
        graded = [
            GradedDoc(d, self._grade_of(float(s)), float(s), self.refine(query, d))
            if s >= self.lower else GradedDoc(d, Grade.INCORRECT, float(s))
            for d, s in zip(docs, scores)
        ]
        graded.sort(key=lambda g: g.relevance, reverse=True)
        if self.judge is not None and branch_grade(graded) is Grade.AMBIGUOUS:
            graded = self._llm_judge(query, graded, state)
        return graded

    def _llm_judge(self, query: str, graded: list[GradedDoc], state: RAGState) -> list[GradedDoc]:
        ambiguous = [g for g in graded if g.grade is Grade.AMBIGUOUS][:3]
        passages = "\n\n".join(f"{g.doc.title}: {' '.join(g.kept_sentences)}" for g in ambiguous)
        reply = self.judge.generate(  # type: ignore[union-attr]
            LLM_JUDGE_SYSTEM, f"Question: {query}\n\nPassages:\n{passages}", state
        )
        if not reply.strip().lower().startswith("yes"):
            return graded
        best = ambiguous[0]  # graded is sorted, so this is the highest-scoring ambiguous doc
        return [replace(g, grade=Grade.CORRECT) if g is best else g for g in graded]

    def refine(self, query: str, doc: Doc) -> tuple[str, ...]:
        """Keep the first sentence plus the `top_sentences` most relevant others, in order.

        The first sentence of a Wikipedia paragraph names its subject ('Shirley Temple was an
        actress...'); later sentences often say only 'She', so dropping it loses the entity.
        """
        sents = doc.sentences
        if len(sents) <= 1 + self.top_sentences:
            return sents
        scores = self.scorer.score([(query, f"{doc.title}: {s}") for s in sents[1:]])
        keep = {0, *(int(i) + 1 for i in np.argsort(-scores)[: self.top_sentences])}
        return tuple(s for i, s in enumerate(sents) if i in keep)
