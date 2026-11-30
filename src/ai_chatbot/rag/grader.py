"""Grader adapters (Corrective A)."""

from __future__ import annotations

from ai_chatbot.rag.models import Doc, Grade, GradedDoc, RAGState


class PassThroughGrader:
    """Baseline: trust the retriever, keep every doc whole."""

    def grade(self, query: str, docs: list[Doc], state: RAGState) -> list[GradedDoc]:
        return [GradedDoc(d, Grade.CORRECT, d.score, d.sentences) for d in docs]
