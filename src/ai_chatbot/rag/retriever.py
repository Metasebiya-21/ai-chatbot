"""Retriever adapters."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ai_chatbot.rag.embeddings import Encoder
from ai_chatbot.rag.models import Doc


class DenseRetriever:
    """Semantic search: embed the query and rank paragraphs by cosine similarity.

    Brute force over ~2k vectors is a single matrix-vector product (well under a millisecond),
    so a vector database or ANN index would add complexity with no speed benefit here.
    """

    def __init__(self, docs: list[Doc], embeddings: np.ndarray, encoder: Encoder) -> None:
        assert len(docs) == len(embeddings), "one embedding per doc"
        self.docs = docs
        self.embeddings = embeddings
        self.encoder = encoder

    def retrieve(self, query: str, k: int) -> list[Doc]:
        scores = self.embeddings @ self.encoder.encode_query(query)
        top = np.argsort(-scores)[:k]
        return [replace(self.docs[i], score=float(scores[i])) for i in top]
