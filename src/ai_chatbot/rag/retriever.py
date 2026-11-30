"""Retriever adapters."""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np

from ai_chatbot.rag.embeddings import Encoder, doc_text
from ai_chatbot.rag.models import Doc
from ai_chatbot.rag.ports import Retriever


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


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens. No stemming or stopword list: BM25's IDF already gives words
    like 'the' or 'what' near-zero weight, and exact entity names are what we want to match."""
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    """Keyword search. Complements dense retrieval: it nails rare exact tokens (names, years,
    'A41') that embeddings blur, but misses paraphrases that share no words with the query."""

    def __init__(self, docs: list[Doc]) -> None:
        from rank_bm25 import BM25Okapi

        self.docs = docs
        self._bm25 = BM25Okapi([tokenize(doc_text(d)) for d in docs])

    def retrieve(self, query: str, k: int) -> list[Doc]:
        scores = self._bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [replace(self.docs[i], score=float(scores[i])) for i in top]


class HybridRetriever:
    """Reciprocal Rank Fusion: score(doc) = sum over retrievers of 1 / (c + rank).

    Fusing ranks instead of scores avoids calibrating two incomparable scales (cosine in
    [-1, 1] vs unbounded BM25). c=60 is the value from the original RRF paper; it damps the
    gap between rank 1 and rank 2 so one retriever's top hit cannot dominate.
    """

    def __init__(self, retrievers: list[Retriever], depth: int = 50, c: int = 60) -> None:
        self.retrievers = retrievers
        self.depth = depth  # candidates taken from each retriever before fusing
        self.c = c

    def retrieve(self, query: str, k: int) -> list[Doc]:
        fused: dict[int, float] = {}
        by_id: dict[int, Doc] = {}
        for r in self.retrievers:
            for rank, doc in enumerate(r.retrieve(query, self.depth), 1):
                fused[doc.doc_id] = fused.get(doc.doc_id, 0.0) + 1 / (self.c + rank)
                by_id[doc.doc_id] = doc
        top = sorted(fused, key=fused.__getitem__, reverse=True)[:k]
        return [replace(by_id[i], score=fused[i]) for i in top]
