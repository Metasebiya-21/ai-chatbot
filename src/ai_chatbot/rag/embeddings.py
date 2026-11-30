"""Sentence-embedding encoder and the on-disk embedding cache."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np

from ai_chatbot.rag.models import Doc


class Encoder(Protocol):
    def encode_query(self, query: str) -> np.ndarray: ...
    def encode_docs(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    """Embeddings are L2-normalized, so a dot product equals cosine similarity."""

    def __init__(self, model_name: str, query_instruction: str = "") -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, only when used

        self.model_name = model_name
        self.query_instruction = query_instruction
        self._model = SentenceTransformer(model_name)

    def encode_query(self, query: str) -> np.ndarray:
        return self._model.encode(self.query_instruction + query, normalize_embeddings=True)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(
            texts, normalize_embeddings=True, batch_size=64, show_progress_bar=True
        )


def doc_text(doc: Doc) -> str:
    """What gets embedded. The title is included because HotpotQA questions name entities,
    and many paragraphs never repeat their own title in the body."""
    return f"{doc.title}\n{doc.text}"


def load_or_build_index(
    encoder: Encoder, model_name: str, docs: list[Doc], cache_dir: Path
) -> np.ndarray:
    """Return the (n_docs, dim) embedding matrix, from cache when nothing changed.

    The cache key hashes the model name and every embedded text, so editing the corpus or
    switching models can never silently reuse stale vectors.
    """
    texts = [doc_text(d) for d in docs]
    key = hashlib.sha256("\x00".join([model_name, *texts]).encode()).hexdigest()[:16]
    path = cache_dir / f"emb-{key}.npy"
    if path.exists():
        return np.load(path)
    matrix = np.asarray(encoder.encode_docs(texts), dtype=np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix)
    return matrix
