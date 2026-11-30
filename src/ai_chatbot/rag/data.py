"""Load the jsonl files written by scripts/build_data.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ai_chatbot.rag.models import Doc


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(path: Path) -> list[Doc]:
    """Docs in file order, so `docs[i].doc_id == i` and doc_id indexes the embedding matrix."""
    docs = [
        Doc(r["doc_id"], r["title"], r["text"], tuple(r["sentences"]))
        for r in _read_jsonl(path)
    ]
    assert all(d.doc_id == i for i, d in enumerate(docs)), "doc_id must equal line number"
    return docs


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Rows with qid, question, answer, type, level, gold_titles."""
    return _read_jsonl(path)
