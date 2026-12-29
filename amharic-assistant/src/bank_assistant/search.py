"""Document search and the default answer writer. Standard library only.

BM25 over Amharic stems plus three-letter groups, which forgives endings the light stemmer
misses. On the 58 made-up questions in data/questions_eval.json it did as well as the neural
search and reranking models (see results/search_comparison.md). A real document set may change that,
which is why search is a port.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from bank_assistant.amharic import stem, tokens
from bank_assistant.models import Document, Hit

# Question and filler words: they say nothing about the topic.
_STOP = {stem(t) for t in tokens(
    "ምን ምንድን ምንድነው ስንት ነው ናቸው እንዴት የት መቼ ማን ለምን የትኛው ወይ ወይም እና ግን ይህ ያ እኔ እናንተ አለ አለኝ አላችሁ አለው "
    "እችላለሁ ይቻላል ይችላል እፈልጋለሁ ያስፈልጋል ያስፈልገኛል የሚያስፈልጉ አለብኝ ላድርግ ማድረግ እባክህ እባክዎ እባክሽ ንገረኝ ንገሩኝ "
    "ይሆናል ነበር ድረስ እስከ ብቻ ደግሞ ቢያንስ ቢበዛ ጊዜ ባንክ ባንኩ ባንካችሁ ብር ሌላ አንድ ሰው"
)}

# Everyday or English words -> the word the documents use.
_SAME = {stem(tokens(a)[0]): stem(tokens(b)[0]) for a, b in {
    "አካውንት": "ሂሳብ", "ደብተር": "ሂሳብ", "ፐርሰንት": "በመቶ", "ስቴትመንት": "መግለጫ", "ዶላር": "ምንዛሪ",
    "ሞባይል": "ሞባይል", "ባንኪንግ": "ባንክ", "አፕ": "መተግበሪያ", "አፑ": "መተግበሪያ", "ፓስወርድ": "ይለፍ", "ሚስጥር": "ፒን",
    "pin": "ፒን", "atm": "ኤቲኤም", "vat": "ታክስ", "ቫት": "ታክስ", "መላክ": "ማስተላለፍ", "ለመላክ": "ማስተላለፍ",
    "ተሰርቆብኛል": "የተሰረቀ", "ረስቼዋለሁ": "ከረሱ", "ረሳሁ": "ከረሱ", "ልደውል": "ይደውሉ", "ቼኪንግ": "ተንቀሳቃሽ",
    "ስልኬን": "ስልክ", "ይከፈላል": "ክፍያ", "ያስከፍላል": "ክፍያ", "ዋጋ": "ክፍያ",
}.items()}


_GROUP_WEIGHT = 0.1  # a shared letter group is weak evidence next to a shared word


def terms(text: str) -> list[str]:
    out = []
    for token in tokens(text):
        s = stem(token)
        if s in _STOP or token.isdigit():
            continue
        s = _SAME.get(s, s)
        out.append(s)
        out += [f"#{s[i:i + 3]}" for i in range(len(s) - 2)] if len(s) > 3 else []
    return out


class Bm25Retriever:
    def __init__(self, documents: list[Document], k1: float = 1.2, b: float = 0.75) -> None:
        self._docs = [d for d in documents if d.access == "public"]
        self._k1, self._b = k1, b
        self._tf = [Counter(terms(f"{d.title} {d.title} {d.text} {' '.join(d.asked_as)}")) for d in self._docs]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._mean = sum(self._len) / max(1, len(self._len))
        self._df = Counter(t for tf in self._tf for t in tf)
        self.words = {t for t in self._df if t[0] != "#"}

    def _idf(self, term: str) -> float:
        n = self._df[term]
        return (_GROUP_WEIGHT if term[0] == "#" else 1) * math.log(1 + (len(self._docs) - n + 0.5) / (n + 0.5))

    def search(self, question: str, k: int) -> list[Hit]:
        """Scores run from 0 to 1: a word no document knows counts against every document."""
        asked = set(terms(question))
        total = sum(self._idf(t) for t in asked) * (self._k1 + 1)
        if not total:
            return []
        hits = []
        for doc, tf, length in zip(self._docs, self._tf, self._len):
            norm = self._k1 * (1 - self._b + self._b * length / self._mean)
            score = sum(self._idf(t) * tf[t] * (self._k1 + 1) / (tf[t] + norm) for t in asked if tf[t])
            hits.append(Hit(doc, score / total))
        return sorted((h for h in hits if h.score > 0), key=lambda h: h.score, reverse=True)[:k]


class PassageWriter:
    """Answers with the bank's own words. Nothing is generated, so nothing can be invented."""

    def write(self, question: str, document: Document) -> str:
        return document.text


def load_documents(path: Path) -> list[Document]:
    rows = json.loads(path.read_text(encoding="utf-8"))["documents"]
    return [Document(r["id"], r["title"], r["text"], r["version"], r["access"], tuple(r.get("asked_as", ()))) for r in rows]
