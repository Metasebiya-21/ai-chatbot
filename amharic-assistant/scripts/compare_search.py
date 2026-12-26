"""Compare the built-in search with two neural Amharic models on data/questions_eval.json.

    pip install sentence-transformers && python scripts/compare_search.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bank_assistant.search import Bm25Retriever, load_documents

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else None  # local copies of the models, if any
name = lambda m: str(folder / m) if folder else f"rasyosef/{m}"
docs = [d for d in load_documents(ROOT / "data/documents.json") if d.access == "public"]
texts = [f"{d.title}። {d.text}" for d in docs]
bm25, embed, rerank = Bm25Retriever(docs), SentenceTransformer(name("embedding-amharic-base")), CrossEncoder(name("reranker-amharic-base"))
vectors = embed.encode(texts, normalize_embeddings=True)
ids = [d.doc_id for d in docs]
systems = {
    "Built-in (BM25 on stems)": lambda q: [h.document.doc_id for h in bm25.search(q, 3)],
    "embedding-amharic-base": lambda q: [ids[i] for i in np.argsort(-(vectors @ embed.encode(q, normalize_embeddings=True)))[:3]],
    "reranker-amharic-base over all documents": lambda q: [ids[i] for i in np.argsort(-rerank.predict([(q, t) for t in texts], show_progress_bar=False))[:3]],
}
questions = json.loads((ROOT / "data/questions_eval.json").read_text(encoding="utf-8"))
rows = ["# Search comparison", "", "Written by `scripts/compare_search.py`. Answerable made-up questions only; the sets are small, so read gaps of two or three questions as noise.", "",
        "| Search | dev: right first | dev: in top 3 | test: right first | test: in top 3 |", "|---|---|---|---|---|"]
for label, find in systems.items():
    cells = []
    for split in ("dev", "test"):
        got = [(q["doc"], find(q["q"])) for q in questions[split] if q["doc"]]
        cells += [f"{sum(d == g[0] if g else False for d, g in got)} of {len(got)}", f"{sum(d in g for d, g in got)} of {len(got)}"]
    rows.append(f"| {label} | " + " | ".join(cells) + " |")
(ROOT / "results/search_comparison.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
print("\n".join(rows))
