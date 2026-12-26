# Search comparison

Written by `scripts/compare_search.py`. Answerable made-up questions only; the sets are small, so read gaps of two or three questions as noise.

| Search | dev: right first | dev: in top 3 | test: right first | test: in top 3 |
|---|---|---|---|---|
| Built-in (BM25 on stems) | 11 of 14 | 13 of 14 | 24 of 27 | 26 of 27 |
| embedding-amharic-base | 10 of 14 | 13 of 14 | 20 of 27 | 22 of 27 |
| reranker-amharic-base over all documents | 9 of 14 | 11 of 14 | 21 of 27 | 25 of 27 |
