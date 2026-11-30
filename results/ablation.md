| system | recall@5 bridge | recall@5 comparison | evidence recall | EM | F1 | abstained | EM answered | LLM calls | latency s | vs | ΔEM | 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (dense) | 0.855 | 1.000 | 0.880 | 0.455 | 0.581 | 0.070 | 0.489 | 1.00 | 4.9 |  |  |  |
| +hybrid (BM25 + RRF) | 0.801 | 0.971 | 0.830 | 0.435 | 0.556 | 0.065 | 0.465 | 1.00 | 7.2 | baseline | -0.020 | [-0.060, +0.020] |
| +corrective (grader, refiner, fallback) | 0.855 | 1.000 | 0.860 | 0.470 | 0.578 | 0.060 | 0.500 | 1.14 | 6.0 | baseline | +0.015 | [-0.025, +0.055] |
| +adaptive (planned queries, retrieval only) | 0.855 | 0.985 | 0.865 | 0.455 | 0.569 | 0.100 | 0.506 | 2.16 | 9.2 | corrective | -0.015 | [-0.050, +0.020] |
| +branching (parallel / chained, synthesis) | 0.831 | 0.956 | 0.845 | 0.455 | 0.580 | 0.080 | 0.495 | 3.40 | 19.8 | adaptive | +0.000 | [-0.070, +0.060] |
| full composite (+verifier, escalation) | 0.849 | 0.971 | 0.863 | 0.455 | 0.568 | 0.125 | 0.520 | 5.13 | 24.4 | branching | +0.000 | [-0.025, +0.030] |

200 HotpotQA distractor-dev questions, llama3.2:3b, BAAI/bge-small-en-v1.5, k=5. ΔEM: paired difference against the 'vs' system; 95% CI from 2000 paired bootstrap resamples (contains 0 = not distinguishable from noise). recall@5: gold paragraphs in the top-5 of each planned query's first retrieval. evidence recall: gold paragraphs in what the LLM finally saw.
