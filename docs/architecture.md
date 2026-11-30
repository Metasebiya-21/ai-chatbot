# Architecture

A composite **Adaptive + Branching + Corrective** RAG over a closed HotpotQA corpus.
Each pattern has exactly one job.

```
question ─► Planner ─► Executor ─────────────────────────► generate ─► Verifier ─► answer
           (Adaptive)  (Branching)                                    (Corrective B)
                        per branch: retrieve ─► Grader ─┐                │ fail
                                     ▲   (Corrective A) │                ▼
                                     └── correct: rewrite + BM25 ◄┘   escalate to a stronger
                                                                      strategy, or abstain
```

## Ports (`src/ai_chatbot/rag/ports.py`)

| Port | Single job |
|------|------------|
| `Planner` | Choose `SINGLE`, `PARALLEL` or `CHAINED` and the sub-queries, before retrieving anything. |
| `Retriever` | Return the top-k paragraphs for one query (dense, BM25 or hybrid). |
| `Grader` | Grade each retrieved paragraph `CORRECT` / `AMBIGUOUS` / `INCORRECT` and keep its relevant sentences (refining). |
| `Generator` | The only door to the LLM; charges every call to the question's budget. |
| `Verifier` | Check that the answer is entailed by the evidence and covers the whole question. |

The `Orchestrator` (`pipeline.py`) owns all control flow; the components do not call each other,
except that LLM-backed components use the `Generator`.

## Correction vs escalation

- **Correction** (inside the executor, checkpoint A): the *same* strategy is retried with better
  inputs: a rewritten query and the BM25 fallback retriever. Bounded by `max_corrective_retries`.
- **Escalation** (in the orchestrator, checkpoint B): the verifier rejected the answer, so switch
  to a *stronger* strategy (`SINGLE` → `PARALLEL`/`CHAINED`, or one more hop). If the strongest
  strategy fails, or the LLM budget runs out, the system **abstains** rather than guess.

## State and trace

One `RAGState` per question flows through every step. `state.step(...)` records each decision with
its timing in `state.trace`; `state.llm_calls` counts LLM calls against `llm_budget`.

## Deliberate omissions

- No `DIRECT` strategy: in a closed corpus every answer must come from retrieval.
- No separate `Refiner` port: sentence refining reuses the grader's cross-encoder scores.
- No web search: the corrective fallback is BM25 + query rewriting over the same corpus.
