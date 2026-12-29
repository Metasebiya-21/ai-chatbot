# How this project mirrors a bank's own small-model assistant

This repo is a research build on public data (HotpotQA, Wikipedia paragraphs), not a bank system.
It mirrors one because it runs under the same constraints and fails the same way. Below, the
"bank assistant" means an internal or customer-facing assistant with this profile, which is an
assumption, not a description of any specific bank:

- **Model:** a small language model, self-hosted, so no customer data leaves the bank.
- **Knowledge:** a closed set of documents (product terms, fees, policies, procedures), not the web.
- **Rule #1:** answer only from those documents; when unsure, say so and hand off. A confident
  wrong answer about a fee or a rule is worse than "I don't know".
- **Audit:** every answer must be explainable after the fact (which documents, which decision).
- **Hardware:** one modest GPU, so every LLM call has a cost.

## Requirement by requirement

| Bank requirement | What this repo does | Where |
|---|---|---|
| Self-hosted model | Gemma version 6 through a local OpenAI-compatible endpoint. The model name is config, never code. | [config.py](../src/ai_chatbot/config.py), [generator.py](../src/ai_chatbot/rag/generator.py) |
| Closed knowledge base | Answers come only from a fixed corpus (1,991 paragraphs). No web search; the fallback for a bad retrieval is keyword search (BM25) plus a query rewrite over the same corpus. | [retriever.py](../src/ai_chatbot/rag/retriever.py), [executor.py](../src/ai_chatbot/rag/executor.py) |
| Answer only from the documents | Every retrieval is graded by a cross-encoder; paragraphs judged irrelevant never reach the prompt. Prompts say "using ONLY the passages". | [grader.py](../src/ai_chatbot/rag/grader.py) |
| Refuse rather than guess | An NLI model checks that the evidence entails the answer. If not, the system tries a stronger strategy, then answers "I don't know". See [refusal-and-evaluation.md](refusal-and-evaluation.md). | [verifier.py](../src/ai_chatbot/rag/verifier.py), [pipeline.py](../src/ai_chatbot/rag/pipeline.py) |
| Audit trail | Every step (plan, retrieve, grade, rewrite, generate, verify, escalate, abstain) is timed and logged in one `trace`, returned by the API with the source passages. | [models.py](../src/ai_chatbot/rag/models.py), [ask.py](../src/ai_chatbot/api/http/routers/ask.py) |
| Bounded cost per question | Hard limits: 12 LLM calls, 3 hops, 4 branches, 2 retries. Exceeding the budget means a refusal, never an unbounded loop. | [config.py](../src/ai_chatbot/config.py) |
| Measured, not assumed | Each layer was measured against the one it builds on, on the same 200 questions, with confidence intervals. | [results/ablation.md](../results/ablation.md) |

## What a 3B model taught us (this is what transfers)

Measured with the earlier 3B model, before the switch to Gemma.

These are the findings that would apply directly to a bank's 3B assistant:

1. **Prompt bugs cost more than architecture gains.** The model often answered with a passage
   label (`[2]`) instead of the content. One line in the prompt ("never a passage number") moved
   accuracy from 0.365 to 0.455 EM, more than any component added later.
2. **A 3B model can't be trusted to plan in free form.** Asked to pick a strategy as JSON, it
   produced valid JSON 97% of the time but chose the right strategy only 133/200 times. Simple
   rules picked the strategy 196/200 times, so rules decide and the LLM only writes search queries.
3. **It invents entities.** In multi-step questions the model sometimes names a person or thing
   from its own memory. The executor only accepts an intermediate entity if it appears verbatim in
   the retrieved text; otherwise the chain stops. For a bank: never let the model introduce a
   product name, rate or rule that isn't in the retrieved documents.
4. **Retrieval was not the bottleneck; reading was.** The right paragraphs were in the top 5 for
   88% of questions, yet the full system did not beat the plain baseline on accuracy. Extra
   layers bought refusals and explainability, not more correct answers. A bank should judge such
   layers on wrong answers avoided, not on accuracy.
5. **Refusal has a price.** The verifier removed about 19 wrong answers out of 200, but also threw
   away 3–6 correct ones. That trade-off has to be set deliberately (see the threshold table in
   [refusal-and-evaluation.md](refusal-and-evaluation.md)).

## What a real bank deployment would still need

Not built here, and each would be required:

- **The bank's own corpus:** ingestion of PDFs and policy pages, chunking, versioning (which
  version of the fee schedule was valid on a given date), and re-running calibration on it.
  Every threshold here was tuned on HotpotQA.
- **Access control per document,** so a customer never retrieves an internal-only procedure.
- **PII handling:** redaction in logs and traces, retention rules for the audit trail.
- **Multi-turn conversation:** this system answers one question at a time, with no memory.
- **Hand-off to a human** when it refuses, instead of a bare "I don't know".
- **Prompt-injection defences** for documents and user input, and **auth** on the API.
- **A held-out test set** written by the bank's domain experts, and monitoring of the refusal rate
  in production.
- **Serving for many users:** see [serving-20-users.md](serving-20-users.md).
