# Composite RAG: Adaptive + Branching + Corrective

![Architecture](docs/assets/architecture.png)

A multi-hop question-answering system on HotpotQA that combines three RAG patterns, each with one job:

- **Adaptive (planner)** picks a strategy per question: `SINGLE` retrieval, `PARALLEL` sub-queries
  (comparisons), or `CHAINED` hops where hop 1's answer (the *bridge* entity) fills hop 2's query.
- **Branching (executor)** runs the plan: parallel branches with a sub-answer each, or a chain with
  a grounding check (the bridge must appear in the retrieved text).
- **Corrective (critic)** checks at two points:
  - **A, retrieval:** a cross-encoder grades each retrieval CORRECT / AMBIGUOUS / INCORRECT
    (CRAG-style), refines kept paragraphs to their best sentences, and retries the same branch with
    BM25 and an LLM query rewrite.
  - **B, answer:** an NLI model checks that the answer is entailed by the evidence. On failure the
    orchestrator escalates to a stronger strategy, and abstains when none is left.

One `Orchestrator` owns the control flow; every step is timed into a `trace` on one `RAGState`.
Design notes: [docs/architecture.md](docs/architecture.md).

## How it works

```mermaid
flowchart LR
    Q[Question] --> P["Planner (Adaptive)"]
    P --> E["Executor (Branching)<br/>SINGLE · PARALLEL · CHAINED"]
    E --> G["Retrieval grader (Corrective A)"]
    G -. "retry: BM25 / rewrite" .-> E
    G --> A[Answer]
    A --> V["Verifier (Corrective B)"]
    V -. "escalate strategy" .-> P
    V --> O["Answer or 'I don't know'"]
```

Regenerating the diagram image: edit `docs/assets/architecture.html`, then run
`uv run python scripts/render_architecture.py`.

## Run it

```bash
uv sync
cp .env.example .env                     # models, thresholds, limits
# In a second window, start Gemma: bash amharic-assistant/run.sh (see amharic-assistant/MAC.md)
uv run python scripts/build_data.py      # data/corpus.jsonl + data/questions.jsonl
uv run python scripts/evaluate.py --system composite
uv run python scripts/ablation.py        # all six systems (~4-6 h on an 8 GB M1)
uv run pytest                            # unit tests, fakes only: no downloads, no LLM
```

Serve it over HTTP (`API_SYSTEM` in `.env` picks the system; default `composite`):

```bash
uv run uvicorn ai_chatbot.api.http.app:app --port 8000
```

```bash
curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question": "Were Scott Derrickson and Ed Wood of the same nationality?"}'
```

The reply has the answer, whether the system abstained, the strategy it chose, the NLI
groundedness, the source passages and the full step-by-step trace. Docs at `/docs`.

Calibration scripts: `calibrate.py` (grader thresholds), `calibrate_verifier.py` (NLI threshold),
`route.py` (planner routing accuracy).

## Results

200 HotpotQA distractor-dev questions (166 bridge, 34 comparison, all "hard"), closed corpus of
1,991 paragraphs, `bge-small-en-v1.5`, k=5.
**Measured with the earlier language model (named in `results/`), before the switch to Gemma, and not repeated since.**
 Each row adds one layer to the system
in its `vs` column. ΔEM is the paired difference; the 95% CI comes from a paired bootstrap.

| system | recall@5 bridge | recall@5 comparison | EM | F1 | abstained | EM answered | LLM calls | latency s | vs | ΔEM | 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (dense) | 0.855 | 1.000 | 0.455 | 0.581 | 0.070 | 0.489 | 1.00 | 4.9 |  |  |  |
| +hybrid (BM25 + RRF) | 0.801 | 0.971 | 0.435 | 0.556 | 0.065 | 0.465 | 1.00 | 7.2 | baseline | -0.020 | [-0.060, +0.020] |
| +corrective | 0.855 | 1.000 | 0.470 | 0.578 | 0.060 | 0.500 | 1.14 | 6.0 | baseline | +0.015 | [-0.025, +0.055] |
| +adaptive (retrieval only) | 0.855 | 0.985 | 0.455 | 0.569 | 0.100 | 0.506 | 2.16 | 9.2 | corrective | -0.015 | [-0.050, +0.020] |
| +branching | 0.831 | 0.956 | 0.455 | 0.580 | 0.080 | 0.495 | 3.40 | 19.8 | adaptive | +0.000 | [-0.070, +0.060] |
| full composite | 0.849 | 0.971 | 0.455 | 0.568 | 0.125 | 0.520 | 5.13 | 24.4 | branching | +0.000 | [-0.025, +0.030] |

Full table with evidence recall: [results/ablation.md](results/ablation.md); per-question traces
in `results/traces/`.

## Findings

1. **No layer beats the plain dense baseline on EM.** Every CI contains 0, and the full composite
   is exactly level with the baseline (0.455, CI [-0.065, +0.065]) at 5x the LLM calls and 5x the
   latency. With a 3B model and a closed corpus whose recall@5 is already 0.88, the bottleneck is
   reading, not finding.
2. **The biggest single gain was a prompt fix, not an architecture.** The first baseline scored
   0.365: the model often answered with a passage label (`[2]`, `1.`) instead of the name in it.
   Adding "never a passage number" to the answer prompt raised the baseline to 0.455 (19 of 20
   changed answers became correct). Earlier phases had measured the composite against the
   unfixed baseline, which made branching look like +8.5 EM; against the fixed baseline that gain
   disappears.
3. **Branching changes *which* questions are right, not how many.** Against the baseline it wins
   24 questions and loses 24. The CI for this row is the widest in the table for that reason. A
   router that knew when to branch would be worth more than either system alone.
4. **The verifier buys precision with coverage.** The composite abstains on 12.5% of questions
   (vs 8% for branching) and EM on answered questions rises from 0.495 to 0.520. Of its 12 new
   abstentions, 9 were wrong answers under branching; 3 were correct ones it threw away.
5. **Corrective helps comparisons a little; hybrid doesn't help.** Corrective lifts comparison EM
   from 0.559 to 0.647 (3 of 34 questions, within noise), mostly from the sentence refiner: the
   retry loop fired on only a handful of questions. BM25 fusion lowered recall@5 (0.88 to 0.83):
   on Wikipedia paragraphs, dense retrieval already handles names well.

## Caveats

- **Tuned and tested on the same 200 questions.** The grader and verifier thresholds, the
  synthesis prompt and the planner's heuristic rules were all chosen on this set, so every number
  above is optimistic. A held-out split is the next thing to add.
- **200 questions is small.** A 3-point EM difference is noise here (see the CIs).
- **Gemma version 6 is trained for Amharic, and most English words were cut from it** to make it small. It can still
  read English letter by letter, but how well it does on this set has not been measured.
- **One small local model.** A stronger reader would likely change the picture: planning and
  verification add more when the model can use what they give it.
- **HotpotQA's `type` labels are noisy;** some "bridge" questions are really comparisons.
- **Latency is from an 8 GB M1** running the earlier language model and the NLI model on CPU, under memory pressure in
  the last two rows.
