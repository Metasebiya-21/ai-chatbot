# How the answer check decides when to refuse, and how it was evaluated

The answer check is checkpoint B of the corrective layer
([verifier.py](../src/ai_chatbot/rag/verifier.py)). It runs after an answer is generated and
before anything is returned. The verifier only gives a verdict. Deciding what to do next belongs
to the orchestrator ([pipeline.py](../src/ai_chatbot/rag/pipeline.py)).

## 1. Two checks

**Completeness** is structural, rule-based and free (no LLM call). The answer fails if:
- it is empty or "I don't know" (then nothing else runs);
- a chain of hops stopped early, or a parallel branch found no sub-answer;
- its shape doesn't fit the question: a yes/no question without yes/no, a "when" or "how many"
  question without a number, or a "who/which" question answered with a bare date.

**Groundedness** asks whether the evidence entails the answer, judged by an NLI model
(`nli-deberta-v3-base`):
1. The LLM restates question + answer as one declarative sentence ("Jaws was directed by Steven
   Spielberg."). NLI models judge statements, not question-and-fragment pairs: the raw
   "question + answer" string scored 0.002 entailment for a correct answer, the restated sentence
   0.997. The restatement must still contain the answer's exact words; otherwise the LLM may have
   answered the question itself, and we'd be checking its answer instead of ours, so we fall back
   to the template.
2. Premises are each kept paragraph and **each pair of paragraphs**. A multi-hop answer is often
   entailed only by two paragraphs together (one names the entity, the other states the fact).
3. Groundedness is the highest P(entailment) over all premises. The answer is grounded if that
   is ≥ the threshold (0.006, see below).

The answer passes only if it is both complete and grounded.

## 2. What happens when it fails: escalate, then refuse

```
SINGLE ──fail──► PARALLEL (comparisons) or CHAINED ──fail──► CHAINED + 1 hop ──fail──► "I don't know"
```

Each step re-runs retrieval and generation with a stronger strategy and verifies again. The system
refuses in two cases:
- the strongest strategy also fails verification (`abstain: top strategy failed verification`);
- the 12-call LLM budget runs out mid-way (`abstain: LLM budget of 12 calls exhausted`).

Either way the trace records the rejected answer and why, so a reviewer can see what the system
almost said.

## 3. How the threshold was chosen

The script is [calibrate_verifier.py](../scripts/calibrate_verifier.py); its output is
`results/verifier_calibration.json`.

- **Data:** the 182 answered questions from the branching system (90 correct, 92 wrong by exact
  match).
- **Policy:** keep 90% of correct answers, then see how many wrong ones that rejects. For an
  assistant that must not annoy users with needless refusals, losing correct answers is the
  cost that gets fixed first.

| Threshold | Correct answers kept | Wrong answers rejected |
|---|---|---|
| **0.006 (chosen)** | **90%** | **20%** |
| 0.05 | 82% | 26% |
| 0.2 | 77% | 30% |
| 0.5 | 73% | 34% |
| 0.9 | 68% | 42% |

**The NLI signal is weak.** Median entailment was 0.993 for correct answers and 0.972 for wrong
ones. Most wrong answers are a real entity from the passages, just the wrong one, so the evidence
"supports" them too. That is why the threshold is so low: anything higher throws away many
correct answers to catch a few more wrong ones. A deployment that values safety over coverage
would move down this table deliberately, for example to 0.5 (keep 73%, reject 34%).

## 4. End-to-end results (200 questions, full composite)

| | Baseline | Branching (no verifier) | Composite (with verifier) |
|---|---|---|---|
| Refused | 7% | 8% | **12.5%** |
| Accuracy on answered questions (EM) | 0.489 | 0.495 | **0.520** |
| Accuracy overall (EM) | 0.455 | 0.455 | 0.455 |

What the verifier did, question by question:
- The first answer passed for 156 questions and failed for 44.
- Of those 44, escalation produced an accepted answer for 19 (5 correct, 14 wrong), and 25 ended
  in a refusal (23 after the strongest strategy failed, 2 because the budget ran out).
- Of the 12 refusals that are new compared with branching, 9 replaced wrong answers and 3 threw
  away correct ones. Against the baseline, 6 of the 25 refusals were questions the baseline got
  right.

So the verifier makes the system more trustworthy when it does answer (+3 points of accuracy on
answered questions) at the price of answering less. It does not add correct answers.

## 5. Tests

[tests/test_verifier.py](../tests/test_verifier.py) uses fakes only (no models, no LLM):
completeness rules, premise pairs, an answer that needs two documents to be entailed, the
"restatement must keep the answer" rule, skipping the LLM for "no answer", the escalation
ladder, and refusing when the top strategy fails or the budget runs out mid-escalation.

## 6. Limits of this evaluation

- **Same data for tuning and testing.** The threshold was chosen on the same 200 questions it was
  evaluated on, so the numbers are optimistic. A held-out set is needed.
- **Exact match is a harsh label.** "Chief of Protocol" vs "Chief of Protocol of the United
  States" counts as wrong, which blurs both columns of the threshold table.
- **Calibration used full paragraphs,** while the live verifier sees the refiner's kept sentences
  (`shortcut:` comment in the script). Logging the kept sentences in the trace would remove that
  gap.
- **Small numbers.** 44 failed checks and 25 refusals; a few questions either way change the
  percentages noticeably.

Next steps to improve refusals: calibrate on a held-out set from the target domain, add a second
signal next to NLI (e.g. agreement between two independently generated answers), and report the
precision of refusals ("how many refusals were wrong answers avoided") as the headline metric.
