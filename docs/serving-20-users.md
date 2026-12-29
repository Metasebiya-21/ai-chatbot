# Serving ~20 concurrent users on a single 16 GB GPU

**Status: a plan, not built or load-tested.** The system was measured on an 8 GB M1 laptop
with a server that answers one request at a time. The memory numbers below are worked out from the
model configs; the throughput claims are what has to be verified with a load test before
promising anything.

**Written for the earlier 3B language model.** The sizes and times below are for that model, not for Gemma version 6,
and need working out again before anyone uses this plan.

## 1. What one question costs (measured, composite system, 200 questions)

| | Median | p95 | Max |
|---|---|---|---|
| LLM calls per question | 4 | 8 | 12 (hard budget) |
| Latency on the M1 laptop | 19 s | 55 s | |

The calls are short: plan, sub-answers, bridge extraction, a query rewrite, the final answer and
the verifier's restatement. Outputs are a few to a few dozen tokens; inputs are up to ~10 refined
passages. So the work is mostly **prefill** (reading the prompt), not generation. Besides the LLM,
three small models run per question: the embedder, the cross-encoder grader and the NLI verifier.

20 concurrent users therefore means roughly 20–40 LLM requests in flight (parallel branches run at
the same time), each with a prompt of up to ~2k tokens.

## 2. Does it fit in 16 GB?

The earlier model: 3.21 B parameters, 28 layers, 8 key-value heads × 128 dims.

| Item | Size |
|---|---|
| LLM weights, fp16 | ~6.0 GiB |
| KV cache per token, fp16 (2 × 28 layers × 8 heads × 128 dims × 2 bytes) | 112 KiB |
| KV cache for 32 sequences × 2k tokens = 64k tokens | ~7.0 GiB |
| Embedder + cross-encoder + NLI (33 M + 22 M + 184 M params, fp16) | ~0.5 GiB + activations |
| CUDA context, activations, fragmentation | ~1–1.5 GiB |
| **Total** | **~14.5–15 GiB of ~15 GiB usable** |

That fits, but with no headroom. Two ways to get headroom, each to be checked against the
evaluation set before use:
- **FP8 KV cache** (`--kv-cache-dtype fp8`): halves the 7 GiB, so about twice as many tokens in
  flight.
- **4-bit weights (AWQ/GPTQ):** weights drop to ~2 GiB. With a 3B model, quantization can cost
  noticeable accuracy, so re-run the ablation before switching.

## 3. The serving setup

```
clients ──► FastAPI (1 process, admission limit) ──► vLLM (OpenAI-compatible, continuous batching)
                      │
                      └── embedder · cross-encoder · NLI on the same GPU (one shared copy each)
```

1. **Serve the model with vLLM.** vLLM batches requests continuously (new requests join the batch
   between token steps) and stores the KV cache in small pages instead of reserving the maximum
   per request. Settings to start with: `--max-model-len 4096`, `--max-num-seqs 32`,
   `--gpu-memory-utilization 0.80` (leaves ~3 GiB for the small models),
   `--enable-prefix-caching` (every request starts with the same system prompts, so their
   prefill is reused). **No code change:** the generator already speaks the OpenAI API, so it is
   `LLM_BASE_URL` and `LLM_MODEL` in `.env`.
2. **One API process, not several.** Each uvicorn worker would load its own copy of the three
   small models. One process with a thread pool is enough: requests mostly wait on vLLM.
3. **Admission control.** Cap in-flight questions at ~24 with a semaphore; beyond that, return
   `429` with `Retry-After` instead of letting latency grow for everyone. Add a timeout and a
   retry to the OpenAI client.
4. **Small models on the GPU.** The NLI model is forced onto CPU today because of an Apple-GPU
   bug (`shortcut:` in [verifier.py](../src/ai_chatbot/rag/verifier.py)). On CUDA it should use
   the GPU: this is a one-line device setting. The embedder and cross-encoder already pick the
   GPU automatically.
5. **Thread safety of the small models.** Many request threads call the same PyTorch models.
   That works but each call runs alone on the GPU. If profiling shows them as the bottleneck,
   batch calls from different requests together (a small micro-batching queue).

## 4. Reducing the load itself

The ablation ([results/ablation.md](../results/ablation.md)) shows the plain baseline (1 LLM
call) is as accurate as the composite (median 4 calls) on this data; the composite's gain is
refusing instead of guessing. Options:

- Serve the baseline when speed matters more than refusals: `API_SYSTEM=baseline`, about 4×
  fewer LLM calls per question.
- Cap the escalation ladder at one step under load. The worst-case questions (8–12 calls) are
  the ones that escalate repeatedly, and they are the most likely to end in "I don't know"
  anyway.
- **Stream progress, not the answer.** A verified answer can't be streamed token by token,
  because the verifier must see the whole answer before it is released. Instead, stream status
  events ("searching", "checking the answer") so users see progress.

## 5. How I'd prove it works

1. Load test with 20 simulated users asking questions from the evaluation set (e.g. Locust or a
   short asyncio script), ramping from 1 to 30 users.
2. Record p50/p95 latency, errors and 429s, GPU memory and vLLM's KV-cache usage.
3. Re-run the 200-question evaluation through the vLLM endpoint, to confirm accuracy and refusal
   rate match the laptop numbers (different backends can produce slightly different outputs
   even at temperature 0).
4. Write the measured numbers into this document in place of the estimates.

Exact GPU latency isn't estimated here: it depends on the card (a T4 and an RTX 4080 both have
16 GB but very different speed) and can only be honestly reported after step 1.
