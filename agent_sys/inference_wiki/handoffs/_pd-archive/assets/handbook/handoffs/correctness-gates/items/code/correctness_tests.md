# correctness_tests.py — the 23-test long-context correctness suite (ours)

What: a dependency-free Python client that hits a live PD stack through the router's OpenAI API
(`/v1/chat/completions`, server-side chat template) and runs 23 deterministic probes:
- smoke x 6: 17*23 = 391, first five primes, capital of France; each greedy (T=0) and sampled (T=1.0, top_p=0.95);
- needle x 15: haystacks of ~8k / 32k / 64k / 128k / 256k tokens from deterministic filler sentences (~12 tokens each,
  random seed 7), a 5-digit passkey inserted at depth 10 / 50 / 90 %, sampled;
- multi-fact x 2: ~100k-token haystack with 5 "house is painted <colour>" facts, greedy and sampled.
Each probe writes one JSON line (test, sampling, expect, pass, content, reasoning, usage, finish, secs) to
`<outdir>/results.jsonl` and prints PASS/FAIL with finish_reason.

Why: perf runs used simulated MTP acceptance, which garbles text by design; this suite was the cheap check run with
real acceptance on the best perf config (cx90) and on every OffloaderV2 variant (ofs0c, ofg4c, ofg3c, ofg2c) to show
the KV path, long-context prefill and speculative decode still produce correct answers at 8k-256k context.

How: run against the router of a stack launched with the simulate envs removed:
`python3 -u correctness_tests.py http://<router-host>:<port> <served-model-name> <outdir>`.
Runtime is dominated by the 256k prefills (the first one took 470 s on a cold cache).

Known limits (keep when reusing):
- Not a quality benchmark and not a logit diff; one run per test.
- `max_tokens` 4096 is too small for a reasoning model on 128k needles: two FAILs were reasoning exhausting the budget
  (finish=length, empty content). Raise it (e.g. 16384) for reasoning models.
- Sequential requests only: it does not exercise concurrency, so it cannot catch batch-dependent garble. Pair it with a
  concurrent garble probe (200 prompts at 64 in flight).
- Pass criterion is substring match on `content` only; a garbled `reasoning_content` with a correct final answer passes.
- New model: change the sampling params to the model's generation_config and the token-per-sentence estimate.
