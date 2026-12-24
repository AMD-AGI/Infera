### Result

**Unit tests: no failures.** Same setup and 16 test files as in #72396 (one MI355X, the vLLM ROCm nightly image of main `44d15cc43` with each tree's changed `vllm/*.py` files copied over the installed package):

| Tree | Passed | Failed |
|---|---|---|
| This PR (`ba8b00b4e2`) | 1,293 | 0 |
| #72396 (`556e1bbced`) | 1,275 | 0 |
| #73258 alone (`7a4bbc2d72`) | 1,256 | 0 |

- Seven `MultiConnector` tests that load a model first failed in all three trees for environment reasons only (the gated `meta-llama/Llama-3.2-1B-Instruct`; `ray` missing). Rerun offline with the same weights from the public `unsloth/Llama-3.2-1B-Instruct` cached under the meta-llama repo id, `Qwen/Qwen3-0.6B` cached, and `ray` installed, all seven pass in all three trees. The counts above include them.
- `ruff check` and `ruff format --check` (ruff 0.17.2) pass on the Python files changed on top of #73258 by #72396 and this PR.

**PD serving: with this PR and #72396, +3.6% throughput and TTFT p50 / p90 −56% / −56%.** Same setup and runs as in #72396: DeepSeek-V4.1-Flash 1P1D on one MI355X node, UMBP host KV tier on the prefill engine, a multi-turn agent trace at 1152 concurrent sessions for about 105 minutes. "On" is both PRs (`--scheduling-policy shortest_prefill_first`, UMBP `lookup_prefetch_limit` 8, TTL 2 s); "off" is FCFS without the prefetch.

| | Off (FCFS) | On (#72396 + this PR) |
|---|---|---|
| Total throughput, tok/s/GPU | 826,862 | 856,943 (**+3.6%**) |
| TTFT p50 / p90 | 7.11 / 17.83 s | 3.12 / 7.79 s |
| GSM8K (200 questions) | 0.975 | 0.975 |

- Different nodes, each after a discarded warm-up run; six runs of the earlier version of the two PRs on three nodes spread ±0.65% around their mean (847,824). See #72396 for the full table and the rest of the stack.
- This PR's share was not measured separately on this code. In the earlier runtime-patch measurement, the policy's counters showed 560–570k waiting-request key evaluations with a known hit against 52–55k unknown per run with the lookahead; without it, known stayed 0, so the waiting queue was never reordered.

