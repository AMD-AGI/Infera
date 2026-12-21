### Result

**Duplicate check.** No other open PR generalizes #70331. #64930 (pure-TP microbatches) and #68535 (AG/RS in CUDA DBO) are different mechanisms.

**PD serving, the deployment this PR targets: +3.0% throughput, TTFT about halved.** DeepSeek-V4.1-Flash 1P1D on one MI355X node: the prefill instance is DP2 on two GPUs, the decode instance DP2 on the other two, KV over Mooncake RDMA. The workload is a multi-turn agent trace at 1152 concurrent sessions for about 105 minutes (prefix-cache hit rate 0.98); the score is total tokens/s per GPU over the whole run. With this PR the prefill instance sets `VLLM_ROCM_MOE_SPLIT_AG_RS=1 VLLM_ROCM_MOE_SPLIT_AG_RS_CHUNKS=3 VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS=4096 VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS=1`; without it, those four are unset. Everything else is identical, with default HIP queues on both instances.

| | With this PR (6 runs, 3 nodes) | Without (1 run, a 4th node) |
|---|---|---|
| Total throughput, tok/s/GPU | 842,331–853,339, mean 847,824 | 822,207 (**−3.0%**) |
| TTFT p50 / p90 | 3.69–4.18 / 9.48–11.88 s | 7.21 / 18.54 s |
| Prefill tokens/s per prefill rank | 66,624–67,935, mean 67,375 | 64,368 / 64,640 (−4.3%) |
| Mean decode requests per decode step | 344–360 | 313–314 |
| GSM8K (200 questions) | 0.960–0.985 | 0.975 |

- The with-PR runs are within ±0.65% of their mean across three nodes; the run without the PR is 3.0% below the mean, about 4.6 times that spread. It is one run, on another node, so the size of the difference is approximate.
- How it adds up: the prefill instance is saturated at this concurrency (the median step is a full 32k-token step in every run). Without the split it prefills about 4% slower, requests wait longer for their first token, and fewer of them are decoding at any time, so total throughput drops.
- Needle-in-a-haystack at 16k / 64k / 128k context (32 questions each) passed in every run.
- The stack under test is vLLM `899943466` plus our other open PRs (#72388, #72385, #72389, #72384, #72381, #72396, #72397, and an earlier version of #74895 on decode only), the Mooncake fixes it needs (#63998, #72215, #71195, #69230), and a fused Q RoPE kernel not yet upstream. This PR's code in that stack is identical to `e2af0ab6c9` (no diff under `vllm/model_executor/layers/fused_moe/`). Every run was preceded by a warm-up run on the same allocation, which was discarded.

**Prefill-only benchmark on two GPUs: +24% for this PR alone, +10% on top of the production prefill settings.** DP2 on two MI355X, `vllm bench serve` with 16k-token prompts, 1 output token, concurrency 32; then a decode-heavy load (1k in, 1k out, concurrency 512), then the prefill load again in the same servers. Two pairs of GPUs on the same node ran with and without the PR at the same time. "Production prefill settings" means MXFP4 dispatch (#72388), FP8 combine (#72385) and `--long-prefill-token-threshold 8192`.

| With ÷ without this PR | prefill | prefill again | decode-heavy | prefill after decode-heavy |
|---|---|---|---|---|
| This PR alone | +23.7% | +24.2% | −2.5% | +23.8% |
| On top of production prefill settings | +9.6% | +9.5% | −1.4% | +9.6% |

- These runs set `DEBUG_HIP_DYNAMIC_QUEUES=0` on both pairs (see the next paragraph). Without this PR: 104,519 / 105,588 / 24,360 / 106,103 tok/s alone, and 139,136 / 143,629 / 25,262 / 143,411 with the production settings.
- An earlier run of the same two comparisons on two other nodes (each the first run after the node was allocated) gave +22.2 / +22.4 / −3.0 / +22.2% and +7.1 / +10.2 / −2.1 / +10.0%.
- The decode-heavy load has mixed steps above the 4096-token gate, with unequal token counts across the ranks, and they are split too. Its 1.4–3.0% loss was not analysed further; in PD the decode instance does not enable the split.

**HIP queue assignment.** The gain needs the collectives and the experts on different hardware queues and, among those, on different hardware pipes. HIP decides that, not this PR:

- With HIP's default dynamic queue assignment, in one two-GPU run (this PR alone) the collectives and the experts were on separate queues during the first prefill load (129,510 tok/s). During the decode-heavy load, the runtime moved the comm stream onto the queue the experts use, and the prefill load after it ran at 102,298 tok/s, no faster than without the PR. Packet snapshots of the hardware queues showed the move. In another run with the production prefill settings the two shared one queue from the start, and the split ran at 128k–133k tok/s, below the 139k–143k of runs without it on other nodes.
- With `DEBUG_HIP_DYNAMIC_QUEUES=0` (static queues) the two stayed on different pipes in every snapshot we took, giving the table above.
- In the PD runs the prefill instance runs only prefill, and the default queues gave the +3.0% above. Static queues on the prefill instance did not help there: in a same-node A/B/A they gave 843,964 vs 849,514 / 853,339 tok/s/GPU (−0.9%; three identical runs on one node spread over 0.56%). So we keep the default queues in deployment. Inference, not verified: without decode-heavy phases on the prefill instance, the runtime has no reason to move the comm stream.
- Ways to give the collectives their own queue from code were all worse than static queues in the two-GPU prefill benchmark (this PR alone, prefill tok/s): a CU-masked stream 114,587, a high-priority stream with `DEBUG_HIP_IGNORE_STREAM_PRIORITY=0` 115,168, `GPU_MAX_HW_QUEUES=16` 113,091 (and decode −31%), vs 128,862–129,684 with static queues. In each case one rank's experts and collectives ended up on different queues of the same pipe, and the HIP API cannot choose a pipe.
- The default-queue and alternative-stream runs were each the first run after the node was allocated, which on this cluster reads up to about 6% low. The drop after the decode-heavy load (−21% within one server) is larger than that, and the queue move was seen directly in the snapshots.

**Unit tests**, HEAD `2f49451bbe` (this branch merged with main `44d15cc43`), in the `vllm/vllm-openai-rocm:nightly-44d15cc43` image with this branch's files mounted, MI355X gfx950, two GPUs: `tests/kernels/moe/test_split_ag_rs_layout.py` gives `32 passed, 3 warnings in 21.11s`. The image as shipped fails to collect the new tests, as expected.

Tests (extending #70331's `tests/kernels/moe/test_split_ag_rs_layout.py`):

- **Layout gates:** `test_layout` gets two-rank and single-rank cases. The old `([32768, 32769], 5120, False)` case is now `True`. `test_layout_slices_and_token_gate` covers the rows >= K and token gates.
