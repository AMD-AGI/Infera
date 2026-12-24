### Result

- Large decode batch (720 concurrent requests, ~360 per rank, ~1080 tokens per rank per step, FULL CUDA graphs): **+2.3%** total throughput (A1/A2 drift −0.2%).
- Prefill-only steps (16k input, 1 output, concurrency 32): **+4.6%** (drift +0.6%).
- **Losses with the switch on**: decode at concurrency 64 (32 per rank, below the threshold): −3.8% (drift +0.7%); decode at concurrency 512 with continuous arrivals (mixed steps): −4.3% (drift +0.4%).
- Outputs: the column combine is bit-identical to #72385's FP8 combine (unit-tested, eager and CUDA graph replay). DSpark acceptance length unchanged (A1/B/A2: decode 1.975/1.960/1.978, decode512 1.977/1.970/1.973, dwave720 1.959/1.960/1.981).

Setup: MI355X, 2 GPUs, DeepSeek-V4.1-Flash, DP2 TP1, `vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8` (vLLM 0.35.0rc1.dev928+g44d15cc43, Python 3.14.10) with the branch's files mounted over the installed package. One A1 → B → A2 run per workload on the same GPUs (one server per phase, workloads in the order below); variability is shown as the A2 vs A1 drift. `VLLM_GPU_SYNC_CHECK=error` was not run.
- A = #72385 (938ddf9691) + #72389, `VLLM_MOE_AG_RS_FP8_COMBINE=1 VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=1024`
- B = this PR (1ce87287e1, same tree as 7b5aab8276) + #72389, same env + `VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2`
- B − A = exactly `938ddf9691..1ce87287e1`. #72389 is in both so that the DSpark draft's MoE is not rearranged.

Unit tests (tests and the 11 changed `vllm/` files of 1ce87287e1, tree-identical to this PR's head 7b5aab8276, mounted over the same image; 4 GPUs visible). On the unmodified image both files fail at collection, as expected:

```
python3 -m pytest -q -rfEs tests/kernels/moe/test_decode_moe_combine_overlap.py tests/distributed/test_moe_fp8_combine.py
50 passed, 6 warnings in 78.01s (0:01:18)
```




**PD serving, the PR's first commit (other cluster, one node).** DeepSeek-V4.1-Flash 1P1D on one MI355X node (prefill DP2 on two GPUs, decode DP2 on the other two), a multi-turn agent trace at 1152 concurrent sessions for about 105 minutes, scored as total tokens/s per GPU over the whole run. The decode instance ran `bb36068041`'s code (this PR's first commit, ported to vLLM `899943466` with our other open PRs) with `VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2`. Without it, the stack and settings were otherwise the same, including #72385's FP8 combine with its follow-up fix:

| | Without | With |
|---|---|---|
| Total throughput, tok/s/GPU | 828,498 | 854,302 (**+3.1%**) |
| Decode step at 360 requests (fit over pure-decode steps) | 68.8 ms | 66.9 ms (−1.9 ms) |
| Accuracy (GSM8K 200 questions, needle 16k/64k/128k) | passed | passed (GSM8K 0.970) |

- One run each, in the same allocation of one node, about nine hours apart (not interleaved), neither of them the first run of the allocation. Two more runs on that node without the FP8 combine fix, which made no difference by itself, gave 830,891 / 825,034 tok/s/GPU and 68.5 / 69.1 ms; repeat runs of one setup on that node differed by 0.2–0.7%.
- The later commits of this PR were not run in PD. They share the FP8 combine decision with `moe_combine` and add guards; on Model Runner V2, where the AITER custom reduce-scatter never opens, a decode step takes the same combine as before (`c7c780a2b7`).

