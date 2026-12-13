# Draft "Result" sections for the upstream PRs (12-13, for review before any PR is edited)

Data from `w/scripts/pr_ab3.sh` (main vs main + PR on one node, both arms at once; see TEST-PLAN-PR-1213.zh-CN.md §7).
Each section is written to replace / extend the PR's current "Result". Nothing has been posted.

Common setup (all sections): image `vllm/vllm-openai-rocm:nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409`
(vLLM 0.35.0rc1.dev892+g5a571ad7f, AITER 0.1.31.post1). The image's copies of the files a PR changes match the PR's base
on 5a571ad7 (byte-compared before every round); the PR arm bind-mounts the PR's versions read-only, nothing else differs.
DeepSeek-V4.1-Flash, `vllm serve` DP2 x TP1 per arm (attention DP, MoE TP across the 2 ranks through the
allgather_reducescatter backend), fp8 KV cache, DSpark 2 draft tokens, FULL_DECODE_ONLY graphs, max-num-batched-tokens
32768; one arm on GPUs 0,1 and the other on GPUs 4,5 of one 8x MI355X node at the same time; round 2 swaps the halves
(on a second node). Workloads (`vllm bench serve`, random, `--ignore-eos`, seed 1): prefill 16,384 in / 32 out, 512
prompts, concurrency 32; decode 1,024 / 1,024, 640 prompts, concurrency 64. GSM8K: zero-shot, all 1,319 test questions,
concurrency 64 (correct = last number of the answer). DSpark acceptance length from the servers' spec-decode counters.

## Branches prepared for the PR updates (pushed to the fork 12-13 21:30; no PR touched, no force-push)

Commits rebuilt with `git commit-tree` so they carry only `Signed-off-by` (and human co-authors), none of the
environment's assistant trailers:

| For | Fork branch (`llying-001/vllm`) | Commit | Content |
|---|---|---|---|
| #72394 | `llying/split-ag-rs-plain-stream` | 5c1dc7736d | on the PR head ef314e2d59: the comm stream fix (33bd5563a6 + 3e16358f79) squashed into one commit, message = 3e16358f79's |
| #72385 | `llying/moe-fp8-combine-own-rows` | 6e4f92e571 | on the PR head a2e9f8a155: the follow-up bef7f914f1, same tree, without its `Co-authored-by: Claude` line |
| new PR (fused Q RoPE, vLLM side) | `llying/dsv41-smla-fused-q-rope-main` | a604363116 | on main 5a571ad7: 3a1ed17873 (test fixture fix), without the assistant trailer |
| new PR (decode MoE combine overlap) | `llying/dsv41-decode-moe-overlap` | 374c13fd60 | on main 5a571ad7 + #72385's two commits (as cherry-picked; see below) |
| (image stack variant) | `llying/dsv41-decode-moe-overlap-stack` | a7fbaaad98 | the same change on the image's PR stack |

Updating #72394 / #72385 = pushing those commits onto the PR branches (fast-forward, no force) — pending your OK.

**Trailer audit (fact, `git log`):** the commits already on our open PRs carry `Co-authored-by: Claude ...` lines:
#72381 dce94d16af; #72384 65fa9e3048, c508ebb609; #72385 a2e9f8a155; #72388 25ef563922, d041090116, 2da8be31bd;
#72389 ad7078ca92; #72394 f8664bab7d, ef314e2d59; #72397 6f2e803414, 52077e2f2f, 373db1bb5f, cbb8df196c. Removing them
needs history rewriting (force-push), which I have not done; your call. The decode-overlap branch stacks copies of
#72385's commits that carry the same line.

---

## #72385 — FP8 combine for the all-gather/reduce-scatter backend (with follow-up bef7f914f1)

Status: **prefill gain not established yet**: the A/A control (both arms unmodified) gave −2.0% / +7.5% on the same
512-prompt prefill workload; rerun with a 4x longer prefill workload queued (`pr72385l`). Accuracy and decode as below.
**Note:** the follow-up commit bef7f914f1 (quantize and exchange only the rows for other
ranks; `pynccl.all_to_all_single` row size from the shape) is on `llying-001:llying/exp-moe-fp8-combine-fix`, not yet on
the PR branch; these numbers include it. Pushing it to the PR branch is a plain push (no force), pending your OK.

Draft text:

> **Validation on DeepSeek-V4.1-Flash** (setup above; PR arm: this PR's files, `VLLM_MOE_AG_RS_FP8_COMBINE=1`,
> `VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=1024`). The FP8 combine replaces the bf16 reduce-scatter where the AITER custom
> reduce-scatter does not apply: eager / prefill steps. Decode steps run in FULL graphs with uniform batches and keep the
> AITER path, so decode is unchanged by design.
>
> **Accuracy** (GSM8K zero-shot, 1,319 questions; standard error ±0.0054):
>
> | | round 1 | round 2 | both |
> |---|---|---|---|
> | main | 0.964 | 0.960 | 0.962 |
> | main + this PR | 0.957 | 0.961 | 0.959 |
>
> DSpark acceptance length unchanged (prefill / decode / GSM8K workloads: main 1.288 / 1.970 / 2.562 and 1.280 / 1.977 /
> 2.550; PR 1.283 / 1.964 / 2.546 and 1.279 / 1.960 / 2.540).
>
> **Prefill** (16,384 in / 32 out, 512 prompts, concurrency 32):
>
> | round (PR on) | total tok/s | TTFT p50 / p90 (ms) | TPOT p50 (ms) |
> |---|---|---|---|
> | 1 (GPUs 4,5) | 81,079 → 86,010 (+6.1%) | 1,519 / 3,003 → 1,324 / 2,645 | 158.7 → 152.6 |
> | 2 (GPUs 0,1) | 80,775 → 87,985 (+8.9%) | 1,711 / 2,909 → 1,549 / 2,675 | 156.0 → 142.0 |
>
> **Decode** (1,024 / 1,024, 640 prompts, concurrency 64): output tok/s 3,914 → 3,862 (−1.3%) and 3,978 → 3,946 (−0.8%);
> TPOT p50 15.5 → 15.6 and 15.2 → 15.3 ms.

Open point: decode is −1.3% / −0.8% in both rounds although decode steps should not reach the FP8 combine; the
workload's admission (prefill) steps of new requests do. Within run-to-run noise (main's prefill on the same node and
GPUs: 78,226 and 81,079 tok/s in two runs), but consistent in sign; a longer decode-only run would settle it.

---

## #72394 — split AG/RS overlap (+ comm stream fix)

Status: data complete for the switch-on comparison (3 valid rounds). The first round with the old driver (both arms
started at once, identical container PIDs: NCCL IPC trouble seen in the same condition) gave PR −3.1% and is discarded;
the rerun on the same node and GPU layout with the fixed driver gave +20.1%. **Note:** these numbers include the comm
stream fix (fork `llying/exp-split-comm-prio` 33bd5563a6 + 3e16358f79), which is not on the PR branch yet (a plain push
of the two commits, pending your OK; the commits carry the environment's `Co-authored-by` trailer, ★16).

Draft text:

> **Validation on DeepSeek-V4.1-Flash** (setup above; PR arm: #70331 + this PR's files,
> `VLLM_ROCM_MOE_SPLIT_AG_RS=1`, 3 slices, `VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS=4096`,
> `VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS=1`). The split runs in eager steps of at least 4,096 tokens summed over the
> DP ranks (prefill); decode steps in FULL graphs are not split.
>
> **Accuracy** (GSM8K zero-shot, 1,319 questions, ±0.0054): round 1 0.962 → 0.962, round 2 0.957 → 0.960. DSpark acceptance
> length unchanged (decode workload 1.980 → 1.972, 1.967 → 1.958).
>
> **Prefill** (16,384 in / 32 out, 512 prompts, concurrency 32):
>
> | round (PR on) | total tok/s | TTFT p50 / p90 (ms) | TPOT p50 (ms) |
> |---|---|---|---|
> | 1 (GPUs 4,5) | 79,017 → 94,893 (+20.1%) | 1,655 / 2,983 → 1,436 / 2,426 | 159.9 → 131.5 |
> | 2 (GPUs 0,1) | 78,210 → 90,949 (+16.3%) | 1,443 / 2,705 → 1,190 / 2,131 | 168.5 → 145.3 |
> | 2, repeat (GPUs 0,1) | 78,441 → 91,737 (+17.0%) | 1,458 / 2,897 → 1,420 / 2,407 | 164.8 → 138.1 |
>
> **Decode** (1,024 / 1,024, 640 prompts, concurrency 64): output tok/s 3,932 → 3,883 (−1.2%), 3,945 → 3,892 (−1.4%),
> 3,975 → 3,944 (−0.8%).

Decode −0.8…−1.4%: the A/A control shows −0.8% / −0.6% between two unmodified arms (the later-started one lower), so
this is the test's arm bias, not the PR. Prefill gains of +16…20% are well above the A/A spread (−2.0% / +7.5%). Also still to add: the comm
stream root cause (CU-masked HIP queue made the split ~20% slower; P single-engine and 1P1D data in CONCLUSION-1211).

## #72388 — MXFP4 naive DP dispatch for DeepSeek-V4.1's AITER a4w4 MoE (stacked on #71277)

Status: data complete (2 rounds). The PR arm carries #72388's branch as is: #71277's two commits in the version #72388 is
stacked on (25ef563922, d041090116; #71277's current head 4c0326a69a is newer) plus 2da8be31bd. main = the image (a4w4
experts on, BF16 all-gather).

Draft text:

> **Validation on DeepSeek-V4.1-Flash** (setup above; both arms `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`; PR arm: this PR's
> files, `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1`, which gathers MXFP4 above 512 gathered tokens).
>
> **Accuracy** (GSM8K zero-shot, 1,319 questions, ±0.0054): 0.960 → 0.962 and 0.964 → 0.962. DSpark acceptance length
> unchanged (e.g. decode512 workload 1.972 → 1.963, 1.958 → 1.975).
>
> **Prefill** (16,384 in / 32 out, 512 prompts, concurrency 32):
>
> | round (PR on) | total tok/s | TTFT p50 / p90 (ms) | TPOT p50 (ms) |
> |---|---|---|---|
> | 1 (GPUs 4,5) | 78,678 → 93,262 (+18.5%) | 1,687 / 2,975 → 1,474 / 2,540 | 161.7 → 134.4 |
> | 2 (GPUs 0,1) | 79,659 → 93,052 (+16.8%) | 1,809 / 3,231 → 1,213 / 2,540 | 151.5 → 139.4 |
>
> **Large decode batches** (1,024 / 1,024, 2,560 prompts, concurrency 512: ~256 sequences per rank, decode steps gather
> more than 512 tokens with 2 draft tokens): output tok/s 12,462 → 13,060 (+4.8%) and 12,393 → 13,422 (+8.3%); TPOT p50
> 37.6 → 35.8 and 37.7 → 35.0 ms; ITL p50 65.7 → 62.0 and 65.3 → 60.6 ms.
>
> **Small decode batches** (1,024 / 1,024, concurrency 64: below the 512-token window, BF16 path unchanged): output tok/s
> +0.7% / −1.1%.

## #72381, #72389, #72384, #72396, fused Q RoPE

Queued (TEST-PLAN-PR-1213.zh-CN.md §8). #72397 needs a P/D deployment with the UMBP connector; not covered by this driver.
