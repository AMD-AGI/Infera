# Qwen3.8-Flash-Next SGLang admission-192 GPU fault and the QSA continuation-cut alignment fix on MI455X

## Purpose

Record why raising the SGLang admission cap from 128 to 192 at client concurrency 192 crashed the GPU at the KV-full edge on one MI455X, how the failing device assert in the Qwen Sparse Attention (QSA) extend path was localized, which scheduler rule fixed it, and what the fixed stacks measured. Readers porting the fix should use the rule merged as fork PR `xiaobochen-amd/sglang#63`, not the first local patch (Watch out 3 and 4).

## Tree position

- Parent: `qwen-3-8-flash-next`.
- Children: none.
- Edges: none in this public projection.
- Tags: `layout:aggregated`, `qwen3.8-flash-next`, `agentx`, `sglang`, `mi455x`.

## Propose reason

Observed symptom. At c192 with admission 128 the cap was the binding stage: running requests sat at 127.9 of 128 with about 67 queued, and Little's law closed (queue over arrival rate 11.7 s, server queue time 11.55 s, client TTFT 11.9 s). Raising the cap to 192 crashed the server twice with an HSA hardware exception (2026-12-21, 14:43:35 and 15:10:40 UTC). Both faults came inside a prefill batch at the KV-full edge: locked device KV usage 0.96-0.99 with about 177-189 running requests.

Competing explanations:
- (a) a real out-of-bounds access guarded by one of nine unconditional `torch._assert_async` sites in the pinned tree (QSA write-plan bound or alignment, KV band page move, host-load window rows, radix window positions and others);
- (b) a false-positive assert (an over-strict invariant that would be harmless to skip);
- (c) memory exhaustion at the edge with no assert involved.

The crash output could not separate them. The second crash named only the kernel `at::native::_assert_async_cuda_kernel<bool>`, which is the same object for every assert site. The Python stack showed the first later host sync (`fla/index.py:29 prepare_chunk_indices`), not the assert. The ROCm debug agent printed no wave report.

Control. A third run with an assert-site probe (Watch out 6) wrapped `torch._assert_async` with a per-site device counter and skipped the device assert. A failure at a site followed by a memory fault supports (a); a site failure with a clean continuation supports (b); a fault with no site supports (c). A fix was then accepted on four conditions: realignment log lines near KV usage 0.99, no extend prefix off the 4-token grid, no fault over a FAST window at admission 192, and a real-acceptance GSM8K gate. The merged PR form was checked against the tested patch on the same GPU.

## How to run

Run `./items/command` from this content directory with a Python that has `jsonschema`. It validates `items/result/summary.json` and recomputes both comparisons from the recorded run values. It does not use a GPU and cannot re-measure the historical runs.

GPU reproduction of the candidate arm:
1. Use the SGLang fork branch `mi455_qwen38` at 5dbbffb024 with `xiaobochen-amd/sglang#63` applied (merged head 2d26c7e962), mounted over the image's SGLang python tree.
2. Disable GPU core dumps (Watch out 7), then launch `items/result/raw/server-1.txt` on one MI455X; `$MODEL_DIR`, `$SERVER_HOST` and `$PORT` are placeholders.
3. Run InferenceX AgentX FAST (`AIPERF_EXPERIMENTAL_FAST=1`) at client concurrency 192 with simulated acceptance 2.32 for timing. Validity requires a request error rate of at most 10 % and AIPerf TTFT/ITL coverage of at least 95 %.
4. Gate correctness separately under real MTP acceptance: InferenceX lm-eval GSM8K 5-shot chat at c192, floor 0.90.

Lock the GPU on a shared node.

## Result

Localization (probe run, 2026-12-21 15:42:40 UTC). The probe reported exactly one failing site: `qwen_sparse_attn_backend.py:805`, `torch._assert_async((prefix_lens % ratio == 0).all())` in the QSA extend write plan (ratio 4, page 64). It failed twice, once each for the target and draft QSA backends, right after a 1-token prefill batch (`#new-token: 1, #cached-token: 0`) at locked KV usage 0.99 with 182 running. With the assert skipped, the same batch faulted in `qsa_index_k_compress_kernel` with `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`. No other site and no invariant check reported anything. This supports (a); (b) and (c) are refuted for this fault. Excerpt: [probe and fault lines](items/artifacts/001-assert-probe-site.txt).

Mechanism (code read; the fix's log confirmed the budget class and the cut path, not a faulting cut). At the KV-full edge `PrefillAdder._fit_next_chunk` cuts a chunked continuation to the memory budget's remaining tokens. The base `PrefillBudget` returns `available_chunk_tokens = min(limit, remaining_total)` with no page floor for continuations, so the next extend prefix can fall off the 4-token QSA group grid. First-chunk cuts are page-aligned. The fix run logged `budget=PrefillBudget` with a memory cut of 7,992 tokens at locked KV usage 0.99. An earlier code-read lead that the server used the page-granular `ChainPrefillBudget` was wrong.

Fix and merged form:
- First local patch (fix1): a continuation cut short of its prompt ends on `lcm(page_size, truncation_align_size)`, 64 tokens here. If no whole page fits, the request waits for this pass. A host-side log reports any extend prefix off the 4-token grid before the device assert can fire. Its run at admission 192 logged 104 scheduler lines at locked KV usage >= 0.99, realigned two memory cuts (7,992 to 7,936 and 92 to 64; [log lines](items/artifacts/002-fix-realignment-lines.txt)) and saw 0 off-grid prefixes. It was not submitted (Watch out 3).
- Fork PR `xiaobochen-amd/sglang#63`, opened from this campaign, backports upstream `sgl-project/sglang#60307` with its upstream authorship kept: the QSA ratio is registered in `truncation_align_size` and memory cuts are floored to that grid. The PR adds a regression test that fails on the pre-fix code at the bug cases (head acf2c71cf4), and the backport passes the 54-test `PrefillAdder` suite.
- After code review the PR gained follow-up 2d26c7e962: every non-final continuation cut ends on a page when Mamba checkpoints are shared, and memory-cut rounding became prefix-relative (Watch out 4). An independent probe sweep ran 21,824 cases per tree; mismatched restored Mamba depths: base 14,648, acf2c71cf4 14,396, follow-up 0.
- The PR merged into the fork on 2026-12-22 at 11:09 UTC.

Stability:
- Unpatched tree at admission 192: 3 of 3 FAST windows faulted, between about 5 and 18 minutes into the window. One failed InferenceX's coverage check, one its error-rate check (185 of 1,366 requests, 13.5 %); the third was the probe run.
- Fixed trees at admission 192: 0 of 6 windows faulted. The four fix1 windows (three on node-a, one on node-c) each reached device KV usage 1.00. The two PR-head windows on node-c logged 284 and 305 scheduler lines at KV usage >= 0.99.

Throughput, as AgentX total tok/s/GPU (InferenceX `tput_per_gpu`, FAST, simulated acceptance 2.32). Run rows and source locators are in `items/result/summary.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `pr63-head-vs-page-grid-same-gpu` | 350,052.55 (1) | 354,837.40 (1) | +1.37% | matched | node-c/gpu3, 57 min apart; only the fix variant differs (fix1 vs merged PR head 2d26c7e962); inside the KV-edge spread, so read as no measured loss. |
| `adm128-to-adm192-fix1` | 354,378.36 (2) | 377,328.37 (3) | +6.48% | directional | Context only. node-a, c192; admission 128 to 192 and the fix1 tree change together; gpu0/1/3; every candidate run is above both controls. |

Second signal for the directional comparison (steady minutes 6-19 of the per-minute server timeline):

| Signal | Admission 128 (2 runs) | Admission 192 + fix1 (3 runs) |
|---|---|---|
| Server input rate | 372.7k, 370.9k tok/s | 422.8k, 396.6k, 400.1k tok/s |
| Decode output | 4,084, 4,073 tok/s | 4,482, 4,233, 4,269 tok/s |
| Running / queue | 126.9 / 67.7-67.75 | 178.7-184.8 / 3.4-6.2 |
| TTFT p50 | 15.25 s, 15.17 s | 0.94-1.65 s |

The means moved by +9.3 % for steady input (371.8k to 406.5k tok/s) and +6.1 % for decode output (4,078.5 to 4,328 tok/s) (derived). The queue nearly emptied, so the admission cap no longer binds at c192.

Correctness:
- Gate on the exact fix1 candidate stack (admission 192, concurrency 192, real MTP acceptance): InferenceX lm-eval GSM8K 5-shot chat at temperature 0, 1,319 samples, 0.9788 ± 0.0040 under both strict and flexible extraction against a floor of 0.90, with real accept length 2.83.
- The PR trees passed the same gate on node-c: acf2c71cf4 0.978 ± 0.004 and 2d26c7e962 0.9795 ± 0.0039.

## Environment

See [recorded environment](items/env/environment.md) for the model, image, harness, trace, fork commits, node aliases and server memory. All throughput runs used one aggregated SGLang TP1 instance on one MI455X, the FAST protocol (1,200 s window, one warmup per lane) and simulated MTP acceptance 2.32; they are not comparable with 3,600 s results. The gates used real acceptance.

## Watch out

1. The validation runs never exercised a cut that would have faulted. Both realigned cuts (7,992 and 92 tokens) were already multiples of 4, so the unpatched tree would also have passed them. The stability claim rests on construction (every short continuation ends on the grid) and on 3 of 3 faulting windows against 0 of 6 on the fixed trees, not on a captured faulting cut.
2. The GSM8K gate runs with an almost empty KV pool (peak device KV usage 0.02 and cached-prefill fraction 0.0004 on the fix1 stack), so the realignment path never executed under real acceptance. The gate qualifies the patched stack's normal path only.
3. Port the merged rule, not fix1. fix1's page grid on every continuation cut fails two existing CPU tests of the `PrefillAdder` suite (SWA window-limited continuation, sharded sub-page budget). The first PR head (4-token grid only) would have kept the measured run's cuts at 7,992 and 92. A CPU replay of the logged cuts shows that only the follow-up reproduces fix1's 7,936 and 64 on the served configuration: `extra_buffer_lazy`, page 64, no DCP, no mixed chunk.
4. On hybrid models with shared Mamba checkpoints a 4-token grid is not enough. A cut off the page grid can publish a Mamba state deeper than its page-floored radix key, so a later request resumes from another prompt's suffix. This was pre-existing on the base tree and is fixed by the follow-up.
5. Still not covered: QSA with `--disable-radix-cache` combined with `--enable-mixed-chunk`, the PR's stated limitation. Upstream `sgl-project/sglang#38180`, open at the time, disables mixed chunk for compressed QSA. This deployment does not use mixed chunk.
6. A ROCm device assert is hard to place: the faulting kernel names no site, the host stack points at the next host sync and the debug agent printed no wave report. The assert-site probe wraps `torch._assert_async`. Per call site (file and line plus two caller frames) it adds `!cond` into a device int32 counter, copies the counters non-blocking to pinned memory and lets a 10 ms watchdog thread print newly failed checks. It arms at device initialization, so asserts captured into graphs are covered; compiled code, fake or CPU tensors and capture before its buffers exist keep the original assert. It costs one or two tiny kernels plus one 2 KB device-to-host copy per eager assert call. With the device assert skipped the server runs past the failed check with untrusted outputs and dies one kernel later, so a probe run is diagnostic only and is never scored.
7. A faulting server wrote a GPU core dump of more than 40 GB into its run directory on a shared root disk (two records give 48.7 GB and 42.9 GB for the same run). Set `ulimit -c 0` and `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` before any run that can reach the KV edge.
8. Admission 192 puts the server at the KV-full edge, where FAST replicates spread 5.5 % against 0.24 % at admission 128; the spread followed the device-hit vs host-hit split at equal total hit. Judge levers at this point with replicates and mechanism metrics.
9. Scores depend on the node. The same fix1 tree scored 350,053 on node-c against 369,296-390,904 on node-a, all at c192, admission 192 and HiCache 298. Compare within one node, preferably on one GPU.

## Feed back

- Disposition: fixed. The campaign adopted fix1 into its reference stack on 2026-12-21; the fork now carries the reviewed rule through merged PR #63.
- Confidence: high for the site and mechanism (probe site, aperture fault after the skipped assert, realignment log, code read) and high for stability (3 of 3 faults vs 0 of 6). Medium for the size of the admission-192 gain: +6.48 % directional with n=2 vs n=3, while the admission-192 replicates spread 5.5 %.
- Transfer: SGLang chunked prefill under memory pressure, for any model whose extend path needs an aligned prefix (QSA compress ratio) or that shares Mamba checkpoints. Upstream issue `sgl-project/sglang#60277` reports the same bug with the FP8 checkpoint, HiCache and AgentX on MI355X. Upstream main 43843984ca had moved the cut logic into `PrefillCuts` and still had the gap on 2026-12-22, so re-check the cut path on newer engines rather than assume the fork fix applies.
- Next discriminator: a real-acceptance check that actually exercises realigned cuts, for example long-context prefix reuse at admission 192 near KV-full, because GSM8K never reaches the edge. Also same-GPU replicate pairs to size the admission-192 gain.

## Sources

[Selected raw result files and source inventory](../SOURCE.json). Run values, original locators and SHA-256 digests are in `items/result/summary.json`; its `historical-archive/` paths are relative to the private campaign archive in the Infera Knowledge repository (Knowledge PR #24).
