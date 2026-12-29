# Qwen3.8-Flash-Next SGLang shortest-prefill-first ranking with an in-place prompt match and ranking-match reuse on MI455X

## Purpose

Record the scheduler change in the campaign's final max-throughput configuration at client concurrency 384: xiaobochen-amd/sglang#83 with `SGLANG_OPT_SPF_RANK_REUSE=1`. It lowers the CPU cost of SGLang's shortest-prefill-first (SPF) ranking pass, which runs inside `get_next_batch_to_run` between forward passes:
- **In-place prompt match** (always on in the PR code): a waiting request that has not decoded is ranked on its prompt array in place, instead of on a fresh `origin_input_ids + output_ids` copy built on every pass.
- **Ranking-match reuse** (opt-in, the flag): a waiting request keeps its last ranking match and the match's LRU refresh is replayed, instead of walking the prefix tree again on every pass.

The record admits one matched end-to-end comparison (the same fork tree with and without the change), a device-timer A/B that locates the saved time, and the real-acceptance gate of the candidate stack.

## Tree position

- Parent: `qwen-3-8-flash-next` (the model's evidence collection).
- Children: none.
- Edges: none in this public projection.
- Tags: `layout:aggregated`, `qwen3.8-flash-next`, `agentx`, `sglang`, `mi455x`.

## Propose reason

**Observed.** At the c384 configuration (SPF with prefill-decode interval 10 and min-bs 44, admission 192, HiCache 450 GB with a 110 GB host Mamba share) about 120 requests waited at any time (control run: mean 119.6, maximum 249), with a mean input of about 86k tokens. Two readings of the scheduler point at its CPU work between forwards:
- A torch profiler trace without Python stacks (a 55-step capture over a 1.56 s window, the same configuration delivered as an overlay of the same fork code): 81.44 ms of a 1,555.7 ms forward span was GPU idle while `get_next_batch_to_run` ran on the CPU, about 5.2 % (derived).
- The device-timer control arm of the later A/B (Result): `get_next_batch_to_run` time with no forward in flight at one or both ends of the call was 8.21 % of wall time, and its time per prefill pass grew with the waiting queue.

**Competing explanations.**
1. SPF matches every waiting request against the prefix tree on every prefill-scheduling pass and copies each not-yet-decoded prompt as the match key; that CPU time sits between forwards and leaves the GPU idle.
2. The scheduler work is mostly hidden under in-flight forwards, so cutting it leaves throughput unchanged because the run is bound elsewhere.
3. A 1-2 % FAST score difference is noise.

**Control that separates them.** A device-timer A/B (`SGLANG_ENABLE_METRICS_DEVICE_TIMER=1`) on the same GPU, configuration and concurrency, without the change against with both parts, splits `get_next_batch_to_run` time by forward overlap and measures forward occupancy, with Welch 95 % intervals over 60 s blocks. Explanation 1 predicts less exposed scheduler time and higher occupancy; explanation 2 predicts less total scheduler time with unchanged exposed time and occupancy. Explanation 3 is addressed by a matched pair with a replicated candidate, judged on score and decode token rate together. CPU tests of the change came first, and a real-acceptance gate ran on the candidate stack.

## How to run

Run `sh items/command` with a Python that has `jsonschema` (Draft 2020-12); the script resolves its own location. It validates `items/result/summary.json` against the bundled schema and recomputes the comparison from the recorded run values. It replays saved evidence only and drives no GPU.

To reproduce on hardware:
1. Code: xiaobochen-amd/sglang `mi455_qwen38` at fd490bb5 for the control, and fd490bb5 plus xiaobochen-amd/sglang#83 (squashed head 52f29f3b) for the candidate. aiter: a plain checkout of xiaobochen-amd/aiter `mi455_qwen38` at 7c7a32bb first on the server's `PYTHONPATH` (its first start compiles JIT modules). Image, model and workload pins: [the recorded environment](items/env/environment.md).
2. Server: the command and environment in `items/result/raw/server-1.txt`, with `SGLANG_OPT_SPF_RANK_REUSE=1` for the candidate (defaults `SGLANG_OPT_SPF_RANK_REUSE_W=32` and `SGLANG_OPT_SPF_RANK_REUSE_K=8`). The in-place prompt match is always on in the PR code.
3. Run InferenceX AgentX FAST (1,200 s window, one warmup per lane) at client concurrency 384 with simulated acceptance 2.32, a fresh server per run, control and candidate on the same GPU; replicate.
4. Read the score, the decode token rate (the server's decode `realtime_tokens` counter over the window) and the prefill-plus-decode cycle. For the mechanism, repeat control and candidate with `SGLANG_ENABLE_METRICS_DEVICE_TIMER=1` and split `get_next_batch_to_run` time by forward overlap over 60 s blocks, skipping the first 120 s of the profiling phase.
5. Gate with real acceptance, with no `SGLANG_SIMULATE_ACC_*` variable in the server environment: one chat completion, InferenceX lm-eval GSM8K chat 5-shot (1,319 questions, client concurrency 192) and 50 needle prompts at 16k-200k tokens (concurrency 4).

## Result

With the change and the flag on, the candidate scored 928,738 and 941,460 AgentX total tok/s/GPU against 913,036 for the same tree without it: **+2.42 %** on the pair mean (+1.72 % and +3.11 % per run, derived). The comparison is matched: same GPU (`node-b/gpu3`), protocol, point and server command; only the sglang tree and the reuse flag differ. The two candidate runs differ by 1.37 % (derived).

Second signals, from each candidate's readout against the control (server metrics and log) and the client summaries:

| Metric | Control r61c | r69a | r69b |
|---|---:|---:|---:|
| decode token rate (tok/s) | 8,816.2 | 8,965.7 (+1.70 %) | 8,976.0 (+1.81 %) |
| decode token rate outside KFD-eviction slices (tok/s) | 8,878.6 | 8,980.7 (+1.15 %) | 8,988.1 (+1.23 %) |
| prefill-plus-decode cycle (ms) | 281.12 | 274.64 | 275.74 |
| decode passes per second | 34.100 | 35.156 | 35.033 |
| decode passes per prefill pass | 9.586 | 9.655 | 9.660 |
| KFD queue-eviction share (campaign metric: every increment from the AgentX start, warmup included, over the scored slices) | 0.075 % | 0.252 % | 0.500 % |
| client qps (mean of 1 s windows) | 10.564 | 10.803 | 10.777 |
| client ITL p50 (ms) | 12.45 | 11.97 | 12.01 |
| server waiting requests, mean | 119.6 | 121.3 | 119.5 |

All three shares are below 1 %, and a scored-interval count can only be lower, so the pair is inside the 1-point rule (derived). Both candidates had a higher campaign share than the control, which would count against them rather than for them (inferred).

**Device-timer A/B** (one run per arm on the same GPU and configuration with `SGLANG_ENABLE_METRICS_DEVICE_TIMER=1`; the arms differ only in the sglang tree and the reuse flag; 1,120 s of each profiling phase after skipping 120 s; differences of 60 s block means with Welch 95 % intervals):

| Metric | Without the change (r64c) | Both parts, flag on (r64f) | r64f - r64c [95 % CI] |
|---|---:|---:|---|
| `get_next_batch_to_run` with no forward in flight (% of wall) | 1.400 | 0.706 | -0.726 [-1.037, -0.415] |
| `get_next_batch_to_run` with no forward in flight at one or both ends (% of wall) | 8.214 | 4.258 | -3.908 [-5.674, -2.141] |
| `get_next_batch_to_run` total (% of wall) | 10.582 | 7.412 | -3.125 [-4.460, -1.790] |
| forward occupancy (%) | 87.247 | 89.825 | +2.571 [1.114, 4.028] |
| `get_next_batch_to_run` ms per prefill pass | 30.670 | 20.865 | -9.972 [-14.419, -5.525] |
| ms per prefill pass per waiting request (1 s slice OLS) | 0.1095 | 0.0487 | -0.0608 [-0.0692, -0.0524] |

- By waiting depth (1 s slices binned by the number of waiting requests): at 0-50 waiting, 13.76 ms (without) and 13.47 ms (with) per prefill pass; at 100-150 waiting, 32.23 ms and 22.01 ms; at 150-200 waiting (mean about 162), 34.99 ms and 22.69 ms.
- The server log's own occupancy field, time-weighted over the same window, moved +2.67 points from r64c to r64f, against +2.57 points in the exported metric.
- "At one or both ends" is SGLang's overlap estimate of exposed scheduler time, not measured GPU-idle seconds.

**CPU micro-benchmarks** (context; simulated plain `RadixCache`, page 64, 95 % cached prompts of about 86-87k tokens, one node per path):
- In-place prompt match: median ranking pass 24.13 -> 19.93 ms at 160 waiting requests and 27.63 -> 23.46 ms at 192.
- Ranking-match reuse on top, in a separate bench (W = 32, K = 8): 19.52 -> 5.41 ms at 160 waiting and 23.71 -> 5.94 ms at 192; matches per pass 160 -> 48 and 192 -> 52, with the same order in 33 of 33 passes. With 24 nodes per path: 94.13 -> 29.76 ms and 112.40 -> 34.37 ms. The served configuration uses the unified tree, whose replay cost was not benchmarked.

**Correctness.**
- Real-acceptance gate (run label gate-optab, 2026-12-25 01:39-01:44 UTC, same GPU) on the candidate tree with the flag on, HiCache 450 GB with a 110 GB Mamba share: InferenceX lm-eval GSM8K chat 5-shot, 1,319 of 1,319 questions at client concurrency 192: 0.9788 strict and 0.9788 flexible (stderr 0.0040). Needles: 50 of 50 (10 of 10 at each of 16k, 48k, 96k, 160k and 200k tokens, concurrency 4). Chat check: "15% of 240 is **36**". The gate's server command equals r69a's, and its server environment equals r69a's without the three `SGLANG_SIMULATE_ACC_*` variables. All throughput runs used simulated acceptance 2.32, hence `correctness_status: mixed`.
- CPU checks of PR #83 (CPU-only environment): five targeted test files gave 95 passed and 276 subtests passed with the flag off and on; the one failure, `TestRadixCache::test_memory_allocated`, also fails on the base commit. The broader unified-radix-cache suite fails identically on the base commit and on the branch with the flag on (byte-identical failure lists). Ten small mutations of the change were each caught by at least one test.
- Code identity: the six server files of the PR head equal the measured tree's files by sha256 once the flag name is changed back.

The table uses AgentX total tok/s/GPU (FAST, simulated acceptance 2.32). Run rows and source locators are in `items/result/summary.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `optab-e2e-matched` | 913,035.62 (1) | 935,098.99 (2) | +2.42% | matched | Same tree with and without the change, same GPU and command; decode token rate +1.70 % / +1.81 %. |

## Environment

See [the recorded environment](items/env/environment.md) for the hardware, image, model, code revisions, workload pins and serving flags. The matched pair shares one regime: InferenceX AgentX FAST (1,200 s window, one warmup per lane) with simulated acceptance 2.32, on GPU 3 of `node-b`. The device-timer arms ran the same protocol with the device timer on and are used only for their time split.

## Watch out

1. **The end-to-end gain is about one same-configuration FAST spread.** The two candidate runs differ by 1.37 %, and two same-configuration runs elsewhere in the same session differed by 1.82 % (derived, each against the first run of its pair). The decision rests on score and decode token rate moving together and on the device-timer split; there is one control run.
2. **Flag name.** The measured runs used an internal pre-rename name of the flag. PR #83 reads `SGLANG_OPT_SPF_RANK_REUSE`; on the PR code the old name has no effect (inferred from the rename). Equivalence with the measured tree is by sha256 of the six server files, not by a GPU run of the PR head.
3. **Where reuse is active.** Only under SPF, without an external-store probe, and for caches whose `replay_rank_touch` accepts the replay: `RadixCache` when not disabled and not in EAGLE mode, and `UnifiedRadixCache` when not disabled and without a session radix cache. Otherwise every request is matched on every pass.
4. **Reuse changes the ranking order only.** Admission still re-matches each candidate before it is added (PR self-review). Requests outside the first W = 32 of the last order can be ranked on matches up to K = 8 passes old, which the ranking and the prefill delayer then see.
5. **The in-place prompt match alone is not qualified end to end.** Its first end-to-end gain did not replicate, and the device-timer arm with only that part had a 95 % interval including 0 for the exposed scheduler time. Use the PR with the flag, as measured.
6. **The gain depends on the waiting queue.** The scheduler time per prefill pass was 13.5-13.8 ms in both arms at 0-50 waiting requests; it fell from 32.2 to 22.0 ms at 100-150 and from 35.0 to 22.7 ms at 150-200 waiting. Configurations with smaller host pools and shorter queues were run without a correctness gate and are not qualified here; measure the exposed scheduler time first.
7. **Host memory.** The pair used HiCache 450 GB, about 1.7 times a per-GPU host-memory budget of (node RAM - 16 GiB) / 4 GPUs = 264.98 GB on the measured node. The gain is established only at this pool size and queue depth.
8. **Device-timer limits.** One run per arm. The Welch intervals treat adjacent 60 s blocks as independent, an approximation. The timer's own overhead was not measured, and the arms' own scores are not used (inside the FAST noise).
9. **No reuse counter.** The change does not count kept against re-made matches, so the reuse rate was not measured.
10. **Compare within one delivery form.** Earlier runs of the same configuration used an overlay delivery of the same fork code (extra CSV files and an aiter overlay directory); comparisons against them change two things at once and are not part of this record.
11. **Gate and protocol scope.** The gate covers the candidate tree with the flag at HiCache 450 / Mamba 110 (GSM8K at concurrency 192, needles at 4), not the c384 load. FAST scores with simulated acceptance are timing evidence and are not comparable with official 3,600 s results. The client accounting dropped 6, 8 and 6 requests as invalid inference results in the control and the two candidates.

## Feed back

- **Disposition:** kept. The change with the flag is in the campaign's final best configuration (928,738 and 941,460 AgentX total tok/s/GPU at c384, FAST). Fork PR #83 was open with head 52f29f3b when checked on 2026-12-28.
- **Confidence:** high for the mechanism (the intervals on the exposed scheduler time and on forward occupancy exclude 0); medium for the size of the throughput gain (one control run, a gain of about one same-configuration spread, supported by the decode token rate of both candidates).
- **Transfer:** SGLang SPF scheduling with a deep waiting queue of long, mostly cached prompts, where a device-timer split shows scheduler time with no forward in flight. Reuse also needs a prefix cache that accepts the replay (Watch out 3).
- **Next discriminator:** add a reuse counter (kept against re-made matches per pass); run the device-timer A/B at a shorter queue to measure how the saving scales with queue depth; benchmark the unified tree's replay cost; re-sweep client concurrency on this stack (whether a cheaper scheduler pass moves the concurrency knee is untested).

## Sources

Run values, readouts, the device-timer readout and gate results with their original archive locators and SHA-256 digests are in `items/result/summary.json`. Every published file, its source, digest and transformation is listed in [the source manifest](../SOURCE.json). Archive paths are relative to the private campaign archive `qwen38-mi455x-agentx/` of Knowledge PR #24.
