# Qwen3.8-Flash-Next SGLang prefill-decode interval 8 against 6 under shortest-prefill-first on MI455X

## Purpose

Record why, on the stack with newer decode kernels, the campaign's aggregated max-throughput recipe paced prefill with `--prefill-decode-interval 8` rather than the earlier 6. The scheduler bundle is `--schedule-policy shortest-prefill-first --prefill-decode-interval N --prefill-decode-interval-min-bs 44 --scheduler-recv-interval 1` on one aggregated SGLang TP1 instance per MI455X GPU. This record admits one matched comparison of N (8 against 6) on the s7prq stack at client concurrency 288, and the real-acceptance gate of the exact N = 8 command.

## Tree position

- Parent: `qwen-3-8-flash-next` (the model's evidence collection).
- Children: none.
- Edges: none in this public projection.
- Tags: `layout:aggregated`, `qwen3.8-flash-next`, `agentx`, `sglang`, `mi455x`.

## Propose reason

**Mechanism (code read).** With `--prefill-decode-interval N`, SGLang runs N decode rounds after each prefill batch before it schedules the next prefill. The interval applies only while the running batch holds at least `--prefill-decode-interval-min-bs` requests and something is decoding (`Scheduler._should_defer_prefill` and the flag help, identical on fork revisions 5dbbffb024 and 8fcc2229a5). In an aggregated instance every prefill pass interrupts the decode batch, so N sets how prefill and decode share the GPU.

**Observed.** The interval had been 6 on earlier stacks of the campaign; the s7prq reference command used 8. The s7prq stack added the decode-kernel changes of fork PRs #77 (QSA sparse decode for VERIFY and DRAFT_EXTEND) and #78 (row-compact commit of the GDN spec-decode state). The re-sweep asked whether 6 or 8 balanced prefill and decode better at the c288 operating point.

**Competing explanations.**
1. FAST run-to-run noise: one run per configuration cannot separate a few tenths of a percent.
2. A GPU-to-GPU offset on the shared node.
3. A composition shift: a different interval changes which requests complete inside the 1,200 s window, which moves the score without a rate change.

**Controls.** Same GPU (`node-c/gpu1`), same session and an identical server command except the interval. The interval-6 arm ran between the interval-8 reference (r28n) and its replicate (r33n). qps, ITL, completed ISL/OSL and the server's running and waiting means are read next to the score. The exact interval-8 command was gated with real acceptance on the same GPU between r28n and the interval-6 run.

## How to run

Run `sh items/command` with a Python that has `jsonschema` (Draft 2020-12); the script resolves its own location. It validates `items/result/summary.json` against the bundled schema and recomputes the comparison from the recorded run values. It drives no GPU and cannot re-measure the runs.

To reproduce on hardware:
1. Use the image, model, sglang tree, aiter checkout and workload pins in [the recorded environment](items/env/environment.md).
2. Start a fresh server per run with the command and environment in `items/result/raw/server-1.txt` (interval 8), and the same command with `--prefill-decode-interval 6`, on the same GPU. Run InferenceX AgentX FAST (1,200 s window, one warmup per lane) at client concurrency 288 with simulated acceptance 2.32. Replicate the reference.
3. After boot, confirm in `server_args` that `prefill_decode_interval`, `prefill_decode_interval_min_bs=44` and `scheduler_recv_interval=1` took effect.
4. Read the score (`request_metrics.throughput.per_gpu.total_tput_tps`), qps, ITL p50, P90 interactivity, TTFT and the server's running and waiting means for each run.
5. Gate the chosen command with real acceptance, with no `SGLANG_SIMULATE_ACC_*` variable in the server environment: InferenceX lm-eval GSM8K chat 5-shot at client concurrency 192, multi-needle prompts of 16k-160k tokens and one chat completion.

## Result

Interval 8 scored 757,332 and 756,805 AgentX total tok/s/GPU against 731,018 at interval 6: **+3.56 %** on the pair mean. The comparison is matched (same GPU, protocol, concurrency and command except the interval). The two interval-8 runs differ by 0.07 %, and each lies 3.5-3.6 % above the interval-6 run (derived).

Second signals from the same three runs (client values from each run summary; server values from its decode log lines):

| Metric | Interval 6 (r32n) | Interval 8 (r28n / r33n) |
|---|---:|---:|
| qps (mean of 1 s windows) | 8.345 | 8.627 / 8.592 |
| completed requests | 10,235 | 10,578 / 10,535 |
| mean ISL / OSL of completed requests | 87,045 / 800.6 | 87,223 / 811.6 and 87,517 / 812.0 |
| ITL p50 (ms) | 22.11 | 17.63 / 17.68 |
| P90 interactivity (tok/s/user) | 41.6 | 52.5 / 51.8 |
| TTFT p50 / mean (s) | 0.46 / 3.30 | 0.47 / 3.66 and 0.47 / 4.01 |
| server running requests, mean / max | 132.8 / 192 | 117.2 / 175 and 115.7 / 179 |
| server waiting requests, mean | 33.3 | 51.0 / 49.3 |
| server generation throughput, mean (tok/s) | 7,041 | 7,192 / 7,168 |
| KV token usage, mean | 0.618 | 0.548 / 0.554 |

- qps at interval 6 was 3.3 % below the reference run r28n and 3.1 % below the interval-8 pair mean, while the mean ISL and OSL of completed requests moved by at most 0.5 % and 1.4 % (derived). The score difference is mainly a rate difference, not a composition shift.
- At interval 6 the server held more requests running (mean 132.8, reaching the admission cap of 192) and fewer waiting, while ITL p50 was 25 % higher and the logged generation throughput 2 % lower (derived). At interval 8 more requests waited and mean TTFT rose, with TTFT p50 unchanged.

**Correctness gate (real acceptance) on the exact interval-8 command** (run label gate-s7prq, 2026-12-23 13:38-13:44 UTC, same GPU): InferenceX lm-eval GSM8K chat 5-shot, 1,319 of 1,319 questions at client concurrency 192: 0.9750 strict (stderr 0.0043) and 0.9742 flexible (stderr 0.0044). Multi-needle retrieval: 40 of 40 (10 each at 16k, 48k, 96k and 160k tokens, concurrency 4). A chat completion answered "15% of 240 is **36**". The gate's server command equals r28n's byte for byte. The campaign's gate record states that its server environment matches r28n's except for the absent simulated-acceptance variables (the device-selection variable was left out of that comparison). All three throughput runs used simulated acceptance 2.32, hence `correctness_status: mixed`. The interval-6 control was not gated; it is the rejected arm.

The table uses AgentX total tok/s/GPU (FAST, simulated acceptance 2.32). Run rows and source locators are in `items/result/summary.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `pdi8-vs-pdi6-s7prq-c288` | 731,018.32 (1) | 757,068.59 (2) | +3.56% | matched | Same GPU; the interval-6 run ran between the interval-8 reference and its replicate. |

## Environment

See [the recorded environment](items/env/environment.md) for the hardware, image, model, code revisions, workload pins and shared serving settings. All three runs share one regime: InferenceX AgentX FAST (1,200 s window, one warmup per lane) with simulated acceptance 2.32, on GPU 1 of `node-c`.

## Watch out

1. **Receive-interval override.** The base launcher passes `--scheduler-recv-interval 10` and the bundle appends `1`; the last value on the command line wins. A launcher that de-duplicates or reorders arguments silently keeps 10. With a receive interval of 10, SGLang's receive skipper polls new requests only after ten decode or verify rounds (weight 1 each) or after one round of any other forward mode (weight 1000) (`scheduler_components/recv_skipper.py`, identical on fork revisions 5dbbffb024, 8fcc2229a5 and fd490bb5). With an interval below 10, requests that arrive during the decode rounds can then miss the next prefill pass (inferred from the code; not measured separately). Check `server_args` after boot.
2. **The best interval depends on the stack.** Interval 6 had been chosen on an earlier stack; on the stack with the newer decode kernels, interval 8 scored 3.56 % above it. Compare interval values again after kernel, concurrency or chunk-size changes.
3. **Only 6 and 8 are ranked here.** Interval 10 was also run, on this and on other stacks, and 15 on a later stack; 8 against 10 stayed inside the FAST noise, and those comparisons are not part of this record. Do not extrapolate beyond the measured pair.
4. **Latency cost.** The longer interval keeps more requests waiting: mean TTFT 3.66 and 4.01 s at interval 8 against 3.30 s at 6, with TTFT p50 unchanged. Choose a separate operating point for latency-bound use.
5. **Scheduling policy held fixed.** Both arms ran shortest-prefill-first. The bundle's gain over first-come-first-served scheduling on an earlier stack is not established by this record: that stack was never gated with the bundle, and most of its FAST-window gain came from one burst minute.
6. **Gate and protocol scope.** The gate covers the exact interval-8 command at GSM8K concurrency 192 and needles at concurrency 4, not the c288 load. FAST scores with simulated acceptance are timing evidence and are not comparable with official 3,600 s results. There is one control run; the conclusion rests on the replicated reference (0.07 % apart) and on qps moving with the score.

## Feed back

- **Disposition:** kept. Interval 8 stayed on the s7prq stack and interval 6 was rejected; the campaign's later max-throughput recipes kept the bundle with an interval of 8 or 10.
- **Confidence:** medium for 8 over 6 on this stack: same GPU, a replicated reference 0.07 % apart, qps and ITL moving in the same direction as the score, and a gated candidate command. One control run.
- **Transfer:** engine-level SGLang scheduling for one aggregated instance that runs prefill and decode on the same GPU. A starting value is the number of decode rounds that fit while one chunk budget of new prefill work arrives (inferred); confirm it with a matched, replicated comparison on the target stack.
- **Next discriminator:** replicate the interval-6 control; compare 8, 10 and 12 with replicates at the final operating point, reading a steady-window decode token rate next to the score; one 3,600 s run per value to remove the FAST window edge.

## Sources

Run values, gate results and their original archive locators with SHA-256 digests are in `items/result/summary.json`. Every published file, its source, digest and transformation is listed in [the source manifest](../SOURCE.json). Archive paths are relative to the private campaign archive `qwen38-mi455x-agentx/` of Knowledge PR #24.
