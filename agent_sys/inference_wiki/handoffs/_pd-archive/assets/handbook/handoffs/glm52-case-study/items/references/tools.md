# Tools: what each one measures, what it reads, and how to port it

Current campaign procedure: [Hyperloom Forge and external AKLR KB](../../../../../forge-migration.md).
Use `agent-sys-kernel-forge` for new runs; historical tables retain original revisions.

Scope: the scripts shipped in `tools/` of this skill (per-run analysis, plus minimal versions of the node probe, run
wrapper, run queue and run guard), and the tool PATTERNS used in the GLM-5.2 campaign that are not shipped as code
(/metrics sampler, KV-transfer instrumentation, RDMA preflight, engine-internal decode bench, kernel overlay, hang
watch). Every tool here is small, read-only where possible, and was built because a specific question could not be
answered from the score. Parent knowledge: `handoff:tools` (area overview; its inline tree nodes `node-probes`,
`transfer-instrumentation`, `rdma-preflight-tools`, `decode-bench-tools`, `kernel-overlay-tool`, `run-automation`,
`run-supervision` have no handoff directory of their own - they are written inline in `handoff:tools` (section
Sub-items)) and `handoff:analysis-toolkit` (full per-tool detail and validations).

Conventions: `${RUN_DIR}` = one run directory, `${WORK}` = campaign workspace, `<prefill-node>` / `<decode-node>` =
the two legs. Run ids (llrN, dcpxN, ppdaN, g3x1 ...) are campaign labels and are explained where used. All throughput
numbers come from runs with SIMULATED MTP acceptance (`sim-acceptance-waiver`): they measure speed, not correctness.
"Second-hand" = a teammate's measurement, not re-run by us.

## 0. Which tool answers which question

| question | tool | shipped? | section |
|---|---|---|---|
| Did the run get faster, and did qps / ISL / TTFT / TPOT / hits / stage times move with the score? | `llsum.py` + `hist.py` | yes | 1 |
| Which PD stage binds (queue upstream of the bottleneck)? | `bneck.py` / `bneckw.py`, `extract_pd_stats.py` (shipped), /metrics sampler + Little's law (pattern) | partly | 1, 2 |
| Does the binding stage or the workload drift inside the run? | `qseries.py`, `isl_series.py` | yes | 1 |
| The result JSON is lost - what was the score? | `jsonl_score.py` | yes | 1 |
| What really differs between my run and the reference kit? | `argdiff.py` (+ container env diff), dryrun + tokdiff | yes / pattern | 1, 7 |
| Decode step time under DCP or at matched load? | `decode_stats_dcp.py`, `step_quantiles.py`, `agentx_context_load.py` | handoff only | 1 |
| Is the NIC, the host CPU or the GPU saturated? | `node_probe1s.sh` + `probe_mem.sh` (shipped); GPU telemetry sampler, py-spy (pattern) | partly | 2 |
| KV transfer is slow but the wire looks idle - where does the time go? | send-boundary instrumentation, LD_PRELOAD copy shim | pattern | 3 |
| Are the RDMA rails healthy and mapped as I think? | pinned-NIC probe, byte-verified GPU probe, full matrix, rail-id-from-GID | pattern | 4 |
| What does one decode step cost at fixed (batch, context), and which kernels / shapes? | engine-internal decode bench, kernel tables, shape recorder, eager-collective counter | pattern | 5 |
| A/B an experimental kernel end-to-end without rebuilding the image | sitecustomize overlay | pattern | 6 |
| Keep nodes busy, one variable per run, reproducible | `run_llr.sh` + `site.env.example` + `queue_runs.sh` (shipped); dryrun + token diff, role hooks, bench validator (pattern) | partly | 7 |
| Detect a dead / hung run unattended | `guard_llr.sh` progress guard (shipped); hang watch, warm-up stack watcher (pattern) | partly | 8 |

## 1. Shipped: per-run analysis scripts (`tools/`)

Source: `handoff:analysis-toolkit` (README T1-T9, `items/code`, `items/command`). Python 3 stdlib only; run with
`python3 -I`; read-only on run directories. Inputs are what every run should already keep: the AgentX (aiperf) result
`agentx_conc<C>.json`, aiperf `profile_export.jsonl`, aiperf `server_metrics_export.csv` (exists only if the client
scrapes the servers' `/metrics`), and the SGLang scheduler status lines `Prefill batch, ...` / `Decode batch, ...` in
the server logs (SGLang `--decode-log-interval`, default 40, assumed).

| script | inputs | output | validated / used (evidence) |
|---|---|---|---|
| `llsum.py ${RUN_DIR}` (calls `hist.py`) | `agentx/agentx_conc*.json`, `agentx/**/server_metrics_export.csv` | header + one row: `round score qps isl ttft_p50 ttft_p90 tpot gpu_hit cpu_hit err kvlat xfer_stage pqueue dtransferred` (last four = p50/p90 of prefill `kv_transfer_latency_ms` in s, prefill stage `prefill_transfer_kv_cache`, prefill `queue_time_seconds`, decode stage `decode_transferred`) | used on the llr runs (from 2026-10-24); e.g. llr24 (C96, 44,432) row `... 2.942 119883 5.51 16.27 17.6 ...` |
| `hist.py <label> <csv>` | `server_metrics_export.csv` | JSON per `role|metric|stage`: n, avg, p50, p90 | p50/p90 = MEAN of per-DP-rank estimates (approximation; compare run-to-run only) |
| `bneck.py ${RUN_DIR} [skip_min=10] [tail_min=3]` (`bneckw.py` = explicit window) | decode + prefill0 logs (names via `DECODE_LOG` / `PREFILL_LOG` / `CTR`, section 9) | steady window per decode DP rank: running mean/p50/p90, KV usage, `#prealloc-req` mean + fraction > 0, `#transfer-req`, `#queue-req`, gen tok/s, implied step ms; prefill PP0: batches/s, new/cached tok/s, hit, queue/bootstrap/inflight/pending | llr24 C96: per-rank running 12.2-13.3, KV 0.90-0.91, prealloc > 0 on 57-61 % of lines -> decode-bound verdict (with node probes) |
| `qseries.py ${RUN_DIR} <HH:MM:SS> <HH:MM:SS> [bucket_min]` | same logs + profiling window | per bucket: decode running (sum over ranks, 10-s grid), prealloc, transfer, KV usage mean/max, per-rank running min-max; prefill PP0 queue/bootstrap/batches/s | llr24 (10-min buckets): decode running (4-rank sum) 35.3 -> 66.5 -> 36.1 while KV usage stayed 0.86-0.93 after the first 10 min (drift) |
| `isl_series.py <profile_export.jsonl> [bucket_min]` | aiperf per-request export | per start-time bucket: n, ISL mean/p90, OSL mean | llr24 (C96): ISL mean per 10-min bucket 99-117k in the first 40 min, 147-166k in the last 20 min (llr23 C88 same shape) |
| `jsonl_score.py <profile_export.jsonl> <n_gpus>` | aiperf export | score = sum(in+out tokens of profiling, non-cancelled records) / (last end - first start) / n_gpus; TTFT p50/p90; ISL mean; bad (non-JSON, e.g. NUL) lines counted and skipped | reproduced llr14 43,043 and llr19 42,659 exactly; rescued llr21 (42,983) when a quota hit lost the result JSON |
| `argdiff.py <logA> <logB> [labA labB]` | two server logs | every differing key of the first `server_args=ServerArgs(...)` line (EFFECTIVE args, defaults included) | found ours-vs-kit decode diffs (extra_slots 48 vs 0, graph max bs 64 vs 256, max_running 96 vs 256, mem 0.95 vs 0.92) |
| `extract_pd_stats.py --prefill .. --decode .. [--rank R] [--run-min N] [--json out]` | both legs' logs | mean/median/p95/max of the five PD queue states, Mooncake throughput sum (needs `MC_TE_METRIC=1`), transfer-error scan | the five-state verdict input of `handoff:bottleneck-localization`; under DCP4 decode C40 -> C52 the queue readout showed decode running flat ~18.5-19.4, decode transfer-in 4.9 -> 18.2 (read as transfer-bound, not confirmed by transfer timing; the exact invocation was not recorded) |
| `decode_stats_dcp.py`, `step_quantiles.py`, `agentx_context_load.py` | decode logs (any `[ts DP? PP? ATTN_CP? MOE_DP? TP? EP?]` prefix, `.gz` ok), aiperf export | ms/step + graph % + imbalance (DPA or DCP); step p50/p90 binned by running; time-average decode rows and context | `decode_stats_dcp` reproduced a kit parser exactly (7653 lines, 47.6 ms/step) |

Procedure per run (from `handoff:analysis-toolkit` items/command): llsum -> bneck -> qseries + isl_series ->
(jsonl_score if the JSON is lost) -> argdiff when reproducing a reference -> extract_pd_stats once per configuration ->
gather derived outputs (not multi-GB logs) into the run's pack-up.

Shipped: llsum, hist, bneck (+ bneckw), qseries, isl_series, jsonl_score, argdiff, extract_pd_stats (section 9). The
last row (DCP / matched-load decode tools) is in `handoff:analysis-toolkit` `items/code` only.

### Porting the analysis scripts to a new model / engine version

| what changes | where it bites | what to do |
|---|---|---|
| Status-line format of a new SGLang version | every log parser (regexes for `#running-req`, `#prealloc-req`, `accept len`, `gen throughput`) | re-validate each parser once against a run with a known answer (handoff rows 1, 4, 5) |
| Rank tag shape: DPA `DP<r> TP<t>`, PP prefill `PP<s>`, DCP decode `TP<t> EP<t>` (no DP) | bneck reads prefill `PP0` only; extract_pd_stats applies one `--rank` to both legs | run per side when tags differ; count PP0 only (each PP stage repeats the batch) |
| Decode DP size | `qseries.py` hard-codes 4 decode DP ranks | edit the constant |
| GPUs per shape | `jsonl_score.py` n_gpus (8 for 4+4: all GPUs of both legs) | pass the shape's total; check against the client's official per-GPU score |
| Per-rank running level | `extract_pd_stats --run-min` default 15 is per rank and per line; DPA4 decode ran 12-13 per rank at C96 | set to ~half the per-rank running (inference from code + numbers, not a value used on GLM-5.2) |
| Endpoint port of the prefill | `hist.py` falls back to port 29101 = prefill when the CSV has no `engine_type` | change the port |
| Client schema (aiperf export, result JSON keys) | llsum, jsonl_score, isl_series | re-validate jsonl_score against an intact official score after a client upgrade |
| Spec decoding off / different | bneck implied step = running x `accept len` / gen tok/s | without MTP set accept = 1; under simulated acceptance accept is the forced value |

Traps (all from `handoff:analysis-toolkit` Watch out): three incompatible "step ms" definitions (bneck implied step on
busy lines; decode_stats_dcp wall/steps incl. idle; step_quantiles line gap / interval); a naive grep picks counters
out of the `server_args` echo line; whole-run means hide drift; a higher score at equal qps can be a longer mix (llr51
+1.7 % score at equal qps, +1.8 % ISL, unreplicated); argdiff misses env-only differences (diff container env too:
the 4+4 kit differed in `MC_IB_TIMEOUT`, `MC_ENABLE_DEST_LOCAL_RAIL`, `MC_MAX_MR_SIZE`, `HSA_USERPTR_FOR_PAGED_MEM`).

## 2. Node probes (shipped: `node_probe1s.sh`, `probe_mem.sh`) and the /metrics sampler (pattern)

Node: `node-probes` (inline in `handoff:tools`). Read-only, safe during a scored run. Shipped: `node_probe1s.sh`
(row 1 below, minus `docker stats`) and `probe_mem.sh` (VRAM / `docker stats` / `free` every 10 s, runs
`node_probe1s.sh` in parallel); usage in section 9. The other rows are patterns.

| probe | reads | interval | output | what it found |
|---|---|---|---|---|
| 1-s node probe (`node_probe1s`) | `/sys/class/infiniband/<nic>/ports/1/hw_counters/` `tx_rdma_ucast_bytes`, `rx_rdma_ucast_bytes`, `tx_rdma_retx_pkts`, `tx_rdma_ack_timeout`; `/proc/stat` per core; `rocm-smi` use/power (10 s); `top -H` threads > 30 %; VRAM / `docker stats` | 1 s (NIC), 10 s (GPU) | per-rail GB/s series, per-core busy, hot threads | llr7r (the 41.7k stack's profiled replicate, ~133 s window): prefill-node tx sum mean 16.35 GB/s = 8.2 % of line rate, p90 33.45, max 65.90; retx / ack-timeout deltas 0; rails uneven (1.52x) -> more bandwidth not indicated. llr24 C96: decode GPUs 100 % busy, prefill 61-81 %, decode VRAM 286-288 of 288 GiB |
| host-thread census | `top -H` + `py-spy dump --native` of each scheduler | a few dumps per window | which threads burn CPU and where | decode DP controller 99.9 % CPU in a non-blocking zmq recv loop; a blocking-poll patch was neutral (llr52 47,402 vs C104 mean 48,204, single run) - a hot thread is not automatically on the critical path. Second-hand: a teammate found the decode TokenizerManager at 100 % CPU; `--tokenizer-worker-num 4` took C144 22,238 -> 25,269 (+13.6 %) |
| GPU telemetry sampler | clocks, power, throttle counters | 10 s | per-GPU clock / power / PPT-throttle share | decode GPUs not throttled (~760 W of 1400 W cap); prefill GPUs PPT-throttled 10-28 % of the time. The aiperf client ran with `--no-gpu-telemetry`, so a separate sampler was required |
| /metrics sampler + digest | SGLang `/metrics` of every DP rank of both legs (`num_queue_reqs`, `num_decode_transfer_queue_reqs`, `num_decode_prealloc_queue_reqs`, `token_usage`, `hicache_host_used_tokens`, ...) | 5 s | TSV `(ts, role, dp, metric, value)`; digest of per-DP token_usage max/p90, queue means, retractions, host-pool fill | feeds Little's-law residence |
| Little's-law residence | the sampler TSV + qps | per window | residence(stage) = mean over samples of (sum over DP of gauge) / qps | q1 stack (an earlier v0.5.21 same-node config) C44/C48/C52: prefill queue 2.0/3.6/5.2 s, KV send 4.5/6.5/8.2 s, decode running ~12-13 s flat -> prefill side limits. Validated by closure: decode #running / lambda matched e2e - TTFT within 0.1-0.2 s |

Adapting: NIC counter names are driver-specific (these are the `ionic` names) - list `hw_counters/` on the new NIC and
always use DELTAS (fault counters carry historical non-zero values). Gauge names change across SGLang versions; the
prefill `num_running_reqs` gauge can hold a stale last-batch snapshot, so prefill phases may over-sum. Decode gauges
refresh only on decode batches (0 during a `max_tokens=1` warm-up); failed scrapes must be recorded as error rows, not
zeros. The per-batch prefill `cache_hit_rate` gauge differs from the request-weighted AgentX hit rate.

## 3. Pattern: KV-transfer instrumentation at the send boundary (not shipped)

Node: `transfer-instrumentation` (inline in `handoff:tools`); findings in `handoff:sender-queue-shard` and
`handoff:dcp-pack-fix`. Rule: when the transfer STAGE is slow but the WIRE is idle, time the sender's sub-steps.

| instrument | how | output | what it found |
|---|---|---|---|
| Per-shard sender stats in the Mooncake connector (`conn.py`), env-gated `<P>_XFER_LOG=1` (`<P>` = your overlay prefix) | log-only class with a thread-safe dict per shard; hooks: enqueue in `add_transfer_request` (stamp), worker loop around `queue.get()` (idle time; queue wait = now - stamp), around `kv_chunk.wait_event.synchronize()` (GPU-event wait), around `engine.batch_transfer_sync` (calls, blocks, bytes, wall, slowest call). Logs one line per shard per 60 s and resets; default 0 = original path | per shard: enq, deq, wait mean/max, calls, blocks/call, GiB, GiB/s, wall max, sync, idle; aggregator per DP per 5-min window | the one-worker transfer shard (hashed-room sharding: +8.2 % under a DCP4 decode, kept; +7.5 % same-node with TPOT 13.3 -> 15.0 ms, not adopted; `handoff:sender-queue-shard`). Under PP4 prefill: DCP4 decode 12.8 GB/s while in transfer, 1.9 ms per call; DPA4 decode 23.5 ms per call at 14.2 GB/s |
| Sub-timers on the DCP pack path (wrappers on `_transfer_data`, `send_kvcache_dcp`, `try_pack_dcp_src`; pack split into index / launch / sync) | log-only wrappers | per-round pack vs RDMA aggregates | pack = 91 % of send time; an idle-GPU test of the same kernel took 0.66 ms, so the rest was queueing -> fix 77.6 -> 0.6 ms/pack, 19,997 -> 24,753 (+23.8 %) (`handoff:dcp-pack-fix`) |
| `LD_PRELOAD` shim on the HIP copy API (`hipMemcpyAsync` >= 64 KiB, `hipEventRecord`, `hipEventSynchronize`) | interposer library on the prefill leg only | one line per batch: wall, enqueue, sync, gpu_span, gpu_sum, streams | same-node HIP transport: clean batches wall/GPU-span 1.00, 4.89 GiB/s per copy (`handoff:same-node-hip-ipc`). Shim run 21,280, inside the baseline band |
| py-spy dumps of sender threads + NIC counters at t0/t1 | 5 dumps per prefill scheduler over ~120 s, both nodes | thread states, per-rail bytes, retx | transfer workers at ~100 % CPU spinning in `getBatchTransferStatus` (waiting, not work) while host CPUs were 4-19 % busy and rails ran 2.5-3.9 GB/s of ~38 GB/s capable |

Why it was needed: Mooncake has no per-transfer timing log (`MC_TE_METRIC=1` needs a metrics-enabled build and gives
only per-engine interval throughput; trace logging shows routes without timing).

Traps: the copy shim timed at most 1024 copies per batch; 14,664 of 40,641 batches overflowed, and whole-run figures
(wall/span 1.46, 6.35 GiB/s) had to be recomputed on clean batches (1.00, 4.89) - flag truncated records before
computing ratios and raise the caps. Per-minute aggregation averages bursts away. These are overlay patches of the
engine file: check after an engine upgrade that the hooked functions still exist (`kernel-overlay-tool` traps apply).

Adapting: instrument the same four points of whatever connector the new engine uses (enqueue, dequeue, pre-transfer
GPU-event wait, transfer call); add sub-timers inside any pack/gather kernel the connector launches.

## 4. Pattern: RDMA preflight and RCA (not shipped)

Node: `rdma-preflight-tools` (inline in `handoff:tools`); verifies `handoff:rail-pinning`; procedure in
`handoff:node-preflight`.

| tool | what it does | measured | notes |
|---|---|---|---|
| rail-id-from-GID | rail id = 2nd hextet of `/sys/class/infiniband/<dev>/ports/1/gids/1`; NUMA from `/sys/bus/pci/devices/<bdf>/numa_node` and `rocm-smi --showtoponuma` (agree both ways) | on the surveyed nodes rail order != device index order; GPU n <-> NIC n NUMA-local | rail identity is a fabric property, not the device index |
| pinned-NIC probe | the preflight's exact launch plus both ends pinned to one HCA (`MC_GID_INDEX=1`), Mooncake WRITE, byte-verified | pinned 41.1 GB/s NUMA-local, ~31 GB/s cross-NUMA; an earlier fleet survey ceiling 48.7 GB/s (97 % line rate, 2 QPs, 1 MiB) | separates engine auto-selection divergence from broken rails |
| per-rail GPU-to-GPU probe | for each rail k: both ends pinned to rail k, every GPU reaches the peer | local NUMA 38.3-38.6 GB/s, cross-NUMA 27.5-29.6; CPU-DRAM RDMA 8.3-11.8; TCP 0.09 | NUMA locality changes bandwidth ~25 % |
| byte-verified GPU-memory transfer, both directions, every matched rail | write GPU memory across rails and verify bytes | 8/8 directed transfers PASS at 40.11-42.44 GB/s | host-memory perftest is not proof of GPU DMA; registration success is not a health test |
| full cross-rank matrix | P rank i -> D rank j for all i, j, also under concurrency (fan-in) | second-hand: the stock preflight passed the same gpu_id to both ends, i.e. 8 diagonal paths, none of the 56 off-diagonal pairs cross-rank routing uses | required whenever routing allows i != j (e.g. DCP decode: each prefill rank sends to all decode ranks) |
| HCA counter capture + classifiers (second-hand, a teammate's RCA kit) | 1-10 s counter capture, NIC rx loss = MAC unicast frames - RDMA-accepted packets, per-rail packet conservation, ACK-timeout event classes (no-retransmit / pure-duplicate / with-loss), 22 certify gates incl. 64-pair byte-verify and zero CQE errors | - | always deltas |

Method rule (first cross-node bring-up, 2026-09-18): a symmetric, cleanly grouped failure (GPUs 4-7 failing both directions) was about to be
reported as broken rails; the cheap contradiction - CPU-DRAM RDMA over the same NICs passed - plus a pinned probe showed
a configuration default. Look for such a contradiction before blaming hardware.

Adapting: replace NIC names, GID index and counter names; keep (1) rail map from the fabric, (2) byte-verified GPU
memory per rail, both directions, (3) the full i x j matrix if routing is not diagonal, (4) a probe that reproduces
the engine's exact transport choice.

## 5. Pattern: engine-internal decode bench and kernel / shape tables (not shipped)

Node: `decode-bench-tools` (inline in `handoff:tools`); serves `kernel-ab-protocol`, `kernel-profiling-graphs`.

| tool | what | output | evidence |
|---|---|---|---|
| internal decode bench | drives `TpModelWorker` + the EAGLE worker directly with its own TP ranks: real weights, routing, EAGLE steps and graph capture/replay; synthetic KV prefix and simulated acceptance; recorded knobs `--input-len-spec` (uniform / bimodal / normal / list), `--profile` (torch-profiler window, per-stage device timers, capture inventory), `--dry-run`, plus an opt-in shape recorder; batch size and graph on/off are set per data point (exact flag names not in the evidence) | step ms per (batch, context); profiler window; per-stage device timers | ~6 min per data point vs a full server bring-up. Porting it to the serving image needed three fixes (config initialisers, startup weight-load overlap flag, decode-graph eligibility) - expect similar churn per engine version |
| server-level decodebench | cached prompts, waves of N requests, median step ms at running == N, two pairs with GPU halves swapped | step ms per N | a 300-600 s smoke showed +12 % (19,542 vs 17,409) that vanished on swapped halves (16,914 vs 16,960); a smoke said custom AR ON was worse (17,102 vs 20,948), the decodebench showed it faster (-3.5..-3.9 ms/step, `dcp-step-levers`) |
| kernel -> op -> shape tables per spec phase | join each device kernel to its launching op and input dims (grid, calls/iter, us/iter), attributed to TARGET_VERIFY / draft DECODE / DRAFT_EXTEND / glue via host `record_function` annotations | Markdown tables per phase | graph-ON traces lose the launching op and grid; join the graph-ON ranking with graph-OFF (eager twin, same bs) shapes |
| module shape recorder | every module call per forward mode with input/kwarg/output tensors, call count and layer set, captured at a chosen verify iteration (`--shape-capture-step`) | per-mode module census | exposed which layers carry the indexer, which reuse top-k, dense vs MoE layers - input for a kernel workset |
| eager-collective counter | count NCCL/RCCL INFO collective lines AFTER the server reports ready | count per rank | silent graph fallback: ~17.8k eager collectives per rank with `index_share_for_mtp_iteration=true` vs 0 with false (`handoff:index-share-for-mtp`) |

Traps: a fixed-batch bench measures steady-state step cost, not serving (no scheduler, no arrivals); never profile
beside another job; a profiled run is not a score.

## 6. Pattern: drop-in kernel overlay via sitecustomize (not shipped)

Node: `kernel-overlay-tool` (inline in `handoff:tools`); used by `kf-decode-overlay`; delivery rules in
`handoff:runtime-patch-delivery`.

Mechanism (code read of the overlay): an overlay directory (`sitecustomize.py` + a kernel package) is mounted
read-only into the DECODE container only and put first on `PYTHONPATH`; `sitecustomize.py` chains the distribution's
own sitecustomize and imports the package only if a per-kernel switch (`<P>_KF_SPARSE`, `<P>_KF_INDEXER`, `<P>_KF_MOE`
...) is 1. A post-import hook patches the target call sites (sparse-MLA forward, paged MQA logits, top-k transform, MoE
runner). Each patch: checks validated shapes (e.g. sparse rows <= 512, indexer rows <= 128) and otherwise calls the
original; the first eligible eager call also runs the original and logs the SNR; any exception disables that kernel
and falls back; callers one level up record the forward mode so only TARGET_VERIFY rows take the new kernel; every
decision logs `[<p>-kf] ... rows=N -> KF|orig`.

| check before / after a run | why (evidence) |
|---|---|
| target module / function exists in THIS image | a fused-indexer switch was a silent no-op because the image kept the class under an older module path; the run (43,497) was just a replicate of its reference (43,716). Fix: alias the old path + double-patch guard |
| per-rank `installed: [...]` and per-shape `-> KF` lines in the decode log, no `RAISED` | absence of the line = the run measured nothing |
| forward-mode gate | a non-verify call (rows=82) into a verify-only kernel faulted the GPU |
| engine knob that routes around the hooked op | `SGLANG_OPT_USE_TOPK_V2` silently routed top-k away from the overlay; `=false` let it engage (+1.8 %, 41,679) |
| mount absent on the prefill leg; mount list merged | the harness allowed one decode mount list; a mount list without a trailing newline silently drops its last row |

Result of the pattern (not of the tool): +8.0 % (37,743 -> 40,777, decode step p50 70.1 -> 55.3 ms) on the reproduced
4+4 kit; e2e correctness of the overlay was not run.

Adapting: list the new model's hot ops from section 5's tables, hook only those entry points, gate on (shape x forward
mode x layout), keep the self-check and fail-safe, and A/B per `kernel-ab-protocol`.

## 7. Run automation (shipped: `run_llr.sh`, `queue_runs.sh`, `site.env.example`; the rest is pattern)

Node: `run-automation` (inline in `handoff:tools`); harness traps in `handoff:shell-harness-traps`. The shipped
`run_llr.sh` implements the one-point wrapper below on top of a borrowed PD kit (`${KIT_DIR}/engine/up.sh` and
`engine/agentx/agentx.sh`); `queue_runs.sh` implements the run queue + stop file but does NOT freeze (copy) the site
file at queue time - copy it yourself (the llr34 lesson below). Dryrun + token diff, the role hooks inside the kit and
the bench validator are not shipped.

| component | behavior | lesson / evidence |
|---|---|---|
| one-point run wrapper | wait until both nodes run no containers -> remove only OUR exited containers (name-prefix guarded, no volume removal) -> disk check -> up -> bench -> save `docker logs` of every one of OUR containers (name prefix) -> stop -> rsync compact results (no file > 300 MB) from node-local disk -> print a done marker | idempotent; logs saved before stop; other scripts wait on the marker |
| one env file per run | header names "reference + ONE change" | trust the rendered dryrun, not the header (a header once described the previous round) |
| dryrun + token diff | render the full docker/engine argv/env of both legs without starting anything; diff token by token against the reference dryrun; launch only when the diff equals the intended delta | caught inherited or dropped settings; a recipe knob in an env variable the launcher never read had 0 matches in the "proven" run's log |
| role-scoped hatches | `PREFILL_/DECODE_EXTRA_ARGS`, `*_EXTRA_ENV` (validated `NAME=value`), `*_MOUNTS`; empty = unchanged | made per-leg bisects config changes (found `--disable-custom-all-reduce` in a bisect) |
| hooks on a borrowed kit | back up the kit files, assert-unique string replacement, `bash -n`; empty hook value = kit unchanged | the reference kit stays reproducible |
| run queue + stop file | launches the next queued env within 30 s of the done marker; a stop file halts before the next launch | nodes once sat idle ~2.5 h after a crash; editing a queued env after launch ran the old content (llr34) -> freeze (copy) the env at queue time, record the real parent from what ran |
| bench validator | before measuring: router workers == topology; per-instance tp/ep/dp/dpa/hicache/mtp/max_running/graph bs/backends; KV backend; simulated-acceptance env; identical settings per role; aborts on orphan client processes; writes the runtime env into the result | a knob in a recipe may never reach the process (`live-config-verification`) |
| preemptible clusters (second-hand) | ssh shim to `srun --overlap`; a guard step that removes the experiment containers on SIGTERM; campaign resumes the plan at each requeue; 2-min patrol | allocations lasted 31-62 min with 9 preemptions in two days -> windows cut to 1800 s (`handoff:cluster-preemption`) |

## 8. Unattended run supervision (shipped: `guard_llr.sh`; the rest is pattern)

Node: `run-supervision` (inline in `handoff:tools`). `guard_llr.sh` is the first row (v2, armed after the profiling
phase starts); `queue_runs.sh` starts it next to each queued run.

| guard | trigger | evidence |
|---|---|---|
| progress guard on the node | armed only after the client logs its profiling phase start; every 60 s: no `Decode batch` line in the last 300 s, or `HSA_STATUS_ERROR` / `Memory access fault` / `Fatal Python error` in the last 90 s -> stop only our bench client | v1 armed at start and killed a healthy run in warm-up (decode logs no batch lines for ~19 min of warm-up); patrols grepping the last 5000 lines missed a dead decode for ~55 min (llr8); the guard later caught llr17 within 1 min |
| liveness, not HTTP | a dead or wedged scheduler still answers `/metrics` 200 with frozen gauges; `/health` timed out | check progress counters (tokens in/out, completed requests), not an endpoint answering |
| remote guard inside the job (second-hand) | engine fatal strings or 15 min without completed requests -> stop client, save `/metrics`, tear down | a local reminder failed to wake the agent overnight (~9 h idle); in-job guard: ~2 min |
| counter-based hang watch (second-hand) | requests present but `realtime_tokens_total` / `kv_transfer_latency_ms_count` flat for 10 min -> auto py-spy + rocgdb (HSA queue pointers, active dispatches, all stacks) | rocgdb attaches in ~5 s; HSA runtime has no symbols (addresses only) |
| warm-up stack watcher | warm-up not finished within 300 s -> py-spy dumps of all python processes of the leg | found an aiter JIT-lock deadlock |
| one-shot py-spy for a silent stall | scheduler stopped batching with no error | main thread in a zmq send under the KV-events emitter; also tells cold Triton JIT from a hang |

## 9. What is in `tools/` (shipped files)

Python scripts: Python 3 stdlib, `python3 -I`, read-only on run directories. Shell scripts: bash; the probes are
read-only, `run_llr.sh` / `queue_runs.sh` / `guard_llr.sh` start, stop and remove containers (only exited ones with
the `${CTR}-` name prefix; never volumes). Logic unchanged from the campaign pack-ups (only paths, host names,
container / log-name prefixes and NIC lists were desensitized into variables; each file's header names its origin
and what was changed).

| file | usage | purpose | port before use |
|---|---|---|---|
| `llsum.py` | `llsum.py ${RUN_DIR}` | one summary row per run (calls `hist.py` next to it) | result JSON key names of your client version |
| `hist.py` | `hist.py <label> <server_metrics_export.csv>` | per role/metric/stage n, avg, p50, p90 of SGLang histograms | prefill port fallback (29101) when the CSV lacks `engine_type` |
| `bneck.py` | `bneck.py ${RUN_DIR} [skip_min] [tail_min]` | steady-window per-rank decode + PP0 prefill readout | log files `${DECODE_LOG:-${RUN_DIR}/logs/${CTR}-decode.log}`, `${PREFILL_LOG:-${RUN_DIR}/logs/${CTR}-prefill0.log}` (`CTR` = container-name prefix); prefill tag `PP0`, decode tags `DP<r>` |
| `bneckw.py` | `bneckw.py ${RUN_DIR} '<start>' '<end>' ['<excl start>' '<excl end>']` (`YYYY-mm-dd HH:MM:SS`) | bneck over an explicit window minus an optional excluded sub-window (matched-load comparison of two runs; exclude a profiling perturbation) | as bneck |
| `qseries.py` | `qseries.py ${RUN_DIR} <HH:MM:SS> <HH:MM:SS> [bucket_min=5]` | queue counters per time bucket | exactly 4 decode DP ranks hard-coded; log names as bneck |
| `isl_series.py` | `isl_series.py <profile_export.jsonl> [bucket_min=10]` | workload drift (n, ISL mean/p90, OSL mean, ISL sum per bucket) | aiperf export schema |
| `jsonl_score.py` | `jsonl_score.py <profile_export.jsonl> [n_gpus=8]` | independent re-score | validate against an intact official score first |
| `argdiff.py` | `argdiff.py <logA> <logB> [labA labB]` | effective `server_args` diff of two logs of the same leg | env differences need a separate container-env diff |
| `extract_pd_stats.py` | `extract_pd_stats.py --prefill <log..> --decode <log..> [--rank DP0] [--label X] [--run-min 15] [--json out]` | five PD queue states (mean/median/p95/max), Mooncake throughput sum, transfer-error scan | `--rank` default `DP0` applies to both legs (PP prefill tags `PP<s>`, DCP decode `TP<t> EP<t>`: run per side); `--run-min` vs per-rank running; Mooncake lines need `MC_TE_METRIC=1` |
| `node_probe1s.sh` | `bash node_probe1s.sh <outprefix> [seconds=120]` on the node | `<out>.<host>.{rdma1s,cpu,gpu,topH,done}`: 1-s RDMA counters per NIC, per-core busy over the window, rocm-smi every 10 s, threads > 30 % | `RDMA_DEVS` (default = 8 `ionic_*` names) and the counter file names are vendor specific; compute deltas |
| `probe_mem.sh` | `CTR=... bash probe_mem.sh <outprefix> [seconds=180]` on the node | `<out>.<host>.{vram,dstats,memdone}` every 10 s + node_probe1s outputs | expects `node_probe1s.sh` next to it; `rocm-smi` flags |
| `run_llr.sh` + `site.env.example` | `WORK=... KIT_DIR=... bash run_llr.sh <site.env> <run-id>` on the prefill node | one benchmark point end to end; prints `agentx rc=` and `RUN_LLR_DONE` | kit entry points `${KIT_DIR}/engine/up.sh`, `engine/agentx/agentx.sh`, the kit's `${WORK_DIR}/current_run`; the site variables other than `CTR`/`IMAGE`/`WORK_DIR`/`DECODE_SSH`/`CONC` belong to the kit. It waits until NO container (anyone's) runs on either node |
| `queue_runs.sh` | `WORK=... KIT_DIR=... DECODE_SSH=... CTR=... bash queue_runs.sh <prev-tag> <tag>:<site> ...` | runs site files back to back, starts `guard_llr.sh` per run; `${WORK}/STOP_QUEUE` halts before the next launch | expects `run_llr.sh`, `guard_llr.sh` in `${WORK}`; reads the first `CONC=` of the site file; copy (freeze) site files before queueing |
| `guard_llr.sh` | `WORK=... DECODE_SSH=... CTR=... bash guard_llr.sh <tag>` on the prefill node | stops OUR client container if decode logs no `Decode batch` in 300 s or a fatal string in 90 s | profiling-start string of your client; decode status-line text; fatal strings of your runtime |

Not shipped here (documented in section 1, code in `handoff:analysis-toolkit` `items/code`): `decode_stats_dcp.py`,
`step_quantiles.py`, `agentx_context_load.py`. Patterns of sections 3-6 and the unshipped rows of 2, 7, 8 have no
code in this skill.

## 10. Minimum tool set before the first tuning run of a new model

1. Run wrapper with dryrun + token diff, role-scoped hatches, a done marker, and a bench validator (section 7;
   `run_llr.sh` / `queue_runs.sh` are a starting point, the dryrun diff and validator you build).
2. Progress guard armed after warm-up (section 8; `guard_llr.sh`).
3. RDMA preflight: rail map, byte-verified GPU transfer per rail both directions, full matrix if routing is not
   diagonal (section 4).
4. Per-run analysis (section 1), each parser validated once against a run with a known answer.
5. 1-s node probe (`node_probe1s.sh` / `probe_mem.sh`) + 5-s /metrics sampler on both legs during every scored run
   (section 2).
6. Build on demand: send-boundary instrumentation when the transfer stage is slow (section 3); internal decode bench
   and phase-split kernel tables when decode step time binds (section 5); the overlay pattern for kernel A/Bs
   (section 6).

Tools localize a stage; they do not establish a mechanism - that needs a code read or a one-variable experiment.
