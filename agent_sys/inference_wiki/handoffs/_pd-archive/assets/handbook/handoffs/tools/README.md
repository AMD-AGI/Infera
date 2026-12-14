# Tools (log-only analysis, probes, run automation, kernel and transfer instrumentation)

## Purpose

What this node is: the overview of the small scripts, probes and harness hooks that produced every measurement
of the GLM-5.2 PD-disaggregated AgentX campaign (20.7k -> 48.2k tok/s/chip) and kept two nodes running
experiments unattended. None of them is a throughput lever by itself; each one either (a) located the binding
stage before a lever was chosen, (b) made a lever possible to A/B (overlay, per-leg hooks), (c) proved a lever
engaged, or (d) stopped a broken run before it wasted node-hours.

Applies to: any PD-disaggregated deployment (SGLang-style scheduler, Mooncake-style RDMA KV transfer, a
closed-loop benchmark client). The patterns are engine- and model-agnostic; the concrete scripts read SGLang
scheduler lines, aiperf exports, ionic (AMD Pollara) NIC sysfs counters and ROCm/HIP APIs, so the regexes, counter
names and API names must be re-checked on a new stack.

Transferability: [agnostic] patterns; [specific] script internals (SGLang v0.5.21/0.5.22 log format, ionic
counters, HIP runtime, the teammate kit's launcher layout). Desensitize before reuse.

Takeaway for a new model: before the first tuning run, have these seven things ready, in this order:
1. an RDMA preflight that mirrors the engine's own transport choice (pinned NIC, byte-verified GPU memory, every
   rail, both directions, full cross-rank matrix);
2. a one-point run wrapper + role-scoped (prefill / decode) extra args / env / mounts hooks, so every experiment
   is a one-line config diff against a named reference;
3. a guard that arms after warm-up and stops the client when decode stops batching or logs a fatal, and a run
   queue with a stop file so the nodes never idle;
4. the per-run analysis toolkit (child `analysis-toolkit`) run on every run;
5. 1-s node probes (NIC counters per rail, per-core CPU, GPU use/power, hot threads) + a 5-s `/metrics` sampler;
6. log-only instrumentation at the KV-transfer send boundary, ready to mount when transfer looks slow;
7. an engine-internal decode bench and a mountable, self-checking kernel overlay for kernel work.
Each item below says what it found on GLM-5.2; four kept levers were found or made testable by them (+8.2 % and
+23.8 % found at the send boundary, +18.9 % A/B'd through the overlay, and the 16/16 rail fix found by the pinned
probe; see Result). The tools themselves add no throughput.

## Tree position

- Parent handoff: `root` - PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on
  MI355X, SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip).
- Child handoffs: `analysis-toolkit` - Per-run analysis toolkit (llsum, bneck, qseries, isl_series, jsonl_score,
  argdiff, extract_pd_stats).
- Sub-items covered inline (section "Sub-items"): `node-probes`, `transfer-instrumentation`,
  `rdma-preflight-tools`, `decode-bench-tools`, `kernel-overlay-tool`, `run-automation`, `run-supervision`.
- Cross-links (edges of the inline sub-items and the child, from the tree):
  - `node-probes`: `serves -> bottleneck-localization`
  - `transfer-instrumentation`: `found -> sender-queue-shard`, `found -> dcp-pack-fix`
  - `rdma-preflight-tools`: `verifies -> rail-pinning`
  - `decode-bench-tools`: `serves -> kernel-ab-protocol`
  - `kernel-overlay-tool`: `used-by -> kf-decode-overlay`
  - `analysis-toolkit` (child): `serves -> bottleneck-localization`, `serves -> judge-beyond-score`
  - The `tools` node itself has no edges of its own.
- Incoming edges (other nodes pointing here): `rail-pinning` `verified-by -> rdma-preflight-tools`;
  `node-preflight` `uses -> rdma-preflight-tools`; `sender-queue-shard` and `dcp-pack-fix`
  `found-by -> transfer-instrumentation`; `kf-decode-overlay` `uses -> kernel-overlay-tool`; `kernel-ab-protocol`
  `uses -> decode-bench-tools`.
- Related (not formal edges): `measurement-discipline` (noise band),
  `campaign-process` (ledger, queue discipline), `shell-harness-traps`, `runtime-patch-delivery`,
  `kernel-profiling-graphs`, `gpu-fault-localization`.

## How to run

`items/command` has the commands with placeholders; `items/code` has desensitized copies of the scripts.

Decision guide - which tool when (campaign order):

| when | question | tool (sub-item / child) | read | decision it feeds |
|---|---|---|---|---|
| before the first bring-up, after every node / fabric change | can every GPU reach its peer rank's GPU over the rail the engine will use? | pinned-NIC probe, byte-verified GPU-memory transfer per rail and direction, full i x j matrix (`rdma-preflight-tools`) | PASS count, GB/s per GPU vs NUMA locality | bring up, or fix NIC selection / launch config first |
| when a transfer failure looks like hardware | is it the NIC or the config? | a second path over the same NIC (CPU-DRAM RDMA, a pinned probe) | does the cheap contradicting path pass? | config fix vs hardware ticket |
| setting up the harness | can I change one knob on one leg without editing scripts? | role-scoped `PREFILL_/DECODE_EXTRA_ARGS / _EXTRA_ENV / _MOUNTS` hooks, config overlays, bench validator (`run-automation`) | a site/config file per run, header "reference + ONE change" | every A/B |
| every run | is the run alive in the scored phase? | guard armed at the profiling start, progress-based patrol, warm-up py-spy watcher (`run-supervision`) | `Decode batch` lines per 300 s, fatal strings, client progress counters | stop early and keep nodes busy |
| every run | did it get faster and which stage binds? | `analysis-toolkit` (child) | one summary row + per-rank queues + 10-min series | keep / reject; next lever |
| steady window of a run under suspicion | is the wire, a CPU thread or a GPU saturated? | 1-s node probes + `/metrics` sampler (`node-probes`) | NIC GB/s vs line rate, retx / ack-timeout deltas, per-core CPU, hot threads, GPU use / power / throttle | localize: network vs host CPU vs GPU |
| transfer stage slow but the wire idle | where in the sender is the time? | per-shard / per-call sender stats, LD_PRELOAD copy shim, py-spy of sender threads (`transfer-instrumentation`) | queue wait vs call wall vs pack time vs bytes; active workers per DP | sender fixes (queue shard, pack path) |
| kernel work | what does one decode step cost at a fixed (batch, context), and which ops / shapes? | engine-internal decode bench, per-phase kernel and module tables, eager-collective counter (`decode-bench-tools`) | ms/step, kernel -> op -> shape per spec phase | kernel candidates, graph fallback check |
| e2e kernel A/B | does the new kernel win e2e without an image rebuild? | decode-only sitecustomize overlay (`kernel-overlay-tool`) | per-rank `installed` line + per-shape decisions, then TPOT / step p50 / score | keep / reject the kernel |

Suggested procedure on a new model (adapt the order to what you already have):
0. Before any costly run or instrumentation build, do the cheap analysis in `## Open directions`: read the code
   path you are about to instrument (LSP / serena), search upstream issues / PRs, and read the logs, `/metrics`
   and probe output you already have. Spend GPU hours on an instrumented run only when it can tell named
   hypotheses apart (e.g. "wire-bound" vs "sender serialized" vs "GPU pack-bound").
1. Preflight the fabric (`items/command` step 1). Aim for byte-verified PASS on every GPU / rail / direction and on
   the cross-rank pairs the router can produce; a partial pass hid real failures before (correctness hazard).
2. Install the run wrapper, hooks, guard and queue (steps 2-3). A dry run of the reference config through the bench
   validator (live server args equal the declared config) catches most config slips cheaply.
3. Run the reference; run `analysis-toolkit` on it (step 4) and keep the outputs with the run.
4. Probe the steady window of the reference with the node probes and the `/metrics` sampler (step 5); write the
   bottleneck verdict (see `bottleneck-localization`).
5. When the transfer stage is implicated and the wire is well below line rate (here < ~50 %): mount the transfer
   instrumentation (step 6) - it is log-only and was measured inside the noise band.
6. For kernel work: decode bench first (step 7), then the overlay A/B on the full stack; an op-level speedup is a
   hypothesis until the e2e A/B confirms it.

Tool trust: prefer numbers from a tool that reproduced a known answer (a re-scorer reproducing an official score, a
probe agreeing with a second method, a shim whose truncation is handled), and compare an instrumented run with the
uninstrumented band before quoting it. These steps and the item checks are a minimum aid, not a gate; polishing
their trivia is wasted time. If several consecutive one-knob changes land inside the noise band, step back,
re-localize the binding stage with these tools and consider a structural option from `## Open directions`; keep some
budget for exploratory runs. GLM-5.2 findings below are priors, not rules.

## Result

Tools have no throughput delta of their own. The tables give (1) the child's headline, (2) what each inline tool
found on GLM-5.2 and the lever / decision it led to, with the measured effect of that lever as stated in the linked
handoff. Simulated MTP acceptance (`SGLANG_SIMULATE_ACC_LEN` 3.61 / 2.99) on every scored run: throughput only,
not correctness.

### Children (headline comparison)

| child | status | headline | validation / use |
|---|---|---|---|
| `analysis-toolkit` | method | none (tools) | `jsonl_score` reproduced the official scores of two intact runs exactly (43,043 and 42,659), then re-scored a run whose result JSON was lost to a disk-quota event (42,983); `decode_stats_dcp` reproduced another kit's parser exactly; bneck / qseries / isl_series gave the decode-bound verdict at C96 and the in-run ISL drift (2026-10-25/26) |

### What the inline tools found (and the lever each led to)

| # | tool (sub-item) | finding on GLM-5.2 | value | led to / effect (linked handoff) | date | evidence |
|---|---|---|---|---|---|---|
| 1 | pinned-NIC probe (`rdma-preflight-tools`) | GPUs 4-7 failing both directions looked like dead rails; CPU-DRAM RDMA over the same NICs passed and a probe with both ends pinned to one NIC passed | pinned: 41.1 GB/s NUMA-local, ~31 GB/s cross-NUMA (fleet ceiling 48.7 GB/s, 97 % of line rate) | per-GPU NIC pinning; `rail-pinning` headline: 8/16 -> 16/16 byte-verified | 2026-09-18 | experiment |
| 2 | byte-verified GPU-memory probe (`rdma-preflight-tools`) | pre-bring-up gate, matched rails, both directions | 8/8 directed PASS, 40.11-42.44 GB/s | gate before every PD bring-up | 2026-09-23 | experiment |
| 3 | per-rail cross-node probe (`rdma-preflight-tools`) | before the cross-node 1P1D runs | GPU-NIC same-NUMA 38.3-38.6 GB/s, cross-NUMA 27.5-29.6 GB/s, CPU-DRAM RDMA 8.3-11.8 GB/s, TCP 0.09 GB/s | rail i <-> rail i plan for the cross-node shape | 2026-10-21 | experiment |
| 4 | 1-s node probes (`node-probes`) on the reproduced 4+4 kit (llr7r = a profiled replicate of llr7, 41,679) | KV transfer not link-bound | prefill tx sum mean 16.35 / p90 33.45 / max 65.9 GB/s = 8.2 % of 4 x 400 Gb/s line rate; > 50 % in 0-0.8 % of samples; retx / ack-timeout deltas 0 | "more RDMA bandwidth / rail changes not indicated"; why KV transfer p50 / p90 was still 1.99 / 4.72 s (llr7) on an idle link was left unknown (a separate latency investigation) | 2026-10-24 | experiment |
| 5 | 1-s node probes + py-spy (`node-probes`) | decode host threads near 100 %: DP controller 99.9 % (in zmq error path in 2/3 samples, busy-poll is an inference), scheduler main threads 89-96 %, one native thread 98.7 % (~83 % system time, identity unknown) | thread CPU % | open: whether they delay GPU launches was not measured | 2026-10-24 | experiment |
| 6 | 1-s node probes at C96 (llr24 = then-best 44,432) | decode GPUs 100 %, VRAM 286-288 of 288 GiB; prefill GPUs 61-81 % | GPU use | decode-bound verdict with the child's bneck (see `bottleneck-localization`) | 2026-10-26 | experiment |
| 7 | GPU telemetry sampler (`node-probes`) | decode GPUs not throttled (PPT 0.01-0.39 %, ~760 W of 1400 W, sclk ~2384 MHz); prefill GPUs PPT-throttled 10-28 % of time at 500-1100 W | 10 s samples | throttling ruled out on decode; prefill throttle not the discriminator of a fresh vs warm gap | 2026-10-11 | experiment |
| 8a | per-shard sender log (`transfer-instrumentation`), same-node v0.5.21 kit with 1:1 DP-rank routing (g4xb5 = "dest" variant) | every prefill DP used ONE transfer shard (one active worker), busy mostly 50-100 %, queue wait mean up to 25.8 s; the mixed-key variant (g4xm4) had 4 shards / DP, wait mean 0.07-0.57 s (only ~30 min of its log survived a disk-quota event) | per-DP 5-min GiB/s 0.2-4.2 | same-node mixed-key A/B: +7.5 % (A2 21,262 -> 22,854) but TPOT 13.3 -> 15.0 ms, not adopted (see `sender-queue-shard`) | 2026-10-19 | experiment |
| 8b | py-spy probe of the prefill schedulers (`transfer-instrumentation`), cross-node DCP4 decode (dcpx6) | in each of 10 dumps exactly ONE transfer worker per prefill DP active, the other 3 idle in the queue get; NIC tx ~2.5 GB/s per rail. A re-probe of the `room % 4` attempt (dcpx7) still showed one worker per DP (a different one per DP): that key equals the DP rank, so the attempt did not test the hypothesis | active workers per DP | hashed room shard (dcpx7b); `sender-queue-shard` headline +8.2 % (dcpx6 19,691 -> 21,302, C56) kept | 2026-10-22 | experiment |
| 9 | send-boundary timers (`transfer-instrumentation`) | NIC tx 2.5-3.9 GB/s per rail, transfer workers ~100 % CPU spinning in `getBatchTransferStatus`, host CPUs 4-19 % busy; DCP pack = 91 % of send time, 77.6 ms per pack vs 0.66 ms kernel on an idle GPU | pack share 91 % | cached pack metadata + priority stream; `dcp-pack-fix` headline +23.8 % (19,997 -> 24,753, C56) | 2026-10-22 | experiment |
| 10 | per-call transfer stats after the fix (`transfer-instrumentation`) | PP4 prefill -> DCP4 decode (ppdc1): 45,252.9 GB in a 14,404 s window-sum, 3.14 GB/s, 12.8 GB/s while in transfer, 1.9 ms per call, pack 23 % of DCP send time (0.6 ms / pack); DPA4 decode (ppda1): 23.5 ms per call, 14.2 GB/s while in transfer | per-call ms | transfer no longer pack-bound; reading of the per-call numbers (inference): many small DCP sends vs fewer large DPA sends | 2026-10-23 | experiment |
| 11 | hipMemcpyAsync LD_PRELOAD shim (`transfer-instrumentation`), same-node HIP-IPC transfer | on clean (non-OVERFLOW) batches > 1 GB, call wall / GPU span median 1.00 (p90 1.25), per-copy GPU rate median 4.89 GiB/s; the first whole-run figures (1.46, 6.35 GiB/s) were wrong because 14,664 of 40,641 batches overflowed the 1024-copy cap | wall = copy execution on the GPU | same-node transfer is slow inside the copies; why the copies run at ~4.9 GiB/s not measured (see `same-node-hip-ipc`) | 2026-10-21/22 | experiment |
| 12 | Mooncake registration census mount (`transfer-instrumentation`) | per-region base-address check of all KV / aux / state registrations on both legs | interior = 0 (n = 166 per prefill rank) | the suspected interior-registration bug was not triggered by this config | 2026-10-10 | experiment + code-read |
| 13 | eager-collective counter (`decode-bench-tools`) | with `index_share_for_mtp_iteration=true` decode fell back to eager DP-padded draft/verify silently | ~17.8k eager NCCL lines per rank vs 0 with the flag false | graph fallback detected; see `index-share-for-mtp` | 2026-10-10 | experiment |
| 14 | engine-internal decode bench (`decode-bench-tools`) | ~6 min per (batch, context) point vs a full server bring-up; smoke: bs 16, ISL 110,000, 4 eager verify iterations, 124.5 output tok/s, realized accept 4.0 vs requested 3.61 | smoke only | exact op shapes; workset of 13 definitions / 80 workloads covering ~73 % of kernel time at bs 4 (not validated) | 2026-10-08/15 | experiment |
| 15 | sitecustomize kernel overlay (`kernel-overlay-tool`) | decode-only kernels A/B'd without an image rebuild | per-rank engagement lines | `kf-decode-overlay` headline +18.9 % (34,288 -> 40,780, C80); later a renamed target module made one overlay kernel a silent no-op (0 decision lines) until aliased | 2026-10-23/27 | experiment |
| 16 | guard (`run-supervision`) | a run whose client kept going ~55 min against a dead decode (llr8, patrol grepped only the last 5000 lines); guard v1 armed at start killed a healthy run in warm-up (decode logs no batch lines for ~19 min) | node time lost ~55 min | guard v2 (armed at profiling start) stopped a crashed run (llr17) within ~1 min | 2026-10-24 | experiment |
| 17 | run queue + stop file (`run-automation`) | nodes idle ~2.5 h after a crash while waiting for a prompt (llr25) | idle ~2.5 h | rule adopted: queue + stop file + periodic analyzer that appends the next run | 2026-10-26 | experiment (incident) / inference (rule) |
| 18 | remote guard in the job (teammate, `run-supervision`) | a local reminder failed to wake the agent overnight | idle after crash ~9 h -> ~2 min | supervision belongs in the remote job | 2026-10-23 | second-hand |

Run labels: `llr<N>` = runs on the reproduced teammate 4+4 kit (PP4 prefill -> DPA4 decode, C80-C104); `dcpx<N>`
/ `ppdc<N>` / `ppda<N>` = cross-node rounds with a DCP4 decode, PP4 prefill + DCP4 decode, PP4 prefill + DPA4
decode (2026-10-22/23); `g4h1` = a same-node v0.5.21 run with the copy shim.

Noise band: on the best stack +-1 % around a 3-run mean at C104 (see `measurement-discipline`). Instrumented runs:
the copy-shim run scored 21,280 (A2), inside its baseline band; the transfer stats lines were mounted together with
another change in dcpx8c (not separable, see `dcp-pack-fix`). Probe captures are short (about 120-133 s, 3-12
py-spy dumps); every row is n = 1 capture unless stated.

## Environment

See `items/env/environment.md`. Two 8x AMD MI355X nodes (<prefill-node>, <decode-node>), 8 isolated 400 Gb/s
RoCE v2 rails per node (ionic NICs), ROCm; ${IMAGE} = SGLang v0.5.21- and v0.5.22-based ROCm images + local
patches (one leg of the DCP rounds used the SGLang overlay commit 93034eba91); Mooncake transfer engine (RDMA
cross-node, HIP transport same-node); InferenceX AgentX client on aiperf. Tools: bash, python3 stdlib, py-spy,
rocm-smi, rocgdb (teammate's hang capture), sysfs NIC counters; no extra packages on the nodes.

## Watch out

- A tool you did not validate measures nothing: the copy shim's 1024-copy cap silently biased the first whole-run
  ratios (1.46 / 6.35 GiB/s, superseded by 1.00 / 4.89 on clean batches); a progress grep went blind once counts
  crossed 1,000 (thousands separators) and in phases that print no progress line.
- A preflight that does not mirror the engine's transport choice reports false failures (auto HCA choice,
  missing GPUDirect provider library mount -> empty `dev`) or false passes (diagonal-only i -> i pairs, 16
  bidirectional paths, none of the 56 off-diagonal pairs cross-rank routing uses - second-hand). Mirror the
  container layout too: one container per GPU pair produced false `hipIpcGetMemHandle` failures (second-hand).
- NIC hardware counters are cumulative and may hold historical non-zero fault values: always diff t0 / t1.
- Liveness: a dead or wedged scheduler can still answer `/metrics` (200) with frozen counters; an on-disk log
  follower can die silently (a watcher reported 0 faults from a dead file for ~90 min); a two-sample check 10 min
  apart called a slow drain (~8 req/min) a hang. Check progress counters on the primary source, sampled faster.
- Arm watchdogs after warm-up (AgentX warm-up requests are max_tokens=1: no `Decode batch` lines for ~19 min).
- Instrument the implementation that is actually live: a host-restore timing patch went into the radix-cache
  class the run did not use (second-hand); a kernel overlay target path absent from the image was a silent no-op.
  Grep for a positive per-rank `installed` / `patched` line every run.
- A non-verify call routed into a verify-only overlay kernel faulted the GPU: gate overlays on forward mode as well
  as shape.
- The decode bench sizes KV uniform-max for mixed-ISL batches (no capacity headroom from short requests) and
  measures steady state at fixed batch / context with synthetic KV and simulated acceptance. Short e2e smokes are not
  scores (second-hand, another session's kit: a +12 % smoke, 19,542 vs 17,409, vanished when the two GPU halves were
  swapped, 16,914 vs 16,960; that kit's decodebench A/B swaps the halves for this reason).
- The transfer workers spin a full core each while waiting (`getBatchTransferStatus`): budget host cores for them.
- Probes are read-only but profiling is not: a profiled replicate scored below its unprofiled run; never quote a
  profiled run as a score. Stack dumps (`py-spy`) are safe during scored benches; quoting through ssh broke one
  probe.
- Automation traps (second-hand, preemptible-cluster campaign): transitional scheduler states read as "job left",
  a failed prepare step idled 2 nodes for ~7 h, steps without `--gres=gpu:8` see no GPUs, `set -euo pipefail` +
  a non-matching `grep` exits silently, `pkill -f` matched its own shell.
- A "resume" after a killed client is a new full run on a warm service; never merge its window or percentiles with
  the killed one (second-hand).
- Scripts in `items/code` are desensitized copies; container names, paths and the NIC device list must be adapted.
  The run wrapper removes only our own exited containers by name prefix and never with `-v`; keep that guard.

## Open directions

- **Not measured / not isolated on GLM-5.2.** Whether the ~100 % decode host threads (DP controller, one native
  thread of unknown identity) delay GPU launches (row 5); why KV transfer p50 / p90 was 1.99 / 4.72 s on an idle link
  (row 4); why same-node HIP copies run ~4.9 GiB/s, SDMA vs blit and contention with HiCache / offloader copies (row
  11); the transfer stats mount was confounded with another change in dcpx8c; the kernel workset is unvalidated (bs
  8-14 not timed); decode-bench TPOT for mixed-ISL batches (uniform-max KV) is open. Probe rows are n = 1 captures.
- **Where the GLM-5.2 tool choices could flip (inference).** With the wire near line rate, the send-boundary method
  (rows 8-10) is the wrong first tool - look at rails / bandwidth instead. A transfer library with its own
  per-transfer timing makes the conn.py patch unnecessary. Fewer host cores make the spinning transfer workers
  (`getBatchTransferStatus`) a real cost. Other NICs / runtimes need new counter names, shim APIs and overlay paths.
- **If a lever these tools found stalls:** re-localize (`bottleneck-localization`) and consider a structural option:
  decode layout (`decode-dpa-vs-dcp`), P:D ratio / instances (`shape-pd-ratio-instances`), prefill parallelism
  (`prefill-pp4-tp1`), node shape (`shape-same-vs-cross-node`), async CPU KV tier (`async-cpu-tier`), decode prefix
  reuse (`context-resend-decode-radix`).
- **Cheap analysis before a GPU run.** Code (LSP / serena): the Mooncake connector `add_transfer_request`, the
  transfer worker loop (`queue.get()`, `kv_chunk.wait_event.synchronize()`, `engine.batch_transfer_sync`), the
  router's DP-rank assignment (DP rank = `room % dp_size`; inference: reading it first would have saved the dcpx7 run),
  Mooncake `HipTransport::submitTransfer`; the overlay target module in the actual image. Upstream: search Mooncake /
  SGLang issues and PRs for transfer timing, registration and renamed modules (GLM-5.2 examples: Mooncake PR #4340
  interior registration; SGLang commit 693d333 renamed the fused-indexer module). Data you already have: NIC tx vs
  line rate and retx deltas, active workers across py-spy dumps, eager-collective line count, per-rank `installed`
  lines. Decisive vs unnecessary: wire > ~50 % of line rate -> sender instrumentation unnecessary; one active worker
  per DP -> a shard-key A/B is decisive; a sub-step share far above its isolated cost (pack 91 %, 77.6 vs 0.66 ms)
  -> fix that step; 0 engagement lines -> the A/B would measure nothing.

## Sub-items

### node-probes - 1-s node probes and /metrics sampler
[agnostic] Edge: `serves -> bottleneck-localization`.
- `node_probe1s.sh <out> <s>` (items/code): per second, `tx/rx_rdma_ucast_bytes`, `tx_rdma_retx_pkts`,
  `tx_rdma_ack_timeout` of `ionic_0..7` from `/sys/class/infiniband/<dev>/ports/1/hw_counters`; per-core busy from
  `/proc/stat` over the window; `rocm-smi --showuse --showpower` every 10 s; `top -H` threads > 30 %. Companion
  probes added VRAM and `docker stats`. `rdmactr.sh` snapshots 11 counters incl. out-of-sequence, duplicate
  requests, retry-exceeded, ECN/CNP.
- `/metrics` sampler (5 s, both legs, all DP ranks) -> TSV `ts role dp metric value`; digest per DP: token_usage
  max / p90, queue / transfer / prealloc / inflight queues, retractions, HiCache host-used fraction; `pdbal.py`
  averages chosen gauges per role / DP over a window. Pitfalls: decode gauges stay 0 during warm-up (they refresh
  only on decode batches); failed scrapes appear as `_error` rows; append mode merged two benches into one file -
  give each bench its own file; `grep -ci retract` on logs matched ~23k non-retraction lines - use the
  `num_retracted_reqs` gauge; the per-batch prefill `cache_hit_rate` gauge differs from the request-weighted
  benchmark hit rate.
- GPU telemetry: the benchmark client ran with GPU telemetry disabled, so a separate 10-s sampler of clocks /
  power / throttle accumulators was added (Result row 7).
- Findings: Result rows 4-7. Also (second-hand, a teammate's 3P1D run): the decode's single-process tokenizer
  manager was at 100 % CPU and `--tokenizer-worker-num 4` gave 22,238 -> 25,269 (+13.6 %) at C144; this campaign
  then ran decode tokenizer / detokenizer 4 / 4 by rule.
- Lesson: sample faster than the phenomenon; a slow process and a stopped one look identical at a 10-min interval.

### transfer-instrumentation - KV transfer instrumentation at the send boundary
[agnostic method, SGLang / ROCm tools] Edges: `found -> sender-queue-shard`, `found -> dcp-pack-fix`.
Method: when the transfer stage is slow but the NIC counters show the wire mostly idle, time each sub-step of the
sender and compare with the isolated cost of that step.
- Per-shard sender stats in the Mooncake connector (env `XFER_LOG=1` in our patch, prefixed with an author tag;
  default 0 = original code path). Four timing points: enqueue in `add_transfer_request` (stamp), worker loop
  around `queue.get()` (idle time; queue wait = dequeue - enqueue stamp), around `kv_chunk.wait_event.synchronize()`
  (GPU-event wait, last-chunk split), around `engine.batch_transfer_sync` (calls, blocks, bytes, wall, slowest
  call with its session). One line per shard per 60 s; busy = span - idle. Mooncake itself had no per-transfer
  timing (`MC_TE_METRIC=1` needs a metrics build and gives per-engine interval throughput only; `MC_LOG_LEVEL=TRACE`
  logs routes without timing). With `MC_TE_METRIC=1`, throughput lines are per transfer thread: SUM all threads in
  the same 5-s window (not max); error strings to scan: `Outstanding work requests`, `Failed to poll completion`,
  `Slice timeout detected`, `ASIO exception`, `Process failed for slice`.
- Per-call stats with DCP pack sub-timers (`[<tag>-xfer]` lines, env `XFER_STATS=1` in our patch): window, calls,
  blocks, bytes, transfer time, DCP send calls / time, pack calls / time (index / launch / sync); aggregated by
  `xsum.py` (Result rows 9-10).
- `hipxfer_trace.c` LD_PRELOAD shim (prefill only): splits host enqueue / gap / sync wait / GPU span / per-copy GPU
  time of the HIP transport per batch without rebuilding Mooncake (Result row 11). Raise `MAXC` (1024) and `MAXS`
  (16) before use.
- py-spy dumps of the sender processes during the scored window (`xferprobe.sh`): counting active threads across
  5-12 dumps exposed the single active transfer worker, and later 4 transfer workers per rank at ~100 % CPU spinning
  in `getBatchTransferStatus` inside `batch_transfer_sync` (waiting, not working) while per-CPU busy was 4-19 %.
- Registration census mount: per-region `hipMemGetAddressRange` check of every Mooncake registration (Result row
  12) - a cheap runtime census of a latent transport assumption beats reasoning from code.
- Other log-only diagnostic patches of the inventory: DSA seed guard (0 bad entries in ~1.24 M rows: ruled a
  suspect out), DSA indexer top-k input guard (found the bad k-only calls), decode allocator-state log per decode
  batch line, decode bench port + shape capture.
- py-spy also catches a fix that did not test its hypothesis: after a `room % 4` shard key, the dumps still showed one
  active worker per DP (a different one per DP), because the router already assigns DP rank = room % dp_size
  (Result row 8b; code read in `sender-queue-shard`).
- Lesson: instrument the caller of a transfer library at enqueue / dequeue / pre-transfer wait / transfer call so
  queueing, GPU wait and wire time are separable before changing any transfer knob.

### rdma-preflight-tools - RDMA preflight and RCA tools
[agnostic method, ionic tools] Edge: `verifies -> rail-pinning`.
- Pinned-NIC probe: the platform preflight run in the exact container setup of the engine, with both ends pinned
  to one HCA (`INFERA_PREFLIGHT_RDMA_DEVICE=<ionic_dev>`, `INFERA_PREFLIGHT_MOONCAKE_OPCODE=write`,
  `MC_GID_INDEX=1`), byte-verified WRITE. Distinguishes auto-selection divergence from broken rails.
- Byte-verified GPU-memory transfer on every matched rail, both directions (built on the platform's Mooncake perf
  helpers; per-GPU `RDMA_DEVICE` JSON, `MC_GID_INDEX=1`, host `libionic.so` bind-mounted): host-memory perftest is
  not proof of GPU DMA; allocation / registration success is not a health test.
- Per-rail cross-node probe: `rail_probe <ionic_k> <prefill-node> <decode-node>` for k = 0..3 with
  `MC_TE_FILTERS=ionic_0..3` (Result row 3); NUMA crossing costs ~25 %.
- Preflight harness gotchas: the stock preflight script sources no config, mounts the GPUDirect provider library
  only when `HOST_RDMA_LIB` is exported (otherwise every GPU transfer fails with an empty `dev`), enumerates all 8
  GPUs and ignores per-GPU JSON maps. With the library mounted, the stock (auto-HCA) run gave CPU-memory RDMA
  7.28 / 7.25 GB/s and GPU auto mode ~45 GB/s on GPUs 0-3 while GPUs 4-7 failed: the signature later resolved by
  pinning (Result row 1).
- Rail identity: rail id = 2nd hextet of `/sys/class/infiniband/<dev>/ports/1/gids/1` (e.g. `fc01:0800:...` ->
  rail 08); NUMA from `/sys/bus/pci/devices/<bdf>/numa_node` and `rocm-smi --showtoponuma` (both agreed). On these
  nodes ionic_n is NUMA-local to GPU n, but the rail numbers are NOT in device order (ionic_0 -> rail 08, ionic_6 ->
  rail 01).
- Full matrix: the platform preflight passed the same GPU id to initiator and target (8 diagonal paths); a
  teammate's RCA added a pair matrix and a concurrent matrix with fan-in (`--fan-in K`), HCA counter capture at
  1-10 s, a rail-conservation check, an ACK-timeout event classifier (no-retransmit / pure duplicate / with loss)
  and a 22-gate certify script (64-pair byte verify, zero CQE errors, zero failed sessions) (second-hand).
- Bring-up ritual between retries (method): kill processes / containers, wait for GPU memory to return to the idle
  baseline, fresh containers, a minimal cross-node transfer test, then the experiment; stale state looks like a
  regression of your last change.
- Lesson: before naming hardware, look for a cheap contradicting observation over the same component.

### decode-bench-tools - Engine-internal decode bench and kernel/shape tables
[agnostic pattern] Edge: `serves -> kernel-ab-protocol`.
- Decode bench: drives the engine's TP model worker + EAGLE worker directly with real weights, real routing, real
  EAGLE steps and graph capture / replay as in the server, but synthetic KV prefix and simulated acceptance; ~6 min
  per point. Knobs: `--batch-size`, `--max-running-requests`, `--input-len` / `--input-len-spec`
  (uniform / bimodal / normal / list), `--accept-length 3.61 --accept-method match-expected`, `--profile`,
  `--shape-capture-step N`, `--disable-cuda-graph`. Porting it to a new image needed three fixes (no-arg config
  initialisers, a startup weight-load flag, the decode-graph eligibility check). Check the REALIZED acceptance in
  its result JSON (the 4-iteration smoke realized 4.0 for a requested 3.61).
- Kernel tables: each device kernel joined to its launching op and the op's input dims, grid, calls / iteration
  and us / iteration, attributed to a spec phase (target verify, draft decode x steps, draft extend, glue) from host
  annotations. Graph-ON traces lose the launching op and grid, so the graph-ON time ranking is joined with
  graph-OFF shapes at the same batch size.
- Module shape recorder: every module call per forward mode with inputs / outputs and the layer set (exposed which
  layers carry the DSA indexer, which reuse top-k, dense vs MoE layers).
- Workset export in FlashInfer-Trace format for kernel teams (13 definitions / 80 workloads; ~73 % of kernel time
  at bs 4; communication 13.7 % not exportable; not validated).
- Eager-collective counter: count NCCL / RCCL INFO collective lines after "The server is fired up"; non-zero means
  silent eager fallback (Result row 13).
- A/B protocol of another kit's decodebench (cached prompts, waves of N, median step ms at running == N, two pairs
  with GPU halves swapped) - see `kernel-ab-protocol`.

### kernel-overlay-tool - Drop-in kernel/patch overlay via sitecustomize import hooks
[agnostic pattern] Edge: `used-by -> kf-decode-overlay`. Skeleton: `items/code/overlay_sitecustomize_skeleton.py`.
- Overlay dir (a `sitecustomize.py` that chains the distribution's one + a package) mounted read-only into the
  DECODE container only, first on `PYTHONPATH`; per-kernel env switches (sparse MLA, indexer, MoE, DCP variants);
  a post-import hook patches four SGLang call sites. Each patch: validated-shape gate (e.g. sparse MLA rows <= 512,
  indexer rows <= 128 in the run's defaults), forward-mode gate (only target-verify rows; callers one level up record
  the mode), one-time self-comparison with SNR on the first eligible eager call (`..._CHECK=0` disables), fail-safe
  (an exception disables that kernel and falls back), and a log line per decision `rows=N -> new|orig`.
- Engagement audit: decode log shows the installed list and per-shape decisions with no `RAISED`; the audit checks
  the mount is absent on the prefill.
- Pitfalls: the launcher had a single decode mount slot, so combining the overlay with another mounted patch
  needed a merged mount list; a target module renamed upstream (SGLang commit 693d333) made the fused-indexer
  overlay a silent no-op for a whole run (0 decision lines) - fixed with a path alias + double-patch guard.

### run-automation - Run wrapper, harness hooks and run queue
[agnostic pattern] No edges.
- Launcher hooks: role-scoped `PREFILL_EXTRA_ARGS` / `DECODE_EXTRA_ARGS` (word-split, appended) and
  `*_EXTRA_ENV` (validated `^[A-Za-z_][A-Za-z0-9_]*=` -> `-e`), plus `AITER_ALLREDUCE_FUSION=0|1` to make a
  store_true-only flag switchable; defaults keep the old behaviour. This enabled the per-leg bisect that found
  `--disable-custom-all-reduce` on decode (see `custom-ar-garble`).
- Harness overlays: a `<TAG>_OVERRIDES` list of `KEY=VALUE` items exported before sourcing the config; per-leg `MEM_FRACTION`, `MAX_RUNNING`, `CHUNK_SIZE`, `GRAPH_MAX_BS`,
  `TP/EP/DP/DPA`, `EXTRA_ARGS_ADD`, `EXTRA_ENV`, `MOUNTS_ADD`; overlay configs chain a base and change one knob.
  Limit found by code read: one model path for both legs (a per-leg model, e.g. a different draft or quantization
  per leg, needs a harness change). Never edit a config a running driver reads.
- Borrowed kit: minimal decode-only hooks (`DECODE_ENV_EXTRA` appended after the kit defaults, `DECODE_MOUNT_EXTRA`
  single `-v`, `DECODE_CUSTOM_AR=1` drops `--disable-custom-all-reduce`, `PREFILL_ENV_EXTRA`), added by idempotent
  assert-unique string edits with backups and a `bash -n` check; empty = kit unchanged.
- Run wrapper `run_point.sh` and queue `queue_runs.sh` (items/code); a site.env per run whose header says
  "<run> = <reference> + ONE change".
- Bench validator: the repo's AgentX bench checks router workers vs topology, per-instance tp / ep / dp / dpa /
  hicache / mtp / max_running / graph max bs / DSA backends / model override, KV transfer backend, model path,
  `SGLANG_SIMULATE_ACC_LEN`, identical settings per role, GPU model and DRAM, and aborts on orphan client
  processes. Put run deltas in the config file, not only on the launch command line, or the validator refuses
  (correctly) to start. When prefill MTP was enabled, the pre-bench audit and then the bench validator each refused
  the run until their expectation was updated; separately the harness refused to reuse a round name whose stopped
  containers still existed (~30 min lost).
- Recovery: a bench wrapper died on a disk-quota error while its client container ran on; a resume script waited
  for the orphan, flushed both legs and ran the next bench (scored 22,854). Make steps resumable from the live stack.
- Command layer: make "how a command reaches a node" one swappable layer (plain ssh vs scheduler exec shim with
  base64 stdin, 1 MiB cap, base64-tar copy-back) and assert that every writable root contains an owner tag.
- Preemptible clusters (teammate, second-hand): ssh shim to the scheduler, a container guard step that deletes
  experiment containers on preemption, a campaign script that resumes the plan at each requeue, a 2-min patrol;
  allocations of 31-62 min with 9 preemptions in two days -> windows cut to 1800 s.

### run-supervision - Unattended run supervision (guards, patrols, hang watch)
[agnostic] No edges.
- `guard_run.sh` (items/code): Result row 16.
- Patrols must assert forward progress (new batch lines, completed-request counters, client `tot in / out`,
  `unique_in_srv`, `tput_in_srv`), not only grep errors; AgentX stops printing warm-up progress in the warm-up tail
  and prints none in profiling.
- Watchdog by log mtime (`stat -c %Y`, > 10 min stale) plus process / container presence, segfault / collective /
  IPC / memory-fault strings and `/health`; report the ABSENCE of the feared signature explicitly. Scan
  `docker logs` (the primary source), not a follower file.
- Bench result race: the client's exit trap was still writing the result tree; believe a missing result only if
  it is still absent 20 s later.
- Warm-up watcher: py-spy dumps of all processes in the prefill container if `End of disaggregation warmup` is not
  logged within 300 s - found a JIT-lock deadlock.
- py-spy on a silent stall: a scheduler wedge with no error was the main thread blocked in a ZMQ send of KV metrics
  (see `version-migration`); py-spy also separates cold Triton JIT from a hang.
- Counter-based hang watch (teammate, second-hand): hang = requests present but `realtime_tokens_total` and
  `kv_transfer_latency_ms_count` frozen for 10 min; auto-captures py-spy and rocgdb (HSA queue read / write
  pointers, active dispatches, all thread stacks; attach ~5 s; no HSA symbols, addresses only).
- Keep supervision in the remote job (Result row 18).

## Cross-cutting lessons

1. Validate every tool against a known answer before using its numbers; record its caps (copy limit, window,
   threshold) next to the numbers.
2. Prefer log-only, read-only, mountable instrumentation with default-off switches; measure one instrumented run
   against the uninstrumented band.
3. Localize with cheap counters first (NIC bytes vs line rate, per-thread CPU, GPU use, queue gauges), then
   instrument the suspect boundary; two kept levers (+8.2 %, +23.8 %) came from instrumenting the send boundary,
   and the overlay made a third (+18.9 %) testable without an image rebuild.
4. Every runtime patch, overlay and hook must print a positive per-rank line, and the run must be checked for it.
5. Encode each run as "reference + ONE change" in a file; let a validator compare the live service with that file.
6. Automate supervision in the remote job, arm it after warm-up, and keep a queue so the nodes never idle.

## Sources

- pack-up llrepro-c96-bottleneck (2026-10-26): scripts node_probe1s, guard; analysis probes.
- pack-up llrepro-atomdyn-tune (2026-10-25): analysis llr7r REPORT §1 row 6, §4.1-4.2, §7; notes §8.
- pack-up llrepro-kf-ar-topk (2026-10-24): README, notes §1-2, overlay sources, kit hook scripts.
- pack-up llrepro-pp4-dpa4 (2026-10-24): run wrapper, kit hooks; llrepro ops scripts (run wrapper, queue, guard,
  probes) 2026-10-25/26.
- pack-up llrepro-garblefree-sweep (2026-10-28): overlay module-path alias diff; optimization ledger A-22 / A-42.
- pack-ups ppdc-pp4-dcp4 and ppda-pp4-dpa4-kf (2026-10-23): tools rdmactr / xferprobe / prof2 / pdbal / xsum,
  results xfer_stats, opt readme, harness config, ppda2 audit.
- pack-ups dcpx-pack-fix-best and dcpx-xnode-dcp4decode (2026-10-22/23): notes, REPRODUCE §4.
- pack-up v0521-g4tune-xfer (2026-10-20): patches README 0001 / 0002, notes §1 and §5, xfer_sum.
- pack-up v0521-baseline-xnode-g3g4 (2026-10-22): notes §4 / §7, REPRODUCE §2, copy-shim source; brief on slow
  same-node KV transfer §2.3.
- pack-up samenode-v0521 agentx-c44 (2026-10-10): working process R001 / R003 / R007 / R016 / R022-23, runbook §5.
- pack-up 1p1d-v0521-agentx-c44 (2026-10-12): working process R044 / R050 / R052.
- campaign poll log (2026-10-21..26): dcpx6 / dcpx7 py-spy probes, dcpx8 validator refusals, guard incidents.
- other session's DCP pack-up (2026-10-22): smoke vs swapped-halves note (second-hand).
- pack-ups v0521 prefill-kv-bottleneck, hicache-sensitivity, prefill-mem-hicache-policy, runshare-highconc,
  prefill-complete (2026-10-14): telemetry notes, gotchas, harness research.
- pack-ups v0521-offloaderv2-highconc / -burst-c56c64 (2026-10-15/19): warm-up watcher.
- pack-ups 1p1d-samerail-c32-c40 and agentx-c40-realacc (2026-09-18): pin probe, preflight report, poll log,
  patches README 0001; expert8-pd (2026-09-24): byte-verified probe; p8d8 agentx-sweep (2026-09-20): rail map,
  notes §8-9; samenode-p4d4 (2026-09-22): hardware prep.
- pack-up agentx-t2sweep-simacc (2026-09-20): notes §2 / §6 / §7, sweep driver log, launcher patch 0001.
- pack-up samenode-triton-idxshare c40-full (2026-09-23): working process (monitoring), notes, REPRODUCE §4.
- pack-up decode-side-prefill-shapes (2026-10-08): decode bench README, smoke1, kernel / module tables, workset
  handoff.
- patch inventory (2026-10-27): INDEX T01-T07, I01; PR status.
- repo bench AgentX harness (agentx_bench.sh, agentx_env.py).
- teammate notes (second-hand): cross-rank RCA (2026-09-21/22), C144 runtime RCA, observation limits, 2P1D /
  1P1D preemptible campaigns (2026-10-19..22), 3P1D hang watch (2026-10-12), 2P1D v0.5.22 patrol failure and the
  2026-10-23 handoff, tokenizer workers analysis.
- debug ledgers 2026-10-21..26; PD bottleneck-finder skill (SGLang binding); iterative debug loop RDMA reference.
