# Miscellaneous diagnostics and instrumentation

Completed diagnostic/reproduction procedure and selected observed outputs.

## Source and conditions

Original recorded handoff: `tools`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| pinned-NIC probe (rdma-preflight-tools) | 41.1 GB/s NUMA-local, ~31 GB/s cross-NUMA | auto HCA choice: GPUs 4-7 fail both directions |
| byte-verified GPU-memory RDMA probe | 8/8 directed PASS, 40.11-42.44 GB/s |  |
| per-rail cross-node probe | 38.3-38.6 GB/s same-NUMA, 27.5-29.6 cross-NUMA, CPU-DRAM 8.3-11.8, TCP 0.09 |  |
| 1-s node probes on llr7r (4+4 kit) | prefill tx mean 16.35 GB/s = 8.2 % of 4x400 Gb/s; retx/ack-timeout deltas 0 | line rate |
| node probes at C96 (llr24 44,432) | decode GPU 100 %, VRAM 286-288/288 GiB; prefill GPU 61-81 % |  |
| per-shard sender log (same-node v0.5.21, DP-rank routing, g4xb5) | 1 shard per prefill DP, busy mostly 50-100 %, queue wait mean up to 25.8 s; mixed key (g4xm4) 4 shards/DP, wait 0.07-0.57 s |  |
| py-spy probe of prefill schedulers (cross-node DCP4 decode, dcpx6) | exactly one active transfer worker per prefill DP in each of 10 dumps; NIC tx ~2.5 GB/s per rail |  |
| send-boundary pack timers | pack 91 % of send time, 77.6 ms/pack vs 0.66 ms idle kernel |  |
| per-call transfer stats after fix (ppdc1 / ppda1) | 1.9 ms/call, 12.8 GB/s in transfer, pack 23 % (DCP); 23.5 ms/call, 14.2 GB/s (DPA) |  |
| hipMemcpyAsync LD_PRELOAD shim (g4h1) | wall/GPU-span median 1.00, per-copy 4.89 GiB/s (clean batches) | superseded 1.46 / 6.35 GiB/s (OVERFLOW lines mixed in) |
| eager-collective counter | ~17.8k eager NCCL lines/rank (index_share true) vs 0 (false) |  |
| guard v2 / patrol incidents | llr8 ~55 min against a dead decode; llr25 nodes idle ~2.5 h; guard caught llr17 within ~1 min |  |
| remote guard in the job (teammate) | idle after crash ~9 h -> ~2 min |  |

## Procedure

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
| e2e kernel A/B | does the new kernel win e2e without an image rebuild? | decode-only sitecustomize overlay ([integration procedure](../kf-overlay-integration/README.md)) | per-rank `installed` line + per-shape decisions, then TPOT / step p50 / score | keep / reject the kernel |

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

## Applicability

Built and used on the GLM-5.2 MXFP4 PD campaign from 2026-09-18 to 10-28: two 8 x MI355X nodes with 8 isolated 400 Gb/s RoCE v2 ionic rails each (plus same-node rounds on one node), SGLang v0.5.21- and v0.5.22-based ROCm images with local patches, Mooncake KV transfer (RDMA cross-node, HIP transport same-node) and the InferenceX AgentX closed-loop client on aiperf. All throughput numbers quoted with these tools used simulated MTP acceptance (3.61, later 2.99), and the tools do not check output correctness. The patterns are engine- and model-agnostic; regexes, NIC counter names, HIP APIs, container names and overlay targets must be re-checked on a new stack.

## Watch out

1. Validate each tool on a known answer: the hipMemcpyAsync copy shim times at most 1024 copies per batch, and the overflowed batches made the first whole-run ratios wrong (wall/GPU-span 1.46 and 6.35 GiB/s per copy, against 1.00 and 4.89 GiB/s on clean batches). Drop or flag truncated records and raise the caps.
2. Make the preflight mirror the engine: auto HCA choice and a missing GPUDirect provider mount gave false failures, a diagonal-only (i -> i) preflight never tested the off-diagonal pairs that cross-rank routing uses, and one container per GPU pair gave false hipIpcGetMemHandle failures (the last two second-hand). Before blaming hardware, check a contradicting path such as CPU-DRAM RDMA over the same NICs.
3. NIC hardware counters are cumulative and may hold old fault values, so diff a t0 and a t1 reading. Check liveness on the primary source: a dead scheduler still answered /metrics with 200 and frozen counters, and a log follower died silently while a watcher reported 0 faults for about 90 min.
4. Arm guards after warm-up: AgentX warm-up (max_tokens=1) printed no Decode batch lines for about 19 min, and guard v1 killed a healthy run. Progress greps also go blind (no progress line during profiling, thousands separators above 1,000), and the client's exit trap may still be writing the result, so re-check about 20 s later.
5. Instrument the implementation that is actually live: a timing patch went into an unused cache class (second-hand), and an overlay whose target module was renamed upstream became a silent no-op. Require a positive per-rank installed or patched line, and gate overlays on forward mode as well as shape, because a non-verify call routed into a verify-only kernel faulted the GPU.
6. Profiling is not free: a profiled replicate scored below its unprofiled run, so never quote a profiled run as a score. The decode bench sizes KV uniform-max for mixed ISL and uses synthetic KV and simulated acceptance; check the realized accept length, and do not treat short e2e smokes as scores.
7. Re-probe after every fix, not only the score: a room % 4 shard key still left one active transfer worker per prefill DP because the router already sets the DP rank to room % dp_size. Transfer workers each spin a full core in getBatchTransferStatus, so budget host cores; the effect of near-100 % decode host threads on launch latency was not measured.
8. Keep the run wrapper's delete guard: remove only your own exited containers by name prefix, never with -v and never anyone else's, and never write a recursive delete with a variable target.

## RDMA preflight tools - RDMA preflight and RCA tools

Use [ionic counters](items/code/rdmactr.sh), [transfer probe](items/code/xferprobe.sh) and [node probes](items/code/node_probe1s.sh) to obtain actual hardware and transport measurements.
