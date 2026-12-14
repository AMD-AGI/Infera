# Caching-allocator reserve growth and the all-rank empty_cache patch

## Purpose

This node covers one decode-memory lever plus the measurement that found it. A long-running PD decode server
was pushed to a higher `--mem-fraction-static` (a bigger KV pool) and died mid-load with a HIP runtime abort
(`HSA_STATUS_ERROR_OUT_OF_RESOURCES`), never a torch OOM. A per-step memory log showed what filled the device: live tensors
(`torch.cuda.memory_allocated`) were flat, but the PyTorch caching allocator's **reserved** pool
(`torch.cuda.memory_reserved`) grew by ~15-17 GiB above them until the device had < 1 GiB free (the link from that to the HIP abort is inferred from timing, not traced).
The lever is a small patch to the decode scheduler loop. Every 8 iterations, on **every** decode rank, it checks
`torch.cuda.mem_get_info()`. If device free is below 6 GiB it calls `torch.cuda.empty_cache()`.
With the patch the decode ran one notch higher (0.88 instead of 0.85): 27,685 vs 25,941 tok/s/chip (+6.7 %, one run
each, on different nodes).

Transferability: **[agnostic]** (any PyTorch caching-allocator server) for the diagnosis (log allocated vs reserved vs device free) and the rule
"release on every rank". The 6 GiB / 8-iteration numbers and the gain are **[specific]** to GLM-5.2 DCP4 decode
on MI355X (ROCm).

Takeaway for a new model: when raising the decode mem fraction makes the server abort under load without a torch
OOM, do not lower the KV pool first. Log allocated, reserved and device free per decode step on every rank.
If reserved minus allocated grows by many GiB, that is cached-but-free allocator blocks, and an all-rank
conditional `empty_cache()` can buy back the headroom. Measure its cost and replicate before keeping a higher
fraction. In our one data point, the next notch up (0.92) was stable but 18.6 % slower than 0.88, cause unknown.
Allocator env knobs (`expandable_segments`, `garbage_collection_threshold`) did not help here.

## Tree position

- Parent handoff: `memory` (GPU memory budget and KV capacity), under `root`.
- Child handoffs: none.
- Sub-items covered inline (no separate tree nodes): the memlog diagnostic, the allocator-env dead ends, the
  TP0-only failure, the 0.92 contrary point, the port to the DPA4 stack (not run), and a warm-up VRAM drift seen
  elsewhere (second-hand, later explained by a different cause).
- Cross-links: `related -> hsa-oor-headroom` (the same abort string comes from other headroom shortfalls too;
  that node holds the general "free after graph capture" guard rule).

## How to run

Knobs (full commands in `items/command`, patches in `items/code/`):

| Knob | Value used | Where |
|---|---|---|
| memlog diagnostic | append `mem: dev_free / alloc / rsv / peak_alloc / peak_rsv` (GiB) to each "Decode batch" log line | `items/code/01-memlog.metrics_reporter.patch` (TP0 only in our runs) |
| all-rank release | after `self.process_decode_queue()` in both disagg-decode event loops: every 8th iteration, if `torch.cuda.mem_get_info()[0] < 6 * 2**30`: `torch.cuda.empty_cache()` | `items/code/03-ec2-allrank.decode.patch` |
| decode static fraction | `--mem-fraction-static 0.85 -> 0.88` (0.92 also tried) | decode server args |
| tried, no effect | `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`, `PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.9` | decode env |

Suggested procedure (one variable per run, same node class, same concurrency and duration). The steps are guidance
to save GPU hours, not a checklist to complete line by line; adapt them to the new model.

0. Cheap analysis first (no GPU run). Grep the existing decode logs for `HSA_STATUS_ERROR_OUT_OF_RESOURCES` vs torch
   "out of memory", read the startup free-after-graph-capture line, and do the code read and upstream search listed in
   `## Open directions`. If free after capture is already below your release threshold, or the abort is not on the
   decode leg, the patch run below is probably not the right next experiment.
1. Find the highest decode mem fraction that completes a full-length load run (here 0.85, C80, 1800 s). Raise it in
   small steps until it aborts. Record the abort line and the time of the abort.
2. Mount the memlog patch and rerun the aborting fraction. In the decode log, compute `rsv - alloc` and `dev_free`
   over time. Our diagnostic signature: alloc nearly flat (+0.8 GiB), rsv +15.7 GiB, dev_free 16.36 -> 0.92 GiB, then
   abort 2 s later.
   - If **alloc** grows instead, live tensors are the consumer. This patch will not help; look at buffers, graphs
     and KV sizing (parent `memory`).
   - If dev_free falls with neither rsv nor alloc moving, the consumer is outside the torch allocator (see
     `hsa-oor-headroom`).
3. Apply the release patch so that it runs on **every rank** (a correctness-of-method point: a release only at a
   TP0-only log point let TP0 recover while the other ranks aborted). Rerun the same fraction.
4. Useful reads: completion (0 aborts), tok/s/chip, TTFT mean, decode admission-queue mean, decode KV tokens (startup
   log), rocm-smi VRAM on all decode GPUs. The patch cost was NOT measured here; counting `empty_cache()` firings per
   rank and timing each call is the cheapest way to learn it.
5. Decision guidance: a higher fraction is worth keeping when it completes and beats the lower fraction outside the
   run-to-run spread (ours: 25,941 vs 25,433 = 2.0 % on two 0.85 runs on different nodes). The next notch is not a
   safe extrapolation: here 0.92 + patch was stable but slower. If two or three notches land inside the noise band,
   step back to `## Open directions` instead of tuning threshold/period further.

## Result

GLM-5.2-MXFP4, same-node P4D4 (prefill PP4 x TP1 on 4 GPUs, decode TP4 EP4 DCP4 on the other 4 GPUs of one node),
EAGLE 5/1/6, custom all-reduce on, index_share on, simulated acceptance 3.61, AgentX C80, 1800 s, one run each.
Dates: S2 ... S2k on 2026-10-22, S2n / S2m / S2o on 2026-10-23 (UTC).
Labels S2* are the run ids of that campaign (S2 = the teammate's DCP4 PD config at decode mem 0.85, unchanged).
tok/s/chip = total / 8 GPUs.

| Run | Node | Decode mem | Change vs S2 | tok/s/chip | Delta | TTFT mean | TPOT mean | Status | Evidence |
|---|---|---|---|---|---|---|---|---|---|
| S2 | node-C | 0.85 | reference | 25,941 | ref | 17.69 s | 20.32 ms | reference | experiment |
| S2r | node-B | 0.85 | rerun of S2 | 25,433 | -2.0 % vs S2 | 18.71 s | 20.54 ms | reference | experiment |
| S2g092, S2a, S2b | node-B / node-A | 0.92 | plain; S2a no draft-extend graph; S2b + graph max bs 64 | - | - | - | - | aborted (HSA OOR) | experiment |
| S2d | node-A | 0.88 | none | - | - | - | - | aborted after ~10 min under load | experiment |
| S2e | node-A | 0.88 | + memlog | - | - | - | - | aborted; rsv +15.7 GiB vs alloc +0.8 GiB | experiment |
| S2h | node-A | 0.88 | + memlog + `expandable_segments:True` | - | - | - | - | aborted; gap 16.6 GiB | experiment |
| S2i | node-A | 0.88 | + memlog + `garbage_collection_threshold:0.9` | - | - | - | - | aborted; gap 15.4 GiB | experiment |
| S2j | node-B | 0.87 | + memlog | - | - | - | - | aborted; gap 16.7 GiB | experiment |
| S2k | node-A | 0.88 | + release at TP0-only log point | - | - | - | - | aborted (ranks 1-2); TP0 recovered to 10.7 GiB free | experiment |
| **S2n** | node-A | **0.88** | **+ all-rank release** | **27,685** | **+6.7 % vs S2, +8.9 % vs S2r** | **13.16 s** | 21.10 ms | **kept** | experiment |
| S2m | node-A | 0.92 | + all-rank release | 22,540 | -18.6 % vs S2n | 24.18 s | 20.59 ms | open (stable, slower, cause unmeasured) | experiment |
| S2o | node-D (other node class, SDMA off) | 0.92 | + all-rank release | 24,114 | not comparable (different node class) | 20.93 s | 20.66 ms | completed | experiment |

Decode-side detail (means over the run):

| Run | Decode KV logical tokens | Decode running / transfer-in / admission queue | ok requests |
|---|---|---|---|
| S2 (0.85) | 8,869,120 | 30.8 / 22.0 / 12.8 | 3362 |
| S2n (0.88 + patch) | 9,460,736 (+6.7 %) | 36.0 / 17.7 / 8.0 | 3592 |
| S2m (0.92 + patch) | 10,249,216 (+15.6 %) | 25.0 / 37.7 / 6.9 | 2865 |

Later use and ports (no further A/B of the patch itself):

| Where | What | Result | Status | Evidence |
|---|---|---|---|---|
| ppdc1 (cross-node PP4 prefill + DCP4 decode, C56; 2026-10-23) | patch + decode mem 0.88, adopted in one round together with several other changes (PP4 prefill, shortest-prefill-first, HiCache write_back, no weight offloader, prefill mem 0.88, decode max-running 96) | 27,426 tok/s/chip; patch's own share not separated | kept (bundled) | experiment (bundle) |
| DPA4 decode best stack (4+4 PP4 prefill + DPA4 decode; llr* = runs of that later campaign) | patch ported to sglang `e9b22a0818` (anchors at decode.py lines 3049 / 3096), never run | that stack later ran decode mem 0.93 -> 0.95 without the patch (llr33 47,957 tok/s/chip, no HSA errors); 0.96 in llr51 (48,806, single run) | open (not run) | code-read + experiment (no-patch runs) |
| Upstream | filed as sglang issue #46831 (root cause + release cost requested); no empty_cache PR | - | open | - |

Noise and replicates: every row is one run. The only spread estimate is the two 0.85 runs (2.0 %, on different
nodes). S2n is on a different node than S2 / S2r, so the +6.7..8.9 % is a single-sample difference across nodes.
The measured builds (S2n, S2m, S2o) carried three patches: the memlog (01), the TP0-only release (02) and the
all-rank release (03). 03 alone was never run.

## Mechanism (evidenced)

- Abort form (all unpatched runs above 0.85): `rocdevice.cpp:3582 ... HSA_STATUS_ERROR_OUT_OF_RESOURCES` then
  `Fatal Python error: Aborted` on 1-3 decode ranks. There was no torch OOM in any run (experiment).
- S2e memlog, TP0, GiB (dev_free / alloc / rsv): profiling start 16.36 / 248.93 / 250.59 -> 13.22 / 249.05 / 253.65
  -> 4.95 / 249.39 / 261.89 -> 1.40 / 249.26 / 265.42 -> 0.92 / 249.73 / 266.25. The abort came 2 s later. So the
  allocator held ~16.5 GiB of freed blocks (experiment).
- The 0.85 runs survive the same growth: S2r decode VRAM went 265.1 GiB after warm-up -> 281.8 GiB in profiling
  (+16.7 GiB, rocm-smi), which still fits in 288.0 GiB (experiment).
- With the all-rank patch (S2n): TP0 peak reserved 262.29 GiB, released back to ~251-256 GiB. All four decode GPUs
  stayed at or below ~280 GiB by rocm-smi (experiment). In the S2n memlog extract, the lowest TP0 dev_free is 6.43 GiB
  (our read of the extract).
- Not established:
  - The link "device full -> HIP-side allocation fails" is inferred from timing, not traced. S2f (0.92 +
    expandable_segments, other node class) aborted with 2.9 GiB still free 3 s before.
  - Which tensor shapes churn the allocator was not traced. A correlation only: in S2a a VRAM jump coincided with
    first-time Triton compiles and a new fused_moe shape at the warm-up -> profiling switch.
  - Why 0.92 + patch is slower than 0.88 + patch: firing frequency and `empty_cache()` duration were not logged on
    all ranks.

## Sub-items

### Memlog on the "Decode batch" line (tool)
A 6-line patch to the scheduler metrics reporter appends `mem: dev_free X alloc X rsv X peak_alloc X peak_rsv X`
(GiB, from `mem_get_info`, `memory_allocated`, `memory_reserved`, `max_memory_allocated`, `max_memory_reserved`)
to each Decode batch line (`items/code/01-memlog.metrics_reporter.patch`). It prints on TP0 only, because the
Decode batch line is TP0-only. For a new model, add it on every rank: in S2k the TP0 numbers looked fine while
ranks 1-2 were full. KV-usage metrics do not show reserve creep. Cost: one `mem_get_info` per logged step (not
measured).

### Allocator env knobs did not help (pitfall)
`PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` (S2h: gap 16.6 GiB, aborted). `garbage_collection_threshold:0.9`
(S2i: gap 15.4 GiB, aborted). S2f (0.92 + expandable_segments, other node class) also aborted. Trimming CUDA graphs at 0.92 gave +3..6 GiB
start-up headroom but still aborted under load. These include no draft-extend graph
(`SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH=1`, S2a) and that plus `--cuda-graph-max-bs-decode 64` (S2b).
`--context-length 262144` cuts the three graphs from 11.07 to 5.24 GiB at start-up. It was not usable: 11.7 % of
AgentX inputs exceed 256K (max 754,580).

### Release must run on every rank (pitfall)
S2k called `empty_cache()` only inside the TP0-only log path. TP0 fired once (rsv 260.85 -> ~254 GiB, dev_free back
to 10.7-13 GiB) while GPUs of ranks 1-3 stayed at 287.4-287.9 GiB and ranks 1-2 aborted. Any collective-free memory
action must be placed in code that every rank executes.

### Higher fraction is not monotonic: 0.92 + patch slower (open)
S2m (0.92 + patch) completed with 0 aborts but gave 22,540 vs 27,685 for S2n (0.88 + patch) on the same node.
TTFT mean was 24.18 vs 13.16 s, decode running 25.0 vs 36.0, transfer-in queue 37.7 vs 17.7. Single run, cause
not measured. A later review flagged that recommendations to "raise decode memory to 0.94" had left this contrary
point out. The planned check: repeat 0.85 / 0.88 / 0.92 for spread and count `empty_cache` calls. It was not run.

### Port to the DPA4 stack (not run)
The patch anchor (`self.process_decode_queue()` + blank line + `# Get the next batch to run`) occurs exactly twice
in the later image's decode.py (sglang `e9b22a0818`, lines 3049 and 3096). The port is those two hunks only. That
decode.py differs from `ab7a898b77` by 101 changed lines, so do not mount the old file. The kit had a single
decode mount slot already used by a kernel overlay, so applying it needed a kit edit. Not run. At 0.95 the < 6 GiB
condition would be true from the start of serving (inference: post-capture free on the K3 stack was 5.80-5.83 GB at 0.95 and
3.16 GB at 0.96, versus 11.4-11.7 GB at 0.93; see `decode-mem-fraction`). It would then fire every 8 iterations, at an unmeasured cost. The DPA4 stack later reached 0.95/0.96
without the patch (llr33 47,957 at 0.95, llr51 48,806 at 0.96, single runs, no HSA errors). The earlier K5 version of that stack (EAGLE 5/1/6, larger verify graph) hit
`HSA_STATUS_ERROR_OUT_OF_RESOURCES` without the patch in other configs: 0.95 with custom AR + a fused-kernel overlay
(llr8), 0.93 under heavier load (llr17), 0.93 with decode graph cap 80 (llr25, 5.85 GB free after capture). No
allocator trace was taken in those runs, so whether reserve growth played a part is unknown.

### Warm-up VRAM drift is not automatically allocator growth (second-hand)
On a teammate's 2P1D v0.5.21 deployment, decode VRAM rose ~3.2 GiB per GPU in the first round (273.9 -> 277.1 GiB),
then ~1.3 GiB more before flattening, in step with a per-step slowdown. The "allocator growth" hypothesis was not
confirmed. The cold/hot step gap was later located in the MTP draft-layer indexer `k_scatter` (draft KV left
uninitialized when the prefill ran without MTP) and removed by giving the prefill the EAGLE flags. Lesson: track
per-GPU VRAM and same-load step time over the first rounds, and explain any drift before you compare configs.

## Environment

- 8 x MI355X (288.0 GiB HBM each by rocm-smi) per node, same-node P4D4 (prefill GPUs 0-3, decode GPUs 4-7).
  amdgpu 6.14.14 on the main nodes. The other node class (S2f, S2o) had amdgpu 6.16.13 and needed
  `HSA_ENABLE_SDMA=0` on both legs.
- `${IMAGE}`: SGLang v0.5.22-dev-based ROCm image + Mooncake (PR #4340 backport) + the local DSA DCP/PD branch at
  sglang `ab7a898b77`, with patches 01-03 mounted as a read-only overlay. PyTorch 2.9.1+rocm7.2.0.
- Port target (not run): sglang `e9b22a0818`.
- Model GLM-5.2-MXFP4 (`${MODEL_DIR}`), fp8_e4m3 KV, EAGLE 5/1/6, `SGLANG_SIMULATE_ACC_LEN=3.61`.
- Decode: TP4 EP4 DP1 `--dcp-size 4`, cuda graph max bs 96, max running 96, ctx 1M, custom AR on, index_share on,
  env `SGLANG_DSA_DCP_KEEP_KV_B_BF16=1 SGLANG_DSA_DCP_SPLIT_DECODE_INDEXER=1 SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON=1`.
- Prefill: PP4 x TP1, chunk 8192, HiCache on.
- Workload: InferenceX `918524ff` AgentX, C80, 1800 s, warm-up 10 per lane, seed 42.
- See `items/env/environment.md`.

## Watch out

- One run per row. The gain (+6.7 % / +8.9 %) compares runs on different nodes, and the noise band was measured
  only once (2.0 %).
- The measured builds carried patches 01 + 02 + 03 together. 03 alone, and the cost of `empty_cache()`, were never
  measured. S2n TPOT mean 21.10 ms vs 20.32 / 20.54 at 0.85 is not attributable.
- 0.92 + patch was stable but 18.6 % slower than 0.88 + patch, cause unmeasured. Do not extrapolate "more KV =
  more throughput".
- The patch must run on every rank. TP0-only placement (inside a TP0-only log path) fails.
- The abort is a HIP runtime error, not a torch OOM. Grep for `HSA_STATUS_ERROR_OUT_OF_RESOURCES`, not "out of memory".
  The device-full -> abort link is inferred from timing. One run aborted with 2.9 GiB still free.
- Experiment-grade patch: hard-coded 6 GiB threshold and period 8, and a `getattr` counter. Upstream wants a switch
  and a root cause. It was filed as sglang issue #46831, not as a PR.
- Simulated acceptance (3.61): no correctness evidence. Never present these runs as correctness.
- With a threshold above the steady-state free memory, the patch fires every 8 iterations from the start. Check the
  post-capture free memory before you port it to a higher fraction.

## Open directions

GLM-5.2 numbers here are priors, not rules. Not tried or not isolated:
- Patch 03 alone (measured builds also carried 01 + 02); the cost of `empty_cache()` (firings per rank, duration);
  replicates of S2n / S2m on one node (all single runs; the +6.7 % crosses nodes).
- Why 0.92 + patch is 18.6 % slower than 0.88 + patch (S2m: TTFT 24.18 vs 13.16 s, transfer-in queue 37.7 vs 17.7).
- Which shapes churn the allocator (only a correlation with first-time Triton compiles / a new fused_moe shape, S2a).
- The port to the DPA4 stack (P25, sglang `e9b22a0818`), never run; that stack reached 0.95 / 0.96 without it, and its
  earlier K5 aborts (llr8 / llr17 / llr25) had no allocator trace.
- A threshold derived from steady-state free memory instead of the hard-coded 6 GiB / period 8.

Could flip on another model / hardware (inference): a decode with fixed shapes (less shape churn), a larger KV-free
headroom after graph capture, a CUDA build where `expandable_segments` behaves differently, or an abort whose consumer
is outside the torch allocator (S2f aborted with 2.9 GiB free) would make this lever irrelevant.

If this lever stalls, consider structural options instead of more fractions: decode layout (`decode-dpa-vs-dcp`: DCP4
carried replicated index-K and other overheads, DPA4 reached 0.95 unpatched), smaller MTP verify graph (`mtp-depth`:
K3 freed memory that enabled 0.95), graph set (`decode-max-running-graph-bs`), or more decode capacity via P:D ratio /
instance count (`shape-pd-ratio-instances`). Also `decode-mem-fraction` and `hsa-oor-headroom`.

Cheap analysis before a GPU run on a new model:
- Code read (LSP / serena): the two disagg-decode event loops in `python/sglang/srt/disaggregation/decode.py`
  (around `process_decode_queue()` / `get_next_disagg_decode_batch_to_run`), and the "Decode batch" line in the
  scheduler metrics reporter (`metrics_reporter.py`) to place the memlog on every rank.
- Upstream: sglang issue #46831 (our filing: root cause + release cost requested); search `gh search issues/prs`
  for `empty_cache`, `memory_reserved`, `HSA_STATUS_ERROR_OUT_OF_RESOURCES`, `expandable_segments` in sglang / PyTorch.
- Logs / metrics: abort string, free after graph capture, then a memlog run (alloc vs rsv vs dev_free, all ranks).
- Decisive vs unnecessary: rsv - alloc growing many GiB before the abort makes the patch run decisive; alloc growth or
  dev_free falling with rsv flat makes it unnecessary (look at `memory` / `hsa-oor-headroom` instead).

## Sources

- pack-up dcp4-decode-gmu (2026-10-23): OPTIMIZATION.md §1-§5, results/RESULTS.md (S2e ... S2o), results/memlog,
  patches 01-03, scripts/stages S2n / S2m, environment.md, REPRODUCE.md.
- pack-up ppdc-pp4-dcp4 (2026-10-23): opt.readme.md row 6, README run table (ppdc1), patches ec03 / memlog01.
- analysis atom-dynamo-vs-sglang (2026-10-23): analysis.md CRITIC (0.92 contrary point), REPORT.md §5.1.
- pack-up llrepro-atomdyn-tune (2026-10-25): analysis/ec_port README, coderead_r2_ec_kf.md "EC (verified)".
- patch-inventory (2026-10-27): INDEX.md S12, reviews/S12-issue-body.md, PR_STATUS.md (issue #46831).
- optimization ledger (2026-10-28): P25 row, rows 33 and 51 (decode mem 0.95 / 0.96 without the patch).
- teammate 2P1D status log (2026-10-19 .. 10-21): warm-up VRAM drift and the k_scatter explanation (second-hand).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/01-memlog.metrics_reporter.patch` (unreleased historical overlay, diff or raw log).
- `items/code/02-ec-tp0only.metrics_reporter.patch` (unreleased historical overlay, diff or raw log).
- `items/code/03-ec2-allrank.decode.patch` (unreleased historical overlay, diff or raw log).
