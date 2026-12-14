# DCP pack fix: cached device metadata + priority stream (+23.8 %)

## Purpose

This node is one KV-transfer lever. It applies when the decode leg uses decode context parallelism (DCP) and the
prefill is a non-DCP layout, so each prefill rank must gather its strided KV rows into a dest-contiguous staging
buffer (the "DCP pack", `try_pack_dcp_src` in SGLang `disaggregation/common/dcp_pack.py`) before every RDMA send to
each decode rank. Transferability: **[layout:DCP under PD]** (MLA, or GQA with kv_heads < attn_TP; measured on MLA). The mechanism behind it is **[agnostic]**: any small
staging kernel on the KV-send critical path that waits on the compute default stream picks up the prefill
forward's latency.

On GLM-5.2 (MI355X, SGLang overlay 93034eba91, cross-node <prefill-node> -> <decode-node>, AgentX C56), changing
only the decode leg to DCP4 (dcpx6, the first DCP4 cross-node run) gave 19,691 tok/s/chip, against 25,524 with the
DPA4 decode (g3x1, the previous best stack). KV transfer p50 was 21.29 s against 1.00 s, and the wire was mostly
idle. A hashed transfer-queue shard (sibling node `sender-queue-shard`) brought it to 21,302 (p50 11.29 s). Log-only
timers at the send boundary then showed the GPU pack taking **91 % of send time, 77.6 ms per pack**. The kernel
itself takes 0.66 ms on an idle GPU, so most of the 77.6 ms was not kernel work (read as queueing; the wait itself was
not traced). The fix keeps pack metadata cached on the device,
stages the row indices pinned and non_blocking, runs the gather on a priority -1 stream, and drops the
default-stream wait. Pack time went 77.6 -> 0.6 ms, KV transfer p50 12.29 -> 0.93 s, and score 19,997 -> 24,753
(**+23.8 %**, one run each, simulated acceptance).

Takeaway for a new model: if PD transfer latency is high while the NIC is idle, time each sub-step of the sender
(queue, pack, RDMA call, sync) before you touch the network. Keep transfer-side kernels off the compute default
stream and avoid per-call pageable H2D metadata. Removing a stream wait is a correctness decision, so prove the
data is ready on every send path. The upstreamed revision (sglang PR #46819, draft) **keeps** the producer wait.
The +23.8 % therefore belongs to the historical no-wait variant and does not carry over to the PR.

## Tree position

- Parent handoff: `kv-transfer` (KV transfer (Mooncake over RDMA / HIP IPC)), under `root`.
- Child handoffs: none.
- Sub-items covered inline (from this node's evidence, see "Sub-items"): the three-step pack ladder
  (dcpx8c -> dcpx9 -> dcpx10); the upstream revision (#46819) and its microbenchmark; the open question of no-wait
  pack ordering under a PP prefill; pack-buffer memory on the prefill; the related Mooncake HIP copy-stream priority
  knob (prepared, not run).
- Cross-links (edges, from the tree):
  - `part-of -> case-dcp-decode-leg` (Phase 4 case: DCP4 decode leg, transfer fixes, PP4 prefill, verdict DPA4)
  - `found-by -> transfer-instrumentation` (KV transfer instrumentation at the send boundary)
  - `related -> decode-dpa-vs-dcp` (Decode layout: DPA4 vs DCP4; with transfer fixed DPA4 still won)
- Sibling to read with it: `sender-queue-shard` (the hashed bootstrap_room shard, applied one round earlier, dcpx7b).

## How to run

Knobs (as they ran on GLM-5.2; the env-var names are shown as renamed in `items/code/`):

| knob | value | where |
|---|---|---|
| replacement `disaggregation/common/dcp_pack.py` (cached metadata + priority -1 stream + no default-stream wait) | mounted into the prefill container only | prefill |
| pack mode env (local patch gate; mode 2 = full fix, 1 = no-wait only) | `2` | prefill |
| harness knobs | `DCPX_SHARD=xstats DCPX_PACKNOWAIT=2` (mode 2 requires the stats + hashed-shard conn mount) | harness config |
| transfer stats (log-only, every 30 s per process) | `..._XFER_STATS=1` | prefill |
| decode | unchanged (TP4 EP4 DP1, `--dcp-size 4`, mem 0.85, max-running 128, graph max bs 128, EAGLE simulated acceptance 3.61) | decode |

Suggested procedure (one variable per round; adapt the order to what your stack already has). The steps are a
guide, not a checklist to complete; skip what your analysis already settled.
0. Analyze before spending GPU hours (details in "Open directions"): read the pack call path in your engine, check
   upstream for #46819 / #42163, and read the transfer metrics you already have. Run the experiment only if it can
   tell "pack queueing" apart from "queue serialization" or "wire-bound".
1. Confirm the symptom. KV transfer latency (`kv_transfer_latency` p50/p90, prefill `transfer_kv` stage) is high
   while NIC tx per rail is far below line rate (here 2.5-3.9 GB/s per rail, ~38 GB/s capable) and sender CPUs are
   not saturated. Transfer workers spinning in `getBatchTransferStatus` are waiting, not working.
2. Fix sender queue sharding first (sibling `sender-queue-shard`). Otherwise one worker per rank serializes all
   sends and hides the pack cost.
3. Instrument the send boundary with log-only wrappers on `_transfer_data` (RDMA call), `send_kvcache_dcp` and
   `try_pack_dcp_src`. Read the share pack/dcp and ms/pack (`items/command` step 2).
4. If pack dominates, split it with sub-timers (index copy / launch / sync). Time the pack kernel alone on an idle
   GPU at the production row counts (1 / 777 / 8192 rows) and check byte equality against the stock kernel.
   Kernel time far below ms/pack means queueing.
5. Apply the fix in two steps: (a) no default-stream wait plus pinned non_blocking indices, (b) device-cached
   metadata plus a priority -1 gather stream. Keep `gather_stream.synchronize()` before the RDMA send: the pack
   buffer is reused peer after peer.
6. Prove ordering. Without the default-stream wait, the KV rows must be complete for another reason (the chunk's
   `TransferKVChunk.wait_event`, or the chunk being queued after the forward). Enumerate every send path,
   especially early cached-prefix sends and PP prefill with overlap off. Then run a real-acceptance correctness
   check: smoke including a long-prefix repeat, GSM8K, and acceptance length.
7. Measure the AgentX score at the reference concurrency, one variable vs the previous round, and read
   ms/pack, pack/dcp, KV transfer p50/p90, decode running count and prefill queue p90.

Decision guide: keep if ms/pack drops to the order of the idle-GPU kernel time, KV transfer p50 returns to the
non-DCP reference (here g3x1 1.00 s), the score rises beyond the ~3 % run-to-run spread, and the correctness check
passes on every prefill layout you deploy (including PP). For an upstream contribution, re-measure the narrowed
change on its own (step 4 microbenchmark). Do not reuse the stack number.

`items/command` holds the commands: harness knobs, log greps, the stats summary and the idle-GPU kernel test.

## Result

GLM-5.2-MXFP4, cross-node <prefill-node> (TP4/DP4 DPA prefill, OffloaderV2 G3, HiCache 260 GB/rank, prefill MTP,
mem 0.90, chunk 32768) -> <decode-node> (TP4 EP4 DP1, `--dcp-size 4`, mem 0.85). AgentX C56, 3600 s, A1 only (one
run per round), simulated MTP acceptance 3.61 (no correctness claim). Run-to-run spread on this stack is ~3 %.

| run (label) | change vs previous row | score tok/s/chip | delta | TPOT ms | TTFT p50/p90 s | KV xfer p50/p90 s | ms/pack | pack/dcp | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g3x1 (DPA4 decode, v0.5.21 stack, previous best) | reference | 25,524 | - | 15.9 | 4.28 / 21.96 | 1.00 / 1.95 | n/a | n/a | 10-21 | reference | experiment |
| dcpx6 (first DCP4 decode) | decode leg -> DCP4 | 19,691 | -22.9 % vs g3x1 | 15.6 | 19.82 / 45.52 | 21.29 / 39.53 | not measured | - | 10-22 | baseline | experiment |
| dcpx7b | + hashed transfer-queue shard | 21,302 | +8.2 % vs dcpx6 | 16.7 | 11.13 / 36.99 | 11.29 / 28.99 | not measured | - | 10-22 | kept (sibling node) | experiment |
| dcpx8c | + prefill MTP + log-only stats (not separable) | 19,997 | -6.1 % vs dcpx7b | 16.9 | 11.57 / 42.57 | 12.29 / 32.28 | 77.6 | 0.91 | 10-22 | pack baseline | experiment |
| dcpx9 | + no-wait only (pinned non_blocking indices, no default-stream wait) | no score (stopped in A1) | - | - | - | - | 40.9 (launch 20.82 + sync 19.89) | 0.88 | 10-22 | void for score (transfer stats only) | experiment |
| **dcpx10** | + device-cached metadata + priority -1 gather stream | **24,753** | **+23.8 % vs dcpx8c**; -3.0 % vs g3x1 | 17.7 | 3.70 / 17.48 | 0.93 / 1.97 | 0.6 (launch 0.06, sync 0.37) | 0.09 | 10-22 | kept | experiment |
| dcpx11 | + decode graph max bs 96, 13 capture sizes | 25,197 | +1.8 % (inside spread) | 18.4 | 3.46 / 15.32 | 0.88 / 1.95 | 0.7 (short window) | 0.13 | 10-23 | kept (DCP best) | experiment |
| dpax1 (DPA4 decode, same v0.5.22 image / prefill / rails / stats as dcpx10) | decode leg -> DPA4 (TP4/DP4 DPA, mem 0.95, max-running 96, graph max bs 64, router affinity on; not layout-only) | 26,321 | +4.5 % vs dcpx11 | 16.7 | 3.32 / 18.18 | 0.83 / 1.76 | no DCP sends | 0 | 10-22 | best at the time (a PP4 prefill run beat it on 10-23) | experiment |

Transfer aggregates from the `[xfer]` stats over all 4 prefill ranks (profiling windows):

| run | sent | avg rate | RDMA rate while in call | ms per RDMA call | send_kvcache_dcp time | pack time |
|---|---|---|---|---|---|---|
| dcpx8c | 12.2 TB (12,207.6 GB) | 2.27 GB/s | 11.8 GB/s | 7.9 | 9,872 s | 8,998 s (91 %) |
| dcpx9 | 11,891.8 GB | 2.45 GB/s | 15.5 GB/s | 6.1 | 5,281 s | 4,636 s (88 %) |
| dcpx10 | 40,717.0 GB | 2.81 GB/s | 13.3 GB/s | 7.1 | 2,678 s | 242 s (9 %) |

Other dcpx10 observations (first 20 min of profiling): decode running ~23.4 (dcpx7b ~17.2), decode generation
1,406 tok/s (1,174), prefill inflight per DP ~1.0-1.2. Prefill queue p90 14.15 s became the next visible limit.

Kernel-only test (one idle GPU, stock vs cached-metadata kernel, outputs byte-equal):

| rows | cached kernel ms | stock kernel ms | equal |
|---|---|---|---|
| 1 | 0.037 | 0.061 | True |
| 777 | 0.056 | 0.083 | True |
| 8192 | 0.655 | 0.661 | True |

Upstream revision, sglang PR #46819 (draft, 10-27). It keeps the producer-stream wait and the final sync. Isolated
microbenchmark on one MI355X (PyTorch 2.9.1, ROCm 7.2; 20 layers x 576 B/row, GPU-resident indices; it does not
measure the stream priority or the pinned index copy): main vs cached median 39.57 -> 17.15 us (1 row),
39.09 -> 17.07 us (777), 130.42 -> 107.52 us (8192). GPU regression 3 passed + 16 subtests. Status: **open**. No
serving number exists for the retained-wait version.

Reuse on later stacks (experiment, simulated acceptance): with a PP4 prefill + DCP4 decode (ppdc1), the same pack
ran at 0.6 ms/pack, pack/dcp 0.23. A teammate's cross-node 4+4 setup (PP4 prefill on 4 GPUs of one node, DCP4 decode on
4 GPUs of another), with the same pack + shard files and HiCache on, passed smoke 6/6 (including `long_prefix_repeat`), GSM8K 0.9712 / 0.9697 (two scores as reported; metric split not stated)
and real acceptance median 4.53, at ~0.4 ms/pack (**second-hand**).

What is not established:
- Which half of step (b), cached metadata or priority stream, matters. They were applied together.
- dcpx8c vs dcpx7b mixes prefill MTP and the stats logging. The pack ladder dcpx8c -> dcpx9 -> dcpx10 is clean:
  the token diff is the mount + env only.

## Environment

- Hardware: 2 nodes x 8 MI355X (288 GB HBM each). The prefill used GPU0-3 of <prefill-node>, the decode GPU0-3 of
  <decode-node>. RDMA: 8 ionic NICs per node plus one mlx5, isolated rails (NIC i reaches only NIC i), MC_GID_INDEX=1.
  DCP fan-out used "dest-local" rails: both legs register all four NICs and the sender posts on the receiver-pinned
  HCA (see `dcp-fanout-rails`).
- Software: `${IMAGE}` (SGLang v0.5.22-dev ROCm image + local patches) with SGLang overlay commit 93034eba91 on both
  legs (decode server-info `0.5.22.dev20261020+geae134d61f`); Mooncake faae8dd4 + PR #4340 port + local dest-local-rail
  / ib-timeout / dest-pinned-HCA changes. Upstream microbenchmark: PyTorch 2.9.1, ROCm 7.2, sglang main 8a455f1 vs PR
  #46819 head aed9bc6.
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`), MLA + DSA indexer, EAGLE MTP (5/1/6), decode `SGLANG_SIMULATE_ACC_LEN=3.61`.
- Workload: AgentX closed-loop, C56, 3600 s, 10 warm-up requests per lane. ISL mean ~129-131k tokens (dcpx6 134.6k).
- Details: `items/env/environment.md`.

## Watch out

- **The +23.8 % is the no-wait variant.** The upstream draft #46819 keeps the producer wait. Its measured benefit
  is a ~22 us/call metadata saving per pack call, not a serving gain. Do not quote the stack number for it.
- **No-wait ordering is a correctness hazard.** Without the default-stream wait, ordering relies on
  `TransferKVChunk.wait_event` or on queueing after the forward. Under a PP prefill with overlap off, the early
  cached-prefix send has no wait event. Our own PP runs used simulated acceptance. The only real-acceptance pass is
  the teammate's PP4 + DCP4 check on another node pair (second-hand). Re-verify on your layout.
- **Simulated acceptance (3.61) is not correctness.** All scores here are throughput under simulated acceptance.
- **n = 1 per round**, ~3 % spread. dcpx11's +1.8 % is inside the noise. The +23.8 % is well outside it and is
  backed by the mechanism metrics (ms/pack, transfer p50).
- **Two halves not separated** (cached metadata vs priority stream).
- **The pack fix did not make DCP win.** With transfer fixed, DPA4 on the same stack still scored higher (26,321 vs
  25,197). See `decode-dpa-vs-dcp`.
- **Pack buffers are allocated after KV sizing.** Each prefill rank allocates 4 (one per transfer queue,
  `SGLANG_DISAGGREGATION_QUEUE_SIZE=4`) on the first DCP decode registration. Each is the effective per-rank
  chunk x sum(per-token bytes): 351.0 MB at 8192 tokens per rank (78 entries x 576 B), ~1.4 GB per GPU. Under
  attention DP the global `--chunked-prefill-size` is divided by the attention-DP size (code read), so a TP4/DP4
  prefill with a global chunk 32768 runs 8192 per rank; the DPA4 prefill kit with chunk 32768 logged 4 x 351.0 MB.
  A per-rank chunk of 32768 (e.g. a TP1/PP prefill with chunk 32768) would need about 5.6-6.0 GB per GPU
  (arithmetic, not measured). Budget it via a lower prefill `--mem-fraction-static` and grep
  `PD DCP pack buffers allocated`. No OOM was observed in these runs.
- Do not drop `gather_stream.synchronize()`. The pack buffer is reused for the next peer.
- Stats wrappers must stay log-only. dcpx8c added them together with prefill MTP, so that round's -6.1 % is not
  attributable to either.
- The first sub-timer numbers written for dcpx9 (launch 35 / sync 36 ms) came from an early window. The full
  profiling window gives launch 20.82 / sync 19.89 ms. Quote the full window.

## Open directions

GLM-5.2 numbers here are priors, not rules.

Not tried or not isolated: cached metadata vs priority stream (applied together); a serving number for the
retained-wait upstream revision (#46819, microbenchmark only); no-wait ordering on every PP send path (one
second-hand real-acceptance pass); dcpx9 (no-wait only) has no score; Mooncake HIP copy-stream priority
(`MC_HIP_STREAM_PRIORITY`, Mooncake draft #5005) prepared, never run; pack-buffer memory at a per-rank chunk of
32768 is arithmetic only.

Where the conclusion could flip (inference): the 77.6 ms/pack was queueing behind the prefill forward (kernel
0.66 ms idle), so a prefill with shorter forwards or less load may show a much smaller pack share; with the producer
wait kept (the upstream form) the measured gain is ~22 us per call, not a serving gain; a decode layout that needs no
fan-out pack (DPA, or GQA with kv_heads >= attn_TP) makes this lever moot.

If this lever stalls: on GLM-5.2 DPA4 still beat DCP4 after the fix (`decode-dpa-vs-dcp`); the next visible limit
was the prefill queue (p90 14.15 s), which `prefill-pp4-tp1` addressed; also `shape-pd-ratio-instances`,
`sender-queue-shard` and `dcp-fanout-rails`.

Cheap analysis before a GPU run on a new model:
- Code (LSP / serena): `try_pack_dcp_src` (`disaggregation/common/dcp_pack.py`), `copy_mla_rows_into_pack`
  (upstream `python/sglang/kernels/ops/kvcache/pd_dcp_gather.py`), `send_kvcache_dcp`, `_transfer_data`,
  `TransferKVChunk.wait_event`. Look for `wait_stream(default)` and per-call `torch.tensor(..., device=...)`.
- Upstream: `gh` search sglang #46819 (merged or not), #42163, #44724, #39768, #43782; Mooncake #4340, #5005.
- Metrics: `kv_transfer_latency` p50 vs a non-DCP reference, NIC tx per rail vs line rate, `[xfer]` pack/dcp and
  ms/pack vs the idle-GPU kernel time.
- Outcome: KV transfer p50 already near the non-DCP reference, or pack/dcp ~0.1 (dcpx10 level) -> the experiment is
  unnecessary; ms/pack far above the idle kernel time with pack dominating send time -> the experiment is decisive.

## Mechanism (evidenced)

Upstream location: in current sglang main the pack kernel wrapper lives in `python/sglang/kernels/ops/kvcache/pd_dcp_gather.py`
(`copy_mla_rows_into_pack`); the overlay that ran here had the call site in `disaggregation/common/dcp_pack.py`.

Code read of the overlay `try_pack_dcp_src` (stock): `torch.as_tensor(src_token_indices, device=...)` (pageable
H2D on the default stream), `gather_stream.wait_stream(default_stream)`, then `copy_mla_rows_into_pack`, which
builds `torch.tensor(metadata, device=...)` (another pageable H2D) per call, then `gather_stream.synchronize()`.
The measurements fit "queued behind the prefill forward": the kernel takes 0.66 ms idle against 77.6 ms in service,
and the no-wait step alone halved it to 40.9 ms with launch and sync now equal (~20 ms each). The remaining wait
disappeared once per-call metadata H2D was removed and the gather moved to a priority -1 stream (launch 0.06 ms).
This sequence comes from the sub-timers. Which device-side contention explains the remaining 40 ms was not
traced. The cached kernel stores the per-layer byte prefix in its metadata and computes the pack offset as
prefix x num_rows, so the metadata no longer depends on the row count and can be cached per
(pointers, widths, strides) key.

## Sub-items

### Pack ladder dcpx8c -> dcpx9 -> dcpx10 (experiment)
See the Result table. Each step changed one prefill mount + env. The dcpx9 sub-timers showed index copy 0.13 ms,
launch 20.82 ms, sync 19.89 ms per pack. dcpx9 was stopped during A1 to save time, so it has no score.

### Upstream revision #46819 (experiment, open)
Narrowed scope: cache one metadata layout per pack buffer (invalidated on pointer / width / stride / device
change), pinned contiguous row indices staged on the gather stream, high-priority stream for DCP pack buffers
only. Producer wait and completion sync retained. Remaining work listed on the PR: PP producer-readiness, CUDA,
isolated priority / pinned-index effect under concurrent prefill, overlap with #44724, #39768 and #43782.
Related shard PR (not ours): #42163.

### No-wait pack under PP (open, inference + second-hand check)
Open on our side. The teammate's real-acceptance pass (above) covers one PP4-prefill configuration with HiCache.
Its smoke `long_prefix_repeat` case targets exactly the early-send-after-prefix-hit path, but one pass on one layout
is not a proof for every path.

### Pack-buffer memory (code-read)
See Watch out. The logged buffer size also tells you the draft entry count: 79 entries (355.5 MB at chunk 8192)
when the NextN draft layer is sent, 78 (351.0 MB) when it is not.

### Mooncake HIP copy-stream priority (prepared, not run)
Same idea on the same-node HIP IPC path: `MC_HIP_STREAM_PRIORITY=high` on both legs with a rebuilt Mooncake
(the HIP copy-stream priority option was later filed as Mooncake draft PR #5005; its serving effect was never measured). It was prepared on 10-12 (the dryrun differed only in the image and the
env) and never run end to end. Status open; no number.

## Sources

- Pack-up dcpx-pack-fix-best (2026-10-23): README, opt.readme §1-§2, notes, results/summary.tsv,
  results/xfer_stats.txt, results/probes xsum8c / xsum9, patches/tests t_pack2 output, envs dcpx9 / dcpx10.
- Pack-up dcpx-xnode-dcp4decode (2026-10-22): results/summary.tsv (dcpx6).
- Debug ledger, entries 2026-10-22T14:2xZ .. 2026-10-23T04:4xZ (dcpx7b .. ppdc1).
- Patch inventory (2026-10-27): INDEX §S10, PR_STATUS (S10 / #46819), reviews S10 final body and GPU perf comment,
  patches/S10 diff.
- Teammate notes: 2p1d-v0522 README (10-23 04:49 plan A correctness), dcp4-improve README §2.2 (second-hand).
- Pack-up dcp4-pd (2026-10-22): spec/design pd_dcp_dsa §4 and t4_runbook (pack buffers).
- Pack-up v0521-prefill-mem-hicache-policy (2026-10-14): working process N1 (MC_HIP_STREAM_PRIORITY).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/dcp_pack.cached-metadata-priority-stream.patch` (unreleased historical overlay, diff or raw log).
