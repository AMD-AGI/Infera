# DCP pack timing with cached metadata and a no-wait gather stream

Only pack timing is qualified. The no-wait bundle used simulated acceptance 3.61. Producer ordering on PP layouts remains unproven. SGLang PR #46819 retained the producer wait and completion sync, so its metadata microbenchmark cannot establish the same transfer or serving gains.

This node is one KV-transfer lever. It applies when the decode leg uses decode context parallelism (DCP) and the prefill is a non-DCP layout, so each prefill rank must gather its strided KV rows into a dest-contiguous staging buffer (the "DCP pack", `try_pack_dcp_src` in SGLang `disaggregation/common/dcp_pack.py`) before every RDMA send to each decode rank. Transferability: **[layout:DCP under PD]** (MLA, or GQA with kv_heads < attn_TP; measured on MLA). The mechanism behind it is **[agnostic]**: any small staging kernel on the KV-send critical path that waits on the compute default stream picks up the prefill forward's latency.

On GLM-5.2 (MI355X, SGLang overlay 93034eba91, cross-node <prefill-node> -> <decode-node>, AgentX C56), changing only the decode leg to DCP4 (dcpx6, the first DCP4 cross-node run) gave 19,691 tok/s/chip, against 25,524 with the DPA4 decode (g3x1, the previous best stack). KV transfer p50 was 21.29 s against 1.00 s, and the wire was mostly idle. The measured pack comparison held sender-queue sharding fixed. Log-only timers at the send boundary then showed the GPU pack taking **91 % of send time, 77.6 ms per pack**. The kernel itself takes 0.66 ms on an idle GPU, so most of the 77.6 ms was not kernel work (read as queueing; the wait itself was not traced). The fix keeps pack metadata cached on the device, stages the row indices pinned and non_blocking, runs the gather on a priority -1 stream, and drops the default-stream wait. Pack time went 77.6 -> 0.6 ms and KV transfer p50 12.29 -> 0.93 s. The unqualified serving score went 19,997 -> 24,753 (+23.8 %, one run each, simulated acceptance 3.61).

## Source and conditions

Original recorded handoff: `dcp-pack-fix`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| dcpx8c | 77.6 ms/pack; KV transfer p50 12.29 s | Matched pack baseline |
| dcpx10 | 0.6 ms/pack; KV transfer p50 0.93 s | dcpx8c 77.6 ms/pack; 12.29 s |

Unqualified serving score, one run each, simulated acceptance 3.61: dcpx8c 19,997, dcpx10 24,753.

## Procedure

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

## Applicability

Measured on GLM-5.2-MXFP4 (MLA + DSA indexer, EAGLE 5/1/6) on MI355X with an SGLang v0.5.22-dev ROCm image and overlay `93034eba91`: a cross-node TP4/DP4 DP-attention prefill sending over Mooncake RDMA with dest-local rails to a TP4 EP4 DP1 decode with `--dcp-size 4`, AgentX C56, 3600 s, one A1 run per round, simulated acceptance 3.61. It applies where a non-DCP prefill packs strided KV rows for each DCP decode rank (MLA, or GQA with kv_heads below attention TP). Only pack timing is qualified; end-to-end output correctness was not established on the measured stack.

## Watch out

1. Quote the +23.8 % only for the historical no-wait bundle (dcpx8c 19,997 -> dcpx10 24,753, one run each). SGLang PR #46819 keeps the producer wait and the completion sync and has only a metadata microbenchmark, so the stack number does not apply to it.
2. Removing the default-stream wait is an ordering hazard. Readiness then relies on `TransferKVChunk.wait_event` or on queueing after the forward, and under a PP prefill with overlap off the early cached-prefix send has no wait event, so re-verify your layout with a smoke test including a long-prefix repeat, GSM8K and real acceptance.
3. Keep `gather_stream.synchronize()` before the RDMA send. The pack buffer is reused peer after peer.
4. Treat every score as throughput only. The rounds used simulated acceptance 3.61 and one run per round against an about 3 % run-to-run spread, and the cached-metadata and priority-stream halves were applied together, so their separate effects are unknown.
5. Keep the transfer-stats wrappers log-only and change one variable per round. dcpx8c added prefill MTP and the stats wrappers together, so its change from the previous round is not attributable to either.
6. Budget the pack buffers. Each prefill rank allocates four (one per transfer queue, `SGLANG_DISAGGREGATION_QUEUE_SIZE=4`) on the first DCP decode registration, after KV sizing: about 1.4 GB per GPU at 8192 tokens per rank and about 6 GB at a per-rank chunk of 32768 (arithmetic); lower the prefill `--mem-fraction-static` and grep `PD DCP pack buffers allocated`.
7. The pack fix alone did not make the DCP4 decode beat the DPA4 decode on GLM-5.2. Choose the decode layout on its own evidence.
8. Quote sub-timers from the full profiling window. Early-window sub-timer readings of an intermediate round differed from its full-window values.
