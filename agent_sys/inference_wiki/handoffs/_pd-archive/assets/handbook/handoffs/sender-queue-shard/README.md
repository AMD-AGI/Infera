# Sender transfer-queue sharding (one active worker per DP)

## Purpose

**What it is.** In SGLang PD disaggregation with the Mooncake backend, each prefill DP process sends KV through
`SGLANG_DISAGGREGATION_QUEUE_SIZE` (4 here) FIFO transfer queues. Each queue has one worker thread. A chunk's queue is
chosen in `MooncakeKVManager.add_transfer_request` as `sum(destination session ports) % len(queues)`. When every request
of one prefill DP goes to the same destination set, the key is constant. Two layouts did this on GLM-5.2: 1:1 DP-rank
affinity (prefill DPi -> decode DPi), and a DP1 decode such as DCP4, where every request goes to the same 4 decode
ranks. In both cases one worker per prefill DP did all of that DP's sends and the other three sat idle. Sharding by
the request id (`bootstrap_room`) spreads requests across the 4 workers. Each request's chunks still stay in one FIFO.
**The room must be hashed.** Plain `room % 4` is the prefill DP rank (the DP controller routes by
`bootstrap_room % dp_size`), so it is constant too.

**Bottleneck it addresses.** KV transfer is slow (high `prefill_transfer_kv_cache` / `kv_transfer_latency`), but the
wire or link is far below its capacity and the sender threads are busy or have long queue waits. This is
sender-side queueing, not bandwidth.

**Transferability:** [agnostic] for any SGLang PD + Mooncake deployment, for any model. The degenerate key appears
whenever a prefill rank's destination set is constant per rank: DP-rank affinity routing, or a DP1 decode such as DCP
or plain TP. The size of the effect depends on how long one transfer call takes on your path (HIP IPC same node, DCP
pack + RDMA fan-out, ...).

**Takeaway for a new model.** Run `py-spy dump` on a prefill scheduler under load and count the `transfer_worker`
threads that are active. Do this again after every change of decode layout or routing. If only one worker is active,
hash the room id (golden-ratio multiplicative hash, or splitmix64 as in upstream sglang PR #42163). Then A/B on the
score, on the transfer histograms **and on TPOT**. On GLM-5.2 it cut transfer time 1.9-4.6x (DCP p50 21.3 -> 11.3 s;
same-node avg 9.98 -> 2.16 s). It gave
+8.2 % under a DCP4 decode, where it was kept. It gave +7.5 % same-node, where TPOT also rose 13.3 -> 15.0 ms and the
user did not adopt it.

## Tree position

- Parent handoff: `kv-transfer` (KV transfer (Mooncake over RDMA / HIP IPC)).
- Child handoffs: none (leaf).
- Sub-items covered inline (see `## Sub-items`): sender structure (code facts), the degenerate-key root cause and the
  `room % N` aliasing trap, same-node `mix` A/B, DCP `hash` A/B, the per-request-FIFO ordering invariant, upstream status.
- Cross-links (edges): `found-by -> transfer-instrumentation`, `related -> dcp-pack-fix`.
  Siblings referenced in the text: `same-node-hip-ipc`, `transfer-event-gating`, `dcp-fanout-rails`,
  `transfer-metric-semantics`, `decode-dpa-vs-dcp`.

## How to run

Knobs. The local patches are bind-mounted over `srt/disaggregation/mooncake/conn.py`. In this KB their env names are
shown without the personal prefix the archived patches carry.

| knob | values | where | effect |
|---|---|---|---|
| `SGLANG_DISAGGREGATION_QUEUE_SIZE` | default 4 | prefill, upstream | number of FIFO transfer queues, 1 worker thread each, per prefill DP process |
| `XFER_SHARD` (v0.5.21 patch) | `dest` (= upstream) / `room` / `mix` | prefill env | queue = port sum % Q / `room % Q` / `((room * 0x9E3779B97F4A7C15) mod 2^64 >> 32) % Q` |
| `DCP_SHARD=room` (v0.5.22 overlay patch) | unset / `room` | prefill env | hashed room as above, **only** when a destination session has `requires_dcp_relayout`; otherwise stock port-sum |
| `XFER_LOG=1` | 0/1 | prefill env | log-only per-shard per-minute stats (enq/deq, queue wait, `batch_transfer_sync` calls/blocks/GiB/wall, busy) |
| upstream alternative | sglang PR #42163 (open draft) | — | shards Mooncake transfers by bootstrap room with splitmix64 |

Procedure (a guide, not a checklist; one variable at a time on the same nodes keeps the A/B readable). The patch is
cheap, but each bench run is a 3600 s AgentX run on the full deployment, so steps 1-2 come first and often decide the question:
1. **Analyze before running** (see `## Open directions` for what to read and search). Read the shard rule in your
   image: `grep -n "shard_idx\|transfer_queues\|QUEUE_SIZE" .../mooncake/conn.py`, and how the DP controller routes
   (`grep -n "bootstrap_room %" .../data_parallel_controller.py`). If the routing modulus and the queue count share
   factors, `room % Q` is constant per DP. Also check the per-item wait gating (`transfer-event-gating`).
2. **Measure worker spread** on an existing run under steady load: `py-spy dump` each prefill scheduler PID and count
   the `transfer_worker` threads that are not idle in `queue.get`, or enable the per-shard log and count distinct
   `shard=` values per DP per minute. One active worker per DP means the key is degenerate. If several workers are
   already active, or the transfer stage is small next to TTFT, this lever is probably not the one to spend on.
3. **Apply the hashed-room shard** (`items/code/`): `mix` on v0.5.21, `DCP_SHARD=room` on the DCP overlay, or
   PR #42163. Keep every chunk of a request in one queue (correctness; see Watch out).
4. **Dryrun and token-diff** the launch against the reference if your harness supports it; ideally only the conn.py
   mount and one env differ.
5. **Run the AgentX bench** at the reference concurrency and read what helps the decision, e.g.:
   - score, qps and ISL mean;
   - prefill `transfer_kv` stage p50/p90/avg and `kv_transfer_latency` p50/p90;
   - TTFT p50/p90 and TPOT;
   - `prefill_forward` avg and `decode_transferred`;
   - decode running requests;
   - py-spy active workers.
6. **Decision rule.** Keep the change if the score gain is above the run-to-run band (~3 % on this setup), the
   transfer stage drops, and TPOT stays within your latency budget. If TPOT matters, or prefill/decode interference
   would confuse later analysis, record it as "gain available, not adopted" (this is what happened same-node).

`items/command` has the apply + measure commands with placeholders.

## Result

Score = AgentX `total_tput_tps` per GPU (tok/s/chip), 3600 s, sim MTP acceptance 3.61. Correctness was not
evaluated: simulated acceptance is not correctness. n = 1 per arm. Run-to-run / node-to-node spread is about 3 %
(pack-up estimate). dcpx6 A1 vs A2 on the same stack differed by 4.3 % (19,691 vs 18,846).

**A. Same node, v0.5.21, 1P1D P4D4 on one 8-GPU node, TP4/DP4 DPA both legs, OffloaderV2 G4, C56, HIP IPC transport
(2026-10-19).** Run labels: `g4xb5` = R1 baseline with stock sharding; `g4xm4` / `g4xm3` = R2 with hashed room (`mix`).

| run | shard | node | score (A2, scored) | delta vs g4xb5 | qps | ISL mean | TTFT mean (s) | TPOT (ms) | transfer_kv p50/p90/avg (s) | kv speed p50 (GB/s) | prefill_forward avg (s) | decode_transferred p50 (s) | decode alloc p90 (ms) | status | evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g4xb5 | dest (upstream) | <node-A> | **21,262** (A1 20,606) | ref | 1.223 | 138,105 | 20.59 | 13.3 | 7.31 / 21.76 / 9.98 | 0.86 | 4.18 | 15.17 | 573.6 | reference | experiment |
| g4xm4 | mix | <node-A> | **22,854** (A1: no JSON, quota error) | +7.5 % | 1.372 | 132,321 | 14.83 | 15.0 | 1.89 / 4.01 / 2.16 | 3.09 | 4.62 | 7.96 | 1.2 | rejected (user decision, not a perf rejection) | experiment |
| g4xm3 | mix | <node-B> | 22,495 (A1 21,769) | +5.8 % (different node, computed) | 1.329 | 134,476 | 15.88 | 14.4 | 1.96 / 4.12 / 2.22 | 2.94 | 4.82 | 8.31 | 400.7 | supporting | experiment |

Per-shard log, same node:
- **dest (g4xb5):** every DP used 1 shard. Per-DP 5-min rates were mostly 1-4 GiB/s (range 0.2-4.2) and the single
  worker was busy mostly 50-100 %. Queue wait mean reached 25.8 s (DP3, one 5-min window).
- **mix (g4xm4):** after warm-up 4 shards per DP, wait mean 0.07-0.57 s (warm-up windows: 2-4 shards, wait
  0.80-1.33 s). Only ~30 min of mix log was captured (disk quota), so the steady-state mix sample is 3 windows.
- **Warm-up (first ~10 min):** ~0.2-0.3 GiB/s per DP in both modes.

Earlier same-node pair at C40 (2026-10-10, single runs):
- **e2e** (dest): 19,565. One shard per DP, worker busy ~75-100 %, 0.4-2 GiB/s per shard, wait mean up to 7-17 s.
- **e2f** (plain `room % 4` **plus** a second change: a local prefill patch that records the non-final-chunk
  wait event at launch instead of after the next forward): 19,864. Still one shard per DP (DPi -> shard i), so this
  run did not test spreading, and the +1.5 % (computed) is not attributable to either change (two variables, inside
  the ~3 % band).

**B. Cross node, v0.5.22 overlay 93034eba91, prefill TP4/DP4 DPA on <prefill-node> -> decode TP4 EP4 DP1 + DCP4 on
<decode-node>, Mooncake RDMA, C56, A1 (2026-10-22).** Run labels: `dcpx6` = first complete DCP4 run (stock shard);
`dcpx7` = plain `room % 4`; `dcpx7b` = hashed room.

| run | shard | score (A1) | delta vs dcpx6 A1 | qps | TTFT p50/p90 (s) | TPOT (ms) | kv_transfer_latency p50/p90 (s) | transfer_kv stage p50/p90 (s) | active workers / prefill DP (py-spy) | status | evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dcpx6 | stock (port sum) | **19,691** (A2 18,846) | ref | 1.163 | 19.82 / 45.52 | 15.6 | 21.29 / 39.53 | 18.29 / 49.41 | 1 | reference | experiment |
| dcpx7 | `room % 4` | stopped in A1, no score | — | — | — | — | — | — | 1, a different thread per DP (DP0..3 -> Thread-5..8) | void (did not test the idea) | experiment |
| dcpx7b | hashed room | **21,302** | **+8.2 %** | 1.315 | 11.13 / 36.99 | 16.7 | 11.29 / 28.99 | 8.94 / 40.65 | 2-4 | **kept** (in all later DCP rounds) | experiment |

More detail on dcpx7b vs dcpx6:
- **First 15 min of profiling:** decode running 17.2 vs 14.4; decode gen throughput 1,174 vs 1,071 tok/s; decode
  transfer queue 18.0 vs 22.9.
- **RDMA:** tx stayed ~2.5-3.9 GB/s per rail (dcpx6 2.46, dcpx7 2.6, dcpx7b 2.69 in A1 and 3.1-3.9 in A2) with
  rails balanced, against a rail capacity of ~38 GB/s. The wire was not the limit.
- **py-spy timing:** the dcpx6 "1 active worker" observation comes from its A2 probes (10 dumps x 4 schedulers);
  dcpx7 and dcpx7b were probed in A1.
- **CPU:** each of the 4 transfer workers per rank was ~100 % busy, spinning in `getBatchTransferStatus`. That is
  waiting, not work.
- **What remained:** transfer p50 was still 11.3 s vs 1.0 s on the DPA reference. The next limit was the DCP GPU pack
  (`dcp-pack-fix`: 21,302 -> 19,997 with prefill MTP + stats, then 24,753 with the pack fix).

**Headline:** under a DCP4 decode, hashed-room sharding gave 19,691 -> 21,302 (+8.2 %, n = 1, above the ~3 % band) and
was kept. Same-node it gave +7.5 % with TPOT +1.7 ms and was not adopted.

**Where it was and was not active later.** The DCP patch only re-shards when a destination needs DCP relayout (code
read of the patch). The later DPA4 decode rounds (dpax1, 26,321) ran with stock sharding even though the mount was
present. g3x1 (DPA4, stock shard, cross-node) had kv_transfer_latency p50 1.00 s. The final best stack's optimization
ledger has no entry for this shard (text search); whether it is active there is not recorded.

## Environment

- Hardware: 8 x MI355X per node (gfx950), RDMA NICs on isolated rails (cross-node set). Same-node set: one node,
  prefill GPU0-3 and decode GPU4-7 over HIP IPC / XGMI.
- Software, same-node set: `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches). sglang upstream commit
  `11b1fb21de` (`0.5.21.dev20261008+g11b1fb21de`); Mooncake `faae8dd4` + PR #4340 HIP IPC port; InferenceX AgentX bench
  `918524ff94`.
- Software, DCP set: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches) with sglang overlay `93034eba91` on
  both legs. Server-info version `0.5.22.dev20261020+geae134d61f`. Mooncake `faae8dd4` + PR #4340 port +
  dest-local-rail / dest-pinned-HCA / IB-timeout patches (a teammate's).
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`), EAGLE MTP 5/1/6, `SGLANG_SIMULATE_ACC_LEN=3.61`.
- Full placeholder environment: `items/env/environment.md`.

## Watch out

- **Shard by request, never by chunk.** The receiver needs per-request FIFO: non-final chunks before the final one,
  aux/Success last. Hash `bootstrap_room` so that all chunks of a room land in one queue. Failed-session early abort
  is checked per chunk in the worker, so it still works in any queue (code read).
- **`room % N` aliases with the DP routing.** The DP controller sends a request to DP `bootstrap_room % dp_size`
  (`data_parallel_controller.py:883` in the overlay). With dp_size 4 and 4 queues, `room % 4` equals the DP rank.
  Two runs wasted on this: e2f same-node and dcpx7 cross-node. Use a multiplicative or splitmix hash.
- **Re-check after every layout change.** Under DPA4 + 1:1 affinity the stock key is also one-worker-per-DP (same code rule;
  measured same-node, not py-spied cross-node), but cross-node transfer was cheap there (p50 ~1 s). Switching the decode to DCP4 (DP1) made the same one-worker path the bottleneck
  (p50 21.3 s). The DCP patch is gated on `requires_dcp_relayout`, so it does nothing for DPA destinations.
- **TPOT can rise.** Same-node mix TPOT went 13.3 -> 15.0 ms and prefill_forward avg 4.18 -> 4.62 s. DCP dcpx7b TPOT
  went 15.6 -> 16.7 ms. Measured alongside: decode running 14.4 -> 17.2 (DCP, first 15 min of profiling). Whether more
  running requests (or, same-node, copies competing with compute) cause the TPOT rise is inference; mechanism not
  established. The user rejected same-node mix because P/D interference hampers analysis, not because
  of the score. Do not re-propose it on that setup without the user.
- **Mix drift.** ISL mean moved (138,105 -> 132,321) between the same-node arms. Judge by qps + stage histograms +
  TPOT, not only the score.
- **Check the wait gating first.** On 2026-10-10 part of the dest-mode queue wait (size not measured) came from a local patch that
  over-waited on the non-final-chunk event (code read; fixed in e2f together with the `room % 4` change, so e2f is a
  two-variable run). Fix gating before measuring the shard lever.
- **Single runs.** n = 1 per arm. g4xm4 A1 has no score (the bench wrapper died on a disk-quota error). dcpx7 was
  stopped without a score. The mix log covers ~30 min.
- **Simulated acceptance (3.61) hides KV corruption.** Before trusting a new transfer path, do a correctness run with
  `--disaggregation-enable-kv-checksum` on both legs (built into v0.5.21; cost not measured).
- **A worker at ~100 % CPU is not proof of work.** Mooncake `batch_transfer_sync` spins in `getBatchTransferStatus`.
  Use py-spy stacks plus per-call wall/wait, not `top`.
- **Mooncake has no per-transfer timing log** without a `WITH_METRICS` build. The per-shard log was a conn.py mount.
- **Do not fork upstream.** sglang PR #42163 (open draft, external author) implements the same room shard with
  splitmix64. Our data was posted there as a comment. Prefer tracking it over a competing PR.
- **Hash detail.** The DCP patch omits the `mod 2^64` mask. `((room*K) >> 32) % 4` reads bits 32-33 of the product,
  which the mask does not change. Same result (arithmetic check).
- **Layer-group parallel submission (k-way) gave no gain** (~6.5 us/block serialized process-wide; microbench).
  Concurrency has to come from separate requests on separate workers, not from splitting one call. See
  `transfer-event-gating`.

## Open directions

GLM-5.2 numbers here are priors, not rules.
- **Not tried / not isolated.** `SGLANG_DISAGGREGATION_QUEUE_SIZE` stayed at 4 in every recorded run. All arms are
  n = 1 (no replicate of dcpx7b or g4xm4). The hashed shard was never run against a cross-node DPA4 decode (the DCP
  patch is gated on `requires_dcp_relayout`), and stock DPA4 cross-node was not py-spied. Whether the shard is active
  on the final best stack is not recorded. No kv-checksum run of the hashed path is recorded. Why TPOT and
  prefill_forward rose is open. Same-node mix is parked by a user decision, not by data.
- **When the conclusion could flip (inference).** The gain tracks per-call transfer cost: on a path where transfer is
  already cheap (cross-node DPA p50 ~1.0 s) it may be small. If routing is not 1:1 DP affinity and the decode has
  several DP ranks, the stock port-sum key may already spread. If decode binds, faster transfer can mostly raise
  decode running/TPOT rather than the score.
- **If this lever stalls, go structural:** the decode layout (`decode-dpa-vs-dcp`: DPA4 beat DCP4 once transfer was
  fixed), the next transfer limit (`dcp-pack-fix`, `dcp-fanout-rails`), fewer bytes per turn
  (`context-resend-decode-radix`: transfer MB p50 864 -> 45 with decode radix), cross-node instead of same-node HIP IPC
  (`same-node-hip-ipc`), and the wait gating (`transfer-event-gating`).
- **Cheap analysis before a GPU run on a new model.**
  - Code (LSP/serena): `MooncakeKVManager.add_transfer_request`, `transfer_worker` and the `batch_transfer_sync` call in
    `srt/disaggregation/mooncake/conn.py`; the `bootstrap_room % len(workers)` routing in `data_parallel_controller.py`.
  - Upstream: `gh pr view 42163 -R sgl-project/sglang` (room shard, splitmix64) and `gh search prs "mooncake transfer
    queue shard"`; check whether your image already contains #42163 or an equivalent.
  - Traces/metrics: py-spy active `transfer_worker` count per prefill DP; `transfer_kv` stage and `kv_transfer_latency`
    quantiles vs TTFT; per-shard queue wait vs call wall (GLM-5.2: wait ~5.6x wall); RDMA tx per rail vs capacity
    (GLM-5.2: 2.5-3.9 of ~38 GB/s).
  - Decisive vs unnecessary: one active worker, queue wait >> call wall and an idle wire make the A/B worth its hour;
    several active workers, a small transfer stage, or a busy wire make it unnecessary.

## Mechanism (evidenced)

- **Code read (sglang `11b1fb21de` and overlay `93034eba91`, `disaggregation/mooncake/conn.py`).**
  - The sender per prefill DP process has `SGLANG_DISAGGREGATION_QUEUE_SIZE` FIFO queues, one `transfer_worker` thread
    each.
  - `add_transfer_request` puts a chunk on `sum(int(port) for dst sessions) % len(queues)`.
  - Each chunk is one blocking `batch_transfer_sync`.
  - The `THREAD_POOL_SIZE` executor is used only on the custom-mem-pool path (NVLink/Barex), not on ROCm.
  - DP routing: `target_rank = bootstrap_room % len(workers)`.
- **Experiment.**
  - The per-shard log showed 1 shard per DP with dest and room, and 4 with mix.
  - py-spy showed 1 active worker per DP with stock and with `room % 4` (a different thread per DP), and 2-4 with
    hashed room.
  - Transfer stage: avg 9.98 -> 2.16 s same-node; p50 21.3 -> 11.3 s DCP.
- **From production stats (2026-10-10, C40, dest), inference.** Per call wall mean 0.24 s, queue wait call-weighted
  mean 1.34 s (~5.6x wall). Each queued item first waits for its own chunk's compute event. The single worker therefore
  blocks later, already-computed items, which makes "more workers per destination" the lever rather than faster copies.
  - **Confound found right after (code read, same day).** Part of that wait was self-inflicted: a local recipe patch
    recorded the non-final-chunk wait event after the NEXT forward had been launched, so every queued item over-waited
    (head-of-line). Recording it at launch removed the over-wait (log: event already complete at hand-over for 42/42
    non-final chunks). After that the single worker was ~100 % busy inside `batch_transfer_sync` itself (copy
    throughput limit, same-node). Before blaming sharding, check whether the per-item wait gating is correct (sibling
    `transfer-event-gating`).
- **Not established:** why mix raised TPOT and prefill_forward same-node.

## Sub-items

### Sender structure (code facts, v0.5.21)
- **Queues and calls.** 4 FIFO queues x 1 thread per prefill DP. One blocking `batch_transfer_sync` per chunk, all
  layers in one batch.
- **HIP transport.** `hipMemcpyAsync` per block over 64 streams, then serial event sync.
- **Production call shape** (2026-10-10): ~75 blocks/call, one contiguous run per layer buffer per chunk. Avg block
  ~9 MiB (16,384 tok x 576 B). Later g4tune: 76-78 blocks of 4.6-5.4 MiB.
- **Full context every request.** The whole context is sent each request (decode prefix reuse is off with EAGLE; see
  the `kv-transfer` parent).

### Root cause: constant shard key
- **dest.** With 1:1 DP-rank affinity, or a DP1 decode, the destination set of a prefill DP never changes. The port
  sum is then constant: 1 queue, 1 worker, strict FIFO.
- **room.** `room % 4` equals the DP rank under 4-way DP routing, so it is also constant.
- **Lesson.** Any shard key correlated with the routing key collapses. Hash it.

### Same-node `mix` A/B (v0.5.21) — gain, not adopted
Table A above. The transfer stage dropped 4.6x at avg and TTFT mean fell 20.6 -> 14.8 s. TPOT rose and prefill
forward slowed. The user decided on 2026-10-20 that same-node stays on `dest`.

### DCP `hash` A/B (v0.5.22 overlay) — kept
Table B above. Kept in every later DCP round (dcpx8c..dcpx12; DCP best dcpx11 25,197 with the pack fix and graph
changes). After it, the transfer bottleneck moved to the DCP pack (`dcp-pack-fix`).

### Ordering invariant
- **Per-request FIFO.** Ordering correctness only needs per-request FIFO, not per-destination FIFO.
- **Validation.** The patch validates its env at import and raises `ValueError` on an unknown value.

### Upstream status
- **sglang PR #42163** "[PD] Shard Mooncake transfers by bootstrap room" is an open draft by an external author,
  using splitmix64.
- **Our part.** The evidence (dcpx6 -> dcpx7b, g4tune dest -> mix including the TPOT regression) was posted there as
  a comment. No duplicate PR was filed. The per-shard logging is local tooling and should not be upstreamed.

## Sources

- **pack-up v0521-g4tune-xfer (2026-10-20):** README §Result, notes §1-§2, patches/README §0001/0002, results.csv,
  xfer_sum.g4xb5_g4xm4.txt, config.xferfix2.
- **pack-up dcpx-pack-fix-best (2026-10-23):** opt.readme §2, notes §1/§3, results/summary.tsv.
- **pack-up dcpx-xnode-dcp4decode (2026-10-22):** README, results/summary.tsv (dcpx6).
- **pack-up v0521-1p1d-agentx-c44 (2026-10-12):** working_process R033-R036, R039 cont., R040 (e2f config).
- **pack-up ppdc-pp4-dcp4 (2026-10-23):** config.dcpx (DCPX_SHARD knob).
- **patch inventory (2026-10-27):** INDEX §S03/§S11, PR_STATUS, reviews/PR42163-evidence-comment.
- **v0.5.21 debug ledger:** entries 2026-10-19 05:5x, 06:2x, 10:5x, 18:2x, 22:2x and 2026-10-20 01:2x; dcpx entries
  2026-10-22 11:29-15:47.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/dcp-hashed-room-shard.patch` (unreleased historical overlay, diff or raw log).
- `items/code/xfer-shard-dest-room-mix.v0521.patch` (unreleased historical overlay, diff or raw log).
