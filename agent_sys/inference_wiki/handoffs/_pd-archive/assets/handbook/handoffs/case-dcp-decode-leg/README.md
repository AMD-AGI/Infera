# Phase 4 (10-21..10-23): DCP4 decode leg, transfer fixes, PP4 prefill, verdict DPA4

## Purpose

This is a **case** node: the three-day campaign (2026-10-21..23) in which the GLM-5.2 PD stack tried decode context
parallelism (DCP4: decode TP4 EP4 DP1 + `--dcp-size 4`) instead of DP attention (DPA4: decode TP4 / DP4 with
`--enable-dp-attention`) on the decode leg, on an MLA/DSA model with MTP (EAGLE) under AgentX (long-context
agentic, closed loop, heavy prefix reuse). Transferability: **[specific]** for the numbers; the method lessons
below are **[agnostic]**, and the DCP-specific parts are **[arch:MLA/DSA + MTP]**.

What happened, in order:
1. Same-node, decode only changed to DCP4 (the "r-series", 10-21): best scored 18,321 tok/s/chip vs 22,114 with
   the DPA4 decode (-17.2 %); target 20k not met.
2. Cross-node, our best stack (g3x1 = the cross-node DPA4 best, 25,524 at C56) with ONLY the decode leg swapped to
   DCP4 (dcpx6): 19,691 (-22.9 %). Per-request decode was faster, but KV transfer p50 was 21.3 s vs 1.0 s.
3. Two prefill-side transfer fixes (hashed transfer-queue shard, then the DCP pack fix) and a decode graph trim took
   DCP4 to 25,197 (dcpx11). The DPA4 arm on the same new prefill/image/rails (dpax1; decode mem 0.95 vs 0.85, max-running 96 and graph 64
   also differ) scored 26,321: DCP4 still -4.3 %.
4. PP4 x TP1 prefill + DCP4 decode (ppdc, several prefill changes at once) reached 27,426 at C56 and 31,128 at C72.
   PP4 prefill + DPA4 decode (ppda1) then scored 34,288 at C80 vs 31,076 for DCP4 at C80 (-9.4 % for DCP; a bundle: the
   DPA4 arm also ran decode mem 0.95 vs 0.88, graph max 64 vs 96 and no empty_cache patch).
5. Verdict of record: on these runs the DPA4 decode won; the later 37-48k stacks all use PP4 prefill + DPA4 decode.

Takeaway for a new model: when you trial a new decode layout, change one leg of a known-good PD stack, and read the
per-stage histograms (KV transfer latency, prefill transfer stage, decode running count), not only TPOT. A decode
layout that changes the prefill -> decode fan-out (here each prefill rank must send to every decode rank) can lose end
to end on the transfer path even when its per-request decode is faster. Fix the transfer, then run the old layout as a
control on the *same* new stack before you declare a win. Choose the decode layout by the end-to-end score (total
tok/s per chip) at each layout's best concurrency, not by TPOT. Re-sweep concurrency after every structural change.

## Tree position

- Parent handoff: `glm52-case-study` (GLM-5.2 case study: the 20.7k -> 48.2k climb), under `root`.
- Child handoffs: none.
- Sub-items covered inline (no separate tree nodes; see "Sub-items"): S1 the same-node DCP4 r-series and its
  step-time planning model; S2 cross-node bring-up dcpx1-dcpx6 (memory aborts, rails); S3 the transfer collapse and
  its two fixes (dcpx7b, dcpx10); S4 graph trim and decode mem (dcpx11, dcpx12) and the DPA4 control (dpax1);
  S5 the parallel same-node runs with a teammate's v0.5.22 config (S1/S2/S3) and the decode mem > 0.85 work (S2n);
  S6 PP4 prefill + DCP4 (ppdc1-4) and its concurrency sweep; S7 PP4 prefill + DPA4 (ppda1), the verdict.
- Cross-links (edges, from the tree):
  - `exercised -> decode-dpa-vs-dcp` (Decode layout: DPA4 vs DCP4; the lever-level verdict and DCP step anatomy)
  - `exercised -> dcp-pack-fix` (DCP pack fix: cached device metadata + priority stream, +23.8 %)
  - `exercised -> allocator-empty-cache` (caching-allocator reserve growth and the all-rank empty_cache patch)
  - `exercised -> prefill-pp4-tp1` (PP4 x TP1 prefill instead of TP4/DPA4 prefill)
  - incoming: `dcp-pack-fix` is `part-of -> case-dcp-decode-leg`; `decode-dpa-vs-dcp` has `history -> case-dcp-decode-leg`.
- Siblings worth reading with it: `case-crossnode-g3x1` (the stack this phase started from), `case-llrepro-48k`
  (what came after, on PP4 + DPA4), `sender-queue-shard` (fix 1), `rail-pinning` (cross-node fan-out rails),
  `dcp-step-levers` and `dcp-on-pd-enablement` (DCP decode step knobs and the porting checklist),
  `decode-max-running-graph-bs` (graph capture set), `prefill-mtp-seed` (prefill carries the EAGLE flags),
  `concurrency-sweep`.

## How to run

This case is a procedure, not a single knob. To repeat the experiment on a new model (MLA/DSA-like attention, MTP,
PD over RDMA), `items/command` has the exact flags in placeholder form.

Knobs that define the DCP4 decode leg (as they ran, DSA-DCP sglang overlay = upstream main fda84f80b7 + sglang PR #44322 + local DCP-PD commits, v0.5.22-dev):

| knob | value | leg |
|---|---|---|
| `--tp-size 4 --ep-size 4 --dcp-size 4`, no `--enable-dp-attention`, no `--dp-size` | DCP needs attn_tp % dcp == 0, so no DPA | decode |
| `SGLANG_DSA_DCP_KEEP_KV_B_BF16=1` | keep kv_b in BF16 (q-projection replication path) | decode |
| `SGLANG_DSA_DCP_SPLIT_DECODE_INDEXER=1`, `SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON=1` | split DSA indexer with Triton merge | decode |
| custom all-reduce ON (no `--disable-custom-all-reduce`) | the r5b recipe; a teammate measured it costs ~14 GiB/GPU under DCP (second-hand) | decode |
| `--mem-fraction-static` | 0.85 (0.87 ran; 0.90 / 0.92 abort without the empty_cache patch; 0.88 with it) | decode |
| `--cuda-graph-max-bs-decode 96 --cuda-graph-bs-decode 1 2 4 8 12 16 24 32 40 48 64 80 96` (dcpx11, max-running stayed 128); `--max-running-requests 96` = graph max from ppdc1 on | dcpx11 graph trim (was 128 / 35 sizes); ppdc: no eager full-width DSA buffers above graph bs | decode |
| router `INFERA_PD_DP_RANK_AFFINITY=false` | decode has one DP rank; affinity would route to ranks 1-3 that do not exist | router |
| `--disaggregation-ib-device` = all four rails on both legs, `MC_TE_FILTERS` = all four, `MC_ENABLE_DEST_DEVICE_AFFINITY=1`, `MC_ENABLE_DEST_LOCAL_RAIL=1`, `MC_IB_TIMEOUT=18` (rebuilt Mooncake), `MC_MAX_MR_SIZE=1073741824` | cross-node fan-out: every prefill rank sends to all 4 decode ranks | both |
| prefill carries the decode EAGLE flags (`--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6`) | draft-layer KV for prompt tokens is produced on the prefill (from dcpx8) | prefill |
| hashed transfer-queue shard + DCP pack fix (local patches, mounted into the prefill only) | see `sender-queue-shard`, `dcp-pack-fix` | prefill |
| `SGLANG_SIMULATE_ACC_LEN=3.61` | simulated acceptance: throughput only, output not correct | decode |

Suggested order (a guide, not a gate: skip or reorder steps when your evidence already answers them; the KB checks
are a minimum bar, and polishing trivia is a waste of tokens. One variable per round where you can):
0. Desk analysis first, because a layout trial costs days of GPU time here (details in "Open directions"): read the
   fan-out and sender-queue code paths, the per-token memory account and the decode KV usage you already have, and
   search upstream. Run the GPU trial only if it can tell named hypotheses apart (e.g. "decode KV-bound, DCP capacity
   pays" vs "step slower, DCP loses"); if the paper account already rules DCP out, record that and move on.
1. Pick a scored, known-good PD stack as the reference (here g3x1, A1 25,524 / A2 25,376 at C56). Keep its prefill
   as it is and change only the decode leg, so a regression is localized. If the new layout needs a new image or
   engine overlay, put it on both legs and check which of your prefill patches the overlay already contains.
2. Dry-run and diff the launch lines against the reference (ideally only the decode flags, decode env, router
   affinity and rails differ). Read free device memory after init on the decode (startup log) before you raise
   mem-fraction: that protects against the HSA abort below.
3. Run one bench at the reference concurrency. Read: score, client TPOT and TTFT, `kv_transfer_latency` p50/p90,
   prefill `transfer_kv` stage, `kv_transfer_speed`, decode running count from `Decode batch` lines, prefill
   inflight / waiting gauges, decode transfer-queue gauge (`items/command` step 3).
4. If TTFT and KV transfer latency blow up while TPOT is flat, the loss is on the handoff path. Instrument the send
   boundary (queue / pack / RDMA call / sync) before touching the network; fix the sender-side serialisation first
   (`sender-queue-shard`), then the staging kernel (`dcp-pack-fix`).
5. Once the transfer is back to the reference latency, run the old decode layout as the control on the same new
   stack (image, overlay, prefill, rails, stats logging as equal as you can make them). This pair is what answers
   "is the new layout better"; on GLM-5.2 the DPA4 arms still differed in decode mem / graph / max-running.
6. If the prefill becomes the limit (prefill queue p90 of seconds), change the prefill (here PP4 x TP1), then run both
   decode layouts again on it and re-sweep concurrency.
7. Decision guide: keep the new decode layout if it beats the control on the same stack by more than the run-to-run
   spread (~3 % here) at the concurrency where each peaks, with transfer latency not worse; otherwise keep the old
   layout, record the new one's ceiling, and look at the structural options in "Open directions" rather than
   stacking more one-knob rounds inside the noise band.

## Result

All runs: GLM-5.2-MXFP4, MI355X, AgentX (closed loop, 3600 s unless noted), score = total tok/s / 8 GPUs
("tok/s/chip"), simulated acceptance 3.61 (no correctness claim), **one bench per row** unless noted. Run-to-run /
node-to-node spread is ~3 % (pack-up estimate); the only replicate pair here is g3x1 A1/A2 (25,524 / 25,376).

### Cross-node 1P1D P4D4, <prefill-node> GPU0-3 -> <decode-node> GPU0-3, Mooncake RDMA

| run | prefill | decode | change vs previous | C | score | delta | TPOT ms | TTFT p50/p90 s | KV xfer p50/p90 s | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g3x1 | TP4/DPA4, OffloaderV2 G3, HiCache 260 GB, v0.5.21 image | DPA4, mem 0.95 | reference (previous best) | 56 | 25,524 (A2 25,376) | - | 15.9 | 4.28 / 21.96 | 1.00 / 1.95 | 10-21 | reference | experiment |
| dcpx2 | g3x1 prefill on the v0.5.22 overlay | DCP4, mem 0.85, max-running 64 | decode only -> DCP4 | 56 | none (stopped in A1) | - | ITL ~21.0 (last 60 s) | - | - | 10-22 | void | experiment |
| dcpx3 / dcpx4 | same | DCP4, mem 0.92 / 0.90, max-running 128, graph 128, index_share on, rail patch image | memory up | 56 | aborted (HSA OUT_OF_RESOURCES 7 / 12 min into profiling) | - | - | - | - | 10-22 | void | experiment |
| dcpx6 | same | DCP4, mem 0.85, max-running 128, graph 128 | mem back to 0.85 | 56 | 19,691 | -22.9 % vs g3x1 | 15.6 | 19.82 / 45.52 | 21.29 / 39.53 | 10-22 | baseline | experiment |
| dcpx7 | + transfer queue shard by `bootstrap_room % 4` | same | shard attempt | 56 | "changed nothing" (room % 4 = prefill DP rank) | - | - | - | - | 10-22 | rejected | experiment |
| dcpx7b | + shard by hashed `bootstrap_room` | same | fix 1 | 56 | 21,302 | +8.2 % vs dcpx6 | 16.7 | 11.13 / 36.99 | 11.29 / 28.99 | 10-22 | kept | experiment |
| dcpx8c | + prefill MTP flags + log-only transfer stats | same | two changes, not separable | 56 | 19,997 | -6.1 % vs dcpx7b | 16.9 | 11.57 / 42.57 | 12.29 / 32.28 | 10-22 | kept (correctness of draft input) | experiment |
| dcpx10 | + DCP pack fix (cached metadata + priority stream + no wait) | same | fix 2 | 56 | 24,753 | +23.8 % vs dcpx8c | 17.7 | 3.70 / 17.48 | 0.93 / 1.97 | 10-22 | kept | experiment |
| dcpx11 | same | graph max 128 -> 96, 35 -> 13 capture sizes | graph trim | 56 | **25,197** (DCP best, TP4/DPA prefill) | +1.8 % vs dcpx10 (inside spread) | 18.4 | 3.46 / 15.32 | 0.88 / 1.95 | 10-22/23 (bench 23:39Z-01:04Z) | kept | experiment |
| dcpx12 | same | + decode mem 0.85 -> 0.87 | mem | 56 | 24,651 | -2.2 % vs dcpx11 | 18.3 | 3.56 / 15.32 | 0.89 / 1.95 | 10-23 | neutral (KV not binding) | experiment |
| dpax1 | = dcpx10 prefill / image / rails / stats | **DPA4** TP4/DP4 (EP1), mem 0.95, max-running 96, graph 64 | DPA4 arm (also decode mem 0.95 vs 0.85, max-running 96, graph 64, DP-rank affinity on) | 56 | **26,321** | +4.5 % vs dcpx11 (DCP -4.3 %) | 16.7 | 3.32 / 18.18 | 0.83 / 1.76 | 10-22 | kept (verdict) | experiment |
| ppdc1 | **PP4 x TP1**, chunk 8192, SPF, HiCache write_back, no OffloaderV2, mem 0.88, max-running 256 | DCP4 + empty_cache patch, mem 0.88, max-running 96 = graph 96 | 7 changes at once (user: apply the teammate's options) | 56 | 27,426 | +8.8 % vs dcpx11 (confounded) | 19.3 | 1.68 / 3.59 | 0.55 / 2.23 | 10-23 | kept | experiment |
| ppdc3 | ppdc1 with write_through | same | write policy ablation | 56 | 27,457 | +0.1 % vs ppdc1 | 19.4 | 1.60 / 3.17 | 0.51 / 2.08 | 10-23 | neutral | experiment |
| ppdc2 | = ppdc1 | same | C64 | 64 | 29,817 | +8.7 % vs C56 | 21.2 | 2.17 / 5.40 | 0.79 / 2.42 | 10-23 | info | experiment |
| ppdc2 (2nd bench) | = ppdc1 | same | C72 | 72 | **31,128** (DCP best overall) | +13.5 % vs C56 | 22.5 | 3.85 / 15.14 | 1.40 / 3.68 | 10-23 | kept | experiment |
| ppdc4 | = ppdc1 | same | C80 | 80 | 31,076 | +13.3 % vs C56 | 23.5 | 8.48 / 21.28 | 1.74 / 4.25 | 10-23 | info | experiment |
| ppda1 | = ppdc4 prefill | **DPA4** (dpax1 decode, no DCP envs, no empty_cache patch) | decode leg switched to DPA4 (also mem 0.95 vs 0.88, max-running 96, graph 64, no empty_cache patch) | 80 | **34,288** | +10.3 % vs ppdc4 (DCP -9.4 %) | 20.0 | 4.12 / 22.95 | 1.66 / 4.07 | 10-23 | kept (verdict) | experiment |

ppdc sweep detail (same stack): mean ISL 130,322 / 124,781 / 119,069 / 111,655 and prefill GPU prefix hit 0.877 /
0.828 / 0.715 / 0.711 at C56 / C64 / C72 / C80. The closed-loop mix gets lighter as C rises, so part of the higher
score at higher C comes from shorter requests. The binding limit at C72-C80 was not measured.

### Same-node P4D4 precursors (one node, HIP IPC transfer; not comparable to the cross-node rows)

| run | config | C | score | reference | delta | TPOT ms | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| r2 A2b | DPA4 prefill (TP4/DPA4, no EAGLE, HiCache 450) + DCP4 decode, custom AR off, NCCL_DEBUG=INFO | 40 | 17,053 (A1 16,670) | DPA4 decode e2g A2 22,114 | -22.9 % | 21.5 | 10-21 | rejected | experiment |
| r4 A2 | r2 + custom AR on, NCCL debug off | 40 | 18,321 (A1b 17,473; C52 18,070) | 22,114 | -17.2 % | 19.7 | 10-21 | rejected | experiment |
| r5b A1 | r4 + KEEP_KV_B_BF16 + split Triton indexer + debug agent off, other node / driver / SDMA=0 | 40 | 19,400 (A2 lost to preemption; unscored) | 22,114 | -12.3 % | 17.3 | 10-22 | rejected (not attributable) | experiment |
| S1 | teammate's v0.5.22 config: PP4 x TP1 prefill + DPA4 decode (mem 0.92, graph 256), 1800 s | 80 | 34,509 | - | - | 18.3 | 10-22 | reference | experiment (teammate config, run by us) |
| S2 | S1 with decode -> DCP4 (kv_b BF16, split Triton, mem 0.85, graph/running 96), pre-pack-fix code | 80 | 25,941 | S1 34,509 | -24.8 % | 20.3 | 10-22 | rejected | experiment |
| S3 | S2 + OffloaderV2 G4K1 on the PP4 prefill | 80 | 21,025 | S2 25,941 | -19.0 % | 18.6 | 10-22 | rejected | experiment |
| S2r | = S2 (other node) | 80 | 25,433 | - | - | 20.54 | 10-22 | info | experiment (parallel session) |
| S2n | S2 + all-rank empty_cache patch, decode mem 0.88 | 80 | 27,685 | S2 25,941 / S2r 25,433 | +6.7 % / +8.9 % | 21.10 | 10-23 | kept | experiment (parallel session; other node than S2) |
| S2m | S2n with decode mem 0.92 (same node as S2n) | 80 | 22,540 | S2n 27,685 | -18.6 % | 20.59 | 10-23 | rejected (cause not measured) | experiment (parallel session) |

The step-time planning model used in the r-series (throughput ~ 1 / decode step, from r2: 17,053 at 66.5 ms/step,
19.4 running) predicted ~18.1k for custom AR alone; r4 measured 18,321. It also showed no single validated knob
reached 20k, which redirected effort to the structural gap: the PD decode step was 66.5 ms vs ~53 ms in mixed mode at
matched N. The model ignores prefill limits.

## Environment

- Hardware: 2 nodes x 8 MI355X (288 GB HBM each), 4 GPUs used per node (prefill GPU0-3 on <prefill-node>, decode
  GPU0-3 on <decode-node>); 8 ionic RDMA NICs per node, rails isolated (ionic_i reaches only ionic_i), `MC_GID_INDEX=1`.
  Kernel 6.8, amdgpu 6.14.14. The same-node precursors ran on single nodes (<node-A>, one on amdgpu 6.16.13 with
  `HSA_ENABLE_SDMA=0`).
- Software: `${IMAGE}` (SGLang v0.5.22-dev ROCm image + Mooncake rebuild + local patches) on both legs, with the SGLang
  DSA-DCP overlay (upstream main fda84f80b7 + sglang PR #44322 + local DCP-PD commits) mounted over the package (server reports `0.5.22.dev20261020+geae134d61f`).
  Mooncake faae8dd4 + port of Mooncake PR #4340, plus dest-local-rail / dest-pinned-HCA / IB-timeout patches (rebuilt
  image, needed for the cross-node DCP fan-out). The reference g3x1 ran on a v0.5.21-based image.
- Model: GLM-5.2-MXFP4 at `${MODEL_DIR}`, KV cache fp8_e4m3, DSA prefill/decode backend triton, EAGLE 5/1/6
  (MTP), `index_share_for_mtp_iteration` true (false in dcpx1/dcpx2).
- Workload: AgentX bench, 3600 s (same-node teammate-config runs 1800 s), per-chip score over 8 GPUs (under PP the
  harness must count TP x PP GPUs; it reported total/5 before the fix).
- Full placeholder environment: `items/env/environment.md`.

## Watch out

- **Simulated acceptance (3.61) in every run: no correctness claim.** The no-wait DCP pack under a PP prefill (overlap
  off, early cached-prefix send without a wait event) was not correctness-checked on our stack; a teammate ran the
  same pack + shard fix on a PP4 prefill and reported GSM8K 0.9712 / 0.9697 (second-hand).
- **Single runs.** Every score except g3x1 is one bench. dcpx11 vs dcpx10 (+1.8 %) is inside the ~3 % spread.
- **Confounded rounds.** dcpx8c added prefill MTP and stats logging together; ppdc1 changed seven things at once
  (PP4, SPF, write_back, no OffloaderV2, prefill mem / max-running, decode empty_cache + mem 0.88, decode max-running
  96); r5b changed node, driver, SDMA, debug agent, two knobs and code together. Only write_back was ablated (neutral).
- **Same-node vs cross-node are not comparable.** Same-node transfer goes over HIP IPC (much slower transfer on this
  stack); never mix those rows with the cross-node table.
- **dpax1 vs g3x1 (+3.1 %) is not a lever**: image, prefill MTP, dest-local rails and `MC_MAX_MR_SIZE` all differ.
- **Metric traps.** `kv_transfer_total_mb` may be inflated by the DCP replica factor (code read: the metric multiplies
  by `get_kv_replica_factor`; the inflation itself was not verified against wire bytes): the DCP rows on the TP4/DPA4
  prefill (dcpx6-dcpx12) show ~23-25 GB p50 vs ~4-4.5 GB for DPA, while the DCP rows on the PP4 prefill (ppdc1-4) show
  ~3.6-4.1 GB (not explained); `kv_transfer_speed` is derived from waits. Compare latencies, not MB or GB/s. Decode `Decode batch` lines start only after the AgentX warm-up (warm-up requests are max_tokens=1).
- **Memory.** DCP decode at mem 0.90 / 0.92 aborted with `HSA_STATUS_ERROR_OUT_OF_RESOURCES` (no torch OOM) when free
  memory after init was 11.11 / 5.87 GB; 0.85 (24.12 GB free) ran. In the parallel session's same-node DCP4 runs (S2e, 0.88)
  the same abort followed caching-allocator reserve growth (+15.7 GiB reserved vs +0.8 GiB allocated; the link to the
  HIP-side abort is inferred from timing). No allocator log was taken in dcpx3/dcpx4 (they aborted right after first-time
  Triton DSA metadata kernel loads), so whether they had the same cause is not established; the all-rank `empty_cache` patch made 0.88 run. 0.92 + patch ran but was slower (cause not measured). At 0.85
  the DCP decode had 8.87 M KV tokens vs 12.2 M for DPA4 at 0.95: DCP's ~17.6 GB/GPU smaller weights did not turn into
  more KV; graphs + buffers outside the pool were ~13.4 GB (bs 64) / ~19.3 GB (bs 128) vs ~4.8 GB for DPA4 (measured).
  Candidate reasons from a teammate's analysis (second-hand, not measured here): index-K replicated per DCP rank,
  draft-layer KV counted x4, custom AR ~14 GiB/GPU under DCP (see `decode-dpa-vs-dcp`).
- **Harness traps.** A base config set decode `NCCL_DEBUG=INFO` (~24k log lines during DCP capture); an inherited
  `PD_DP_RANK_AFFINITY=0` broke the cross-node dryrun check; a mounts file without a trailing newline silently drops its
  last row; stopped containers block reuse of a round name; with PP the per-GPU score denominator must be TP x PP.
- **Mechanisms not established**: why DCP admission backed up in S2; why S2m (0.92) was slower than S2n (0.88); the
  binding limit at C72-C80 on the PP4 + DCP4 stack; which half of the pack fix (cached metadata vs priority stream)
  matters. The DCP-vs-DPA TPOT gap (18.4 vs 16.7 ms on the same stack) is analysed in `decode-dpa-vs-dcp`.
- More in `items/watchout`.

## Open directions

GLM-5.2 numbers here are priors, not rules. Not tried or not isolated around this case: index-K sharding across DCP
ranks, the draft-KV x4 accounting and custom AR memory under DCP (teammate ideas, never run here); a DCP-vs-DPA pair
with equal decode mem / graph / max-running / empty_cache (dpax1 and ppda1 are bundles); the empty_cache patch on a
DPA decode; the DP2 x DCP2 hybrid (graph garbling, dropped); which half of the pack fix matters; why S2 admission
backed up and why S2m (0.92) was slower; the binding limit at C72-C80 on PP4 + DCP4; a 40-concurrent sim-off check.
Where it could flip (inference): DCP's case is KV capacity, so it can win when the decode is KV-bound at the target
concurrency (teammate kit C80: decode KV usage 96-99 %; our C56 runs: not binding, dcpx12 neutral), when per-token
state shards fully (no replicated index-K), when decode prefix reuse is on (radix was off in our PD decode), or when
the prefill -> decode fan-out is cheap. A second-hand external recipe (ATOM, see `gap-analysis-vs-reference`) used
PP4 prefill + DCP4 decode with a larger decode pool, async CPU tier and decode prefix reuse.
If this lever stalls: re-diagnose the binding stage (`bottleneck-localization`) and go structural rather than knob by
knob: `prefill-pp4-tp1`, `shape-pd-ratio-instances` (P:D > 1, DEP decode untested here), `context-resend-decode-radix`,
`hicache` (async CPU tier, open), `decode-kv-capacity`.
Cheap analysis before a GPU run on a new model:
- Code (LSP / serena on the engine and Mooncake): the PD connection code that sets `required_dst_info_num` (fan-out
  per request), `get_kv_replica_factor` in `disaggregation/common/conn.py`, the sender's transfer-queue choice (sum of
  destination ports % workers), `send_kvcache_dcp` / `try_pack_dcp_src`, the KV pool sizing (sharded vs replicated
  per-token buffers).
- Upstream (`gh search prs/issues`): sglang #44322 (DSA DCP), Mooncake #4340; the pack and radix PRs listed in
  `dcp-pack-fix` and `decode-dpa-vs-dcp`. Check whether DSA DCP + PD is supported on your base at all.
- Logs/metrics of the incumbent: decode KV token usage and prealloc/transfer-in queue, `Decode batch` running count,
  free memory after init, `kv_transfer_latency` vs NIC tx per rail, active sender workers (py-spy).
- Outcome: if the incumbent decode is not KV-bound and the paper account gives DCP no more KV, the trial is
  unnecessary; if it is KV-bound and DCP holds clearly more tokens, a fixed-batch step A/B plus one e2e pair decides.

## Mechanism (evidenced)

- Fan-out: with a DP1 DCP decode, `required_dst_info_num = 4`, so each prefill DP rank sends each request's KV to all
  four decode ranks (DPA4: prefill DP i -> decode DP i). Code read of the overlay's PD connection code.
- Transfer collapse (dcpx6): KV transfer p50 21.3 s vs 1.0 s, prefill inflight per DP 4.7 / 6.1 / 5.7 / 9.0 vs ~1.0,
  decode transfer-queue gauge 26 vs ~3 per DP; decode running p50 14 / p90 27 vs ~24 (4-DP sum) for g3x1,
  though per-request decode was faster (93.8-100 vs 72.7-80 tok/s/req). NIC tx was 2.5-3.9 GB/s per rail (~38 GB/s
  capable, dcpx6/7b) and prefill CPUs 4-19 % busy, so the wire was not the limit (transfer workers sat at ~100 % CPU
  spinning in `getBatchTransferStatus`, i.e. waiting).
- Cause 1 (code read + py-spy): the Mooncake transfer queue was chosen by `sum(dst session ports) % 4`, constant for a
  DP1 decode, so one worker per prefill rank did every send; `bootstrap_room % 4` equals the prefill DP rank and also
  pinned one worker. A hashed room spread sends to 2-4 workers (p50 21.3 -> 11.3 s).
- Cause 2 (log-only boundary timers + idle-GPU kernel test): the GPU pack before each DCP send took 77.6 ms and 91 % of
  send time while the kernel itself takes 0.66 ms for 8192 rows on an idle GPU, so the rest was queueing (experiment).
  Which queue: removing only the default-stream wait took 77.6 -> 40.9 ms/pack (dcpx9, measured); the stock wrapper does
  a pageable `torch.tensor(..., device=)` H2D of metadata each call (code read); with metadata cached on the device and
  the gather on a priority -1 stream it fell to 0.6 ms/pack (KV transfer p50 12.3 -> 0.93 s). Which of the last two
  changes matters is not separated.

## Sub-items

### S1. Same-node DCP4 r-series and the step model (10-21)
Mission (user decision): keep the known-good 22k prefill (TP4 + DPA4, no EAGLE, small HiCache) unchanged and change
only the decode to TP4/EP4 + DCP4; target 20k+. Correctness gate (eager, simulation off, real draft) passed math and
passkey 8K/34K/96K; perf with simulation 3.61. Decode step from the TP0 log: r4 A2 61.2 ms at 18.75 running (1,057.7
gen tok/s) vs DPA4 e2g 40.9 ms at 3.57 per DP x 4 (320.3 gen tok/s per DP). A DP2 x DCP2 hybrid had intermittent graph
garbling, recorded as a risk and not pursued. Lesson: when a new layout trails by > 15 %, stop knob-stacking and find
the per-step cause with a matched-load trace; a "throughput ~ 1 / step" model ranks knobs quickly.

### S2. Cross-node bring-up dcpx1-dcpx6 (10-22)
dcpx1 stopped (decode NCCL INFO spam); dcpx2 ran without a score (ITL ~21.0 ms at C56, g3x1 ~15.4); dcpx3/dcpx4
(index_share on, max-running 128, graph 128, mem 0.92 / 0.90) aborted with HSA OUT_OF_RESOURCES right after late
Triton kernel loads; dcpx5 / a same-node fallback were stopped by machine loans; dcpx6 (mem 0.85) completed A1. The
late kernel loads appeared only in the index_share-on rounds (mechanism not established). Decode weights under DCP
are ~17.6 GB/GPU smaller than DPA4, but graphs + buffers outside the pool were ~13.4 GB at bs 64 / ~19.3 GB at bs 128
vs ~4.8 GB for DPA4.

### S3. Transfer fixes (dcpx7 -> dcpx10)
See Mechanism; lever details and patches in `sender-queue-shard` and `dcp-pack-fix`. The prefill MTP change (dcpx8)
is in `prefill-mtp-seed`: without it the decode draft layer reads draft KV that the prefill never wrote (code read).

### S4. Graph trim, decode mem, DPA4 control (dcpx11, dcpx12, dpax1)
Graph 128 -> 96 with 13 sizes raised free memory after init 24.12 -> 28.47 GB at mem 0.85 (+1.8 %, inside spread,
TPOT 17.7 -> 18.4 ms). mem 0.87: KV 8.87 M -> 9.26 M tokens, no gain at C56 (decode KV usage was not binding: dcpx6 mean
0.786). dpax1 ran DPA4 on the same new prefill/image/rails (decode mem 0.95, max-running 96, graph 64 also differ): 26,321, KV 3.04 M tokens per DP (12.2 M total).

### S5. Parallel same-node runs with a teammate's v0.5.22 config (10-22..23)
S1 (PP4 x TP1 prefill + DPA4 decode) 34,509; S2 (decode DCP4) 25,941 with decode admission 12.8 / transfer-in 22.0 /
running 30.8 (cap 96), prefill handshake 11.5 / in-flight 17.2, and client decode KV usage 96-99 % (cause not
established); S3 (+ OffloaderV2 on the PP4 prefill) 21,025, TTFT 34.4 s.
The empty_cache work (S2n 27,685 at mem 0.88) is the lever `allocator-empty-cache`. These ran on pre-pack-fix code.

### S6. PP4 prefill + DCP4 (ppdc1-4, 10-23)
With PP4 the prefill stopped being the limit (prefill queue p90 0.06-0.26 s at C56-C64, vs 13.7-15.9 s on the
TP4/DPA4 prefill of dcpx10-12 and dpax1). Per-stage transfer at C56: 4 stages balanced, ~3.1 GB/s each, 0.6 ms/pack. The score
plateaued at C72-C80 while TTFT p90 jumped (5.4 -> 15-21 s), prefix hit fell and TPOT rose 19.3 -> 23.5 ms.

### S7. PP4 prefill + DPA4 decode (ppda1) — verdict
Same prefill as ppdc4, decode back to the dpax1 DPA4 leg: 34,288 vs 31,076 at C80, TPOT 20.0 vs 23.5 ms (a bundle: decode mem 0.88 -> 0.95,
graph max 96 -> 64, empty_cache patch dropped; single run each). A teammate's
4+4 C80 numbers on the same shapes (37,310 DPA4 vs 30,903 DCP4) and their equal-load decode step (~30 % slower under
DCP) point the same way (second-hand). The next phase (`case-llrepro-48k`) built on PP4 + DPA4.

## Sources

- pack-up dcp4-pd (2026-10-22): RESULT.md §2 PD runs, §2.1 decode step; HANDOFF_r5b §2; spec mission.md §0;
  design r5_plan.md §3.
- pack-up dcpx-xnode-dcp4decode (2026-10-22): README, notes §1-4, results/summary.tsv, environment.md.
- pack-up dcpx-pack-fix-best (2026-10-23): README, opt.readme §1-6, notes §1-6, results/summary.tsv, harness DCP
  config, dryruns dcpx11 / dpax1.
- pack-up ppdc-pp4-dcp4 (2026-10-23): README, opt.readme table, notes, results/summary.tsv, dryrun ppdc1.
- pack-up ppda-pp4-dpa4-kf (2026-10-23): README (ppda1 row); opt.readme (ppda1 vs ppdc4).
- pack-up teammate-config DCP S1-S3 (2026-10-22): README, results/RESULTS.md.
- pack-up dcp4-decode-gmu (2026-10-23, parallel session): README, OPTIMIZATION.md §2-5.
- campaign debug ledger, entries 2026-10-22 04:0xZ-07:3xZ and 2026-10-23 (dcpx2 ITL, dcpx3/4 aborts, ppda1 gap).
- weekly report 2026-10-19..26 (main results); project notes status 10-23.
