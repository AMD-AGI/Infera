# Same-node KV over HIP IPC/XGMI and its unexplained slowness

## Purpose

What this node is: the KV-cache path between a prefill leg and a decode leg that share ONE 8-GPU MI355X node
(prefill GPU0-3, decode GPU4-7, "same-node 1P1D P4D4"), when the KV library is Mooncake. On one host Mooncake
does not use the NIC at all: it copies GPU-to-GPU over XGMI through HIP IPC-mapped device memory. This node
records (a) how that path is selected and how to force / verify it, (b) the traps that break it (silent RDMA
loopback failure, wrong env names, IPC-mode mismatch, interior-registration misplacement fixed by Mooncake
PR #4340), and (c) the central open problem: in production the same-node transfer ran at 2.62 GiB/s per
Mooncake call (1-4 GiB/s per prefill DP; 4.89 GiB/s median per copy on the GPU) while an idle microbenchmark at
the production call geometry ran at 57-63 GB/s, and the cause was never established. Splitting the same engine config across two nodes over RDMA gave +14.4..+16.9 % (+19.2 %
with additional prefill changes) at C56 (confounded: node pair, decode NUMA placement, cross-node ISL 4-7 % lower), which is why the campaign left the same-node shape.

Bottleneck / architecture it applies to: any PD deployment where both legs sit on one host and the KV library
has an intra-node GPU-IPC transport (Mooncake HipTransport on ROCm here; the same questions apply to CUDA IPC /
NVLink transports). It matters when the KV send stage is on the TTFT critical path (here: whole-context KV of
p50 ~4.8-5.4 GB per request re-sent every agent turn).

Transferability: [specific ROCm/Mooncake] for the knobs, env names, priorities and numbers;
[agnostic] for the method (verify the selected transport from logs; bracket a production-only slowness with an
idle microbench at production geometry plus separate-process load; byte-exact interior-region transfer test).

Takeaway for a new model: do not assume "same node = fast KV". Before any rail/NIC tuning, establish which
transport actually carries the KV (startup log census), measure per-call transfer bandwidth and queue wait
under production load, and compare against a cross-node split of the same config. On GLM-5.2 the same-node
HIP/XGMI path had a 5.6-6.8x longer per-request transfer stage than cross-node RDMA under load (transfer_kv
p50 6.18-7.53 s vs 1.09-1.11 s at C56), for reasons that remain open; cross-node won.

## Tree position

- Parent handoff: `kv-transfer` — KV transfer (Mooncake over RDMA / HIP IPC).
- Ancestors: `kv-transfer` -> `root` (PD-disaggregated AgentX throughput tuning knowledge tree).
- Child handoffs: none (leaf).
- Inline sub-nodes: none assigned; the following sub-items are covered as subsections below:
  transport selection and forcing (S1), traps (S2), Mooncake PR #4340 interior-registration fix (S3),
  production slowness and its measurements (S4), copy-stall-behind-kernels microbench and copy-stream
  priority lever (S5), what was ruled out / void (S6).
- Cross-links (edges from the tree):
  - `motivates -> shape-same-vs-cross-node` (the slowness is why the campaign moved to cross-node legs)
  - `related -> same-node-colocation` (PID / port / IPC-mode collisions of two co-located containers)
  - `related -> samenode-pid-collision` (the "RCCL init race" case: ROCr `@hsa<pid>` socket collision)
- Also relevant (not formal edges): `sender-queue-shard` (one sender worker per prefill DP; queue wait is the
  other half of transfer_kv), `mooncake-ionic-limits` (no-op env names).

## How to run

Knobs (Mooncake built with USE_HIP; exact names; verify they exist in YOUR build with `strings` on the loaded
`engine*.so` before trusting any of them):

| knob | value used | effect | evidence |
|---|---|---|---|
| `MC_TE_FILTERS` | a non-existent device name (e.g. `no_such_rdma_device`) on BOTH legs | RDMA finds 0 HCAs; only tcp + hip install; same-host KV goes over HIP IPC/XGMI | experiment (census) |
| `MC_DISABLE_HIP` | leave UNSET | if set, hip priority becomes 0 and same-host KV is forced onto RDMA | code-read (multi_transport.cpp) |
| `MC_USE_HIP_IPC` | leave default (IPC mode) | `=0` (fabric/VMM mode) segfaulted `register_memory` at every size, 4 MiB-117 GiB, and stranded ~263 GiB VRAM | experiment |
| `MOONCAKE_PROTOCOL` | leave default (`rdma`) | GPU segments are advertised under every installed transport (`rdma,hip`) regardless | experiment |
| `HSA_ENABLE_IPC_MODE_LEGACY` | identical on both legs (both set or both unset) | mixed modes -> `hipIpcOpenMemHandle` err 201/17, KV transfer fails | experiment (n=1); why the handle formats clash is inference, not established |
| `MC_HIP_NUM_STREAMS` / `MC_HIP_NUM_EVENTS` | default 64 / 64 | copy stream/event pool per device | code-read |
| `MC_HIP_STREAM_PRIORITY=high` | only with the local patch `items/code/M02-*.patch` (draft upstream Mooncake PR #5005) | copy streams at the highest HIP stream priority | microbench only; the name is not read by upstream faae8dd4 (code-read: setting it there is a no-op) |
| `GPU_MAX_HW_QUEUES=16` + `MC_HIP_NUM_STREAMS=8` | env-only alternative to M02 | fewer copy streams on more HW queues | microbench only |
| Mooncake with PR #4340 | on BOTH legs (72-byte handle payload) | correct relocation of interior-registered buffers | experiment (byte-exact pair test) |
| `MC_LOG_LEVEL=TRACE` | diagnostic | prints the per-transfer route (`selectTransport route`) | code-read; not used in production |

Procedure (suggested order; `items/command` has the commands). The checks below are a minimum bar meant to save
GPU hours, not a checklist to polish; adapt them to your build. The hazards that do need care are the
correctness/safety ones (both legs on a #4340-compatible build, matching IPC mode, no forced same-host RDMA).
0. Analyse before a costly run (see `## Open directions`, last bullet): read the transport-selection and
   copy-stream code in the loaded build, search upstream issues/PRs, and read the transfer metrics/logs you
   already have. Run a GPU experiment only when it can tell named hypotheses apart.
1. Pick the transport deliberately. On one host with Mooncake+HIP, the intended path is HIP IPC/XGMI:
   set `MC_TE_FILTERS` to a non-existent device on both legs; do not set `MC_DISABLE_HIP`, `MC_USE_HIP_IPC=0`.
2. Make both legs run the same Mooncake build with PR #4340 (wire format changes; an old peer rejects the
   72-byte form). Verify the loaded `.so` hash inside each running container, not the source tree.
3. Keep IPC-mode and PID settings identical on both legs (see `same-node-colocation`).
4. At bring-up, a quick census of the startup logs per leg is cheap insurance. What we looked for: 4x
   `Found 0 HCAs`, `HIP transport installed` = 4, rdma installs 0, `Invalid argument` 0, `hipIpc... failed` 0,
   OOM/Traceback 0. The routing decision itself is not logged by default (not even at GLOG_v=5).
5. Before the first real run on a new build, a byte-exact transfer test is worth it (correctness): a two-process
   TransferEngine pair test that registers per-layer buffers AND one interior sub-region (a view at a non-zero
   offset of a larger tensor) and checks the bytes. rc=0 does not mean correct.
6. Measure under production load, not only at bring-up: sglang stage `transfer_kv` p50/p90 from the metrics
   export, plus per-call Mooncake rate and queue wait from sender-side logging (bytes / wall per
   `batch_transfer_sync` call, wait in the sender queue). Optionally the LD_PRELOAD shim
   (`items/code/T07-*.patch`) to split call wall into host enqueue / sync / GPU span.
7. Microbench the exact production call geometry (blocks per call x block size) on an idle node and with
   loads in SEPARATE processes (GEMM, H2D, D2H, RCCL all-reduce); an in-process Python load thread confounds
   GIL contention with hardware contention.
8. Run the cross-node control: the same engine config with the legs on two nodes over RDMA (rail i <-> i),
   same concurrency, and compare score, TTFT, transfer_kv and per-call GiB/s.

Decision rule: if same-node transfer_kv p50 is several times the cross-node one and the score is outside the
same-node noise band (here +/-3 %), use the cross-node shape. Keep a copy-path lever (M02 priority streams,
HW-queue env) only after an end-to-end A/B outside the noise band; microbench gains alone did not justify it.

## Result

Shape for all production rows unless noted: GLM-5.2 (MXFP4 weights, fp8_e4m3 KV), 1P1D P4D4, TP4/DP4 with DP
attention on both legs, decode EAGLE MTP 5/1/6 with simulated acceptance 3.61 (correctness waived by
construction), prefill OffloaderV2 G4K1, GTT HiCache 260 GB/rank, prefill mem 0.90, chunk 32768, decode mem
0.95, decode max_running 96, SGLang v0.5.21-based image + Mooncake faae8dd4 + PR #4340 port, AgentX closed loop,
3600 s per phase. Score = AgentX total (input + output) tok/s per chip over 8 GPUs; A1 = fresh stack, A2 = warm
stack after a cache flush on both legs (the scored point).
Run labels: `idxf1a/b/c` = same-node baseline replicates on three different nodes; `g4h1` = same-node baseline +
hipxfer timing shim; `g4c1` = same-node at C52; `g4x1`, `g4x2` = the same config split across two nodes
(<prefill-node> -> <decode-node>, RDMA rail i <-> i); `g3x1` = g4x2 with OffloaderV2 group 3 instead of 4
(one more variable; the is_shuffled offload patch was applied in every offload round, G4 and G3 alike).

Production (2026-10-21, tok/s/chip):

| run | shape | C | A1 | A2 | TTFT p50 s (A2) | TPOT ms (A2) | transfer_kv p50 / p90 s (A2) | ISL mean (A2) | status | evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| idxf1a | same-node | 56 | 20,530 | 21,814 | 13.80 | 12.7 | 6.18 / 19.73 | 138,462 | reference | experiment |
| idxf1b | same-node | 56 | 21,243 | 21,538 | 15.22 | 12.2 | 7.53 / 22.31 | 138,176 | reference | experiment |
| idxf1c | same-node | 56 | 21,291 | 20,516 | 15.27 | 12.3 | 7.39 / 22.60 | 136,509 | reference | experiment |
| g4h1 | same-node + shim | 56 | 20,657 | 21,280 | 16.69 | 12.0 | 8.66 / 23.85 | 140,945 | neutral (inside band) | experiment |
| g4c1 | same-node | 52 | 23,048 | 23,367 | 8.85 | 12.7 | 4.27 / 14.23 | 136,806 | info | experiment |
| g4x1 | cross-node | 56 | 24,976 | 24,362 | 4.55 | 15.7 | 1.11 / 2.03 | 131,845 | kept (shape) | experiment |
| g4x2 | cross-node | 56 | 24,398 | 24,896 | 4.53 | 15.6 | 1.09 / 2.07 | 130,083 | kept (shape) | experiment |
| g3x1 | cross-node + G3 | 56 | 25,524 | 25,376 | 4.53 | 15.4 | 1.09 / 2.09 | 129,627 | kept | experiment |

- Same-node reference = A2 mean of 3 = 21,289 (band 20,516-21,814 = -3.6 % / +2.5 % around the mean; the
  campaign quoted it as about +/-3 %). Cross-node G4 A2
  24,362 / 24,896 = +14.4 % / +16.9 % vs 21,289; g3x1 A2 25,376 = +19.2 % (confounded by OffloaderV2 G3).
  Not normalised for ISL: cross-node ISL mean 127-132k vs 136-141k for same-node (4-7 % lower).
  n = 2 for cross-node G4 (g4x1, g4x2), n = 1 for G3; same-node and cross-node runs used different nodes. TPOT rose 12.2-12.7 -> 15.4-15.8 ms cross-node.
- Per Mooncake `batch_transfer_sync` call over 1 h of A1 (sender log): same-node HIP 2.62 GiB/s, queue wait
  mean 5.43 s (idxf1b); cross-node RDMA 20.1 GiB/s, wait 0.34 s (g4x1).
- KV bytes per request (`kv_transfer_total_mb`): same-node p50 4.8-5.4 GB, avg 7.2-7.9 GB; cross-node p50
  4.5-4.9 GB, avg 6.8-7.4 GB.
- GTT HiCache 260 GB/rank (PR #42553) did not shorten same-node transfer: transfer_kv p50 6.18-7.53 s
  (idxf1a/b/c) vs 7.31 s / p90 21.76 s for the earlier rule (g4xb5, different node). Neutral.

Production sender behaviour (same-node, sender-side logging; experiment):

| quantity | value | context |
|---|---|---|
| call geometry | 78 blocks (one per layer) x ~4.5 MiB = ~351 MiB per call; avg block 4.6-5.4 MiB | v0.5.21 C56 |
| slowest single call | 4.29 s for 351 MiB (0.08 GiB/s) | g4xb5 |
| per-DP rate with one sender thread per DP | 1-4 GiB/s per 5-min window, thread busy 50-100 %, queue wait mean up to 25.8 s | sharding `dest` (upstream) |
| warm-up first ~10 min | ~0.2-0.3 GiB/s per DP | both shard modes |
| earlier C40 round (R035) | ~75 blocks/call, avg block ~9 MiB, 0.69 GiB/call, 0.11-0.40 GiB/s per call during cold warm-up; later high-cache-hit windows 1.4-2.7 GiB/s | v0.5.21 C40, different node |

hipxfer LD_PRELOAD shim over a whole production run (g4h1, recomputed on the 25,977 clean batches of 40,641;
14,664 OVERFLOW batches excluded because the shim timed only the first 1,024 copies of a batch):

| quantity | value |
|---|---|
| data moved | 12,877 GiB |
| wall | 22,522 s -> 0.57 GiB/s |
| GPU span of the copies | 14,549 s -> 0.89 GiB/s |
| per-copy GPU time sum | 25,216 s |
| host enqueue | 117 s |
| sync wait | 19,457 s |
| batches > 1 GB (n = 2,063): wall / GPU span | median 1.00, p90 1.25 |
| batches > 1 GB: per-copy GPU rate | median 4.89 GiB/s |
| batches 0.1-1 GB (n = 16,956): wall / GPU span | median 1.03 |

Reading (measured): on clean batches the call wall equals the GPU span of the copies, host enqueue is
negligible, so the time is spent while the copies execute on the GPU, at ~4.9 GiB/s per copy. Superseded: an
earlier whole-run computation that mixed in OVERFLOW lines (wall/span 1.46, 6.35 GiB/s) — do not quote it.
Shim run score 21,280 sits inside the baseline band (n = 1).

Microbenchmarks (Mooncake HIP transport in the production image, 4 pairs GPU g -> g+4 at once unless noted;
experiment):

| test | geometry | result |
|---|---|---|
| v6 idle | production: 78 x 4.5 MiB per call | 57-63 GB/s (~6 ms/call) |
| v6 GEMM thread inside the sender process | production | 28-32 GB/s |
| v6 GEMM in separate processes | production | ~61 GB/s |
| v4 separate-process loads one at a time (GEMM / H2D 1 GiB / D2H 1 GiB / RCCL 256 MiB all-reduce) | 5825 x 360 KiB (not production) | 42-53 GB/s each (GEMM 49-50, H2D 42-46, D2H 45-49, all-reduce 42-50) |
| v4 all four loads together | 5825 x 360 KiB | 18-26 GB/s |
| torch per-block non_blocking copies, same layout | 5825 x 360 KiB | ~11.6 GB/s idle -> ~0.95 GB/s under GEMM |
| Mooncake idle, 2 GiB per call (earlier node) | 5825 x 360 KiB | 0.042 s/call (~47-51 GB/s); 4 pairs 0.107 s each |
| torch single 4 GiB peer copy vs 10,000 blocks | - | 59.7 GB/s vs 12.9-13.5 GB/s |

No microbenchmark combined the production geometry with the full production load mix (HiCache kernel-backend
copies, OffloaderV2 H2D on a side stream, TP RCCL, prefill compute in the same process). The production rate
(1-4 GiB/s per DP) was never reproduced. Status: OPEN.

Copy stall behind long kernels (microbench R038/R043, one node, GPU0 -> GPU4, 75 x 9 MiB peer copies,
byte-exact in all arms; wall ms for load = idle | torch GEMM stream | 200 ms full-GPU spin kernel on the source
GPU):

| arm | idle | GEMM | 200 ms kernel |
|---|---|---|---|
| a normal priority, 64 streams | 10.9 | 10.9 | 200.6 |
| b `GPU_MAX_HW_QUEUES=16`, 64 streams | 10.9 | 10.9 | 200.0 |
| c high-priority streams, 64 | 10.9 | 10.9 | 11.0 (59.7 GiB/s) |
| d CU-masked, 8 streams | 11.3 | 11.2 | 12.9 |
| e normal, 1 stream | 12.9 | 12.9 | 12.9 |
| f `HSA_ENABLE_PEER_SDMA=0` (blit) | 11.8 | 11.7 | 197.7 |
| h `GPU_MAX_HW_QUEUES=16` + 8 streams | 11.3 | 11.3 | 13.4 |
| i `GPU_MAX_HW_QUEUES=40` + 8 streams | 11.3 | 11.3 | 12.3 |

Also measured (R038): idle 10.9 ms = 60 GiB/s; a NULL-stream GEMM loop did not slow it; `AMD_LOG_LEVEL=4`
showed every peer copy as `forceSDMA=1 engineType=4` (xGMI SDMA) and exactly 4 software queues on 4 HW queues
of one (normal) priority. Mechanism from a ROCm 7.2.0 source read (CLR maps all streams onto
`GPU_MAX_HW_QUEUES`, default 4, normal-priority AQL queues; every packet carries the barrier bit), confirmed by
arms a/b/c/h: the copy stream's packets queue behind long kernels on a shared HW queue — a false dependency,
engine-independent. Production effect: NOT measured; the Mooncake patch (M02) image was built but never run end
to end. Status: OPEN. At that time C40 was decode-bound, so this was rated secondary.

Correctness fix (S3): Mooncake PR #4340 port — pair test before: interior region data misplaced (written
(ptr - base) bytes low, rc=0); after: correct (9/9 writes rc=0). REGBASE logging in all passing production
rounds showed interior = 0 registrations, so the bug was not triggered by this config; #4340 kept as the safe
transport. Status: fixed (latent).

Run status summary: same-node HIP path = info (works, verified); cross-node shape = kept; GTT HiCache for
transfer = neutral; priority streams / HW-queue env = open (microbench only); batched peer-copy kernel = void
(never built); production slowness cause = open.

## Environment

- Hardware: one node with 8x MI355X (XGMI full mesh, all GPU pairs P2P `True`/XGMI including cross-NUMA 0<->4),
  8x 400 Gb/s ionic RDMA NICs (rails), two NUMA sockets; prefill GPU0-3 (NUMA0), decode GPU4-7 (NUMA1).
  Cross-node control: <prefill-node> GPU0-3 -> <decode-node> GPU0-3 over RDMA rail i <-> i.
- Software: ${IMAGE} (SGLang v0.5.21-based ROCm image + local patches; sglang 0.5.21.dev upstream `11b1fb21de`);
  ROCm 7.2.0 HIP/ROCr (RCCL 2.27.7); Mooncake transfer engine `faae8dd4` + port of Mooncake PR #4340
  (head `e8062249`); earlier same-node phase on an SGLang v0.5.19 image (0.5.19.dev20260917). The DCP kit
  (SGLang v0.5.22-based overlay) also uses a #4340 image.
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`), fp8_e4m3 KV.
- Details: `items/env/environment.md`.

## Watch out

- The NIC may be bypassed entirely: on one host Mooncake picks hip (priority 4) over rdma (priority 2) for a
  same-host target. Rail maps and NIC knobs are inert on that path. Confirm the transport before tuning it.
- Same-host RDMA between two DIFFERENT ionic devices connects QPs and then never completes (ib_write_bw exits
  1, no BW row); same-device loopback ~40 GB/s; cross-host 42 GB/s. Host-memory perftest; mechanism not
  established. Never force same-host KV onto RDMA with `MC_DISABLE_HIP=1`.
- Env names that do nothing: `MC_DISABLE_HIP_TRANSPORT` and `MOONCAKE_DISABLE_HIP_DMABUF` are read nowhere in
  Mooncake faae8dd4 (code-read for the v0.5.21 image); `MC_HIP_STREAM_PRIORITY` exists only with the local M02
  patch. Build-dependent: in the earlier v0.5.19 image's Mooncake binary `MOONCAKE_DISABLE_HIP_DMABUF` WAS a
  read name (binary strings; it gates dmabuf GPU registration for RDMA) while `MC_DISABLE_HIP_TRANSPORT` was inert
  there too — so check the loaded `.so`, not a doc or another build. A "no change"
  result for `MC_HIP_STREAM_PRIORITY=high` on a non-M02 image (10-19 microbench) was a no-op test, so stream
  priority was never tested inside Mooncake. Do not "fix" `MC_DISABLE_HIP_TRANSPORT` into `MC_DISABLE_HIP`.
- `MC_USE_HIP_IPC=0` (fabric mode) segfaults `register_memory` on plain hipMalloc/torch memory and strands VRAM.
- IPC mode must match on both legs; also PID/port collisions of co-located containers (see
  `same-node-colocation`, `samenode-pid-collision`).
- rc=0 is not correctness: an interior-registered region was silently misplaced without PR #4340. #4340 changes
  the handle wire format (64 B -> 72 B for interior buffers): both peers need it.
- The production slowness is UNEXPLAINED. Hypotheses never measured: SDMA vs blit for the production copies,
  copy-engine/queue contention with HiCache kernel copies, OffloaderV2 H2D and RCCL, the 64-stream pool vs the
  HW queues, compute occupancy. The cheapest decisive next step (not run): a short rocprofv3 kernel+copy trace
  of one prefill rank during a production round. `HSA_ENABLE_SDMA=0` hung under sender load in the microbench —
  do not try it in production first.
- The 10-19 microbench result "0.35-0.4 GB/s on GPU1-3 under sender GEMM" came from a burn THREAD in the sender
  process (GIL confound) and was not reproduced; retracted.
- Transfer_kv includes queue wait: with upstream sharding each prefill DP used ONE sender worker, so a slow copy
  becomes a long queue (see `sender-queue-shard`; the hashed-room variant was measured +7.5 % same-node but not
  adopted). An earlier over-wait in a local non-final-chunk wait_event patch also inflated queue wait (R036).
- Comparisons are n = 2 for cross-node G4 and n = 1 for G3, same-node vs cross-node on different nodes, ISL not normalised; simulated MTP
  acceptance means none of these runs says anything about correctness.
- Do not compare across concurrency: same-node C52 (23,367) beat same-node C56 (21,289 mean).

## Open directions

GLM-5.2 results here are priors, not rules. Not tried or not isolated:
- The cause of ~4.9 GiB/s per copy in production (vs 57-63 GB/s idle at the same geometry) is open: no
  microbench combined production geometry with the full load mix (HiCache kernel copies, OffloaderV2 H2D, TP
  RCCL, prefill compute); SDMA vs blit for the production copies was never measured.
- M02 high-priority copy streams and the env-only `GPU_MAX_HW_QUEUES=16` + `MC_HIP_NUM_STREAMS=8` variant are
  microbench-only (200.6 -> 11.0 / 13.4 ms); never A/B'd end to end. The 10-19 "no change" for
  `MC_HIP_STREAM_PRIORITY=high` was on a non-M02 image, i.e. a no-op (void).
- Same-node RDMA loopback with identical rails (`MC_DISABLE_HIP=1`, both legs `ionic_0..3`, verify `chosen=rdma`
  at `MC_LOG_LEVEL=TRACE`) was never run; nor the interleaved-GPU layout (prefill 0,1,4,5 / decode 2,3,6,7).
- The cross-node win is confounded (different nodes, decode NUMA placement, 4-7 % lower ISL, n = 2); the
  hashed-room sender shard (+7.5 % same-node, `sender-queue-shard`) was measured but not adopted.
Could flip (inference): a model with much less KV per request (here p50 4.8-5.4 GB re-sent per turn), a
decode-bound regime where transfer is off the critical path (C40 was rated so), or hardware/ROCm whose copy
streams do not share normal-priority HW queues with compute could make same-node competitive.
If this lever stalls: move the legs apart (`shape-same-vs-cross-node`, `rail-pinning`), fix queueing
(`sender-queue-shard`), or revisit the shape (`shape-pd-ratio-instances`, `deployment-shape`).
Cheap analysis before a GPU run on a new model: (a) code-read with LSP/serena the loaded Mooncake build:
transport choice in `multi_transport.cpp` (`selectTransport`), copy path in `hip_transport.cpp`, stream creation
in `stream_pool.cpp`, and the SGLang sender path that calls `batch_transfer_sync` and its queue sharding;
`strings` the loaded `.so` for every env name. (b) Search upstream: Mooncake #4340 (interior registration),
#3548 (alternative), #5005 (stream priority), plus newer HIP-transport issues/PRs. (c) Read what exists:
`transfer_kv` p50/p90 vs cross-node, per-call GiB/s and queue wait from sender logs; the cheapest decisive step
still not run is a short rocprofv3 kernel+copy trace of one prefill rank under production load. If queue wait
dominates, the copy-path experiment is unnecessary (shard first); if copies overlap long kernels on the
same HW queue, the M02 / HW-queue A/B becomes decisive (inference from the R038/R043 mechanism).

## Sub-items

### S1. Transport selection and how to force / verify it
- Code read (Mooncake multi_transport.cpp:477-540, transfer_engine_impl.cpp:400-413, faae8dd4): under USE_HIP
  the HIP transport is always installed next to rdma/tcp; for a multi-protocol segment the transport is chosen by
  fixed priority hip 4 > cxl 3 > rdma 2 > tcp 1; hip is skipped for a different host (port-stripped host of the
  segment name compared); `MC_DISABLE_HIP` set -> hip priority 0. Route trace only at `MC_LOG_LEVEL=TRACE`.
- Experiment (v0.5.19 image, one node): a client with ZERO RDMA transport read a GPU segment the server had
  registered under `protocol="rdma"` -> GPU segments are advertised `rdma,hip`; GPU0 <-> GPU4 (cross-NUMA) HIP
  transfer verified. So same-host KV rides hip even with `MOONCAKE_PROTOCOL` at its default.
- v0.5.21 recipe: `MC_TE_FILTERS=<non-existent device>` -> `Found 0 HCAs` x4 -> tcp + hip only. It was adopted
  after Mooncake RDMA registration failed on one node class (no peer-mem, ionic without ODP; fan-out registration
  also killed the HIP buffer). Census per leg: 4x `Found 0 HCAs`, `HIP transport installed` = 4.
- v0.5.19 same-node C40 reference (21,032 tok/s/chip) ran with ionic filters (`Found 1 HCAs` AND `HIP transport
  installed` per engine); which transport carried its KV was inferred from config and the priority rule, not
  from logs — not established.
- Rail map on same-node (v0.5.19): both legs `ionic_0-3`, rank i -> ionic_i, so any RDMA fallback is
  same-device; inert for KV because KV goes over hip. Untested idea: interleave GPUs (prefill 0,1,4,5 / decode
  2,3,6,7) for NUMA-local rails.
- Another session's DCP kit (code-read, second-hand to this campaign): HipTransport uses the request source as a
  raw device pointer and relocates only the destination, so late registration of a prefill-side pack buffer
  (4 x 351.0 MB per prefill DP rank) is harmless; use only #4340 images.

### S2. Traps (see Watch out). Falsified on the way: `hipIpcGetMemHandle` has no size ceiling (rc=0 at 4 MiB,
1, 16, 32, 64, 100, 110, 117 (real KV pool), 130, 200 GiB); an early "invalid device pointer" was a ctypes
handle-marshalling bug, retracted.

### S3. Mooncake PR #4340 (interior registration)
- Experiment: HIP IPC handles of an interior pointer (slice, caching-allocator sub-allocation, ROCr fragment)
  open with rc=0 in both IPC modes, but byte 0 of the mapping is the ALLOCATION BASE (CUDA-style); each re-open
  maps the whole allocation at a distinct VA. Mooncake faae8dd4 relocated with the registered pointer
  (hip_transport.cpp:700, 799-806) -> writes to an interior region land (ptr - base) bytes low.
- Fix (upstream PR #4340, open at the time, by an upstream contributor): export from the
  `hipMemGetAddressRange` base and carry the offset (72-byte payload; offset 0 keeps the 64-byte form). Local port
  to faae8dd4 = `items/code/M01-*.patch` (hip_transport hunks verbatim, transfer_engine_impl unregister hunks
  hand-rebased, NVLink/MUSA/tests dropped). Build with `git apply --check` + source/artifact assertions; verify
  the loaded engine.so sha256 in each container. Alternative upstream approach: Mooncake #3548.
- Upstream PR text cites the trigger "PyTorch placed DSA index-K buffers and a MoE weight-scale tensor in one
  allocation" (second-hand); in our production REGBASE logging showed interior = 0.

### S4. Production slowness (see Result tables). Open questions in priority order: why ~4.9 GiB/s per copy on
the GPU; whether same-node RDMA loopback with identical rails (`MC_DISABLE_HIP=1`, both legs `ionic_0..3`)
would beat hip (never run; needs `MC_LOG_LEVEL=TRACE` to verify `chosen=rdma`); is it per node (rates similar
where logged on several nodes).

### S5. Copy-stream priority lever (M02, draft upstream Mooncake PR #5005)
- `items/code/M02-*.patch`: `MC_HIP_STREAM_PRIORITY=default|high` in `stream_pool.cpp`; high creates the copy
  streams with `hipStreamCreateWithPriority(..., greatest_priority)`, giving them the separate high-priority
  HW-queue pool. Microbench 200.6 -> 11.0 ms under a 200 ms source kernel. Image built, never run end to end.
  Upstream draft: HIP build + 4/4 CTest cases pass; no serving-speedup claim.
- Env-only variant: `GPU_MAX_HW_QUEUES=16` (or 40) + `MC_HIP_NUM_STREAMS=8` (13.4 / 12.3 ms in the microbench).
  `GPU_MAX_HW_QUEUES=16` alone does nothing (200.0 ms): torch creates its own streams first and CLR assigns
  least-used queues, so the copy streams must be few. Prepared as a next lever at C48; not run.

### S6. Ruled out / void
- Stream semantics vs the NULL stream (H-X1): Mooncake streams are non-blocking; a NULL-stream GEMM loop did not
  slow the copies (code-read + microbench).
- Host-side enqueue cost and time outside the copies' GPU span: negligible on clean batches (shim).
- Batched peer-copy kernel (`MC_HIP_BATCH_KERNEL=1`, M03): never built; moot once production blocks were shown
  to be large (~4.5-9 MiB), not small.
- `HSA_ENABLE_SDMA=1`: no change (microbench); `HSA_ENABLE_SDMA=0` under sender load hung (600 s).
- Chunked prefill 65536 is not a transfer fix (same-node A1 21,092; A2 crashed with HSA out of resources).

## Sources

- Pack-up samenode-p4d4 agentx-c40 (2026-09-22): notes "Retracted conclusions" and "Mooncake on one host";
  analysis mooncake_samehost (§1-3, §15), hip_ipc_limits (Q2-Q3).
- Pack-up v0521-1p1d agentx-c44 (2026-10-12): working_process R011, R016-R020, R035-R039, R043;
  RUNBOOK v2 "Same-node IPC" and "Census".
- Pack-up samenode-v0521 agentx-c44 (2026-10-10): working_process R016-R020, REPRODUCE §1, diag
  mooncake-interior-ipc note.
- Brief "same-node KV transfer is unexpectedly slow" (2026-10-22), §1-§5.
- Pack-up v0521-baseline-xnode-g3g4 (2026-10-22): README headline table, results/summary.tsv, notes §5, §7.
- Pack-up v0521-g4tune-xfer (2026-10-20): notes §1-4, README.
- Pack-up v0521-cap-c44c48 (2026-10-13): notes §1, decode.kvcache report §3, research R3 §4.
- Patch inventory (2026-10-27): INDEX M01-M03, PR_STATUS (Mooncake #5005).
- Teammate's config comparison v0.5.19 vs v0.5.21 (second-hand): §4.1, §5.
- Another session's DCP pack-up (2026-10-22): RUN_BEST_DCP §2, triage R4, ANALYSIS §4 (code-read).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/M01-mooncake-pr4340-port-to-faae8dd4.patch` (unreleased historical overlay, diff or raw log).
- `items/code/M02-mooncake-hip-copy-stream-priority.patch` (unreleased historical overlay, diff or raw log).
- `items/code/T07-hipxfer-ldpreload-trace-shim.patch` (unreleased historical overlay, diff or raw log).
