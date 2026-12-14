# Same-node vs cross-node legs: the KV path decides

## Purpose

What this node is: the placement decision for a 1P1D PD deployment - put the prefill leg and the decode leg on the
same 8-GPU node (split the GPUs, e.g. prefill GPU0-3 / decode GPU4-7), or on two nodes (prefill GPU0-3 on
`<prefill-node>`, decode GPU0-3 on `<decode-node>`) with the KV cache moved over RDMA. It applies to every PD
deployment whose per-request KV is large (agentic, long-context: on GLM-5.2 AgentX the whole context KV, ~4.5-5.4 GB
p50 per request, is re-sent every turn), and to any engine whose transfer library picks a different transport for
a same-host peer than for a remote peer.

Transferability: **[agnostic principle, MI355X / ROCm / Mooncake numbers]**. The principle - "the placement changes
the KV transport, and the transport can dominate; measure the transfer stage on both placements before assuming
co-location is cheaper" - transfers to any model. The size of the effect (HIP IPC ~7x slower than RDMA in
production) is specific to this stack (Mooncake HIP transport on ROCm, MI355X XGMI, ionic RDMA rails) and to its
version; on the older v0.5.19 stack co-location cost only ~5.6 %.

Takeaway for a new model: same-node PD is not "free locality". On GLM-5.2 (SGLang v0.5.21-based image, Mooncake),
same-node KV went over HIP IPC on XGMI because Mooncake prefers the `hip` transport for a same-host peer, and in
production that path ran at ~2.6 GiB/s per transfer call with 5.4 s queue wait, vs ~20 GiB/s and 0.34 s for
cross-node RDMA rail i <-> rail i. Moving the identical C56 config to two nodes cut the prefill transfer_kv stage
p50 from ~7.5 s to ~1.1 s, TTFT p50 from ~15 s to ~4.5 s, and raised the AgentX score +14.4 % / +16.9 % (A2, two
cross-node replicates vs the 3-node same-node mean; +14-20 % across all cross-node C56 runs; confounded by node
pair, decode NUMA placement and 4-7 % lower cross-node ISL). Decode TPOT rose
12.5 -> 15.7 ms, but at matched decode load the per-step cost was identical: the faster transfer simply let more
requests decode concurrently. For a new model: (1) find out which transport each placement really uses, (2) run
the same config in both placements with the transfer-stage histograms on, (3) re-sweep concurrency per placement,
(4) never judge the placement by TPOT alone. Every later GLM-5.2 stack (PP4 prefill, DCP4 / DPA4 decode, the
48.2k stack) ran cross-node.

## Tree position

- Parent handoff: `deployment-shape` - Deployment shape and topology.
- Ancestors: `deployment-shape` -> `root` (PD-disaggregated AgentX throughput tuning knowledge tree).
- Child handoffs: none (leaf).
- Inline sub-nodes: none in the tree; this handoff covers inline (see `## Sub-items`): S1 the first same-node
  P4D4 shape and its three harness fixes; S2 the v0.5.19 co-location decomposition (-5.6 %); S3 the v0.5.21
  same-node vs cross-node A/B (+14-20 %) with per-call transfer numbers; S4 why cross-node TPOT is higher (load,
  not step cost); S5 the expectation for later PP/DCP shapes and what the histograms showed.
- Edges (from tree.final.json):
  - `explained-by -> same-node-hip-ipc` (why the same-node path is HIP IPC/XGMI and why it is slow; cause open).
  - `requires -> rail-pinning` (cross-node on a rail-isolated fabric only works with per-GPU NIC pinning +
    DP-rank affinity, or the Mooncake cross-rank fix).
  - `measured-by -> matched-load-step-time` (the method that showed the TPOT rise is load, not a slower step).
  - `related -> same-node-colocation` (PID / port / IPC collisions when two legs share a host).
  - `related -> samenode-pid-collision` (the same-node "RCCL init race" case).

## How to run

Knobs (exact names as used on GLM-5.2; full sequence in `items/command`):

| placement | knob | value on GLM-5.2 | why |
|---|---|---|---|
| same-node | `PREFILL_GPU_DEVICES` / `DECODE_GPU_DEVICES` (harness) | `0,1,2,3` / `4,5,6,7` | split one 8-GPU node |
| same-node | `ENGINE_PORT_STRIDE` (harness) | `256` | SGLang reserves a block of derived ports above `--port`; base+1 overlapped 9 of 10 ports |
| same-node | start gate (harness `SAME_NODE_START_GATE=health`) | start leg 2 after leg 1 answers `/health` | concurrent init of the two legs killed one leg |
| same-node | `DECODE_PID_OFFSET` (harness) | `30000` | the real cause of the init failure was a PID collision (see `samenode-pid-collision`) |
| same-node | `MC_TE_FILTERS` | a name matching no NIC (e.g. `no_such_rdma_device`) | Mooncake then finds 0 HCAs and uses the HIP transport; `--disaggregation-ib-device` keeps real names because SGLang validates them |
| same-node | `MC_DISABLE_HIP` | never set | same-host RDMA is not a working alternative here (see `same-node-hip-ipc`) |
| cross-node | decode leg on a second node | `DECODE_GPU_DEVICES=0,1,2,3` on `<decode-node>` | |
| cross-node | `--disaggregation-ib-device` (harness `RDMA_DEVICE`) | `{"0":"ionic_0","1":"ionic_1","2":"ionic_2","3":"ionic_3"}` on both legs | rails are isolated: NIC_i reaches only NIC_i |
| cross-node | `MC_TE_FILTERS` | `ionic_0,ionic_1,ionic_2,ionic_3` | NIC whitelist, same four rails |
| cross-node | `MC_GID_INDEX` | `1` | IPv6-only rails |
| cross-node | router `PD_DP_RANK_AFFINITY` | `1` | prefill DP rank i -> decode DP rank i = rail i -> rail i |
| cross-node | `MC_DISABLE_HIP` | absent | Mooncake routes a cross-host target to rdma by itself (code read, `multi_transport.cpp` `isHipReachableTarget`) |
| both | `MC_DISABLE_HIP_TRANSPORT` / `MC_ENABLE_DEST_DEVICE_AFFINITY` (harness defaults) | `1` / `1` in the rendered launch of BOTH placements | carried, not tuned; same-node still used the HIP transport with `MC_DISABLE_HIP_TRANSPORT=1` present (observed; whether this Mooncake build reads that variable was not checked) |

Everything else is held identical between the two placements (same image, same engine flags, same concurrency,
same bench). On GLM-5.2 the cross-node env differed from the same-node baseline env only in the node pair, the
decode GPU set, `MC_TE_FILTERS` and the config overlay that sets them (token diff of the rendered launch commands).

Suggested procedure (a guide, not a checklist; skip steps whose answer you already have, and do not spend
effort polishing trivia - the checks are a minimum bar):
0. Analyse before spending GPU hours (a placement A/B costs two full stacks): read the transport-selection code,
   the existing transfer-stage histograms and the upstream issues/PRs listed in `## Open directions`. If the
   current placement's transfer stage is already ~1-2 s and the sender queue is shallow, the A/B is unlikely to be
   decisive (on GLM-5.2 it stopped deciding the score at that point); look at the binding stage instead.
1. Preflight the cross-node path per rail: byte-verified GPU-memory RDMA write with both ends pinned to rail k,
   every GPU, both directions (10-21: local-NUMA GPUs ~38.3-38.6 GB/s, cross-NUMA 27.5-29.6 GB/s, all reachable).
2. Find out which transport each placement really uses: read the engine startup log (`Found N HCAs`, number of
   rdma installs per leg) and, if needed, the transfer library's transport selection code. The config alone is
   not reliable evidence: on GLM-5.2 an `MC_TE_FILTERS=ionic_*` same-node config still moved KV over HIP IPC.
3. Run the same config at the same concurrency in both placements, A1 (fresh stack) + A2 (after `/flush_cache` on
   both legs), and get a band for the reference: the same-node baseline was run on 3 nodes (C56 A2 21,814 /
   21,538 / 20,516 = mean 21,289, spread -3.6 / +2.5 %), the cross-node point twice.
4. Read, per run: score (tok/s/chip), qps, ISL mean, TTFT p50/p90, TPOT, and the transfer histograms:
   prefill `per_stage_req_latency_seconds{stage=prefill_transfer_kv_cache}` (transfer_kv stage), prefill
   `kv_transfer_latency_ms`, `kv_transfer_speed_gb_s`, `kv_transfer_total_mb`, prefill `queue_time_seconds`, decode
   `per_stage_req_latency_seconds{stage=decode_transferred}`; plus a per-call transfer log at the sender (bytes,
   wall, queue wait per Mooncake call) if you can add one. Wire speed per call is the honest bandwidth number;
   the latency histograms include waits, so bandwidth derived from them misleads (`transfer-metric-semantics`).
5. Re-sweep concurrency in each placement: the peak moved (same-node C52 > C56 by +9.8 %; cross-node C56 >
   C60 > C64). Peak-vs-peak is the fair comparison; one C against another placement's off-peak C overstates it.
6. If decode TPOT differs, bin the decode step time by the busiest DP rank's running requests
   (`matched-load-step-time`) before calling one placement's decode slower.
7. Rule of thumb: prefer the placement with the higher replicated score at its own concurrency peak when the
   transfer-stage histogram explains the difference (transfer stage and TTFT move, decode per-step cost at matched
   load does not). A score delta inside the reference band (+-3-4 % here) with no transfer-stage change is noise,
   not a result. If repeated placement/transport tweaks land inside the band, step back to `## Open directions`.

## Result

Score = AgentX 3600 s `total_tput_tps` per GPU over 8 GPUs (tok/s/chip). All runs EAGLE MTP 5/1/6 with simulated
acceptance length 3.61 (`SGLANG_SIMULATE_ACC_LEN=3.61`): correctness waived, no number is an accuracy result.
Run labels: `idxf1a/b/c` = same-node baseline replicates on three nodes; `g4x1`, `g4x2` = the same config
cross-node (OffloaderV2 group 4); `g3x1` = g4x2 with OffloaderV2 group 3 (one more variable); `g4c1` = same-node at
C52; A1 = fresh stack, A2 = second bench after `/flush_cache` on both legs.

### Main A/B (v0.5.21-based image, 1P1D P4D4, TP4/DP4 DP-attention both legs, 2026-10-21)

| run | placement | C | score A1 / A2 | ISL mean (A1 / A2) | TTFT p50 s (A2) | TPOT ms (A2) | transfer_kv stage p50 / p90 s (A2) | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| idxf1a | same-node | 56 | 20,530 / 21,814 | 136,797 / 138,462 | 13.80 | 12.7 | 6.18 / 19.73 | reference | experiment |
| idxf1b | same-node | 56 | 21,243 / 21,538 | 137,602 / 138,176 | 15.22 | 12.2 | 7.53 / 22.31 | reference | experiment |
| idxf1c | same-node | 56 | 21,291 / 20,516 | 138,289 / 136,509 | 15.27 | 12.3 | 7.39 / 22.60 | reference | experiment |
| same-node mean | same-node | 56 | 21,021 / **21,289** | | | | | reference band -3.6 / +2.5 % | computed |
| g4c1 | same-node | 52 | 23,048 / 23,367 | 137,443 / 136,806 | 8.85 | 12.7 | 4.27 / 14.23 | same-node peak (n=1) | experiment |
| g4x1 | cross-node | 56 | 24,976 / 24,362 | 131,305 / 131,845 | 4.55 | 15.7 | 1.11 / 2.03 | kept | experiment |
| g4x2 | cross-node | 56 | 24,398 / 24,896 | 127,327 / 130,083 | 4.53 | 15.6 | 1.09 / 2.07 | kept (replicate) | experiment |
| g3x1 | cross-node + G3 | 56 | 25,524 / 25,376 | 130,174 / 129,627 | 4.53 | 15.4 | 1.09 / 2.09 | kept (best of its day) | experiment |

Deltas (computed from the table): g4x1 / g4x2 A2 vs same-node A2 mean = **+14.4 % / +16.9 %**; A1 vs same-node
A1 mean = +18.8 % / +16.1 %; g3x1 A1 25,524 vs the A2 mean 21,289 = +19.9 % (vs the A1 mean 21,021: +21.4 %;
also changes OffloaderV2 group). The "+14-20 %"
headline used in the campaign covers this whole range. Against the same-node concurrency peak (g4c1 C52 A2
23,367, n=1) the cross-node C56 A2 points are +4.3 % / +6.5 % (G4) and +8.6 % (G3): the placement gain is
smaller once each placement sits at its own peak, and cross-node at C52 was never run.

Transfer detail, same C56 config (A1 unless noted; prefill-side metrics):

| metric | same-node (idxf1b A1) | cross-node (g4x1 A1) | evidence |
|---|---|---|---|
| `kv_transfer_latency` p50 / p90 / avg | 8.03 / 20.01 / 9.57 s | 1.01 / 1.94 / 1.12 s | experiment |
| `kv_transfer_speed` p50 | 0.74 GB/s | 4.84 GB/s | experiment (latency-based, includes waits) |
| transfer_kv stage p50 / p90 | 7.40 / 21.42 s | 1.08 / 1.98 s | experiment |
| decode `decode_transferred` stage p50 / p90 | 16.08 / 49.05 s | 4.61 / 33.50 s | experiment |
| KV MB per request p50 | 4,815 | 4,795 | experiment (same payload) |
| per Mooncake call, 1 h of A1 (sender log) | 2.62 GiB/s, queue wait mean 5.43 s (HIP) | 20.1 GiB/s, queue wait mean 0.34 s (RDMA) | experiment |
| TTFT p50 | 14.98 s | 4.65 s | experiment |

Same-node HIP copies measured with an LD_PRELOAD timing shim over a whole same-node run (`g4h1`), recomputed on the
25,977 clean batches (the shim times only the first 1,024 copies of a batch, so OVERFLOW batches are excluded):
12,877 GiB, wall 22,522 s (0.57 GiB/s), GPU span of the copies 14,549 s. Batches > 1 GB: wall / GPU span median 1.00
(p90 1.25), per-copy GPU rate median 4.89 GiB/s, so the call wall is copy execution on the GPU. Idle microbench of
the same copies: 57-63 GB/s. Details in `same-node-hip-ipc`.
Why production copies are this slow is **not established** (see `same-node-hip-ipc`).

Concurrency above the cross-node peak (same live stack, A3/A4): G4 C60 23,056, C64 22,670; G3 C60 23,905, C64
22,860; transfer_kv p50 only 1.1 -> 1.3 s while prefill queue avg (7.7-8.7 s at C56 A2 -> 11.6-16.1 s at C60/C64) and GPU
prefix hit (0.85-0.87 -> 0.75-0.84) moved. Observation: above C56 the transfer stage barely changes; what limits
there was not isolated.

### Earlier and later comparisons

| comparison | numbers | delta | date | status | evidence |
|---|---|---|---|---|---|
| v0.5.19, C40 full, tilelang DSA, index_share off, HiCache on: same-node vs cross-node reference `t2f` | ~149,601 vs 158,390 tok/s total (~18,700 vs 19,799 /chip) | ~-5.6 % for co-location | 2026-09-23 | info | experiment; same-node number self-computed from an 89 % window |
| same v0.5.19 era: same-node + triton DSA + index_share on (21,032 /chip) vs the same-node midpoint | 168,260 vs ~149,601 tok/s | ~+12.5 % (triton + index_share, not separated) | 2026-09-23 | info | experiment |
| first same-node P4D4 kit (feasibility), C40 fast, HiCache off | 10,286 tok/s/chip, 0 / 843 errors | no paired cross-node control | 2026-09-22 | kept (works) | experiment |
| PP4 prefill + DCP4 decode cross-node (`ppdc2`, C72 A2, 3600 s) vs a same-node PP4 + DCP4 decode run from another session (`S2n`, C80, 1800 s, mem 0.88 + allocator fix) | 31,128 vs 27,685 | +12.4 % (computed; different images, windows, clients, concurrency) | 2026-10-23 | info | ppdc2 experiment; S2n experiment (parallel session, other node); comparison confounded |
| PP4 prefill + DPA4 decode cross-node (`ppda1`, C80, 3600 s) vs a same-node run from another session (`S1`, C80, 1800 s) | 34,288 vs 34,509 | -0.6 % (computed; different images and windows) | 2026-10-23 | info | ppda1 experiment; S1 experiment (parallel session, other node); comparison confounded |

Noise band and replicates: same-node C56 reference n=3 (-3.6 / +2.5 % around 21,289); cross-node C56 n=2 for G4
(A1 and A2 each), n=1 for G3; g4c1 C52 n=1; later PP-era comparisons n=1 each with different windows. AgentX is
closed-loop, so the request mix also moves: cross-node ISL mean was 4-7 % lower (127-132k vs 136-141k) - not
normalised.

## Environment

- Hardware: 2 x `<node-A>`/`<node-B>` class nodes, 8 x AMD MI355X each (288 GB HBM); host RAM ~2.75 TB; RDMA 8 x
  Pensando ionic 400 Gb/s per node (rails physically isolated, NIC_i reaches only NIC_i) + one management NIC;
  GPU_n <-> NIC_n NUMA-local. Same-node runs: one node, prefill GPU0-3 / decode GPU4-7. Cross-node runs:
  `<prefill-node>` GPU0-3 -> `<decode-node>` GPU0-3.
- Software: `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches; sglang upstream 11b1fb21de + local diff;
  Mooncake faae8dd4 + Mooncake PR #4340 port); ROCm version of the image not recorded here (the timing shim was
  built against ROCm 7.0.2 headers); host kernel 6.8, amdgpu 6.14.14. Upstream sglang PRs in
  the config: #42553 (GTT HiCache), #45483 (idle-batch fix; closed 2026-10-27 as a duplicate of the open sglang #45156), #45484 (OffloaderV2 `is_shuffled`). v0.5.19 era rows:
  sglang 0.5.19.dev20260917+ga9fb1c3238 image.
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`), DSA sparse attention + MoE (256 routed experts) + MTP; fp8_e4m3 KV.
- Config (both placements): 1P1D P4D4, TP4/DP4 DP-attention per leg, decode EAGLE 5/1/6 simulated acceptance
  3.61, prefill mem 0.90 / decode mem 0.95, decode max_running 96, chunk 32768, prefill HiCache 260 GB/rank,
  OffloaderV2 group 4 (g3x1: group 3), decode custom all-reduce on, tokenizer/detokenizer workers 4/4,
  `index_share_for_mtp_iteration=true`.
- Bench: AgentX closed loop, 3600 s, client on the prefill node. Full placeholder form in `items/env/environment.md`.

## Watch out

- **The +14-20 % is not the placement alone.** It bundles (a) the transport change HIP IPC -> RDMA, (b) a different
  node pair and NUMA placement (decode on GPU0-3 / NUMA0 instead of GPU4-7 / NUMA1), (c) a 4-7 % shorter ISL mix,
  and (d) for g3x1 an OffloaderV2 change. The control that would isolate (a) - same-node with RDMA transport -
  was proposed and never run; same-host RDMA is not a working option on this stack anyway (`same-node-hip-ipc`).
- **Compare at each placement's own peak.** Same-node C52 beat same-node C56 by +9.8 %; at that peak the
  cross-node advantage shrinks to +4-9 % (n=1 reference). Cross-node C52 was not run.
- **TPOT went up, and that is not a regression.** 12.5 -> 15.7 ms because decode ran 23 vs 15 requests at once
  (4-DP sum); at equal busiest-rank load per-step cost matched within the noise. The link "faster transfer ->
  bigger decode batches" is a hypothesis: no run varied transfer speed alone.
- **The config does not tell you the transport.** Mooncake advertises the GPU segment as `rdma,hip`, matches the
  host, and prefers hip (priority 4) over rdma (2) for a same-host peer; for the 09-22 kit a zero-RDMA client
  reading the segment proved that a config naming RDMA still moved KV over HIP IPC. The transport of the 09-23
  v0.5.19 reference (config named ionic RDMA, TTFT p50 3.6 s) is **unknown**: the campaign handoff reads it as RDMA
  by config, the 09-22 result suggests HIP; its logs were not checked. So the v0.5.19 "-5.6 %" and the v0.5.21
  "+14-20 %" may not compare the same transports, and whether v0.5.21 made same-node slower is open.
- **The harness carried `MC_DISABLE_HIP_TRANSPORT=1` in both placements** and same-node still used HIP: do not
  assume that variable switches the transport; verify from the logs.
- **Same-node TTFT/transfer gets worse with load in a way an idle microbenchmark hides** (4.89 GiB/s per copy in
  production vs 57-63 GB/s idle). Measure under the real workload.
- **Same-node needs harness fixes that never show cross-node**: unique-host topology check, port stride,
  PID collision between the two legs' containers. See `same-node-colocation`, `samenode-pid-collision`.
- **The 10-23 expectation "cross-node PP+DCP should beat the same-node references" is an inference**; on the
  two available pairs one was +12.4 % and the other -0.6 %, both confounded (images, 1800 vs 3600 s windows,
  clients). Use transfer-stage histograms, not scores, to attribute such differences.
- **Do not credit the campaign's 21,032 -> 25,524 (+21.4 %) to placement.** That 1P1D headline bundles the
  v0.5.19 -> v0.5.21 upgrade, the placement / transport, prefill mem 0.85 -> 0.90, GTT HiCache and OffloaderV2
  changes (mostly not isolated); only the C56 A/B above holds the config fixed.
- Simulated acceptance (3.61) waives correctness; every number here is throughput only.
- Single runs dominate outside the C56 A/B; the closed-loop mix moves > 3 % between runs.

## Open directions

GLM-5.2 numbers here are priors, not rules. Not tried or not isolated on GLM-5.2:
- Same-host RDMA control (would isolate transport from node pair / NUMA / ISL): proposed, never run.
- Cross-node at C52 (peak-vs-peak against same-node C52 23,367): not run; the gain may be +4-9 %, not +14-20 %.
- Which transport the v0.5.19 same-node reference used (logs never checked); whether `MC_DISABLE_HIP_TRANSPORT` is
  read by this Mooncake build; why production HIP peer copies run ~4.9 GiB/s vs 57-63 GB/s idle (`same-node-hip-ipc`).
- What limits cross-node above C56 (transfer moved only 1.1 -> 1.3 s; prefill queue and prefix hit moved): not isolated.
- "Faster transfer -> more concurrent decode" chain: inferred, no run varied transfer speed alone.
When the conclusion could flip (inference): a same-host transport that holds its idle bandwidth under load (other
GPU/driver, a Mooncake fix, a copy-engine path not contended by HiCache/OffloaderV2 host copies); a fabric without
isolated rails or with fewer NICs; short-context traffic where per-request KV is small; a workload where node pair
and NUMA dominate. On v0.5.19 the cost was only ~5.6 %, so the sign and size are version-dependent.
If this lever stalls (transfer already ~1-2 s, deltas inside the band), go structural: `shape-pd-ratio-instances`
(P:D > 1, DEP decode untested here), `prefill-pp4-tp1`, `decode-dpa-vs-dcp`, `context-resend-decode-radix`
(cut bytes re-sent per turn), `async-cpu-tier`; re-localize with `bottleneck-localization`.
Cheap analysis before a GPU run on a new model/stack:
- Code: Mooncake `multi_transport.cpp` `isHipReachableTarget` and the transport priority table (hip 4 > rdma 2);
  the SGLang Mooncake sender `conn.py` (queue shard, per-call wait; see `transfer-instrumentation`).
- Upstream: search Mooncake issues/PRs for HIP/IPC transport and same-host selection (GLM-5.2 image carried a port
  of Mooncake PR #4340, interior-registration fix); sglang PD transfer PRs touching the sender.
- Logs/metrics: startup `Found N HCAs` / rdma installs per leg, prefill transfer_kv stage p50/p90, decode
  `decode_transferred`, per-call sender wall + queue wait. Decisive: transfer stage several seconds and most of
  TTFT in the slow placement -> run the A/B. Unnecessary: both placements use the same transport, or the transfer
  stage is ~1-2 s with a shallow sender queue.

## Mechanism (evidenced)

- Code read (Mooncake `multi_transport.cpp`, `isHipReachableTarget`): a cross-host target is routed to the rdma
  transport; a same-host target is HIP-reachable and the hip transport has priority over rdma. Experiment (09-22):
  a client with zero RDMA transport read a segment registered under `protocol="rdma"`, so same-host KV moved over
  GPU IPC on XGMI.
- Experiment (10-21): per-call sender log - HIP 2.62 GiB/s with 5.43 s mean queue wait vs RDMA 20.1 GiB/s with
  0.34 s. The same-node calls are slow AND queue behind each other; the queue wait is the larger part.
- Not shown: whether the 09-23 v0.5.19 same-node reference used HIP or RDMA (see Watch out).
- Why HIP peer copies run at ~4.9 GiB/s per copy under load (clean-batch median): **mechanism not established** (candidates listed in
  `same-node-hip-ipc`: SDMA vs blit, contention with HiCache / OffloaderV2 host copies, shared HW queues).
- Why TPOT rose: experiment (matched-load binning) shows equal per-step cost; the causal chain from transfer speed
  to decode batch size is inferred, not tested.

## Sub-items

### S1. First same-node P4D4 shape (2026-09-22, v0.5.19 era)
Prefill GPU0-3 / decode GPU4-7 on one node, two containers, TP4/DP4 DPA both legs, decode EAGLE 5/1/6, HiCache off,
C40 fast: 10,286 tok/s/chip, 843 requests, 0 errors, TTFT p50 15.03 s, ITL p50 10.97 ms. Built because machines
became scarce. Three launcher assumptions broke: (1) the topology loader rejected two roles on one host / one IP
(relaxed to reject only an exact duplicate row); (2) SGLang derives a block of ports from `--port`, so legs on
consecutive base ports overlapped 9 of 10 ports (`ENGINE_PORT_STRIDE=256`); (3) one leg died at RCCL/IPC init when
both started together (start-gated on `/health`; later root-caused as a PID-namespace collision, fixed with
`DECODE_PID_OFFSET=30000` - see `samenode-pid-collision`; the first "swap GPU sets fixed it" reading was wrong and
retracted). No paired cross-node control at that config.

### S2. v0.5.19 decomposition: co-location ~-5.6 %
With a same-node tilelang / index_share-off HiCache run as a midpoint (~149,601 tok/s, self-computed from an 89 %
window), co-location cost ~5.6 % vs the cross-node reference (158,390) and triton + index_share gained ~12.5 %
(168,260 = 21,032 /chip). The transport this same-node run actually used was not checked (see Watch out).
Method lesson: an intermediate run splits two opposing effects in a multi-variable
comparison; label partial-window numbers.

### S3. v0.5.21 A/B: +14-20 % cross-node (2026-10-21)
See the main table. Same config, only placement / transport changed (plus the confounds in Watch out).

### S4. Cross-node TPOT 15.7 vs 12.5 ms is load, not step cost
Binned by the busiest DP rank's running requests, g4x1 A1 vs the idxf1 range (ms): [3,5) 9.0 vs 8.9-9.1; [5,7)
11.1 vs 10.6-11.1; [7,9) 12.8 vs 12.5-12.7; [9,12) 16.0 vs 15.4-16.0; [12,16) 18.6 vs 18.2-19.2. The pooled
same-node curve predicts g4x1 within +0.15 / +0.08 ms (noise floor -0.17 to +0.13). 62-69 % of g4x1 tokens were
generated at busiest-rank running >= 9, vs 13-24 % same-node. Client in-flight requests ~40 in both; cross-node
holds 23 of them in decode, 16 in the decode transfer queue, 5 in prefill in-flight; same-node 14.5-16 / 24-26 /
14-16. Log step time agrees: mean step 50.3 vs 39.7-40.1 ms, ratio 1.27 = TPOT ratio. Method: `matched-load-step-time`.

### S5. Later shapes: expectation vs measurement
After the DCP and PP work (10-23) the campaign lead expected cross-node PP+DCP to beat same-node references from
another session (experiment, parallel session, other node: S1 34,509 PP4 + DPA4; S2n 27,685 PP4 + DCP4; both C80, 1800 s) because same-node KV
transfer is slow there too (inference, not measured on those runs). Measured: cross-node transfer
p50 in those rounds 0.51-1.74 s (ppdc rounds) and 1.66 s (ppda1); scores in the table above (+12.4 % and -0.6 %,
both confounded). The ppda1 vs teammate 4+4 gap (34,288 vs 37,310, teammate number second-hand) sat in TTFT, specifically
the decode pre-allocation wait (`decode_bootstrap` stage 3.6-7.5 s vs 1.0-1.7 s per DP rank, measured); our router
gave each decode rank exactly 2,379 requests, and "the router balances by count, not KV load" is inferred. The
transfer stage time was equal even though our per-request transfer was faster on 4 rails (2.7-4.8 vs 1.9-3.2 GB/s
on the teammate's 8-rail run). Reading: once transfer is ~1-2 s it stopped deciding the score on this pair, and
decode admission did (see `gap-analysis-vs-reference`).

## Sources

- pack-up v0521-baseline-xnode-g3g4 (2026-10-22): README Headline, notes.md §4-§7, results/summary.tsv,
  results/xnode/tpot_analysis, scripts/harness config overlay for cross-node, scripts/envs (g4x1, g3x1, idxf1b).
- handoff "1P1D P4D4 tuning 21.0k -> 25.5k" (2026-10-22) §1-§6.
- pack-up samenode-p4d4.agentx-c40 (2026-09-22) README, results/RESULT.md.
- pack-up samenode-triton-idxshare.c40-full (2026-09-23) README "headline comparison".
- pack-up 1p1d-samerail-c32-c40 (2026-09-18) notes §1 (rail isolation).
- pack-up ppdc-pp4-dcp4 (2026-10-23) results/summary.tsv; pack-up ppda-pp4-dpa4-kf (2026-10-23) results/summary.tsv
  and gap-vs-teammate-c80 analysis; ATOM/Dynamo-vs-SGLang analysis (2026-10-23) REPORT §1; teammate-DCP S1-S3
  pack-up (2026-10-22) RESULTS.
- patch-inventory (2026-10-27) config_findings §B; v0.5.21 debug ledger 2026-10-21 entries; weekly report
  2026-10-19..26.
