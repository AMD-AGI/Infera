# KV transfer (Mooncake over RDMA / HIP IPC)

## Purpose

This is the overview handoff of the KV-transfer branch: everything between "the prefill leg finished computing a
request's KV" and "the decode leg holds that KV and can start decoding". It covers the transport (Mooncake over
RoCE RDMA cross-node, Mooncake HIP IPC / XGMI same-node), the NIC/rail routing, the SGLang sender path (transfer
queues, chunk events, DCP packing), the metrics that describe it, and its failure modes (timeouts, wedges, stale
sessions).

Transferability: **[agnostic structure; Mooncake / ionic leaves are specific]**. The decision procedure and the
lessons transfer to any PD-disaggregated deployment; the env-var names, NIC names and patch details are specific to
SGLang + Mooncake on MI355X with AMD ionic RoCE NICs.

Takeaway for a new model: in an agentic multi-turn workload the whole context KV is re-sent on every turn
(GLM-5.2: about 5-8 GB per request), so KV transfer looks like the obvious suspect. Before anything else compute
wire demand = per-token KV cell x mean ISL (whole context, decode radix off) x qps and compare it with the summed
rail line rate. GLM-5.2 (MLA+fp8, ~48-55 KB/token) used ~8 %; a bf16 GQA cell can be ~6.8x larger
(bottleneck-diagnosis.md section 2.2), so the send-boundary-first order below holds only when demand is well below
line rate. On GLM-5.2 the wire was never the limit (1 s NIC counters over a ~2-min window of llr7r, the profiled
replicate of the 41.7k llr7 config: 8.2 % of line rate on average, 0 retransmits; single sample; the dcpx series
showed 2.5-3.9 GB/s per rail over full runs). What did limit or
break transfer was always at the send boundary or in routing: (1) unreachable NIC pairs on a rail-isolated fabric,
(2) receive-side NIC drops under cross-socket writes and NIC fan-in (a teammate's RCA, second-hand), (3) a degenerate sender-queue shard key that
left one transfer worker active per prefill rank, (4) a staging (pack) kernel that waited behind compute on the
default stream, (5) a slow same-node HIP peer-copy path. So: first make every prefill-rank x decode-rank pair
transfer correctly, then diagnose with the sender's own queue and sub-step timers, and only then consider
bandwidth. A transfer fix raises throughput only when transfer is on the critical path; when decode is the
bottleneck it moves TTFT, not the score.

## Tree position

- Parent handoff: `root` — PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on
  MI355X, SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip).
- Child handoffs (read them for the full content; this README only summarizes):
  - `rail-pinning` — Same-rail NIC pinning on rail-isolated fabrics.
  - `cross-rank-fix` — Cross-rank transfer failures: dest-local rail, dest-pinned HCA, MC_IB_TIMEOUT=18.
  - `same-node-hip-ipc` — Same-node KV over HIP IPC/XGMI and its unexplained slowness.
  - `sender-queue-shard` — Sender transfer-queue sharding (one active worker per DP).
  - `dcp-pack-fix` — DCP pack fix: cached device metadata + priority stream (+23.8 %).
  - `context-resend-decode-radix` — Whole-context re-send each turn; decode radix / prefix reuse.
- Sub-items covered inline (section "Sub-items" below): `mooncake-ionic-limits`, `transfer-event-gating`,
  `dcp-fanout-rails`, `transfer-metric-semantics`, `transfer-timeouts`.
- Cross-links (edges of the inline sub-items; the area node itself has none):
  - `mooncake-ionic-limits`: related -> `live-config-verification`
  - `transfer-event-gating`: related -> `pp-comm-overlap`; lesson -> `bottleneck-history`
  - `dcp-fanout-rails`: requires -> `cross-rank-fix`; related -> `decode-dpa-vs-dcp`
  - `transfer-metric-semantics`: related -> `metric-semantics`
  - `transfer-timeouts`: related -> `best-stack-garble`
  - Children's own edges (tree.final.json): `rail-pinning`: requires -> `router-dp-rank-affinity`, verified-by ->
    `rdma-preflight-tools`; `cross-rank-fix`: enables -> `prefill-pp4-tp1`, `decode-dpa-vs-dcp`, `dcp-fanout-rails`;
    `same-node-hip-ipc`: motivates -> `shape-same-vs-cross-node`, related -> `same-node-colocation`,
    `samenode-pid-collision`; `sender-queue-shard`: found-by -> `transfer-instrumentation`, related -> `dcp-pack-fix`;
    `dcp-pack-fix`: part-of -> `case-dcp-decode-leg`, found-by -> `transfer-instrumentation`, related ->
    `decode-dpa-vs-dcp`; `context-resend-decode-radix`: blocked-by -> `spec-cache-interactions`, trades-off ->
    `router-r2-decode-demand`, `decode-dp-balance`.

## How to run

Decision guide for a new model (ordered; each step names the child or sub-item that holds the detail).
`items/command` contains the diagnostic and probe commands in placeholder form. The steps are guidance, not a
checklist to complete: skip what the analysis already answers, and spend GPU hours only on an experiment that can
discriminate between named hypotheses. The fabric-correctness steps (2 and 7) are the ones not to skip.

0. **Analyse before any costly transfer run** (see "Open directions" for the list): read the send path
   (`disaggregation/prefill.py` `send_kv_chunk`, `common/conn.py` queue shard and `required_dst_info_num`) with
   LSP/serena, search upstream issues/PRs, and read the NIC counters and queue gauges of a run you already have. If
   wire demand is far below line rate and the prefill outbound queue is shallow, a transfer experiment is
   unnecessary; go to the binding stage instead.
1. **Size the problem (5 min).** KV bytes per request = context tokens x KV bytes/token (all layers, including
   any indexer / auxiliary state). For agentic multi-turn traffic assume the full context is re-sent every turn
   unless the decode leg has a working prefix cache (`context-resend-decode-radix`). Transfer demand =
   qps x bytes/request; compare with the NIC line rate. On GLM-5.2 this was ~5-8 GB/request and still only 8 %
   of line rate.
2. **Fabric bring-up before any tuning.** Measure the NIC reachability matrix (which local NIC reaches which
   remote NIC) and run a byte-checked GPU-memory transfer per GPU in both directions.
   - Rails isolated and prefill rank i always talks to decode rank i (symmetric layout, router DP-rank affinity on)
     -> `rail-pinning` (per-GPU `--disaggregation-ib-device` JSON map, explicit `MC_TE_FILTERS`, `MC_GID_INDEX`).
   - Any layout where a prefill rank talks to other decode ranks (affinity off, asymmetric P/D sizes, PP prefill,
     DCP / context-parallel decode) -> `cross-rank-fix` (Mooncake dest-local rail + dest-pinned HCA,
     `MC_IB_TIMEOUT=18`) and the fan-out rules in sub-item `dcp-fanout-rails`.
   - Check the NIC driver's memory-registration limits and that every Mooncake env var you set is read by the
     binary (sub-item `mooncake-ionic-limits`; `MC_MAX_MR_SIZE=1073741824` on ionic).
   - After every partial restart: restart the peers too and run a transfer smoke covering every P-rank x D-rank
     pair (sub-item `transfer-timeouts`).
3. **Choose same-node vs cross-node with a measurement, not an assumption.** Same-node PD over HIP IPC was
   slower than the same config split cross-node over RDMA (`same-node-hip-ipc`: +14.4 % / +16.9 % for cross-node; confounded: node pair, NUMA, ISL; see
   `shape-same-vs-cross-node`).
   Verify which transport Mooncake actually selected (startup log census).
4. **Decide whether transfer is on the critical path** (sub-item `transfer-metric-semantics`): sample NIC hardware
   counters at 1 s on both ends (bytes, retx, ack timeouts); read the prefill outbound queue (`#inflight-req`)
   against the decode `#transfer-req`; correlate per-request transfer latency with size and with scheduler
   iteration time. Size-independent latency = control-plane (polling / PP consensus), not bandwidth. A long
   prefill bootstrap / decode alloc tail = decode KV capacity, not the network.
5. **If the sender is the bottleneck, instrument the send boundary** (tool node `transfer-instrumentation`):
   count active transfer workers per prefill rank (py-spy) -> `sender-queue-shard`; time pack / RDMA call / sync
   sub-steps -> `dcp-pack-fix` (DCP / any staging kernel); check per-chunk event gating -> sub-item
   `transfer-event-gating`.
6. **Reduce bytes only if transfer or decode-KV churn still matters**: decode prefix reuse
   (`context-resend-decode-radix`); on GLM-5.2 it cut transfer bytes ~19x at p50 but cost -4 % through DP-rank
   imbalance and is blocked by MTP on stock SGLang.
7. **Count transfer timeouts and failures in every run** (sub-item `transfer-timeouts`) and treat a rising count as
   a red flag even when the score looks fine.

Decision rule for any transfer lever (a guideline): keep it when the AgentX score (or qps) improves beyond the
run-to-run band (about 3 % on GLM-5.2) with TPOT / TTFT / stage histograms consistent; a lever that only shortens the
transfer stage while TPOT rises (same-node shard, `sender-queue-shard`) or only improves TTFT on a decode-bound run
(`transfer-event-gating`) is neutral, not a win. If two or three transfer one-knob changes in a row land inside
the band, stop polishing this lever: re-diagnose the binding stage and consider the structural options in "Open
directions".

## Result

On GLM-5.2 the KV-transfer branch contributed two kinds of results: enabling fixes that made every P x D transfer
pattern work (rail pinning, the cross-rank Mooncake patches, the MR-size cap), and send-boundary fixes that
mattered on the DCP decode leg (+8.2 % shard, +23.8 % pack). The RDMA links themselves stayed at ~8 % of line
rate; decode prefix reuse cut transfer bytes ~19x at p50 but lost 4 %. Tables below; details in the children.

### Children: headline results (GLM-5.2, AgentX, simulated MTP acceptance unless noted)

| child | applies when | reference | value | delta | conc / shape | status | evidence |
|---|---|---|---|---|---|---|---|
| `rail-pinning` | rail-isolated RDMA, symmetric P/D, DP-rank affinity on | stock shared NIC list: 8/16 per-GPU directions pass (GPUs 4-7 `transfer_failed`) | 16/16 verified on each pinned rail | enabling (no throughput A/B) | preflight, 2 nodes x 8 GPUs | fixed (superseded on the final stack by `cross-rank-fix`) | experiment |
| `cross-rank-fix` | prefill rank -> other decode ranks (affinity off, PP, DCP, asymmetric) | base Mooncake: 51 transfer failures, 256,452 tok/s (P8D8 aggregate) | 0 failures, 270,759 tok/s | +5.6 % | C80, P8D8 DPA both legs, 1200 s | fixed / kept | teammate RCA (second-hand) + our enabling runs |
| `same-node-hip-ipc` | P and D on one host | same-node mean of 3 = 21,289 | cross-node g4x1 24,362 / g4x2 24,896 | +14.4 / +16.9 % | C56, 1P1D P4D4 DPA both legs | open (same-node slowness cause not established) | experiment (G4 n = 2 vs 3-node same-node mean); confounded by node pair, decode NUMA placement and 4-7 % lower ISL |
| `sender-queue-shard` | constant destination set per prefill rank (DP1/DCP decode, DP-rank affinity) | dcpx6 19,691 (DCP4 decode, stock shard) | dcpx7b 21,302 | +8.2 % | C56, DPA4 prefill -> DCP4 decode, cross-node | kept (under DCP); same-node +7.5 % not adopted (TPOT 13.3 -> 15.0 ms) | experiment, n=1 |
| `dcp-pack-fix` | DCP / any per-peer staging kernel on the sender | dcpx8c 19,997 | dcpx10 24,753 (77.6 -> 0.6 ms/pack; KV xfer p50 12.29 -> 0.93 s) | +23.8 % | C56, DPA4 prefill -> DCP4 decode | kept (gain does not transfer to the upstream revision) | experiment, n=1 |
| `context-resend-decode-radix` | multi-turn sessions, decode prefix cache possible | llr11 42,506 | llr12 40,814 (transfer MB p50 864.5 -> 44.6) | -4.0 % | C80, 4+4 PP4 prefill -> DPA4 decode | rejected (DP-rank imbalance) | experiment, n=1; teammate runs second-hand |

Run labels: g4x1/g4x2 = cross-node P4D4 runs of the same-node config; dcpx6..dcpx11 = DCP4-decode series;
llr11/llr12 = runs on the reproduced teammate 4+4 kit; llr37 = the best stack run (48,204 tok/s/chip mean of 3).

### Branch-level measurements (inline sub-items)

| measurement | value | context | date | evidence |
|---|---|---|---|---|
| KV bytes per request | kv_transfer_total_mb avg 7.3-8.1 GB/request, p50 ~5 GB (total_mb p50 4,795 MB cross-node); ~143k tok x ~55 KB ~ 7.9 GB estimated | v0.5.21, AgentX ISL ~120-145k, MLA+DSA KV | 2026-10-19 | experiment |
| same, teammate kit accounting | p50 ~850-864 MB; with decode radix p50 45 MB | v0.5.22 kit (different accounting/layout) | 2026-10-24 | experiment |
| RDMA load at the 41.7k stack (llr7r, 1 s probes) | sender tx sum mean 16.35 / p50 12.18 / p90 33.45 / max 65.90 GB/s = 8.2 % of line rate; > 50 % in 0-0.8 % of samples; retx and ack_timeout deltas 0; rails uneven (1.52x) | C80, PP4 prefill -> DPA4 decode, 4 x 400 Gb/s rails used; ~2-min window inside a profiled run (llr7r scored 38,935); single sample | 2026-10-24 | experiment |
| KV transfer latency floor | ~1.5 s at C80 = ~4 PP iterations (431-433 ms each); 205-408 ms at low load; size-independent (r <= 0.2) | PP4 prefill, llr11/12/14 | 2026-10-25 | experiment; mechanism = inference (code-confirmed loop) |
| stage histograms at C96 (llr24) | kv_transfer_latency p50 1.81 / p90 4.13 s; prefill bootstrap p90 9.4 s; decode alloc p90 12.2 s | 4+4 cross-node, C96 | 2026-10-26 | experiment |
| 1800 s transfer timeouts per run | 2-4 (overlap on, C104); 1-21 (PP comm overlap off, C88-C112) | best-stack family | 2026-10-28 | experiment, correlation only |

The best stack (llr37, 48,204 tok/s/chip mean of 3) carries the KV-transfer outcome of this branch: shared
8-NIC list on both legs + `MC_ENABLE_DEST_DEVICE_AFFINITY=1` + `MC_ENABLE_DEST_LOCAL_RAIL=1` + `MC_IB_TIMEOUT=18`
(`cross-rank-fix`), `MC_MAX_MR_SIZE=1073741824`, 1800 s bootstrap / waiting timeouts. These MC_* values are the
teammate kit's defaults and were never isolated by us; whether that kit image's Mooncake honours
`MC_IB_TIMEOUT` / `MC_ENABLE_DEST_LOCAL_RAIL` was not verified (no `strings` check recorded for it). A teammate
note (second-hand) says the two RDMA diffs are not functionally required on the upstream nightly Mooncake
(ATOM PD runs without them). The llr37 stack also garbles with real acceptance (teammate finding, second-hand;
`best-stack-garble`), so 48,204 is a simulated-acceptance throughput figure, not a deliverable one. The sender-shard and
DCP-pack fixes belong to the DCP decode leg, which lost to the DPA4 decode leg (`decode-dpa-vs-dcp`).

Noise: run-to-run spread on GLM-5.2 AgentX was about 3 % (closed-loop mix varies > 3 %); most rows above are
single runs. All throughput numbers use simulated MTP acceptance (`SGLANG_SIMULATE_ACC_LEN`), which is a
throughput study, not a correctness check.

## Environment

See `items/env/environment.md`. Summary: AMD MI355X, 8 GPUs and 8 x ~400 Gb/s RoCEv2 NICs (AMD ionic driver) per
node, GPU_n <-> NIC_n, rail-isolated fabric (NIC_k reaches only NIC_k on the peer), 2 NUMA nodes per host.
`${IMAGE}` = SGLang v0.5.19 / v0.5.21 / v0.5.22-based ROCm images + local patches over the campaign. Mooncake
`faae8dd4` + Mooncake PR #4340 port (same-node HIP IPC) + dest-local-rail / IB-timeout / dest-pinned-HCA patches
(Infera PR #187; Mooncake PRs #4540 / #4541). Upstream reference points: stock v0.5.22 release image Mooncake
`01d1eb2a` (no HIP dma-buf RDMA, no MR auto-split #2644, no `MC_DISABLE_HIP`); upstream nightly 20261018+
Mooncake `78566d45`.

## Watch out

- The wire is rarely the bottleneck; "transfer latency" metrics bundle queueing, polling and PP consensus. Never
  derive bandwidth from a wait or from `kv_transfer_speed_gb_s` (sub-item `transfer-metric-semantics`).
- Env vars that the binary does not read produce void results, not negative ones: `MC_DISABLE_HIP_TRANSPORT`,
  `MOONCAKE_DISABLE_HIP_DMABUF`, `MC_HIP_STREAM_PRIORITY` were read nowhere in Mooncake `faae8dd4`; the stock
  v0.5.22 `engine.so` lacked `MC_ENABLE_DEST_LOCAL_RAIL` / `MC_IB_TIMEOUT` until rebuilt. Grep / `strings` first.
- Do not "fix" `MC_DISABLE_HIP_TRANSPORT=1` to `MC_DISABLE_HIP=1`, and never set `MC_USE_HIP_IPC=0` same-node
  (segfault in `register_memory`; `MC_DISABLE_HIP=1` makes same-host RDMA, which moved nothing across devices).
- A transfer improvement can raise TPOT or prefill forward time (same-node hashed shard: transfer avg 9.98 ->
  2.16 s, +7.5 %, TPOT +1.7 ms, not adopted). Judge with score + qps + TTFT/TPOT + stage histograms.
- Layout changes silently change transfer parallelism and fan-out: a shard key on destination ports collapses
  under a DP1/DCP decode; DCP/PP make every prefill rank (or stage) send to every decode rank, off-rail.
- Removing a producer wait (DCP pack no-wait, early non-final sends) needs a proof that data is ready on every
  send path; under PP with overlap off it is an open correctness question.
- Do not raise `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` when 1800 s KVPoll.WaitingForInput timeouts appear: past
  saturation (P8D8 C144) they were a symptom of requests queueing at prefill; on the best-stack family their
  prefill-side cause is unmeasured (correlation with concurrency and overlap off only).
- Restart prefill, decode and router together; a decode-only restart left stale prefill->decode sessions
  (~3 % failures, teammate) and 10.6 % "no content" errors (ours).
- All numbers are with simulated acceptance; most are single runs; several RCAs are a teammate's (second-hand).
  The best stack (llr37) garbles with real acceptance (teammate, second-hand); its 48.2k is not a correctness result.

## Open directions

GLM-5.2 numbers here are priors, not rules.
- Not tried / not isolated: the best stack's MC_* env (never isolated; whether that image reads `MC_IB_TIMEOUT` /
  `MC_ENABLE_DEST_LOCAL_RAIL` unverified); no isolated A/B of the dest-local-rail patch; `MC_NUM_QP_PER_EP=1` not run;
  D17 PP non-final send gating never GPU-validated; the decisive log-only patch for the PP latency floor (first local
  Success vs release time per rid) not run; its < 100 ms fast mode unexplained; PP prefill -> DCP decode never run
  cross-node; rail-to-PP-stage mapping and `get_kv_replica_factor()` value unknown; prefill-side cause of the 1800 s
  timeouts and of the C128 wedge unmeasured; same-node HIP IPC slowness cause open.
- Could flip on another model / hardware: a larger KV cell (bf16 GQA ~6.8x) can push wire demand toward line rate,
  then bandwidth and rail balance (1.52x uneven here) matter; a non-rail-isolated fabric or another NIC driver
  changes the MR / dma-buf / reachability rules; a prefill- or transfer-bound run (not decode-bound) lets TTFT-only
  transfer gains reach the score (inference); decode prefix reuse (-4 % via DP-rank imbalance, blocked by MTP)
  could flip with a balanced router or no MTP (inference); the pack-fix gain does not carry to the upstream revision.
- If this lever stalls, go structural: `shape-same-vs-cross-node`, `shape-pd-ratio-instances` (P:D > 1, DEP decode
  untested), `decode-dpa-vs-dcp`, `prefill-pp4-tp1`, `context-resend-decode-radix`, `async-cpu-tier`.
- Cheap analysis before a GPU run: read `disaggregation/prefill.py` (`send_kv_chunk`, `process_batch_result`),
  `common/conn.py` (queue shard key, `required_dst_info_num`, registered `data_ptr()`s), `scheduler_pp_mixin.py`
  (PP consensus release) and Mooncake `multi_transport.cpp`; `strings engine.so` for every env you plan to set.
  Search sglang #42163 (room-hash shard), #45524 / #43299 (non-final / early-send gating), Mooncake #4340, #4540 /
  #4541, #2644, Infera #173 / #187. Read 1 s NIC counters (bytes, retx, ack timeouts), `#inflight-req` vs decode
  `#transfer-req`, latency-vs-size correlation, py-spy of sender threads, send sub-timers. Shallow outbound queue +
  low line-rate share = experiment unnecessary; one active worker or a dominant pack/sync sub-step = experiment
  decisive (GLM-5.2: 91 % of send time in the pack found before the fix).

## Sub-items

### mooncake-ionic-limits — Mooncake / ionic limits and no-op env vars (pitfall)

[specific Mooncake/ionic; the method "check limits and that each knob is read" is agnostic]

| item | what happened | knob / rule | status | evidence |
|---|---|---|---|---|
| MR size | ionic max_mr_size is 2 GiB; Mooncake auto-splits a 2,320,846,848 B decode buffer into 2 GiB + rest; exactly the 2 of 632 buffers whose start was 1 GiB-aligned failed `Invalid argument [22]`, killing the PD startup probe; a standalone Mooncake Python repro confirmed it | `MC_MAX_MR_SIZE=1073741824` on both legs (ionic max_mr 16384, ~1,900 MRs per NIC) | fixed | experiment (teammate) |
| stale cross-rank channels | earlier "decode rank cannot get KV after a decode-only restart" symptom was later root-caused to the same MR alignment failure | same | fixed | experiment (teammate) |
| QPs per endpoint | with 2 QPs per endpoint, 16 send workers hung an RDMA write; with 1 QP no hang in 10 deployments | `MC_NUM_QP_PER_EP=1` | fixed in the ATOM kit; not run by us (links 8 % busy, stability only) | second-hand (ATOM PR body) |
| dma-buf per cluster | on a second cluster with a different NIC driver, `MOONCAKE_DISABLE_HIP_DMABUF=0` segfaulted prefill DP1-3 in `schedule_stream`; `=1` fixed it | keep a per-site env file | fixed | experiment (teammate) |
| `MC_USE_HIP_IPC=0` | fabric/VMM mode SEGV (139) in `register_memory` at 4 MiB, 1 GiB, 16 GiB, 117 GiB; default IPC registered 117 GiB | never set it | rejected | experiment; mechanism inference (VMM export needs hipMemCreate memory, the pool is plain torch allocations) |
| `MC_DISABLE_HIP` | the real knob (multi_transport.cpp); setting it same-node drops HIP to priority 0 -> same-host RDMA across ionic devices moves nothing | never set it same-node | rule | code-read + experiment (child `same-node-hip-ipc`) |
| no-op knobs | `MC_DISABLE_HIP_TRANSPORT`, `MOONCAKE_DISABLE_HIP_DMABUF`, `MC_HIP_STREAM_PRIORITY` occur nowhere in Mooncake `faae8dd4` (+#4340); the "stream priority: no change" result is void | grep source / `strings engine.so` before an env experiment | info | code-read |
| forced HIP same-node | `MC_TE_FILTERS=<non-existent device>` -> empty HCA list -> tcp then hip installed; runtime `Found 0 HCAs` | discriminator setting | info | code-read + runtime log |
| routing not logged | no "chose hip" line even at `GLOG_v=5`; only "HIP transport installed for intra-node GPU P2P" and per-rank "Found N HCAs" | use a discriminator transfer experiment | info | experiment |
| dma-buf pin | ionic `ibv_reg_dmabuf_mr` pins the BO in VRAM (`dma_buf_pin`, allow_peer2peer); it does not double the pool (cross-node runs held mem 0.85) | none | info | code-read (medium confidence on the in-VRAM half) |
| registered pointers | GLM-5.2 pool = one torch allocation per layer; `conn.py` registers each `data_ptr()`; post-capture VMM KV sizing off, custom mem pool unset | none | info | code-read |
| teammate kit env set | `MC_TE_FILTERS=<rails>`, `MC_GID_INDEX=1`, `MOONCAKE_DISABLE_HIP_DMABUF=0`, `MC_DISABLE_HIP_TRANSPORT=1`, `MC_ENABLE_DEST_DEVICE_AFFINITY=1`, `MC_ENABLE_DEST_LOCAL_RAIL=1`, `MC_IB_TIMEOUT=18`, `RDMAV_FORK_SAFE=1`, `MC_MAX_MR_SIZE=1073741824`, `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1800`, `SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1800`, `SGLANG_TIMEOUT_KEEP_ALIVE=900` | kit defaults, never isolated by us | info | code-read of the kit worker script |

### transfer-event-gating — Chunk event gating and layer-group parallel sends (knob)

[agnostic SGLang PD] Chunked prefill sends non-final chunks while the next chunk computes; the sender must wait for
a GPU event that marks the chunk's KV as written. Three distinct events matter: chunk computed, send submitted,
transfer Success polled; source KV must stay protected until Success (code read of `disaggregation/prefill.py`,
teammate notes, second-hand).

| run / change | reference | value | status | evidence |
|---|---|---|---|---|
| non-final event recorded at launch of batch N instead of in `process_batch_result(N)` (which under overlap covers batch N+1 too); env `NONFINAL_EVENT=orig\|launch\|off` (local patch, archived env name has a personal prefix) | e2e 19,565 (same-node C40, stock) / warm reference 21,696 | e2f 19,864 (fresh stack); event done at send for 42/42 non-final chunks; TTFT mean 5.57 / p50 2.97 / p95 19.27 s | neutral, void as an A/B: two variables in one run (also plain room shard); fresh-vs-warm comparison; the first "best C40 TTFT" reading was refuted by a later verify (other C40 runs had TTFT mean 5.14 / 5.21 / 5.30 s; fresh-run range 5.1-7.6 s); score not raised, run was decode-bound | experiment + code-read |
| layer-group parallel transfer (`XFER_PAR=k`, k contiguous layer groups as concurrent Mooncake calls, `SGLANG_DISAGGREGATION_THREAD_POOL_SIZE=16`) | PAR=1 | byte-exact, no meaningful gain; reverted to PAR=1 | rejected | experiment (microbench) |
| D17: gate non-final sends on the forward stream under PP (overlap off) | - | fix written, CPU fail-first test only; the same hazard is addressed by external sglang PR #45524 (also early cached-prefix send; merge status not recorded here), related #43299 | open (never GPU-validated) | code-read |

Lesson: in an overlap scheduler record the readiness event at the producing batch's launch; any optimization that
sends earlier must carry a completion event for the source data; parallelizing one request's wire does not help
when the bottleneck is head-of-line across requests.

### dcp-fanout-rails — Fan-out rails: one prefill rank -> all decode ranks (knob)

[agnostic for DCP/PP fan-out] With decode attention-TP 4 vs prefill attention-TP 1, `required_dst_info_num = 4`
(code read of `common/conn.py`): every prefill rank sends every request to all 4 decode GPUs. On a rail-isolated
fabric 3 of 4 of those transfers are off-rail.

| fact | value | evidence |
|---|---|---|
| preflight, both ends pin the same NIC_k | any GPU reaches the peer; ~38.5 GB/s NUMA-local, ~27.5-29.6 GB/s cross-NUMA | experiment |
| chosen mode "destlocal" | both legs register NIC_0..3; Mooncake rebuilt with dest-local-rail + dest-pinned-HCA + IB-timeout patches; the sender posts each WRITE on the HCA the receiver pinned for the destination GPU (one NIC per destination GPU, no fan-in) | code-read |
| result (dcpx6 A1) | no transfer failures, no per-token fallback; later sender tx = receiver rx across NIC_0..3 | experiment; no isolated A/B of the rail patch |
| serial peers | one transfer worker loops the room's 4 peers per chunk, reusing one pack buffer (gather synchronized before each send) -> per-peer work is serialized; observed 2.46 GB/s per rail (~9.8 GB/s total vs ~38 GB/s per rail possible) | code-read + py-spy; fixed by `sender-queue-shard` and `dcp-pack-fix` |
| PP prefill x DCP decode | each decode rank waits for all 4 PP stages; each stage sends to all 4 DCP ranks (16 sender-receiver pairs) | code-read |
| rejected alternatives | TP4-no-DPA prefill (rank j -> rank j); stay same-node | design note |

Knobs: `--disaggregation-ib-device NIC_0,...,NIC_3` on both legs, `MC_ENABLE_DEST_LOCAL_RAIL=1`, `MC_IB_TIMEOUT=18`,
`MC_MAX_MR_SIZE=1073741824`, `MC_GID_INDEX=1` (requires `cross-rank-fix`). The harness also had an alternative
"affinity" mode (`MC_ENABLE_DEST_DEVICE_AFFINITY=1`, the initiator picks the same-named remote NIC); "destlocal" was
the mode used for the DCP runs. No isolated A/B of the rail patch exists. Lesson: multiply out sender x receiver
pairs for the chosen P/D layouts and map each pair onto the NIC topology before going cross-node.

### transfer-metric-semantics — What transfer metrics measure (and when transfer is exonerated) (pitfall)

[agnostic] Read the code that sets each stage timestamp before interpreting it.

| metric | what it actually spans (code read) | GLM-5.2 numbers |
|---|---|---|
| prefill `kv_transfer_latency` (Mooncake leaves `transfer_latency_s` unset) | last-chunk `send_kv_chunk(last_chunk=True)` entry -> Success observed (under PP: at the consensus release) | C80 PP4: ~1.5 s floor = ~4 PP iterations, size-independent; llr24 C96 p50 1.81 / p90 4.13 s |
| `kv_transfer_speed_gb_s` | whole-request size / last-chunk interval (a ratio, not link speed); `total_mb` is also multiplied by `get_kv_replica_factor()` (factor value in these runs unverified) | llr24 C96 p50 0.50 GB/s (for scale: links ran at 8 % of line rate in the llr7r C80 probe; not measured in llr24) |
| prefill `transfer_kv_cache` stage ("inflight") | last-chunk enqueue -> Success poll (polled once per event-loop iteration, includes poll lag) | same-node avg 4.9 s (C48) to 15.8-18.6 s (C64) |
| decode `transferred` / transfer wait | starts at `send_metadata` (before prefill forward under the early policy): covers prefill queue + forward + transfer | C80 9.421 s vs prefill queue + forward 8.696 s (teammate, second-hand) |
| prefill bootstrap / decode alloc | where decode KV allocation waits land (not in the transfer stage) | llr24 bootstrap p90 9.4 s, decode alloc p90 12.2 s |

Rules: never add P and D percentiles; never compute bytes / wait as bandwidth. Transfer is exonerated when the
prefill outbound queue (`#inflight-req`) stays shallow while the decode `#transfer-req` is deep (decode reserved
slots and waits for prefill). This exoneration rule comes from a PD-bottleneck method note whose worked example is a
different model (DSv4-Pro); it was not separately validated on GLM-5.2. Align transfer time series to minutes since bench start before comparing runs
(warm-up differs). Wrong turn: a microbench per-block model (65,536 x 41 KiB blocks, ~6.5 us per block) matched a
production total arithmetically, but production logs showed ~9 MiB contiguous blocks at 0.1-0.4 GiB/s, so the
batched peer-copy kernel it motivated was never built. A fast mode (< 100 ms, 11-17 % of transfers) of the PP
latency remains unexplained.

### transfer-timeouts — 1800 s KVPoll.WaitingForInput timeouts, wedges, stale links (pitfall)

[agnostic SGLang/Mooncake] Decode log line: `Decode transfer failed ... timed out after 1800.0s in
KVPoll.WaitingForInput` — a decode slot waits 30 min for KV the prefill never sends.

| run (C) | setting | timeouts | score / note |
|---|---|---|---|
| llr37 / llr37r / llr37r2 (C104) | best stack, PP comm overlap on, custom AR on | 3 / 4 / 2 | mean of 3 = 48,204 |
| llr48 (C88) | prefill PP comm overlap off + decode custom AR off ("garble-free" settings) | 1 | 44,245 |
| llr46 (C96) | both off | 5 | 42,543 |
| llr44 (C104) | overlap off only (custom AR on) | 12 | 41,457 |
| llr45 / llr45r (C104) | both off | 14 / 17 | llr45 42,186 vs llr45r 37,919 (-10 %); llr45r prefill bootstrap-req mean 15.7 vs 8.9, KV xfer p90 8.3 s |
| llr47 (C112) | both off | 21 | 39,475 |
| P8D8 C144 (ours, v0.5.19) | past saturation | `num_transfer_failed_reqs_total` 24 and climbing, first one timeout after point start | warm-up grew 27 min (C80) -> ~2 h 11 m (C192) -> ~3 h 10 m (C256) |
| P8D8 C144 x2 (teammate) | past saturation | 25 and 29, spread over ranks 0-7 | warm-up 4,494-4,571 s; plateaus released only by the timeout (second-hand) |
| P4D4 C128 (v0.5.19) | past saturation | decode stopped completing; "Decode handshake failed" incl. /health | wedge, cause not established, single occurrence |

All rows are single runs except the llr37 triple (simulated acceptance 2.99 at MTP K3 for the llr runs).
Prefill-side cause of the timeouts is unmeasured (correlation only). Ops rules: restart prefill, decode and router
together (decode-only restart: 10.6 % "no content" errors, ours; ~3 % transfer failures from stale prefill->decode
sessions, teammate, hypothesis not code-verified); smoke-test transfers after any restart (192 x 8k requests,
all P x D pairs); a same-rail "transport retry counter exceeded" 2 s after a peer rank aborted was an effect, so
check the peer's process and GPU state before blaming the fabric; Infera PR #173 adds a PD startup barrier with a
real KV probe and `SGLANG_ENABLE_FAILED_SESSION_PROBE=1` (reliability, not performance; its probe covers max(P DP,
D DP) rank pairs, not all P x D). Distinguish bring-up from live traffic: on the same-node v0.5.21 harness a decode
that failed to START was retried alone (up to 3 attempts, live prefill kept) and came up cleanly; the "restart all
legs" rule is for a decode restarted after it has served traffic.

## Mechanism (evidenced)

- Per-request KV bytes do not limit throughput on this fabric: measured NIC load 8.2 % of line rate, 0 retx
  (experiment). Transfer latency at C80 is size-independent and tracks PP iterations (experiment; consensus
  mechanism = inference consistent with the code).
- Each of the big transfer wins removed a serialization or wait at the sender, or a routing fault: one active worker per prefill DP
  (py-spy, `sender-queue-shard`), a pack kernel queued behind compute on the default stream with pageable H2D
  metadata (sub-timers, `dcp-pack-fix`), receive-NIC drops under cross-socket write fan-in (teammate RCA,
  `cross-rank-fix`).
- Same-node HIP transfers ran 2.62 GiB/s per Mooncake call in production (1-4 GiB/s per prefill DP; 4.89 GiB/s
  median per copy on the GPU, clean batches) vs 57-63 GB/s idle at production geometry; cause not
  established (`same-node-hip-ipc`).

## Sources

- Pack-ups: llrepro-atomdyn-tune (2026-10-25) llr7r REPORT §4.1 and kv_transfer_latency_data; llrepro-garblefree-sweep
  (2026-10-28) README and transfer_timeouts; llrepro-c96-bottleneck (2026-10-26) llr24 hist; llrepro-pp4-dpa4
  (2026-10-24) kit worker script and README Notes; v0521-g4tune-xfer (2026-10-20) notes §1 and patches;
  v0521-cap-c44c48 (2026-10-13) research R3 + verify; v0521-1p1d-agentx-c44 (2026-10-12) working process
  R034-R040; samenode-p4d4.agentx-c40 (2026-09-22) notes and analysis; dcp4-pd (2026-10-22) design notes;
  dcpx-xnode-dcp4decode (2026-10-22) notes §3; ppdc-pp4-dcp4 (2026-10-23) config; p8d8.agentx-sweep (2026-09-20);
  agentx-t2sweep-simacc (2026-09-20) C128 hang summary; patch-inventory (2026-10-27) INDEX and PR_STATUS.
- Teammate notes (second-hand): 2p1d-v0522 README (MR size RCA), second-cluster 2p1d-v0521 RESULT (dma-buf),
  3p1d-tp4-tp8-v0521 STATUS/REPRODUCE (stale sessions), p8d8 tracing analysis (stage semantics, PR #173),
  InferenceX publish plan §5.2 (Mooncake image history).
- Debug ledger and optimization ledger (2026-10-19 .. 2026-10-28); ATOM/Dynamo comparison analysis (2026-10-23).
- Child handoffs listed in "Tree position".
