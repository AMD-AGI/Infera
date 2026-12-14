# GLM-5.2 case study: the 20.7k -> 48.2k climb

## Purpose

This is the overview of the worked example behind the whole knowledge tree: six weeks (2026-09-18 .. 2026-10-28) of
raising GLM-5.2-MXFP4 (MoE + MLA + DSA sparse attention + NextN MTP draft) PD-disaggregated throughput on MI355X for the
InferenceX AgentX agentic-coding replay, from **20,711 tok/s/chip at C40** (cross-node P4D4, SGLang v0.5.19, 09-18) to
**48,204 tok/s/chip at C104, mean of 3 runs** (4+4 cross-node PP4 prefill + DPA4 decode, SGLang v0.5.22-based image,
10-27..28). Every score in this branch uses **simulated MTP acceptance** (3.61 at K5, 2.99 at K3); the 48.2k stack as
run is **not output-correct** under real acceptance (see Watch out).

Transferability: **[specific]**. The numbers, knobs and the order of the phases belong to GLM-5.2 on this hardware, this
engine and this benchmark. Use the branch as (a) a worked example of the method in `tuning-flow`, (b) a differential
reference ("what did the GLM-5.2 campaign measure at this stage?"), and (c) a list of priors (what helped, what did
not, what was never isolated). Do not carry the deltas over as expected gains.

Takeaway for a new model (inference from this one campaign, labelled as such): the large steps came from **removing
system bottlenecks in order, each followed by a concurrency re-sweep** — prefill KV capacity, then the KV transfer path
and placement, then prefill parallelism (PP4 x TP1), then decode routing (R2), then decode-step kernels and MTP depth —
and from **reproducing the strongest available recipe before building on it**. Knob sweeps inside one shape mostly
landed inside the ~1 % noise band. Many steps were bundled (several variables per round), so the per-lever
attribution in this branch is partial; the component nodes and the children say which steps were isolated.

## Tree position

- Parent handoff: `root` (PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on MI355X,
  SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip)).
- Child handoffs (in time order):
  - `case-v0519-start` — Phase 1 (09-18..09-23): v0.5.19 starting point, garble root cause, first sweeps.
  - `case-v0521-samenode` — Phase 2 (10-09..10-19): v0.5.21 same-node capacity push to 23.8k.
  - `case-crossnode-g3x1` — Phase 3 (10-19..10-22): transfer instrumentation, index_share MAF fix, cross-node g3x1 25.5k.
  - `case-dcp-decode-leg` — Phase 4 (10-21..10-23): DCP4 decode leg, transfer fixes, PP4 prefill, verdict DPA4.
  - `case-llrepro-48k` — Phase 5 (10-23..10-28): reproduce the 4+4 kit, stack one variable at a time to 48.2k.
  - `case-best-stack-llr37` — Best stack llr37 (48,204 mean of 3 at C104) and its composition.
  - `case-teammate-campaigns` — Parallel teammate campaigns (09-21..10-28, second-hand).
- Sub-items covered inline (section "Sub-items" below): `case-rejected-ledger`, `case-open-items`,
  `case-external-references`, and nested under it `dcp-upstream-landscape`.
- Cross-links (edges from tree.final.json):
  - `illustrates -> tuning-flow` (this branch is the worked example of the ordered flow).
  - `case-external-references`: `ranked-by -> idea-ranking-ledger`.
  - `dcp-upstream-landscape`: `related -> decode-dpa-vs-dcp`.
- The children's own edges point into the component branches: `rail-pinning`, `custom-ar-garble`,
  `concurrency-sweep`, `version-migration`, `prefill-kv-capacity`, `offloaderv2`, `decode-admission-policy`,
  `sender-queue-shard`, `index-share-maf`, `shape-same-vs-cross-node`, `decode-dpa-vs-dcp`, `dcp-pack-fix`,
  `allocator-empty-cache`, `prefill-pp4-tp1`, `shape-4plus4-pp4-dpa4`, `kf-decode-overlay`, `mtp-depth`,
  `best-stack-garble`, `gap-analysis-vs-reference`, `cross-rank-fix`, `router-r2-decode-demand`,
  `hicache-evict-headroom`.

## How to run

This node is not a single lever; "running" it means using the case as a reference while tuning a new model.
`items/command` holds the reads that make a new campaign comparable with this one (score + qps + ISL + TTFT/TPOT from
the AgentX JSON, the stage counters, the concurrency re-sweep loop, the ledger row format, the correctness gate).

Procedure (the order the GLM-5.2 campaign converged on; see `tuning-flow` for the general version). Treat it as
guidance, not a checklist: the kind check is a minimum bar, and polishing trivia (ledger formatting, extra keys) is
wasted budget. The hard rules are the safety and correctness ones (simulated acceptance is not correctness; gate
real-acceptance output before claiming a result).

0. **Analyse before a costly run** (see Open directions): read the knob's code path, search upstream issues / PRs,
   and read the existing stage counters and traces; run a GPU experiment when it can discriminate between named
   hypotheses, and keep some budget for exploratory structural experiments.
1. **Fix the measurement first** (Phase 2 lesson): one fresh deployment per point or a warm-stack protocol, the same
   window (3600 s), warm-up, caps and graph sizes as the reference; know the noise band (here about +-0.9 % at C80,
   +-1 % at C104 on the 4+4 stack; about -3.6 / +2.5 % on the same-node band in Phase 3). Read qps and mean ISL with
   every score: the closed-loop mix drifts > 3 % between runs.
2. **Get a correct baseline** (Phase 1): pin GPU -> NIC rails on both legs, bisect garble with real acceptance
   (MTP on/off, then custom all-reduce on/off) before the first throughput number.
3. **Reproduce the strongest recipe you can obtain whole** before stacking (Phase 5: the teammate's 4+4 kit, 37,392
   vs 37,310). Use it as the differential reference for stage-by-stage gap analysis (`gap-analysis-vs-reference`).
4. **Locate the binding stage** with stage counters (prefill queue, KV transfer p50/p90, decode running/KV
   usage/prealloc-wait, GPU busy on both legs), not the score alone (`bottleneck-localization`).
5. **Pick the child / component that matches the limiter** (decision guide below), change one variable per run against
   a named reference, record it in one ledger. When about three consecutive kept-or-neutral one-knob changes each gain
   less than ~2x the noise band (here < ~2 %: llr29 / llr32 / llr33), and every ~5 scored runs regardless, step back to step 4 and consider a structural change (shape, P:D ratio, decode layout, prefill parallelism, CPU KV
   tier, decode prefix reuse) rather than another knob.
6. **Re-sweep concurrency after every change of shape, step time or KV capacity**: the peak moved
   C40 -> C48 -> C52/C56 -> C72 (DCP) / C80 -> C88 -> C96 -> C104 over the campaign.
7. **Gate correctness with real acceptance** after any kept change to communication, scheduling depth or
   synchronization, with prompts longer than one prefill chunk (`correctness-gates`).

Decision rule used in Phase 5 (and recommended): keep when the gain exceeds the measured spread and qps / TTFT / TPOT
move the same way; "neutral" inside the spread; "rejected" worse beyond it; crashed / dead-engine runs are "void" and
not averaged; replicate the final stack.

### Decision guide: which child applies when

| situation on a new model | read | what it gives | measured effect on GLM-5.2 |
|---|---|---|---|
| First bring-up of PD on new nodes / new engine; transfer fails or output garbles | `case-v0519-start` | rail pinning, garble bisect, first knee | C40 20,711 (simulated, custom AR on); custom AR off: 8/8 coherent (R03-R07); custom AR off vs on: +0.65 % at C40, -4.2 % at C56 (t2f vs t2e); throughput collapsed past the knee (C72 -55.7 %, C96 -84.7 %) |
| Migrating engine version; prefill KV capacity binds | `case-v0521-samenode` | warm-stack protocol, capacity probe, mem fraction, weight offload | e2g A2 22,114 (C40) -> ofg4b A2 23,771 (C48), +7.5 %; synthetic expert-truncation probe: prefill KV +50.8 % gave +16.1 % (upper bound, not a faithful config) |
| KV transfer stage dominates; same-node vs cross-node choice | `case-crossnode-g3x1` | per-call transfer instrumentation, placement, index_share MAF fix | same-node band mean 21,289 -> cross-node g3x1 25,524 / 25,376 (C56), +19.9 % vs band |
| Considering decode context parallel (DCP) or PP prefill | `case-dcp-decode-leg` | change-one-leg method, DCP transfer fixes, DPA control | DCP4 decode 19,691 -> 25,197 after fixes, still -4.3 % vs DPA4 26,321; PP4 prefill: DCP 31,128 (C72), DPA4 34,288 (C80) |
| A stronger external or teammate recipe exists | `case-llrepro-48k` | reproduce-then-stack, per-run limiter reads | 37,392 -> 48,204 (+28.9 %), largest steps: kernel overlay +8.0 %, K3 +4.8 %, pp-async 1 +2.5 % |
| You want the final recipe as a starting point | `case-best-stack-llr37` | full launch lines, composition, compliance tags | 48,204 mean of 3 (48,713 / 48,103 / 47,795) at C104; not output-correct as run |
| Router, frontend CPU, prefill cache policy, cross-rank transfer | `case-teammate-campaigns` | second-hand campaigns the final stack inherited | tokenizer workers +13.6 %, SPF +15.4 %, write_back +19.3 %, 4+4 C80 37,310, chunk-wait fix restores correctness at 48,360 (all second-hand) |

## Result

Evidence class: experiment (own runs) unless marked second-hand; all scores = InferenceX AgentX total tok/s per GPU
over all P+D GPUs (cached input included), simulated acceptance, no correctness claim. Single runs unless a replicate
is listed. Run ids are labels: `e2g`, `q1`, `pf90`, `ofg4b` = Phase 2 rounds; `g3x1` = cross-node G3 offload round;
`dcpxN` / `dpax1` / `ppdcN` / `ppda1` = Phase 4 DCP / DPA / PP4+DCP / PP4+DPA rounds; `llrN` = Phase 5 runs;
A1 / A2 = first / second benchmark on one stack.

### Headline results of the children

| child | dates | shape | reference | value | delta | conc | status | evidence |
|---|---|---|---|---|---|---|---|---|
| `case-v0519-start` | 09-18..09-23 | cross-node 1P1D P4D4, TP4/DP4 both legs, v0.5.19 | - | 20,711 (start); same-node triton + index_share 21,032 | +6.2 % (21,032 vs cross-node t2f 19,799; 3 variables bundled) | C40 | info | mixed |
| `case-v0521-samenode` | 10-09..10-19 | same-node 1P1D P4D4, HIP IPC transfer, v0.5.21 | e2g A2 22,114 (C40) | ofg4b A2 23,771 | +7.5 % (n=1, other node) | C48 | kept | mixed |
| `case-crossnode-g3x1` | 10-19..10-22 | cross-node P4D4, RDMA rail i <-> i, OffloaderV2 G3 | same-node band mean 21,289 | 25,524 (A1) / 25,376 (A2) | +19.9 % (A1 vs band) | C56 | kept | mixed |
| `case-dcp-decode-leg` | 10-21..10-23 | decode DCP4 vs DPA4; then PP4 x TP1 prefill | ppda1 34,288 (PP4 + DPA4, C80) | ppdc4 31,076 (PP4 + DCP4, C80); DCP best ppdc2 31,128 (C72) | -9.4 % (bundle: decode mem, graph max, empty_cache also differed) | C80 | rejected (DCP); PP4 kept | experiment |
| `case-llrepro-48k` | 10-23..10-28 | 4+4: PP4 x TP1 prefill + TP4/DPA4 decode | llr1 37,392 (C80, K5) | 48,204 mean of 3 (C104, K3) | +28.9 % | C104 | info | mixed |
| `case-best-stack-llr37` | 10-27..10-28 | same 4+4 | C96 mean 47,897 | 48,204 (mean of 3); best single llr51 48,806 unreplicated | +0.6 % | C104 | kept (not output-correct) | mixed |
| `case-teammate-campaigns` | 09-21..10-28 | various (P8D8, 3P1D, 2P1D, 4+4) | 2P1D C176 35,637 (16 GPUs) | 4+4 C80 37,310 (8 GPUs) | +4.7 % (shape, PP4, prefill MTP changed together) | C80 | info | second-hand |

### Timeline (anchor numbers as recorded)

| date | label | what changed (bundled unless stated) | conc | score | note |
|---|---|---|---|---|---|
| 09-18 | C40 start | cross-node P4D4, TP4/DP4 both legs, v0.5.19, decode custom AR on, HiCache 1.5 | C40 | 20,711 | custom AR later shown to garble MTP |
| 09-18 | T1 | first real-acceptance run, different config | C40 | 12,157 | not comparable; must not be chained |
| 09-23 | same-node | triton DSA + IndexShare on + HiCache, same-node | C40 | 21,032 | three variables at once |
| 10-11 | e2g A2 | v0.5.21 target config, warm-stack protocol | C40 | 22,114 | A1 fresh 19,640 (-11.2 %) |
| 10-12 | q1 A3 | decode max_running 96 + prefill mem 0.88 | C48 | 22,306 | |
| 10-14 | pf90 A2 | prefill mem 0.90 | C48 | 23,127 | |
| 10-15 | ofg4b A2 | prefill OffloaderV2 G4K1 | C48 | 23,771 | same-node best, n=1 |
| 10-21 | idxf1a/b/c | new rule set (GTT HiCache 260 GB, index_share + idlefix, custom AR, tok/detok 4/4), same-node | C56 | band mean 21,289 | spread -3.6 / +2.5 % |
| 10-21 | g4x1 / g4x2 | cross-node RDMA rail i <-> i + OffloaderV2 G4 | C56 | 24,362-24,976 | A1/A2 of two bring-ups |
| 10-21 | g3x1 | cross-node RDMA rail i <-> i + OffloaderV2 G3 + is_shuffled | C56 | 25,524 / 25,376 | |
| 10-22 | dcpx6 -> dcpx11 | decode only -> DCP4; transfer shard, pack fix, graph trim | C56 | 19,691 -> 25,197 | KV transfer p50 21.29 s (dcpx6) -> 0.93 s (dcpx10) |
| 10-22 | dpax1 | DPA4 control on the same v0.5.22 stack | C56 | 26,321 | DCP4 -4.3 % |
| 10-23 | ppdc1 / ppdc2 | PP4 x TP1 prefill + SPF + write_back + no OffloaderV2 + decode empty_cache (7 changes) + DCP4 | C56 / C72 | 27,426 / 31,128 | |
| 10-23 | ppda1 | PP4 prefill + DPA4 decode | C80 | 34,288 | |
| 10-23 | ppda3 | + router R2 (`--decode-input-demand`) | C80 | 36,543 | |
| 10-23 | ppda2 | ppda1 + decode kernel overlay (without R2) | C80 | 40,780 | not the llr path; see `shape-4plus4-pp4-dpa4` |
| 10-23 | llr1 | teammate 4+4 kit reproduced on our nodes | C80 | 37,392 | teammate 37,310 (second-hand) |
| 10-23..24 | llr3 -> llr7 | index_share, kernel overlay, custom AR, TOPK_V2=false | C80 | 37,743 -> 41,679 | |
| 10-24..25 | llr11 / llr21 | pp-async depth 1, PP comm overlap | C80 | 42,506 / mean 43,399 | both later implicated in the garble |
| 10-26 | llr24 | concurrency | C96 | 44,432 | |
| 10-26..27 | llr27 -> llr35 | MTP K3, FP8 draft, GEMM retune, decode mem 0.95 | C96 | 46,565 -> mean 47,897 | |
| 10-27..28 | llr37 / r / r2 | concurrency | C104 | 48,713 / 48,103 / 47,795, mean 48,204 | best stack |
| 10-28 | llr51 | decode mem 0.96 | C104 | 48,806 | unreplicated |

### Where the gain came from (spans between anchors; deltas computed from the two numbers)

| span | from | to | delta | what is bundled in the span |
|---|---|---|---|---|
| Phase 1 -> 2 (same-node) | 21,032 (09-23, C40) | 23,771 (10-15, C48) | +13.0 % | engine v0.5.19 -> v0.5.21, warm protocol, decode cap, prefill mem 0.90, OffloaderV2 G4, C40 -> C48 |
| Phase 2 -> 3 | 23,771 (same-node C48) | 25,524 (cross-node C56) | +7.4 % | new rule set (which itself measured 21,289 same-node), cross-node RDMA, OffloaderV2 G3, C56 |
| Phase 3 -> 4 | 25,524 (C56) | 34,288 (C80) | +34.3 % | v0.5.22-dev image + DSA-DCP overlay, PP4 x TP1 prefill + SPF + write_back + no OffloaderV2 (the ppdc prefill), DPA4 decode as in dpax1 (no empty_cache patch), C56 -> C80 |
| router R2 | 34,288 | 36,543 | +6.6 % | R2 decode-demand routing (single change, router env only) |
| Phase 5 | 37,392 (kit, C80) | 48,204 (C104 mean) | +28.9 % | one variable per run; see `case-llrepro-48k` |
| whole campaign | 20,711 (09-18, C40) | 48,204 | +132.7 % | everything above; acceptance 3.61 -> 2.99, concurrency, nodes, kit differ |

Noise: +-0.9 % (C80, 3 runs each of two configs) and +-1 % (C104, 3 runs) on the 4+4 stack; -3.6 / +2.5 % on the
Phase 3 same-node band. Steps below these bands are not individually established even when they stay in the stack.

## Environment

- 2 nodes x 8 AMD Instinct MI355X (gfx950, 288 GiB HBM each); 8 rail-isolated RDMA NICs per node (400 Gb/s each,
  RoCEv2). Placements used: same-node 1P1D (GPU0-3 prefill, GPU4-7 decode, KV over HIP IPC / XGMI) and cross-node
  1P1D `<prefill-node> -> <decode-node>` (4 GPUs per leg, KV over Mooncake RDMA). Score denominator 8 GPUs.
- `${IMAGE}` changed per phase: SGLang v0.5.19-based ROCm image + local patches (Phase 1), v0.5.21-based (upstream
  `11b1fb21de`, Phases 2-3), v0.5.22-dev based with the DSA-DCP overlay `93034eba91` (Phase 4), v0.5.22-based rebuilt
  from Infera commit `fdbafb60` (Phase 5, reports `0.5.22.dev20261018+g8dee3f6bdb`). ROCm 7.2. Mooncake `faae8dd4` +
  port of Mooncake PR #4340, later + destination-local-rail and `MC_IB_TIMEOUT` diffs. Infera Rust router + etcd
  v3.5.14.
- Model GLM-5.2-MXFP4 (`${MODEL_DIR}`), FP8 E4M3 KV, triton DSA backends from Phase 1 same-node onward.
- Benchmark: InferenceX `918524ff` AgentX replay (`cc-traces-weka-062126`), 3600 s, 10 warm-up requests per lane.
- Details per phase: each child's `items/env/environment.md`; summary in `items/env/environment.md`.

## Watch out

- **Simulated acceptance is not correctness.** All scores force MTP acceptance (3.61 at K5, 2.99 at K3). The K3 gain
  (+4.8 %) rests on the simulated value. Never chain the first real-acceptance number (12,157) with the simulated
  start (20,711).
- **The 48.2k stack as run garbles under real acceptance** (teammate detection, 10-27, second-hand): prefill
  `SGLANG_PP_COMM_OVERLAP=1` and `--pp-async-batch-depth 1` each break prompts longer than one prefill chunk; decode
  custom all-reduce was first also named. Our "garble-free" runs removed only PP comm overlap and decode custom AR
  (pp-async 1 stayed on, no fix applied, output never correctness-checked) and scored 37,919-44,245, i.e. -8.2 % to
  -21.3 % vs 48,204 (best C88 44,245 = llr48; C104 llr45 / llr45r 42,186 / 37,919 with 14 / 17 transfer timeouts).
  A teammate's PP chunk-wait patch ("v3") restored his gates with all settings kept, 48,360 at C104 on his node pair
  (second-hand). See `best-stack-garble`, `case-llrepro-48k`.
- **Bundled rounds.** Phase 1 same-node (3 variables), the new rule set of Phase 3, ppdc1 (7 changes) and the teammate
  4+4 kit (shape + PP4 + prefill MTP) changed several things at once; the span deltas above are not per-lever numbers.
  Many inherited kit knobs were never isolated on the final shape (SPF, write_back, HiCache size, layer partition,
  tokenizer workers, fused-qk-norm-rope / allreduce-fusion flags).
- **Cross-node vs same-node and node pairs.** Several references are on other nodes or other node pairs (e.g. ofg4b vs
  pf90; the teammate's 48,360 vs our 48,408); placement changed the KV transport itself (HIP IPC same-node vs RDMA).
- **Mix drift.** Closed-loop mean ISL fell as concurrency rose and varied up to 6 % between runs (llr2: score -3.7 %
  while qps +2.4 %). Read qps and ISL with every score.
- **Operating-point dependence.** A setting's value changed with concurrency or MTP depth (PP comm overlap +1.7 % at C80
  vs -14.4 % when removed at C104; decode mem 0.95 aborted at K5 once the kernel overlay + custom AR were in (llr8, HSA
  out of resources) and ran at K3 (llr33, +1.1 %); on the plain kit at K5 it ran (llr2).
- **Publication compliance.** For an InferenceX submission the kernel overlay, FP8 draft, mounted GEMM csvs and engine
  patches of the best stack are not allowed (`case-best-stack-llr37`).
- **External references are not like-for-like** (other engines, GPUs, precision, GPU counts, clients); see the
  external-reference sub-item.
- Open questions at machine release: see `case-open-items` below.

## Open directions

GLM-5.2 numbers here are priors, not rules. Facts are from the evidence; lines marked (inference) are not measured.
- Not tried / not isolated around this node: the 10-28 run plan was never run (llr51r replicate of decode mem 0.96,
  prefill mem 0.91, prefill BF16 GEMM bucketed retune, C4 verify-graph DPA gather/reduce trace, P26 HiCache load time
  per PP stage, fused indexer fused-indexer build B, P17 re-tokenization); inherited kit knobs never isolated on the final shape
  (SPF, write_back, HiCache size, PP layer partition, tokenizer workers, fused-qk-norm-rope / allreduce-fusion); root
  cause of the 1800-s KV-transfer timeouts; seedless eager draft cost; chunk-wait fix checked only on the teammate's
  nodes (second-hand). Not done: decode chunked-prefill 64, GC fix, CPU-tier async loads.
- When the conclusions could flip (inference): the DPA4-over-DCP4 verdict was taken where decode radix was off and KV
  did not bind at C56 (dcpx12); upstream DCP wins are reported where the non-DCP baseline is KV-capacity bound. The
  phase order reflects which stage bound on this model / MI355X / AgentX; K3 rests on simulated acceptance 2.99;
  "most knobs within ~1 %" was measured only on the final decode-kernel-bound shape.
- If knob-tuning stalls (C104 tail llr40-llr52, llr28/31/34/36 all inside or below the band):
  re-diagnose the binding stage (`bottleneck-localization`, `gap-analysis-vs-reference`) and weigh structural options:
  P:D ratio / instance count (`shape-pd-ratio-instances`, `deployment-shape`; the GB300 reference ran 3 x PP4 prefill
  per DEP8 decode), decode layout (`decode-dpa-vs-dcp`), prefill parallelism (`prefill-pp4-tp1`), async CPU KV tier and
  bigger decode pool (`hicache`; Infera PR #209, ATOM recipe analysis, second-hand), decode prefix reuse (`context-resend-decode-radix`).
- Cheap analysis before a costly run on a new model: (1) code: open the knob's reader with LSP/serena (e.g. aiter
  `get_padded_m` before a GEMM retune; the PP chunk-KV send ordering before enabling comm overlap / pp-async; check the
  path is called at all: `TOPK_FORCE_PATH=one` was a no-op); (2) upstream: `gh search prs/issues` (GLM-5.2 examples:
  sglang #43735, #44322, #45205, #42618, #39378; Infera PR #209 (ATOM recipe analysis, second-hand); InferenceX #4045, #4300); (3) traces / logs: stage
  histograms, send/step-boundary timing, decode KV usage, prealloc-wait. Positive: `dcp-pack-fix` (91 % of send time
  in the GPU pack, found before any fix), `index-share-maf` (eager idle draft on stale indexer metadata), PP overlap
  garble bisect (`best-stack-garble`). Negative: withdrawn chunk-65536 "-9.8 %", a vanished smoke +12 %, env vars read
  nowhere, fused indexer 1.36-1.40x op but -1.5 % e2e. Skip the run if the path is a no-op, upstream, or on a
  non-binding stage (inference); run it when named hypotheses predict different stage counters.

## Sub-items

### case-rejected-ledger — Rejected and neutral items ledger

[specific, priors for a new model] Measured not-kept items, so they are not re-tried blindly. One variable vs the
named reference, single runs unless stated; evidence: experiment. Items from earlier phases are in the children.

| item | run | reference | value | delta | status | note |
|---|---|---|---|---|---|---|
| decode radix cache + router session affinity | llr12 | llr11 42,506 | 40,814 | -4.0 % | rejected | DP-rank imbalance (12.5 / 13.0 / 8.3 / 10.4 running) |
| decode graph capture list of 11 sizes (max 96) | llr9c | llr7 41,679 | 37,990 | -8.9 % | rejected | step 50.5 -> 60.1 ms, padding |
| prefill `--pp-async-batch-depth 2` | llr15 | llr14 | 42,411 | -1.5 % | rejected | depth 1 kept (+2.5 %) |
| prefill HiCache io backend direct | llr16 | llr14 | stopped | - | rejected | prefill PP0 0.21 batch/s |
| prefill chunk 8192 -> 4096 | llr17 / llr17b | ~42.5k | void (decode OOM at mem 0.93) / 42,225 at mem 0.92 | - | rejected | |
| prefill chunk 8192 -> 16384 | llr38 | C96 mean 47,897 | 46,862 | -2.2 % | rejected | |
| MLA bmm per-M configs (Infera PR #209 table) | llr28 | llr24 44,432 | 44,847 | +0.9 % | neutral, not carried | inside spread |
| decode per-rank graph cap 64 -> 80 (K3) | llr31 | llr27 46,565 | 46,406 | -0.3 % | neutral | per-rank running p90 18; cap never binds |
| MTP draft MXFP4 instead of FP8 | llr34 | llr32 47,447 | 47,282 | -0.3 % | neutral | FP8 kept |
| decode mem 0.95 -> 0.96 (C96) | llr36 | llr35 47,843 | 47,861 | +0.04 % | neutral | at C104 see llr51 (open) |
| C112 | llr39 | llr37 48,713 | 45,668 | -6.3 % | rejected | decode KV 0.95, prealloc-wait 0.90 |
| C108 | llr43 | C104 mean of 2 48,408 | 47,322 | -2.2 % | rejected | peak C104 |
| decode `--enable-dp-lm-head` | llr40 | 48,408 | 46,898 | -3.1 % | rejected | |
| dp-attention local control broadcast | llr41 | 48,408 | 48,027 | -0.8 % | neutral | |
| overlay fused decode indexer (live, outputs identical 48/48) | llr42 | 48,408 | 47,674 | -1.5 % | not kept | step p50 43.1 vs 42.4 ms |
| INT4 quick reduce (decode) | llr50 | C104 mean 48,204 | 48,010 | -0.4 % | neutral | |
| DP controller blocking poll (busy-poll was 99.9 % CPU) | llr52 | 48,204 | 47,402 | -1.7 % | neutral | CPU polish inside noise once decode-kernel bound |
| decode detokenizer workers 4 | llr4 | llr3 37,743 | 37,601 | -0.4 % | neutral (not kept) | inside the C80 +-0.9 % spread; single run |
| `TOPK_FORCE_PATH=one` | - | - | no-op | - | not applicable | the aiter top_k_per_row path is never called |
| `MC_NUM_QP_PER_EP=1` | - | - | stability only | - | not applicable | links ~8 % busy: transport not the bottleneck |
| router `--breaker-failure-threshold 0` | - | - | not run | - | not applicable | no breaker-open events in llr37 / llr37r router logs |

Earlier-phase rejections (details in the children): runshare decode in-flight KV cap (-3.8 %, -2.2 %),
prefill_complete policy (sign inconsistent, C64 -42.5 %), HiCache write_through_selective (-4.8 %), decode
tokenizer workers 4 on same-node (opposite signs) in `case-v0521-samenode`; sender queue sharding (+7.5 %, not adopted
by user decision) in `case-crossnode-g3x1`; DCP4 decode (-4.3 %, -9.4 %) in `case-dcp-decode-leg`.

Lesson [agnostic]: once the stack is decode-kernel bound, CPU-side polish and small quantised collectives stayed within
noise; coarse graph batch-size lists cost padding; record rejected items with their numbers.

### case-open-items — Open items and next plan at machine release (10-28)

[specific] Machines were released 10-28 06:45Z with this ordered plan (one variable each vs the llr37 stack; none run):

| # | item | why / status |
|---|---|---|
| 1 | llr51r: replicate decode mem 0.96 at C104 | llr51 48,806 (+1.2 %), qps flat, ISL +1.5 %; keep only if >= +1 % again |
| 2 | llr53: prefill mem 0.91 | site file ready |
| 3 | prefill BF16 GEMM bucketed retune | 3,523 untuned shapes with arbitrary chunk M; read aiter `get_padded_m` to tune buckets |
| 4 | C4: DPA gather/reduce in the verify graph (aiter IPC vs RCCL) | needs a trace that sees inside the verify graph |
| 5 | P26: HiCache load time per PP stage | async loads if large (Infera PR #209 (ATOM recipe analysis, second-hand) attributes ~47-52 % of PP stage time to sync loading there, second-hand) |
| 6 | fused indexer kernel fused-indexer build B once in the overlay | the earlier build fused-indexer build A was live but -1.5 % (llr42) |
| 7 | P17: decode re-tokenization (router / protocol change) | +0.5 % on ATOM (second-hand) |

Also open (not on the run plan):
- Root cause of the 1800-s KV-transfer timeouts seen in every run (2-4 with overlap on, up to 21 with it off).
- Teammate prefill work (second-hand, as of 10-28 08:25Z): E4 = eviction-headroom E1 + early-send of cached prefix
  off (`SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=0`) was queued, motivated by a 4-stage trace in which the
  early-send `.cpu()` blocked the next forward launch (89-140 ms each); E2 (no HiCache write fence) was withdrawn after
  measuring it could save only ~13 % of each eviction; a garble of 4 / 200 probe questions under a 300K-token capped pool
  appeared with and without E1 (independent correctness bug, open).
- Triton sparse MLA slow path when a per-layer KV tensor exceeds 2 GiB (+38 % per layer in a microbenchmark,
  teammate, open).
- Open since the v0.5.21 phase: same-node RDMA vs HIP IPC at C56; why same-node HIP transfers ran 2.62 GiB/s per
  Mooncake call (4.89 GiB/s median per copy on the GPU, clean batches) under load; cost of a seedless eager draft; more prefill KV above C56 (these were suggested controls,
  inference, not run).

### case-external-references — External reference recipes (Infera PR #209 (ATOM recipe analysis, second-hand), GB300 Dynamo, cookbook)

[specific, second-hand / official-source] External numbers set the target and a feature checklist; they are not
like-for-like (engine, GPU, precision, GPU count, window, client differ). Ideas imported from them were ranked against
our measured limiter (`ranked-by -> idea-ranking-ledger`); most did not move our score.

| reference | shape | number | evidence | what we took / what happened |
|---|---|---|---|---|
| InferenceX GB300 SGLang + Dynamo (NVFP4) | 3 x PP4 x TP1 prefill + 1 x DEP8 decode (12:8, 20 GPUs) | c216 55,488; c264 63,647 tok/s/GPU; 1xPP4 + DEP8 c56 28,407 | official source | P:D GPU ratio > 1 with several PP prefill workers; c216 -> c264 changed 5 settings at once; teammate estimate (second-hand): ~11 ms per accepted token there vs 21.6 ms on our stack at ~13 running per card |
| same recipe, decode flags | DEP8 decode: 32 running per rank, graph bs 32, `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8`, `--stream-interval 30`, `--skip-tokenizer-init`, decode chunk 64, extra-slots 0; router decode active-request weight 8192 | - | official source | CLIP 8 (llr14) and stream-interval 30 (llr13) were neutral, kept; decode request weight +2.7 % / +6.9 % on teammate shapes (second-hand) |
| InferenceX #4300 (Dynamo + SGLang PP prefill) | prefill TP1 x PP4, `SGLANG_PP_LAYER_PARTITION=20,20,20,18` (LM head + MTP draft on the last stage), chunk 16384 / 8192 | 1P1D DEP8 c56 28,406.5 on 12 GPUs | second-hand | PP4 x TP1 prefill adopted in Phase 4 (+34.3 % span, bundled); sglang #39378 fixed PP + spec for disagg prefill |
| Qwen3.5 GB300 Dynamo PP4 recipes | prefill PP4 TP1, `--pp-async-batch-depth 1`, `PYTHONOPTIMIZE=1` (bypasses a stale PP+spec assert) | 1P PP4 + 1D DEP4 c200 88,801.3 | second-hand | pp-async depth 1 measured +2.5 % (llr11) but needed the chunk-wait fix for correctness |
| ATOM PD (InferenceX #4045), MI355X | single node 4+4: PP4 x TP1 prefill + TP4/DCP4 decode, Mooncake Store CPU tier | c96 42,884 (PR body); CI run 40,837 | official source / second-hand | same-hardware target; our DCP4 decode lost to DPA4 (see `dcp-upstream-landscape`) |
| Infera PR #209 (ATOM recipe analysis, second-hand) | same shape + async CPU-tier loading + larger decode KV pool (decode prefix-hit cliff C85 -> C100) + decode patches, GC fix (+1.9 %), token-id reuse (+0.5 %) | 48.2k at C112 (from 42.5k at C96) | second-hand (author attribution, no ablation) | lesson: push cache cliffs (async tier loads, bigger decode pool); P26 / P17 still open here |
| InferenceX MI355X SGLang agg | TP4 / EP4, no DPA, HiCache 180 GB write_through, `SGLANG_OPT_USE_TOPK_V2=true` | 18,327 at c16 | official source | TOPK_V2=true +8.6 % on a teammate agg run (second-hand); on our kernel-overlay decode `TOPK_V2=false` was +1.8 % (llr7; run note: the overlay top-k path then engages, not separately traced) |
| SGLang cookbook GLM-5.2 MI355X | "mtp-314" AgentX recipe: EAGLE 3/1/4, golden AL 2.99 | no numbers | official source | MTP K3 adopted: +4.8 % (llr27, simulated acceptance) |

How to read InferenceX AgentX numbers: results live in the GitHub Actions artifacts of each sweep run (one JSON per
point); compare on `request_metrics.throughput.per_gpu.total_tput_tps` (input + output per GPU) at the same GPU count,
with interactivity (`latency.intvty`) and the GSM8K eval gate; PR prose and cookbook pages carry commands, not
reproducible scores. Lesson [agnostic]: copy portable policies (prefill MTP, request-count balance, capped decode
batch, CPU-light streaming) and separate them from hardware advantages (NVLink EP all-to-all, NVFP4).

#### dcp-upstream-landscape — Upstream / SOTA DCP references (dated 10-21, second-hand)

[arch:MLA/DSA] Snapshot of 2026-10-21 (PR states change; author-run numbers, not re-measured). Related:
`related -> decode-dpa-vs-dcp`.

| reference | what | numbers (as stated by the authors) |
|---|---|---|
| sglang #43735 (merged 10-13) | DSA DCP for CUDA SM100/103 trtllm only; index-K replicated per rank; MTP draft keeps a replicated KV pool; rejects HiSparse, HiCache, PD, index_kpool > 1 | GLM-5.3 8xB300 AIME gen tok/s: TP8 1140, DCP2 1041, DCP8 838; with MTP 1876 / 1784 (accept 3.51 / 3.62); index-K costs ~17 % memory at DCP4 |
| sglang main on ROCm with `--dcp-size > 1` | crashes in decode graph capture (trtllm default) or garbles with triton (no LSE, unsharded FP8 latent write) | reviewer report on MI355X, not run by us on main |
| sglang #44322 (AMD triton sparse-MLA DCP, open) | adds LSE, sharded FP8 latent write, sharded MTP draft KV | mixed (non-PD) agentic replay TP4 vs TP4+DCP4: c40 5,144 vs 27,087; c48 4,781 vs 13,252 (pool fills, no HiCache); KV capacity 2.83M -> 8.81M |
| sglang #45205 (+HiCache under DCP, open) | L1+L2 HiCache with DCP | c48 18,169 -> 31,935; c40 25,925 -> 29,339 |
| sglang #42618 (sharded index-K, open) | index-K striped like the latent, top-k exchange | KV pool 3,009,408 -> 10,891,520 tokens (3.6x); c48 33,835 |
| NVIDIA GLM-5.2 DCP PRs (open) | #39215 SM120, #45499 GB300, #36990 Hopper, #39768 PP8 prefill -> DCP2+DP4 decode | #39215 C4 462.65 -> 1,981.70 tok/s/GPU where TP8 was KV-bound (prefix hit 26.8 % -> 97.3 %) |
| ATOM DCP (InferenceX #3205 / #4308 / #4045) | aggregated TP4+DCP4 with LMCache; PD PP4 prefill + TP4/DCP4 decode; index-K sharded, owner-only transfer, landing pool, indexer logits budget, late allocation | agg c48 32,870 / 41,670; PD c96 40,837-42,884 |
| Kimi-K3 aiter DCP (merged), vLLM Kimi PD DCP8 (InferenceX #3582) | decode / verify kernel backend choice moves DCP ITL (~96 -> ~38 ms Gluon -> ASM); the vLLM MI355X recipe sets `VLLM_USE_DIRECT_DCP_*=0` to keep DCP collectives on RCCL, which it calls graph-compatible | other model; vLLM c48 10,882 tok/s/GPU on 16 GPUs |
| GLM-5.3-Flash cookbook | removed its DCP4 option | ~10 % below non-DCP at short context / low concurrency |
| InferenceX | no SGLang + DCP + GLM-5.2 result as of 10-21 | #4064 sweep failed (`lse` UnboundLocalError on an old image) |

Code-read comparison (teammate, second-hand): the sglang DCP overlay replicated index-K per rank, used eager full-width
logits, early allocation, no per-round admission limit and over-counted draft KV x4; ATOM shards index-K, sends each
token only to its owner rank and projects before merge. Measured: DCP4 lost to DPA4 on our stack (-4.3 %, -9.4 %;
`case-dcp-decode-leg`, `decode-dpa-vs-dcp`). Inference, not tested: in our PD decode radix is off and dcpx12 showed KV
not binding at C56, so the capacity / prefix-hit win that drives the large upstream DCP numbers had little to act on.

Lessons [agnostic]: map who has a parallelism feature merged, on which backend / GPU, with which public numbers, before
porting it; "supports DCP for model X" may mean one backend on one GPU family; the biggest DCP wins are reported where
the non-DCP baseline is KV-capacity bound, and DCP is slower when there is no capacity pressure; a DCP path missing the
LSE or the sharded write produces fluent garbage, so gate with a short math prompt and multi-length passkey first.

## Cross-cutting lessons

1. **Order of bottleneck removal** (inference from this campaign's timeline): prefill KV capacity (Phase 2) -> KV
   transfer path and placement (Phase 3) -> prefill parallelism and balance (PP4 x TP1, Phase 4) -> decode routing
   (R2, +6.6 %) -> decode-step kernels (+8.0 %) -> MTP depth (+4.8 %); each step followed by a concurrency re-sweep.
2. **Reproduce the strongest recipe first.** The teammate kit (37,310) was 8.8 % above our own PP4 + DPA4 stack
   (34,288); stage-by-stage gap analysis found equal TPOT, prefill and transfer and put the extra TTFT in decode pre-allocation
   wait; R2 closed most of it (36,543, -2.1 % vs the kit, images differ); the kit was then reproduced whole (37,392)
   and used as the base.
3. **Shape before knobs.** Cross-node placement (+19.9 % vs band), PP4 prefill (+34.3 % span, bundled) and the kit
   (4+4) carried the largest moves; most single serving knobs on a fixed shape were within ~1 %.
4. **Change one leg at a time and keep a control.** DCP4 looked competitive only until DPA4 was rerun on the identical
   new stack (-4.3 %, later -9.4 % with PP4 prefill).
5. **Concurrency is a first-class knob whose peak moves** (C40 -> C104 over the campaign); C112 was -6.3 % past it.
6. **Measure noise and replicate.** The best single run was 1.1 % above the 3-run mean; llr51 (+1.2 %) is unreplicated.
7. **Correctness gates must follow performance changes that reorder CPU/GPU work** (async depth, comm overlap, custom
   AR): pp-async 1 (10-24) and PP comm overlap (10-25) stayed in the stack until real-acceptance probes found garbling
   on 10-27; the teammate's diagnosis (second-hand) is that a non-final PP chunk's KV was handed to the transfer before
   its stage finished computing it.
8. **Keep one ledger** (tried / not tried / todo, run id, reference, counters) and an isolated-vs-carried list per knob;
   the inherited, never-isolated knobs are the first A/B candidates on a new model.

## Sources

- Optimization ledger (OPT_LEDGER) sections A, B, C, F (10-28); priority plan (PLAN.priority, 10-24).
- v0.5.21 debug ledger (poll log) entries 10-13 .. 10-28; weekly report 10-19..10-26, "Main results" / "Next week".
- Project status notes 10-27 / 10-28 (backed-up CLAUDE.md, "Status 10-27 07:20Z", "Status 10-28 07:00Z").
- Pack-up v0521-baseline-xnode-g3g4 handoff (tune.p4p4), section 5 "Suggested next steps".
- Pack-up patch-inventory (10-27), config_findings.
- Pack-up dcp4-pd (10-22) spec/research notes: sglang DCP code read, AMD DCP PRs, cookbook, InferenceX GLM-5.2 DCP,
  InferenceX Dynamo PP, PR sweep delta, critic.
- Pack-up atom-dynamo-vs-sglang analysis (10-23), REPORT section 3 and the InferenceX SGLang + Dynamo note.
- Teammate notes (second-hand): GB300 / ATOM PD analysis (10-21), Infera PR #209 (ATOM recipe analysis, second-hand) analysis (10-23), DCP4 improvement code
  read (10-23), MI355X agg TP4 DPA note (10-15), prefill optimization log (10-27..28).
- Child handoffs of this branch (README and summary.json of each).
