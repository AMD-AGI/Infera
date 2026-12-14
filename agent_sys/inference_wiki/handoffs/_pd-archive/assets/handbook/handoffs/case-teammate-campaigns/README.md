# Parallel teammate campaigns (09-21..10-28, second-hand)

## Purpose

This node records the tuning campaigns a teammate ran in parallel with ours on the same model (GLM-5.2-MXFP4), the
same benchmark (AgentX agentic-coding replay, closed loop) and the same hardware class (MI355X, SGLang + Mooncake RDMA PD).
Our final 48.2k tok/s/chip stack (llr37 = the best stack run, mean of 3 runs 48,204) was built on the teammate's
4+4 kit, so most of its router, scheduling, cache and transport settings come from these campaigns. Each item here was
measured by the teammate; for us it is **second-hand** evidence (we read their reports and, for a few items,
reproduced the end result).

- **Transferability:** [specific, second-hand]. The numbers are GLM-5.2 / MI355X / simulated-acceptance numbers and
  are not portable. The *order of discovery* and the *lessons* are portable; the levers themselves have their own
  component nodes (see Tree position), which carry the agnostic version.
- **What it covers:** nine campaign phases, 09-21 to 10-28: cross-rank transfer RCA; measurement alignment; router and
  cache campaign on P8D8; P8D4 with token-demand decode routing; 3P1D on v0.5.21 (frontend CPU); 2P1D on a second
  cluster (write_back, shortest-prefill-first, prefill MTP); aggregated (non-PD) single instance; v0.5.22 shapes
  (PP4 prefill, 4+4); and the late prefill-optimization work on our best stack (PP chunk-KV race, eviction headroom).

**Takeaway for a new model (one paragraph).** A second engineer running independent campaigns on the same workload
found most of the large wins we later stacked: make cross-rank KV transfer lossless first (it unlocks every
affinity-off shape); then fix the router's lifecycle accounting and pin sessions to prefill ranks; then look at the
CPU frontend (one Python tokenizer process capped a 20-GPU deployment, +13.6 % with 4 workers); then the prefill
cache policy (write_back +19.3 %) and the prefill queue order (shortest-prefill-first +15.4 %); then the shape
(PP4 prefill and a 4+4 per-node shape: 37,310 tok/s/GPU on 8 GPUs beat 35,637 on 16 GPUs; shape, PP4 and prefill MTP
changed together in that comparison). Three of their findings were
correctness root causes that silently inflated or broke performance numbers (prefill without the draft layer;
graph-captured custom all-reduce; a PP chunk-KV race). Reproduce the strongest parallel result first, then gap-analyze
against it: our own climb to 48.2k started by reproducing the teammate's 4+4 C80 point (our llr1 37,392 vs
their 37,310).

## Tree position

- **Parent handoff:** `glm52-case-study`, "GLM-5.2 case study: the 20.7k -> 48.2k climb".
- **Child handoffs:** none (leaf).
- **Sub-items covered inline (no separate node):** the nine campaign phases T1-T9 below (section "Sub-items"), the
  extra items T10, and the table "What our final stack inherited".
- **Cross-links (edges in tree.final.json):**
  - `exercised -> cross-rank-fix`
  - `exercised -> router-r2-decode-demand`
  - `exercised -> hicache-evict-headroom`
- **Related component nodes (not edges; each holds the agnostic write-up of one lever measured here):**
  `router-r1-guard-release`, `router-prefill-session-affinity`, `router-rejected-scores`, `router-dp-rank-affinity`,
  `dsa-backend-choice`, `decode-frontend-cpu`, `hicache-write-policy`, `prefill-spf`, `prefill-chunk-size`,
  `prefill-mtp-seed`, `prefill-pp4-tp1`, `pp-async-batch-depth`, `pp-comm-overlap`, `shape-4plus4-pp4-dpa4`,
  `shape-pd-ratio-instances`, `shape-pd-vs-aggregated`, `prefill-delayer-agg`, `prefill-complete-policy`,
  `spec-cache-interactions`, `context-resend-decode-radix`, `custom-ar-garble`, `best-stack-garble`,
  `topk-v2-gating`, `sparse-mla-2gib`, `decode-mem-fraction`, `saturation-signatures`, `measurement-discipline`,
  `gap-analysis-vs-reference`.

## How to run

This is a case node: "running" it means using a parallel campaign as a source of levers and as a differential
reference. `items/command` shows the inherited recipe (router, prefill, decode flags and env, in placeholder form) and
the teammate's diagnostic checks.

**Procedure (how we used the teammate's work; a suggested order for a new model, adapt freely).**
0. **Analyze before spending GPU hours.** For each candidate lever, do the cheap analysis listed in "Open
   directions" (code path, upstream issues/PRs, the trace or metric that shows whether its bottleneck binds in your
   stack). Run an experiment when it can tell named hypotheses apart; skip it when the analysis already shows the
   lever's bottleneck is not binding.
1. **Collect the parallel campaigns.** Useful fields per item: shape, GPU count, concurrency, reference run, value,
   delta, node pair, image, replicate count, and whether the A/B was same-node and same engine process. Mark it
   second-hand. Record what you have; missing fields are fine.
2. **Reproduce the strongest parallel point** with their kit, as closely as practical, before mixing anything in (we
   reproduced 4+4 C80: our llr1 37,392 vs their 37,310). A reproduction within ~1 % validates both harnesses.
3. **Gap-analyze stage by stage** against the reproduced point (TTFT split by stage, decode step at matched load,
   prefill queue, cache hit vs theory), not by score alone. See `gap-analysis-vs-reference`.
4. **Import levers one at a time** onto the reproduced stack, each with its own A/B; re-sweep concurrency after any
   lever that moves the binding stage (`concurrency-sweep`). If several consecutive one-knob imports land inside the
   noise band, step back to the structural options in "Open directions" instead of continuing down the list.
5. **Re-check their correctness root causes on your stack** (prefill carries the draft flags; custom all-reduce
   under graph capture; PP chunk-KV ordering) with real acceptance and long prompts before trusting any number.
   This one is a correctness safeguard, not trivia.

**Decision guidance.** A second-hand lever is most likely to pay when (a) the bottleneck it relieved in their run is
the one binding in yours (read the stage histograms), and (b) it survives a same-node A/B on your stack. Treat
second-hand deltas from cross-node or node-changed pairs as direction only. These are a minimum bar; time spent
polishing bookkeeping beyond it is better spent on analysis or exploration.

## Result

All values are AgentX total tok/s per GPU (input incl. cache hits + output, divided by all P+D GPUs) unless the metric
column says otherwise; "out" = output tok/s/GPU; "node tok/s" = whole-deployment tok/s. All runs use MTP EAGLE
with simulated acceptance (3.61 unless stated), which is **not** output correctness. All rows are second-hand
(teammate measurements) except the two rows marked "ours". Nearly every row is a single run (n=1); the teammate
measured window-to-window swings of 22k-37k per 5 min in one aggregated run and about -3.5 % between two nodes with
an identical configuration (33,098 vs 31,931, aggregated C48); our own same-node replicates spread +-0.8-1.6 % (C80)
and about +-1 % (C104). Run labels are the teammate's (A0, G0, B1-B4, RB, a1-wb, a1-spf, a5-pmtp, t5b, a3-a7d, b0r-b2, E1, HC500)
or ours (llr = our llrepro series on the teammate's kit).

Shape legend: P8D8 = one 8-GPU TP8/DP8-attention prefill + one 8-GPU TP8/DP8 decode (16 GPUs); P8D4 = decode TP4/DP4
(12 GPUs); 3P1D = three TP4/DP4 prefills + one TP8/DP8 decode (20 GPUs); 2P1D = two TP4/DP4 (or PP4) prefills + one
TP8/DP8 decode (16 GPUs); 4+8 = one prefill (4 GPUs) + one TP8/DP8 decode (12 GPUs); 4+4 = PP4xTP1 prefill + TP4/DP4
decode (8 GPUs); agg = one aggregated (non-PD) TP4/DP4-attention instance (4 GPUs).

### Headline rows (the items our stack inherited)

| item | shape / conc | reference | value | delta | date | status | evidence |
|---|---|---|---|---|---|---|---|
| Mooncake cross-rank fix (dest-local rail + dest-pinned HCA + MC_IB_TIMEOUT=18) | P8D8 C80, 1200 s | 256,452 node tok/s, 51 transfer failures | 270,759, 0 failures | +5.6 % | 10-06 | kept | experiment (2nd-hand) |
| R1 prefill guard release at completion | P8D8 C80 | 20,166.30 (A0) | 21,264.18 (G0) | +5.44 % | 09-23 | kept | experiment (2nd-hand) |
| Prefill session affinity | 3P1D C144 | 19,308 | 21,639 | +12.1 % | 10-13 | kept | experiment (2nd-hand) |
| R2 decode input demand | P8D4 C80 | 21,081 | 23,051 | +9.3 % (node changed) | 10-10 | kept | experiment (2nd-hand) |
| DSA backend TileLang -> Triton (P and D) | P8D8 C80 | 21,480.65 (RB) | 22,755.73 (B4) | +5.94 % | 09-28 | kept | experiment (2nd-hand) |
| Decode `--tokenizer-worker-num 4` | 3P1D C144 | 22,238 | 25,269 | +13.6 % | 10-14 | kept | experiment (2nd-hand) |
| Prefill HiCache write_back | 2P1D C176 | 25,695 (a1-wt2) | 30,659 (a1-wb) | +19.3 % | 10-20 | kept | experiment (2nd-hand) |
| Prefill shortest-prefill-first | 2P1D C176 | 30,659 | 35,377 (a1-spf) | +15.4 % | 10-20 | kept | experiment (2nd-hand) |
| Prefill carries the EAGLE flags (prefill MTP) | 2P1D C176 | 33,793 (cold decode) | 34,582 (a5-pmtp) | +2.3 % (-0.8 % vs warm 34,862) | 10-21 | fixed | experiment (2nd-hand) |
| 4+4 shape (PP4 prefill + DPA4 decode) | 4+4 C80 (8 GPUs) | 35,637 (2P1D C176, 16 GPUs, prefill without MTP) | 37,310 | +4.7 % per GPU (shape + PP4 + prefill MTP together) | 10-22 | kept | experiment (2nd-hand) |
| Our reproduction of the 4+4 point (ours) | 4+4 C80 | 37,310 (teammate) | 37,392 (llr1) | +0.2 % | 10-24 | info | experiment |
| PP chunk-KV wait patch v3 on our stack | 4+4 C104 | 48,408 (our llr37 two-run mean 48,713 / 48,103, our node pair) | 48,360 (llr37 + v3, teammate's node pair) | -0.1 % (node pair differs) | 10-27 | fixed | experiment (2nd-hand) |
| E1 eviction headroom 512K tokens | 4+4 C104 | 48,360 | 49,807 / 49,631 | +3.0 / +2.6 % (mean +2.8 %) | 10-28 | kept (teammate) | experiment (2nd-hand) |

Per-phase tables with every measured row are in the Sub-items section and in `items/result/runs.md`.

## Environment

- Hardware: AMD MI355X (gfx950, 288 GiB HBM), 8 GPUs per node, 8 RDMA NIC rails per node (400 Gb/s each,
  rail-isolated), two clusters (`<cluster-A>` = ours, `<cluster-B>` = a second cluster the teammate also used).
  Node pairs changed between many rows; see "Watch out".
- Software (as written in the sources): SGLang 0.5.19.dev20260916/20260917 nightlies (T1-T4), v0.5.21 (T5-T7),
  v0.5.22 (T7-T9); Mooncake upstream faae8dd4 + three local RDMA patches (upstreamed as Infera PR #187); Infera Rust
  router (R1 = Infera PR #185, session affinity = PR #186 then #188, R2 = PR #188, decode request weight = branch,
  unmerged, later PR #213); InferenceX 918524ff AgentX replay, 3600 s scored window, 10 warm-up requests per lane.
- Images: `${IMAGE}` = an SGLang ROCm image (v0.5.19 / v0.5.21 / v0.5.22-based) + local patches; tags are not given.
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`): MoE, DSA sparse attention (MLA + indexer), one NextN MTP draft layer;
  KV FP8 E4M3, page 64.
- Details: `items/env/environment.md`.

## Watch out

1. **Second-hand, mostly n=1.** Every row except two is the teammate's single run. Many pairs changed the node, the
   cluster, the image or the concurrency together with the lever (flagged per row). Do not multiply the deltas into
   a "total from the teammate"; the phases have different baselines.
2. **Simulated acceptance is not correctness.** All scores use `SGLANG_SIMULATE_ACC_LEN` (3.61, or 2.99 for K3).
   Three numbers were later found to be inflated or broken by correctness bugs: 35,377 (a1-spf) relied on the decode
   draft layer reading uninitialised KV (prefill without MTP); the aggregated custom all-reduce garble; and our
   llr35/llr37 stack garbled long prompts under real acceptance until the PP chunk-wait patch.
3. **Measurement alignment changes results by > 20 %.** Profiling duration and warm-up alone moved one run +21.47 %
   (16,891 -> 20,517). Only compare runs with identical duration, warm-up, caps and graph sizes.
4. **Cross-node A/Bs lie.** The prefill-delayer piggyback looked +6.6 % across nodes and was -1.9 % / +2.7 % on the
   same node. Repeat on the same node pair.
5. **A lever's value depends on what binds.** R2 was -1.01 % (out) at P8D8 (decode KV slack) and +9.3 % at P8D4
   (decode KV bound); R1 was +5.44 % when prefill-bound and noise at a near-saturated decode; decode mem 0.92 was
   -0.9 % at C176 and only paid at C192.
6. **Silent downgrades.** SGLang's PD hook (v0.5.19/v0.5.21) rejects the decode radix cache under any speculative algorithm, so an MTP
   decode silently ran without it; a launch with no error can be a downgraded configuration. Check the live
   server_args.
7. **Our stack differs from the teammate's kit in places:** our decode runs custom all-reduce ON (teammate: off on
   both legs; their later PD decode check: correct, +0.2 %), decode `SGLANG_OPT_USE_TOPK_V2=false` with the kernel
   overlay, MTP K3 and a draft in FP8. E1 eviction headroom and the v3 patch post-date llr37 and are not in it.
8. **Open:** ~20 residual RC ACK timeouts per 1200 s at C80 after the cross-rank fix (no loss, no errors; cause not
   established); 4 garbled answers in 200 probes under a 300K-token capped prefill pool, with and without E1
   (independent bug, open); Triton sparse MLA slow path above 2 GiB (+38 % per layer, open).
9. Full trap list: `items/watchout`.

## Open directions

GLM-5.2 results here are priors, not rules. Labels: [ev] = from the teammate's evidence, [inf] = our inference.
- **Not tried / not isolated.** R3 tiered cache routing ran in shadow only (0/1139 decisions changed, no perf run);
  decode radix under MTP was +3.0 % in one run and never adopted (sglang #40857 was still open at the time of the
  teammate run; it merged to main 2026-10-14 and allows EAGLE/EAGLE3 with decode radix on later bases, see
  `context-resend-decode-radix`; Infera PR #184 draft); decode request weight is an unmerged branch (later PR #213); non-expert FP8 weights are analysis only; the
  residual ACK timeouts, the capped-pool garble and the Triton > 2 GiB path are open. Confounded: 4+4 vs 2P1D
  (shape + PP4 + prefill MTP together), P8D4 + R2 (node changed) [ev].
- **When the conclusion could flip.** R2 paid only where decode KV bound (P8D4 +9.3 %, P8D8 -1.01 %); tokenizer
  workers do not apply when a Rust frontend detokenizes (skip-tokenizer-init); write_back and SPF were measured on
  ~95 %-hit agentic traffic; the custom-AR garble needs eager EXTEND alternating with graph replay (aggregated, not
  PD decode); the 2 GiB Triton path depends on per-layer KV size (64 heads at TP1) [ev]. DCP4 lost on step cost
  (71 vs 92 ms at 52 running); a model whose attention step costs differ could rank DCP/DPA differently [inf].
- **Structural alternatives if a lever stalls.** Instance count and P:D ratio (`shape-pd-ratio-instances`: 2P(PP4)+1D
  38,392 vs 4+4 37,310; 1P1D C128 hit 0.691 vs 2P1D 0.937 [ev]); decode layout (`shape-4plus4-pp4-dpa4`, DCP in T8);
  `prefill-pp4-tp1`; `shape-pd-vs-aggregated`; decode prefix reuse against the per-turn 6.4-6.8 GB KV resend
  (`context-resend-decode-radix`); host-tier policy (`hicache-write-policy`, `hicache-evict-headroom`).
- **Cheap analysis before a GPU run (open with LSP/serena, gh search).** Code: the router's prefill guard lifecycle
  (Infera ActiveGuard, PR #185), SGLang `pd_disaggregation_hook` (on v0.5.19/v0.5.21 decode radix was rejected under spec, from #19746;
  check whether your base contains #40857, merged 2026-10-14, which lifts it for EAGLE/EAGLE3),
  `process_prefill_chunk` and its `enable_overlap`-only wait event, HiCache `evict_for_alloc` /
  `evict_to_free_tokens` / `start_writing(wait_for_forward=True)`, aiter `CustomAllreduce` capture registration.
  Upstream: Infera PRs #185-#188, #210, #213, #184; sglang #19746, #40857. Traces/metrics: stage histograms, live
  server_args, frontend process CPU, scheduler-thread `hipEventSynchronize` share, actual vs theoretical hit,
  draft `k_scatter` times, `tx_rdma_ack_timeout` and transfer failures.
- **What decides it [inf].** Resource not binding (decode KV slack for R2, frontend CPU well below 100 %, no
  eviction blocking, hit near theory): the run is likely unnecessary. Binding plus a code-read mechanism: the A/B is
  decisive. Mind a cross-node +6.6 % that was -1.9 % same-node, and +21.47 % from measurement settings alone [ev].

## Mechanism (evidenced)

Mechanisms below were established by the teammate with a trace, a counter or a code read (second-hand to us). Items
without one are marked "mechanism not established" in the sub-item tables.
- Cross-rank failures: the decode-side NIC drops frames inside the NIC when its DMA writes are back-pressured (cross-
  socket writes to GPU memory, and several NICs writing into one GPU); PFC does not stop it. One failed session is then
  blacklisted and the failures cascade. 56/1350 cross-NUMA picks failed vs 0/1438 same-NUMA.
- R1: the original router held the prefill reservation until the decode stream ended, so a prefill rank looked busy
  while its finished requests were decoding (selected-rank active blocks mean 13,046 -> 3,201 after the fix).
- Tokenizer workers: the decode's single HTTP + TokenizerManager asyncio process ran at 101 % CPU; streaming at
  stream_interval 1 to 60-90 streams is > 1000 events/s on one GIL-bound thread (decode-side TTFT 30 s while the
  prefill finished in 3 s).
- write_back: the cache becomes GPU + host (2.50M + 5.56M tokens per rank) instead of host-inclusive; cache share
  93.0 % -> 95.3 %, new prefill compute -21 %; cost: full prefill chunk +13 % (eviction write-back on the allocation
  path).
- SPF: under FCFS, 49 % of prefill busy time was single long cold requests filling 8192-token chunks while short
  continuation turns (pinned by session affinity) queued behind them.
- Prefill MTP: without the NextN layer on the prefill, PD transfer carries no draft KV / index-K; the decode draft
  indexer reads uninitialised memory (zeros in a fresh process), ties at the top-k threshold make `k_scatter` 15-170x
  slower (887-3,188 us vs 14-183 us).
- Custom all-reduce garble (aggregated): aiter custom all-reduce registers graph-pool input tensors at capture; when
  eager EXTEND steps alternate with graph replay, peers read stale data. PD decode never runs EXTEND.
- PP chunk-KV race: a non-final prefill chunk is sent immediately in non-overlap PP mode, Mooncake reads device memory
  outside CUDA streams, and the wait event existed only for the overlap path (teammate's code read; the v3 patch
  experiment confirmed it). That async batch depth and PP comm overlap exposed it by removing the CPU blocking that
  had kept the CPU close to the GPU is the teammate's explanation, consistent with the length sweep (only prompts
  longer than the chunk broke, also at concurrency 1); not separately measured.
- Eviction headroom: under write_back the scheduler blocked ~35 % in `hipEventSynchronize` inside eviction (79 % of it
  waiting for the running forward); eviction freed only the shortfall, so nearly every step evicted (1.16/step).

## Sub-items

### T1. Cross-rank transfer RCA and Mooncake fix (09-21..10-08) -> `cross-rank-fix`

Contract: P8D8 C80, 1200 s, HiCache off on both legs, shared 8-HCA list, `PD_DP_RANK_AFFINITY=0`, one node pair.

| run | Mooncake | client errors | transfer failures | node tok/s | TTFT mean (s) | ITL mean / p95 (ms) | sender ACK timeouts |
|---|---|---|---|---|---|---|---|
| base (repro-02) | upstream | 54 | 51 | 256,452 | 10.62 | 12.02 / 21.16 | n/a |
| v1 (dest-local rail only) | patch 1 | 2 (warm-up empty) | 0 | 268,402 | 9.77 | 12.19 / 20.75 | 1245 |
| v3 (final) | patches 1-3, `MC_IB_TIMEOUT=18` | 0 | 0 | 270,759 (+5.6 %) | 10.09 | 12.58 / 20.21 | 20 |
| v4 | v3 + `MC_IB_TIMEOUT=20` (4.3 s) | 0 | 0 | 264,555 | 9.74 | 12.68 / 20.45 | 18 |

- Patches (on Mooncake faae8dd4): (1) `MC_ENABLE_DEST_LOCAL_RAIL` (needs `MC_ENABLE_DEST_DEVICE_AFFINITY=1`, else
  ignored with a warning): a WRITE uses the HCA the peer chose for the target buffer; (2) `MC_IB_TIMEOUT` replaces the
  hard-coded RC ACK timeout exponent 14 (67 ms); 18 = 1.07 s; (3) dest-pinned HCA: when several GPUs tie on the same
  preferred HCAs, assign one HCA per GPU by index and always use it when the destination is that GPU.
- `MC_IB_TIMEOUT=24` (69 s) produced transfer failures again, so each ACK timeout is a real QP stall; 18 was kept.
- Cost: ITL mean +~5 %; each decode GPU now receives through one NIC (~41 GB/s same-socket read, ~33 GB/s cross).
- Gates: 64-pair byte-verify matrix clean; 21/22 hard gates pass (only `tx_rdma_ack_timeout` = 20 at C80).
- Earlier, on the teammate's other harness: 48 real transfer failures in 600 s, all cross-DP-rank (0 same-rank).
- Status: kept; upstreamed (Infera PR #187); enabled every affinity-off shape later (PP prefill, P:D DP mismatch, DCP).

### T2. Measurement alignment across clusters (09-22, 10-09)

| comparison | reference | value | delta | note |
|---|---|---|---|---|
| teammate P8D8 C80 aligned to our settings | 19,513.23 (ours, `<cluster-A>`) | 20,517.14 (`<cluster-B>`) | +5.14 % | 3600 s, 10 warm-up/lane, max-running and graph cap 256, grouped-topk JIT 1; single runs, different nightly and cluster |
| same, unaligned 1200 s run vs aligned | 16,891.12 | 20,517.14 | +21.47 % | effective concurrency 43.55 -> 61.63 |
| B4 recipe rebuilt on `<cluster-A>` | 171.95 out (B4, `<cluster-B>`) | 171.43 out | -0.30 % | exact image chain, hashed datasets, key-by-key client env check; differences concentrated in decode (40 vs 3 KV-budget-blocked requests) |

Lesson: avoid comparing runs with different duration/warm-up; cross-cluster reproduction works with an exact image
chain, hashed datasets and a key-by-key env diff, with transport settings adapted per cluster
(`MOONCAKE_DISABLE_HIP_DMABUF` differed: 0 vs 1).

### T3. Router and cache campaign on P8D8 C80 (09-22..10-06)

Base shape: 1P1D P8D8 TP8/DP8/EP1 DPA, prefill HiCache ratio 1.5 write_through (kernel, page_first), decode HiCache
off, chunk 32768 (4096 per DP rank), mem 0.85, max-running 256, EAGLE 5/1/6, kv-aware router overlap weights 20/2.

| item | metric | reference | value | delta | status | note |
|---|---|---|---|---|---|---|
| Prefill HiCache on vs off (1200 s, unaligned) | total; TTFT p50/p90 | 15,518.71; 4.963/25.714 s | 16,891.12; 4.311/19.052 s | out +0.99 %, TTFT p90 -25.9 % | info | single run; host backup 35.9M tokens, load-back 845,760 tokens verified via /metrics |
| C80 -> C112 | total | 20,115.59 | 18,203.50 | -9.51 % | rejected | P queue 5.6 -> 22.4 s; D alloc wait 0.034 -> 0.793 s; miss tokens +29.92 % |
| C144 overload RCA | total | 12,555 (historical C144) | 12,015.5 | n/a | info | not caps/graph/rank compute/NIC; actual hit 84.60 % vs theory 95.85 %; host pool ~99.96 % |
| Chunk 4096 -> 8192 per rank | total | 20,602.16 | 19,681.15 | -4.47 % | rejected | chunks of >= 32K-miss requests 19.49 -> 10.15 but per-chunk window 1.019 -> 2.042 s |
| R1 prefill guard release (A0 -> G0) | total | 20,166.30 | 21,264.18 | +5.44 % | kept | same node, same engine process; TTFT p90 -29.86 %; P queue -44.89 % |
| P GPU KV 3.14M -> 3.40M tokens/rank, host pinned | out | 161.66 | 161.86 | +0.12 % | neutral | cross-node; host hits -66 % |
| R3 tiered cache directory (shadow) | decisions changed | n/a | 0/1139 | n/a | open | no perf run |
| R4 effective-work prefill score | out | 168.70 (G0) | 115.87 | -31.32 % | rejected | misses 4.55 % -> 10.92 % |
| Prefill session affinity | out | 168.70 (G0) | 172.33 | +2.15 % | kept | decode node differed; TTFT mean 7.579 -> 6.515 s; ITL 13.48 -> 14.38 ms |
| Dynamo-style first-pick P score (B1) | out | 172.33 | 168.11 | -2.45 % | rejected | 30 pairs with > 32K extra miss gave 71.1 % of new misses |
| Decode radix (B2) | out | 172.33 | 170.53 | -1.04 % | neutral | TTFT p90 -12.2 %; D reuse 23.62 % |
| Decode radix + D session affinity (B3) | out | 170.53 (B2) | 175.75 | +3.06 % | neutral | output length +2.93 % (confound); reuse ~91.8 %; D RDMA rx -68.5 % |
| Triton DSA on P and D (RB -> B4) | total | 21,480.65 | 22,755.73 | +5.94 % | kept | TTFT p50 -24 %, p90 -32 %; ITL p90 flat |
| Decode radix under MTP (P4D4 C40, env-gated patch) | node tok/s | 166,229 | 171,279 | +3.0 % | neutral | GSM8K 0.9682 / 0.9757; not adopted later |
| Decode HiCache on top of decode radix (P4D4 C40) | node tok/s | 171,279 | 163,539 | -4.5 % | rejected | ITL 13.58 -> 14.42 ms; ~1-1.5 ms fixed step overhead |

Note: the teammate's B4 run is a same-node A/B (P and D backends switched together, single run); the teammate kept
Triton for all later shapes. Prefill queue at C80 was shaped by heavy-tail misses: miss >= 32K requests were 3.44 % of requests
but 41.58 % of miss tokens.

### T4. P8D4 and token-demand decode routing (10-09..10-12) -> `router-r2-decode-demand`

| item | reference | value | delta | status | note |
|---|---|---|---|---|---|
| P8D8 -> P8D4 untuned (decode TP4) | 22,521.42 | 19,258.92 | -14.5 % | info | decode KV-bound: 2,111,808 tokens/rank; 1,597 requests blocked on decode KV |
| P-only affinity + decode graph max bs 256 -> 64 + decode mem 0.85 -> 0.90 | 19,259 | 21,081 | +9.5 % | kept | two changes; decode KV/rank +12.6 %; graph was 7.7 GB/rank with 7-10 running/rank |
| + R2 decode input demand | 21,081 | 23,051 | +9.3 % | kept | node change confounded; one-hot-one-cold samples 36 % -> 0.2 %; ITL p50 21.1 vs 14.2 ms (P8D8) |
| R2 at P8D8 C80 (43-min window) | out 156.37 | 154.79 | -1.01 % | neutral | decode KV slack; KV CV 0.444 -> 0.184 |
| R2 decode hit credit 0.5 + decode KV events | 23,051 | 22,927 | -0.5 % | neutral | decode evictable cache median 0.52M tokens (5.5 %) |

### T5. 3P1D on v0.5.21, 20 GPUs (10-12..10-15)

| item | conc | reference | value | delta | status | note |
|---|---|---|---|---|---|---|
| Baseline r2 (another teammate's 2P1D config + v0.5.21 + cross-rank fix) | C112 | n/a | 20,545 | n/a | info | grouped-topk JIT 1 -> 0 needed: known-answer gate 0/48 -> 48/48 |
| R1 | C144 | 19,503 | 19,308 | -1.0 % | kept (noise) | TTFT -6..-8 %; decode near saturation |
| Prefill session affinity | C144 | 19,308 | 21,639 | +12.1 % | kept | cache share 88 -> 94 % (theory 96.4 %); prefill new compute -42 %; ITL p90 25.2 -> 30.2 ms |
| R2 | C144 | 21,639 | 22,340 | +3.2 % | kept | KV > 90 % time 6.0 % -> 1.1 % |
| Prefill mem 0.85 -> 0.88 + HiCache 400/200 GB per rank | C160 | 21,161 | 22,279 | +5.3 % | kept | flat at C144 (22,238) |
| Decode `--tokenizer-worker-num 4` | C144 | 22,238 | 25,269 | +13.6 % | kept | C160 28,479; C176 30,562; workers busiest 29-36 % CPU |
| Decode mem 0.85 -> 0.92 | C176 | 30,562 | 30,291 | -0.9 % | neutral | KV > 90 % time 37.7 -> 15.3 % |
| Decode mem 0.92 at higher concurrency | C192 | 30,562 (C176) | 31,829 | +4.1 % | kept | concurrency changed too; single run |
| Drop one prefill (2P1D, t5b) | C176 | 30,562 (3P1D) | 28,900 | -5.4 % | info | prefill GPU hit 50.3 %; queue ~10 s; two instances imbalanced |

### T6. 2P1D on v0.5.21, `<cluster-B>` (10-19..10-21)

| item | conc | reference | value | delta | status | note |
|---|---|---|---|---|---|---|
| Prefill QuickReduce off (`ROCM_QUICK_REDUCE_QUANTIZATION=NONE`), a1-wt2 | C176 | 28,900 (t5b) | 25,695 | first valid score | fixed | prefill hang root cause: ranks of one DP group picked different all-reduce backends by local tensor size (rocgdb evidence); cost: full chunk ~13 % slower |
| HiCache write_back (a1-wb) | C176 | 25,695 | 30,659 | +19.3 % | kept | host-read-back correctness check passed for write_through control and write_back |
| Shortest-prefill-first (a1-spf) | C176 | 30,659 | 35,377 | +15.4 % | kept | queue 10.9 -> 3.25 s; TTFT max 685 s (no aging) |
| SPF at C192 | C192 | 35,377 (C176) | 33,698 | -4.7 % | rejected | decode KV filled by requests waiting for transfer; TTFT max 1,182 s |
| prefill_complete late decode allocation | C192 | 33,698 | 32,339 | -4.0 % | rejected | waiting-transfer 7.6 -> 2.2/rank but transfer 2.6 -> 4.7 s enters TTFT |
| Prefill carries EAGLE flags (a4 cold -> a5-pmtp) | C176 | 33,793 | 34,582 | +2.3 % | fixed | -0.8 % vs warm 34,862; prefill pool -6.6 %; 35,377 no longer a valid baseline |

### T7. Aggregated (non-PD) single instance, 4 GPUs (10-15..10-23) -> `shape-pd-vs-aggregated`, `prefill-delayer-agg`

| item | conc | reference | value | delta | status | note |
|---|---|---|---|---|---|---|
| TP4 + DP4 attention agg (a3), reproducing an external B300 recipe | C48 | 42,047 (B300, external) | 31,605 | -24.8 % | info | gap mainly decode (ITL 24.8 ms) |
| write_back + mem 0.92 (a4 vs a3) | C64 | 30,027 | 31,221 | +4.0 % | kept | ITL 31.9 -> 37.2 ms |
| Delayer max-delay-passes 60 -> 20 (a5) | C64 | 31,221 | 29,810 | -4.5 % | rejected | alignment 57 % -> 14 % |
| Delayer 120 + mem 0.90 (a6b) | C64 | 31,221 | 32,228 | +3.2 % | kept | partly within noise |
| TP8/DP8 agg (t8c, 8 GPUs) | C128 | 31,221 (TP4) | 23,366 | -25.2 % | rejected | chunk 8192/rank OOM (MoE buffer); single tokenizer -> router 502 |
| `SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=1` (a7d) | C64 | 32,228 | 29,307 | -9.1 % | rejected | a7/a7b HSA out-of-resources crashes with HSA_NO_SCRATCH_RECLAIM=1 |
| Delayer piggyback patch, same node | C48 | 31,605 (a3) | 31,004 (b2) | -1.9 % | rejected | cross-node looked +6.6 %; other node pair +2.7 % |
| `index_share_for_mtp_iteration` true vs false | C48 | 33,098 | 32,675 | -1.3 % | neutral | v0.5.22 |
| `SGLANG_OPT_USE_TOPK_V2=true` | C48 | 31,931 | 34,662 | +8.6 % | kept | GSM8K 0.980, needle 64/64 |
| Custom all-reduce garble fix (correctness) | GSM8K 200 q | 0.745 (59 garbled) | 0.985 (0 garbled) | n/a | fixed | `--disable-custom-all-reduce`, or the capture copy-in patch (`SGLANG_AITER_AR_CAPTURE_COPY_IN=1`, patched custom_all_reduce.py) |
| `--dsa-prefill-backend aiter` | long-context | 64/64 (triton) | 0/128 (OOM) | n/a | rejected | 64 GiB logits preallocation for 16k tokens |

### T8. v0.5.22 shapes: PP4 prefill and 4+4 (10-20..10-24) -> `shape-4plus4-pp4-dpa4`, `prefill-pp4-tp1`

| item | conc | reference | value | delta | status | note |
|---|---|---|---|---|---|---|
| 2P1D fused config (SPF + write_back + RCCL + TOPK_V2 + index_share false + R1/R2/affinity) | C176 | 35,377 (`<cluster-B>`) | 35,637 | +0.7 % | info | ITL p50 24.8 vs 20.0 ms; prefill still without MTP |
| 1P(TP4) + 1D(TP8), 12 GPUs | C64 | 18,202 (2P1D C64) | 23,241 | +27.7 % | kept | C88 27,453 dominates 2P1D C96/C128 |
| PP4 chunk 16384 -> 8192 | C88 (4+8) | 28,202 | 29,071 | +3.1 % | kept | TTFT p90 18.69 -> 12.10 s |
| PP4 prefill + prefill MTP vs TP4/DPA cold | C64 (4+8) | 23,241 | 27,253 | +17.3 % | kept | two variables; C32 14,153 -> 16,085 |
| 2P(PP4) + 1D | C176 | 35,637 | 38,392 | +7.7 % | kept | C192 36,781 (-4.2 %): both prefills queued 92 % of time |
| 4+4: PP4 prefill + TP4/DPA4 decode, 8 GPUs | C64 / C80 | 35,637 (2P1D C176, 16 GPUs) | 32,532 / 37,310 | C80 +4.7 % | kept | C80 decode KV ceiling (mean/p90/max 76/95/99 %) |
| Decode request weight 1,000,000 (with R2) | C88 (1P1D, `<cluster-B>`) | 26,462 | 27,186 | +2.7 % | kept (branch) | interactivity p90 55.7 -> 79.6 (+43 %); TTFT mean +15 % |
| Same, 4+8 | C88 | 29,071 | 31,088 | +6.9 % | kept (branch) | decode KV slack point only |
| PD decode custom all-reduce on | 4+4 C80 | 37,310 | 37,400 | +0.2 % | neutral | correct (GSM8K 0.9659/0.9674, 0 garbled, needle 64/64) |
| DCP4 decode plan A instead of DPA4 | 4+4 C80 | 37,310 | 30,903 | -17.2 % | rejected | step ~30 % slower at equal load (52 running: 71 vs 92 ms) |
| `--pp-async-batch-depth 1` | 4+8 C112 | 30,071 | 32,235 | +7.2 % | fixed (needs v3 patch) | 2P1D C176 37,761 vs 38,392 (-1.6 %); broke long prompts until the v3 patch |
| PP layer split 19/19/20/20 vs 20/20/20/18 | 4+8 C112 | 30,071 | 29,758 | -1.0 % | rejected | prefill pool -5.9 % |

### T9. Prefill optimization on our best stack (10-27..10-28) -> `hicache-evict-headroom`, `pp-comm-overlap`

Setting: our llr35/llr37 configuration (4+4, PP4 prefill, MTP K3, C104) re-run by the teammate on a different node
pair; 3600 s score; full stack restart per row.

| item | reference | value | delta | status | note |
|---|---|---|---|---|---|
| llr35 under real acceptance (correctness) | n/a | needle 16k 13/64, 100k 2/16; 200-probe 10 garbled | n/a | broken | bisect: `SGLANG_PP_COMM_OVERLAP=1` and `--pp-async-batch-depth 1` each break prompts longer than the chunk, even at concurrency 1 |
| PP chunk-wait patch v3 (event on forward_stream before sending middle chunks and the early cached-prefix send) | 13/64 needle | 64/64 needle 16k, 16/16 at 100k, 1319-probe 0.972 with 0 garbled | n/a | fixed | perf llr37 + v3 48,360 vs our 48,408 (-0.1 %) |
| Prefill trace | n/a | prefill GPU 52-54 % busy | n/a | info | 12,005 evictions, 1,686 s total over ~5,000 s on PP0 |
| E1 eviction headroom `SGLANG_EVICT_HEADROOM_TOKENS=524288` | 48,360 | 49,807; replicate 49,631 | +3.0 %; +2.6 % (mean +2.8 %) | kept | evictions 1.16 -> 0.11/step; beat median 380 -> 328 ms |
| HC300 + E1 (host cache 300 GB/rank) | 48,360 | 49,583 | +2.5 % | neutral vs E1 | 300 GB also filled |
| HC500 + E1 (host cache 500 GB/rank) | 48,360 | 50,574 | +4.6 % | info | over the host DRAM budget used for submission (250 GB kept); decode running 47 -> 52, TPOT 15.1 -> 15.7 ms |
| E1 correctness gate under a 300K-token capped pool | control without E1 | 4 garbled / 200 in both | n/a | open | independent race, not caused by E1 |
| Triton sparse MLA when the per-layer KV tensor > 2 GiB | 3.71 ms (< 2 GB) | 5.12 ms | +38 % | open | no buffer loads above 2^31 bytes; production pool 6.2 GB per layer |

### T10. Other teammate items (not in the phase tables)

| item | evidence | what it says | status |
|---|---|---|---|
| First PD Pareto baseline (Infera PR #210, 10-23) | experiment (2nd-hand) | 2P(PP4)+1D C176 38,392 @ interactivity p90 43.2; 4+4 C80 37,310 @ 44.3; 4+4 C64 32,532 @ 48.6; 1P1D (4+8) balanced C88 31,088 @ 71.7, C64 28,981 @ 86.0, C48 22,331 @ 103.9, C32 16,309 @ 111.7; all PP4 prefill + prefill MTP + chunk 8k, simulated acceptance 3.61. Compared with an external ATOM PD line: -2..-16 % at p90 43-55, +4..+27 % at 60-107 | info |
| PP4xTP1 prefill bring-up (v0.5.22) | experiment (2nd-hand) | needs a model-file patch (PP middle stages have no `embed_tokens`; read `config.hidden_size` instead) and `--disable-overlap-schedule`; one KV pool of 10,738,496 tokens for the instance; GSM8K 0.9674 vs 0.9697 (TP4/DPA); real acceptance median 4.55 | kept |
| C144 miss amplification (P8D8, partial window) | counters (2nd-hand) | actual hit 82.96 % vs trace-theoretical ~95.5 %; host pool ~99.96 % full; compute tokens ~3.8x the infinite-cache ideal (token ratio, not wall time); under write_through GPU and host pools hold duplicates, so they are not additive capacity | info |
| 2P1D bring-up issue list (another harness, skimmed) | second-hand, skimmed | 48 transfer failures in 600 s, all cross-DP-rank; the same image tag drifted between builds (decode ITL p50 ~10-12 -> 43-47 ms at C32-C64): record image digests, not tags; a fused DSA indexer kernel memory fault after 10-13 min of real-acceptance load (disabling it fixed GSM8K 1319/1319); prefill `HSA_STATUS_ERROR_OUT_OF_RESOURCES` mitigated per role with `HSA_NO_SCRATCH_RECLAIM` | info |
| Why PD is costly for AgentX | inference (teammate, analytical) | ~95 % cache hit and ~5 % new compute per turn left dedicated prefill GPUs 35-45 % busy; each turn re-transfers the full context KV (6.4-6.8 GB) and the decode holds a second copy not reused across turns | info |
| Non-expert layers in FP8 as a decode capacity lever | inference (teammate) | attention / dense MLP / gate / lm_head are BF16 (~30 GB per DPA rank); FP8 estimated ~-2 ms/step and +11 % KV on a 4-GPU decode; precision change, benchmark-rule compliance unclear; not run | open |

### What our final stack inherited

| setting | from phase | in llr37 (our best)? |
|---|---|---|
| Mooncake dest-local rail + dest-pinned HCA + `MC_IB_TIMEOUT=18`, `PD_DP_RANK_AFFINITY=false` | T1 | yes |
| Router kv-aware 20/2 + `--session-affinity prefill` + `--pd-prefill-guard-release completion` + `--decode-input-demand on` | T3-T5 | yes |
| Decode `--tokenizer-worker-num 4` | T5 | yes |
| Prefill HiCache write_back 250 GB/rank (kernel, page_first) | T6 | yes |
| Prefill `--schedule-policy shortest-prefill-first` | T6 | yes |
| Prefill carries the decode's EAGLE flags | T6 | yes (K3 in our stack) |
| PP4xTP1 prefill, partition 20,20,20,18, `--disable-overlap-schedule` | T8 | yes (chunk 8192; our llr run with chunk 16384 was -2.2 %) |
| 4+4 shape, decode TP4/DP4 attention | T8 | yes |
| `--disable-custom-all-reduce` on both legs | T7/T8 | no: our decode runs custom all-reduce on |
| `SGLANG_OPT_USE_TOPK_V2=true` | T7 | kit default true; our decode sets it false (since llr7, with the decode kernel overlay) |
| `MC_MAX_MR_SIZE=1073741824` (ionic refuses a 2 GiB MR starting 1 GiB-aligned) | T8 kit | kit default (inferred present; not separately checked in llr37) |
| PP chunk-wait patch v3, E1 eviction headroom | T9 | no: both post-date llr37 |
| Not adopted anywhere: decode radix, decode HiCache, R3, R4, Dynamo P score, decode hit credit, prefill_complete | T3-T6 | no |

## Sources

- Teammate report: cross-rank RCA (2026-09-21..10-08), REPORT sections 3.1, 3.7, 3.8.
- Teammate packup: 1P1D C80 on the second cluster (2026-09-22), aligned-comparison and hicache-results notes.
- Teammate reports: P8D8 C80/C112 tracing (2026-09-22), RECOVERY-AND-FINDINGS, SCHEDULING-QA, REVIEW (chunk 8k);
  C144 runtime RCA (first-run partial and full-run RCA).
- Teammate reports: adaptive / R1 (2026-09-23), R1-R4 4k (2026-09-24), router R2/R3/R4 notes, session affinity
  (2026-09-28), router capacity campaign B1/B2/B3/B4 (2026-09-28), decode radix under MTP and decode HiCache
  (2026-09-24..10-06), experiment summary (2026-10-08), upstream PR notes.
- Teammate reports: B4 alignment on our cluster and P8D4 optimization (2026-10-08..10-12); R2 validation.
- Teammate reports: 3P1D on v0.5.21 (2026-10-12..10-15) README / RESULT / PLAN-TUNING; 2P1D on v0.5.21 on the second
  cluster (2026-10-19..10-21) RESULT sections 0, 1, 2.4-2.14; aggregated TP4/DPA (2026-10-15..10-20) README;
  v0.5.22 correctness (2026-10-19); 2P1D/4+4 on v0.5.22 (2026-10-20..10-24) README; 1P1D decode balance
  (2026-10-21); prefill custom all-reduce (2026-10-23); DCP4 improvement (2026-10-23); prefill-opt (2026-10-27..28)
  README and COMPUTE-FLOW; handoff notes 2026-10-24.
- Our pack-up of the teammate's DCP S1-S3 kit (2026-10-22): analysis of the teammate's work vs our baseline (sections 1-4) and the
  teammate's 4+4 kit README / worker / up scripts.
- Our project status notes (2026-10-24): llr1 reproduction 37,392.
