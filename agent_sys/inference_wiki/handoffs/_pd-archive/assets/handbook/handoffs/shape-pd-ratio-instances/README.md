# P:D ratio and instance count (1P1D, 2P1D, 3P1D, P:D>1, DEP decode)

## Purpose

This node is about how many prefill instances and how many decode GPUs to deploy, and in what ratio, for a
PD-disaggregated agentic (AgentX) workload. It applies once the shape of each leg is fixed (TP/DP/PP layout, see the
sibling nodes). The question it answers is "should the next GPUs go to prefill or to decode, and at which
concurrency does the answer change?".

Transferability: **[agnostic]**. The sizing method (prefill load scales with sessions per prefill instance; a single
prefill instance has a req/s ceiling; per-GPU throughput favours the fewest instances that keep the prefill queue
unsaturated) carries over to any model. The crossover concurrencies and the req/s ceilings are GLM-5.2 / MI355X
numbers.

Takeaway for a new model: treat the P:D ratio and the decode EP width as explicit search dimensions and re-check them
whenever per-instance prefill or decode capacity changes. Measure two things per instance: (1) the req/s ceiling of
one prefill instance (raise concurrency until prefill queue fraction > ~75 % and req/s stops growing), and (2) the
decode leg's binding resource (busiest-rank step time, KV usage, pre-allocation waits). Then pick the smallest number
of prefill instances that does not saturate at the target concurrency, and add prefill instances only above it.
On GLM-5.2 a teammate measured, on the same kit and protocol: one prefill instance gave +27.7 % per GPU over two at C64
(23,241 vs 18,202 tok/s/GPU), one saturated at C88 (TP4/DPA prefill) or between C88 and C112 (PP4 prefill, ~3.0
req/s), and two PP4 prefills + one TP8 decode reached 38,392 at C176 (16 GPUs). Ratios with more prefill than decode
GPUs (the highest published GLM-5.2 points, GB300 12:8 with DEP8 decode) and DEP (EP + a2a) decode were never run on
our stack: our topology stayed fixed at 4+4 (one PP4 prefill + one 4-GPU decode) by user decision.

## Tree position

- Parent handoff: `deployment-shape` (Deployment shape and topology).
- Child handoffs: none.
- Sub-items covered inline: none in the tree; this handoff covers its own items as subsections under "Sub-items"
  (1P1D vs 2P1D crossover, single-PP4-prefill ceiling, 2P(PP4)+1D high-throughput end, 4+4 vs 4+8, 3P1D -> 2P1D,
  unrun 24-GPU shapes, external P:D>1 / DEP decode points).
- Cross-links (edges from tree.final.json):
  - `depends-on -> router-r2-decode-demand` (every teammate ratio point ran with R2 decode-demand routing on; where
    the decode binds, the decode-pick policy changes which ratio wins).
  - `related -> idea-ranking-ledger` (P:D ratio / DEP decode is candidate P28 of the external-idea ledger; it stayed
    "not run").
- Related siblings (not edges): `shape-4plus4-pp4-dpa4` (the shape our best stack used), `shape-tp-width`,
  `gpu-nic-numa-selection` (two prefill workers per node: ports, NIC map), `concurrency-sweep`.

## How to run

Knobs (as used in the teammate's PD kit; any kit with equivalent switches works):

| Knob | Meaning | Values used |
|---|---|---|
| `PREFILL_WORKERS` | number of prefill instances the kit starts and the router waits for | 1, 2 (3 on an older 20-GPU kit) |
| `PREFILL0_GPUS`, `PREFILL1_GPUS` | GPU subset per prefill instance | 0-3 / 4-7 of `<prefill-node>` |
| `DECODE_GPUS` | decode GPUs; decode TP = DP-attention size = number of GPUs | 4 (4+4), 8 (4+8, 2P1D) |
| prefill shape | TP4/DP4-attention (`--tp-size 4 --dp-size 4 --enable-dp-attention`) or PP4xTP1 (`--tp-size 1 --pp-size 4 --disable-overlap-schedule`, `SGLANG_PP_LAYER_PARTITION=20,20,20,18`, chunk 8192) | both |
| port stride between prefill instances on one node | DP attention takes 11 ports from `--port + 233` (DP4) | `PREFILL_PORT + 256*i` |
| `MC_MAX_MR_SIZE` | Mooncake memory-region chunk cap | `1073741824` (needed for an 8-GPU TP8 decode, see Watch out) |
| per-GPU denominator | throughput is divided by ALL P+D GPUs of the deployment | 8 / 12 / 16 / 20 |
| (untested) DEP decode | `--enable-dp-attention --ep-size N --moe-a2a-backend mori` (ROCm a2a choice in SGLang `layers/moe/utils.py:41`) | not run |

Suggested procedure (`items/command` shows the commands; adapt the order to what you already know). A ratio point
costs a fresh multi-node deployment and a 3600 s window, so start with the cheap analysis:

0. Analyse before spending GPU hours (details in `## Open directions`): from the logs of the runs you already have,
   read the prefill queue fraction and completed req/s per prefill instance, and the decode busiest-rank KV usage and
   pre-allocation waits. If the prefill queue is rarely non-empty and the decode KV is full, another prefill instance
   is unlikely to help and a 1P-vs-2P run adds little; if the prefill is queued most of the time while decode KV has
   headroom, the ratio run is worth it. Run a ratio experiment when it discriminates between "prefill binds" and
   "decode binds" at your target concurrency.
1. Fix each leg's internal shape and the router recipe first (R1, prefill session affinity, R2). Ratio results are
   only comparable at equal router settings.
2. Measure one prefill instance's ceiling: run 1P + your decode at rising concurrency (e.g. C32, C64, C88, C112),
   fresh deployment per point. The ceiling is where completed req/s stops growing and the prefill has waiting
   requests in > ~75-90 % of 10 s windows (teammate: 74 % at 1P1D C88 TP4/DPA; 94 % at PP4 C112 with req/s 3.001).
3. Per-instance load scales with sessions per instance: an instance at 2P C128 carries what 1P carries at C64. Use
   this to predict where 1P saturates from a 2P sweep (and vice versa) before spending runs.
4. Below the 1P ceiling, compare 1P+D against 2P+D at matched concurrency per GPU: the extra prefill GPUs add almost
   nothing while prefill is unsaturated, so 1P wins per GPU. Above it, 2P (or 3P) takes over.
5. Size the decode against the prefill: if 1P+D is prefill-bound (queue saturated, decode KV < ~35 %), more decode
   GPUs do not help (4+8 topped at ~29-31k/GPU); if decode KV is full and pre-allocation waits grow (4+4 C80), the
   decode binds and either decode KV capacity or more decode helps.
6. Locate the peak of every new ratio with a concurrency sweep: past it, extra lanes queue in prefill while holding
   decode KV (early allocation), and the score drops (2P(PP4)+1D C192 -4.2 %).
7. Decision rule: keep the ratio with the higher per-GPU score at the target concurrency, with a replicate or a
   step-time / queue explanation when the difference is < ~3 % (the closed-loop mix varies > 3 % between runs). For
   Pareto (throughput vs interactivity) work keep only non-dominated points.

Useful measurements per run (read what your harness exposes; the list is a guide, not a checklist to complete
before moving on): per-GPU score, completed req/s, mean ISL, TTFT p50/p90, interactivity p90 (or
TPOT/ITL), prefill queue fraction and new-token rate per instance, decode running per rank (median and busiest-rank
p90), decode step time by busiest-rank running count, decode KV usage (mean, busiest p90, share of time > 0.9),
pre-allocation waits, requests waiting for KV transfer.

## Result

All numbers: GLM-5.2 MXFP4, MI355X, AgentX replay with the InferenceX client, 3600 s measured window, warm-up 10
requests/lane, simulated MTP acceptance 3.61 (`SIM_ACCEPT_LEN` / `SGLANG_SIMULATE_ACC_LEN`), one fresh deployment per
point, single run per point unless stated. Throughput is tok/s/GPU over all P+D GPUs including cache-hit input.
These are throughput numbers only, not correctness results. Noise band: the closed-loop mix varies > 3 % between
runs; on our own stack three replicates of one config spanned 47,795-48,713 (+-1 %).

### R1. Teammate kit, SGLang v0.5.22, cold TP4/DPA4 prefill, TP8/DPA8 decode (2026-10-20/21) — second-hand experiment

| Shape | GPUs | Point | tok/s/GPU | req/s | intvty p50/p90 | TTFT p50/p90 s | Note |
|---|---|---|---|---|---|---|---|
| 2P1D | 16 | C176 | 35,637 | 4.375 | 40.4 / 35.7 | 4.28 / 8.08 | throughput peak of this shape |
| 2P1D | 16 | C128 | 26,592 | 3.638 | 43.8 / 36.7 | 2.38 / 4.62 | dominated by C176 |
| 2P1D | 16 | C96 | 23,515 | 3.103 | 44.9 / 40.8 | 1.58 / 3.72 | dominated |
| 2P1D | 16 | C64 | 18,202 | 2.248 | 63.2 / 49.4 | 0.96 / 2.90 | prefill almost idle |
| 1P1D | 12 | C32 | 14,153 | 1.071 | 91.7 / 73.2 | 1.04 / 2.86 | |
| 1P1D | 12 | C64 | 23,241 | 2.159 | 65.0 / 51.4 | 2.65 / 5.21 | **+27.7 % vs 2P1D C64**; ~= 2P1D C96 throughput (-1.2 %) at +26 % p90 interactivity |
| 1P1D | 12 | C88 | 27,453 | 2.749 | 49.1 / 42.8 | 4.94 / 9.45 | beats 2P1D C128 (+3 %) and C96; prefill saturated |

Reference for the 2P1D column: the base recipe of this fused config (before the v0.5.22 A/B changes) reached 35,377 at
C176 on another cluster (v0.5.21); C176 here is +0.7 % over it (different cluster and version, not a controlled A/B). The 1P1D points put the prefill on GPUs 4-7 of `<prefill-node>`.

Prefill load per instance (instance busy share / per-rank compute share): 2P1D C64 45-50 % / 14-16 %, C96 62-67 % /
23-25 %, C128 73-77 % / 30-32 %, C176 78-83 % / 46-48 %; 1P1D C64 78 % / 33 % (matches 2P1D C128 per instance);
1P1D C88 81 % / 57 % with waiting requests in 74 % of 10 s windows (mean queue 4.61), i.e. the per-instance load of
2P1D C176. Prefix share stayed ~96 % in all (single instance: host pool full, hits move GPU -> host, no extra
recompute at C64).

### R2. Teammate kit, PP4xTP1 prefill + prefill MTP, chunk 8192 (2026-10-21/22) — second-hand experiment

"4+8" = one PP4 prefill (4 GPUs) + TP8/DPA8 decode (8 GPUs); "4+4" = one PP4 prefill + TP4/DPA4 decode.

| Shape | GPUs | Point | tok/s/GPU | req/s | intvty p90 | TTFT p50/p90 s | Note |
|---|---|---|---|---|---|---|---|
| 4+8 | 12 | C32 | 16,085 | 1.155 | 106.7 | 1.04 / 2.38 | |
| 4+8 | 12 | C64 | 27,253 | 2.447 | 66.0 | 2.49 / 5.54 | |
| 4+8 | 12 | C88 | 29,071 | 2.870 | 50.7 | 4.55 / 12.10 | prefill queue in 81 % of 10 s windows |
| 4+8 | 12 | C112 | 29,540 (+1.6 %) | 3.001 | 49.8 | 5.14 / 11.05 | **single PP4 prefill ceiling ~3.0 req/s** (queue 94 %, mean 24.3) |
| 4+4 | 8 | C64 | 32,532 | 2.042 | 48.6 | 1.90 / 4.20 | decode step on plateau; prefill and KV have slack |
| 4+4 | 8 | C80 | 37,310 | 2.553 | 44.3 | 3.75 / 10.83 | **decode KV full** (rank > 0.9 45 % of time, up to 25 pre-alloc waits) |
| 2P(PP4)+1D(TP8) | 16 | C176 | **38,392** | 4.658 | 43.2 | 4.00 / 9.52 | +7.7 % / p90 +21 % vs cold 2P(TP4/DPA)+1D C176 35,637 |
| 2P(PP4)+1D(TP8) | 16 | C192 | 36,781 (-4.2 %) | 4.548 | 42.3 | 5.16 / 13.70 | both prefills queued 92 % of time; transfer-waiting requests 25.5 -> 46.3 |
| 4+8 + decode request balance | 12 | C88 | 31,088 (+6.9 % vs 29,071) | 2.995 | 71.7 | 4.81 / 11.49 | router change (Infera PR #213), hits the ~3.0 req/s prefill ceiling |

- 2P(PP4)+1D C176 vs 4+4 C80: +2.9 % per GPU, p90 interactivity -2.5 %, neither dominates; 4+4 uses half the GPUs.
  The 2P1D decode KV still had headroom (busiest rank p90 0.87, > 0.9 only 5 % of the time) while 4+4 C80 was KV-full.
- The C176 gain of 2P(PP4)+1D over the cold 2P(TP4/DPA)+1D came with a 7-15 % faster decode step at the same
  busiest-rank load (the teammate attributes it to prefill MTP letting the decode draft layer read real KV; not
  isolated); prefill new-token rate was unchanged (23.8k -> 23.6k tok/s). PP4 and prefill MTP
  contributions were not separated.
- 2P(PP4)+1D: the two instances were imbalanced at C176 (new tokens 10.6k vs 13.0k tok/s, queue 44 % vs 59 %).
- At C192 the decode KV pressure is a consequence of prefill saturation: under early allocation the decode reserves
  KV at the handshake, so requests queued in prefill hold decode KV without producing tokens (teammate's explanation
  of the PD early-allocation path, not code-checked here; busiest-rank KV p90 0.87 -> 0.98).

### R3. Teammate, SGLang v0.5.21, TP4 prefills + TP8/DPA8 decode on `<cluster>` (2026-10-14/15) — second-hand experiment

| Shape | GPUs | Point | tok/s/GPU | Delta | Note |
|---|---|---|---|---|---|
| 3P(TP4)+1D(TP8) | 20 | C176 | 30,562 | reference | best config of that campaign (R1 + prefill affinity + R2 + HiCache + 4 tokenizer workers) |
| 2P(TP4)+1D(TP8) | 16 | C176 | 28,900 | -5.4 % per GPU (total ~-24 %, derived from the GPU counts) | prefill becomes binding: GPU prefix hit 50.3 %, prefill queue 10.2 s; instances imbalanced (queue 2.7 vs 8.1, prefix share 95.6 % vs 89.5 %) from bootstrap backlog + session affinity |
| 3P(TP4)+1D(TP8), decode mem 0.92 | 20 | C192 | 31,829 | +4.1 % | single run; decode KV again near full |

Same teammate later reached 35,377 with 2P1D on another cluster (shortest-prefill-first + write_back recipe). Reading
(inference, not a controlled A/B: different cluster, version and recipe): removing prefill cards shifted the limiter
to the prefix cache, and cache/scheduling changes recovered more than restoring the ratio would have.

### R4. Older shapes (SGLang v0.5.19, teammate) — second-hand

| Shape | GPUs | Point | tok/s/GPU | Note |
|---|---|---|---|---|
| P8D8 (1P TP8 + 1D TP8) | 16 | C80 | 20.1k-22.8k | single TP8 prefill saturates near C100 (C112: 18.2k) |
| P8D4 (1P TP8 + 1D TP4) | 12 | C80 | 19.3k -> 23.1k with R2 | decode KV short (TP4 rank holds ~70 % of a TP8 rank's KV) |
| 2P8+1D8, 4P4+1D8 | 24 | C80 | void | never measured: port conflict on first start (DP event ports overlapped the KV port), then preemption; retries cancelled by a cluster administrator (no reason given) |

### R5. External P:D>1 and DEP decode points — official source, not run on our stack

| System | GPUs P:D | Topology | Point | tok/s/GPU |
|---|---|---|---|---|
| InferenceX SGLang + Dynamo, GB300 NVFP4 (PR #4300 recipe) | 12:8 | 3 x PP4 prefill + 1 x DEP8 decode (TP8 DP8 EP8 dp-attention) | C216 / C264 | 55,488 / 63,647 |
| same | 16:16 | 4 x PP4 prefill + 1 x DEP16 decode | C256 | 44,453 |
| ATOM (Infera PR #209 kit), MI355X | 4:4 one node | PP4 prefill + TP4/DCP4 decode, MTP K3 (AL 2.99) | C112 | 48,154 input + 406.0 output = ~48,560 total (the kit README reports input and output separately; total computed here) |
| Our best stack (llr37 = best stack run), MI355X | 4:4 cross-node | PP4xTP1 prefill + TP4/DPA4 EAGLE decode | C104 | 48,204 total (input + output, mean of 3) |

On the same total-token metric ATOM's C112 point (~48,560) is slightly above our 48,204. It is not a controlled
comparison: ATOM runs same-node with a DCP4 decode, a different AgentX client commit (InferenceX `288471b3` vs our
`918524ff`) and a Mooncake Store CPU tier.

GB300 C216 -> C264 changed concurrency, prefill chunk, prefill mem, HiCache size and decode mem at once; hardware,
precision, GPU count and window differ from ours, so none of these isolates the P:D effect.

### R6. Our stack (4+4 cross-node, `<prefill-node> -> <decode-node>`)

| Item | Status | Evidence |
|---|---|---|
| P28 "P:D ratio > 1:1 / DEP decode with mori a2a" | not run (topology fixed at 4+4 by the user) | ledger |
| Leg balance at C96 (llr24 = C96 run of the stack before K3) | decode GPUs 100 % busy, VRAM 286-288 of 288 GiB, KV 0.90, pre-alloc waits 0.59 of time; prefill GPUs 61-81 % | experiment (probe) |
| Single PP4 prefill throughput on the tuned stack | completed 3.209-3.213 req/s at C104 (llr37 / llr37r), above the teammate's ~3.0 req/s ceiling | experiment |
| Same stack without prefill `SGLANG_PP_COMM_OVERLAP=1` (llr44; the setting a teammate's bisect named as the main cause of garbled output with real acceptance, correctness not verified here) | 41,457 (-14.4 % vs the C104 mean of the first two replicates, 48,408), req/s 2.853, prefill PP0 batches 1.93 -> 1.61/s, pre-alloc waits 0.60 -> 0.84 | experiment |

Measured: on the tuned 4+4 stack the decode was the binding leg at C96 (probe above). Without PP comm overlap both
the prefill batch rate fell and the decode pre-allocation waits rose; which leg binds in that variant, and which ratio
wins for it, was not established.

## Environment

- Hardware: MI355X, 8 GPUs per node, 8 RDMA NICs per node (one per GPU, rail i <-> rail i between nodes);
  teammate shapes on `<prefill-node>` (one or two 4-GPU prefill instances) and `<decode-node>` (4 or 8 decode GPUs);
  the 3P1D shape used three nodes (20 GPUs).
- Software: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches) for R1/R2 and our stack (R6 and the R5
  llr37 row; reported version 0.5.22.dev20261018+g8dee3f6bdb); SGLang v0.5.21 for R3; v0.5.19 for R4. Mooncake RDMA KV transfer; Infera router (kv-aware, prefill/decode overlap weights 20/2,
  `--session-affinity prefill`, `--pd-prefill-guard-release completion` (R1), `--decode-input-demand on` (R2)).
- Model: GLM-5.2 MXFP4 at `${MODEL_DIR}`; decode EAGLE MTP 5/1/6 with simulated acceptance 3.61 for the teammate
  rows and our pre-K3 llr24 probe; our llr37 / llr44 rows EAGLE 3/1/4 (MTP K3) with simulated acceptance 2.99.
- Client: InferenceX AgentX replay (`918524ff`), 3600 s window, 10 warm-up requests per lane.
- Details in `items/env/environment.md`.

## Watch out

- **Per-GPU denominators differ by shape** (8 / 12 / 16 / 20 GPUs). A -5.4 % per-GPU drop from 3P1D to 2P1D is a
  ~24 % total-throughput drop (derived); state both when comparing ratios.
- **Second-hand.** Every ratio comparison here is a teammate's single run per point; none of the P:D comparisons was
  replicated. Mix drift between runs exceeds 3 %.
- **Confounds inside the 2P(PP4)+1D result**: PP4 prefill and prefill MTP arrived together; the gain is not
  attributable to the ratio. The cold 2P1D and 1P1D runs had no prefill MTP.
- **Interactivity plateau**: under DP-attention decode every step waits for the busiest rank; at >= 7 running
  requests on it a step took 80-90 ms (TP8, custom all-reduce off), so lowering concurrency on a fixed ratio bought
  almost no interactivity (2P1D C128/C96 dominated by C176). Dominated points say nothing about the ratio.
- **Removing prefill shifts the limiter to the prefix cache** (2P1D t5b: GPU hit 50.3 %) and creates
  instance-to-instance imbalance via session affinity. Fix cache/scheduling before concluding the ratio is wrong.
- **Past the peak, adding lanes hurts**: the extra requests queue in prefill while holding decode KV (early
  allocation). C192 on 2P(PP4)+1D lost 4.2 %; TTFT p90 +44 %.
- **Two prefill instances on one node**: DP attention takes 11 ports starting at `--port + 233` (DP4); ports that
  differ by 1 collide (`port_base ... is not available`) -> use a 256 stride. A 24-GPU 2P8+1D8 run (v0.5.19) also
  died on a port overlap at first start (internal DP event ports overlapped the external KV port). Also isolate IPC/cache dirs and map NICs by physical index (`gpu-nic-numa-selection`).
- **8-GPU decode KV buffers > 2 GiB**: with an ionic NIC `max_mr_size` of 2 GiB, Mooncake splits each buffer; exactly
  the 1 GiB-aligned allocations failed registration (`Invalid argument [22]`) on 2 of 632 buffers -> set
  `MC_MAX_MR_SIZE=1073741824`. Address alignment is random, so it appears intermittently.
- **Memory release between points**: with HiCache pinned host pools, VRAM took 10-65 min to free after teardown on
  the prefill node; wait for it before the next fresh deployment.
- **DEP decode on ROCm untested**: whether `--moe-a2a-backend mori` runs with the MXFP4 GLM-5.2 MoE was unknown (needs a
  launch test, multi-node RDMA).
- **Open**: P:D > 1 on the tuned 4+4 recipe; DEP decode; 2P(PP4)+1D at C128 with decode request balance (proposed by
  the teammate for p90 48-65, not run); 1P(TP8)+1D (not run).

## Sub-items

### 1P1D vs 2P1D crossover (teammate, cold TP4/DPA prefill)
One prefill is enough up to ~C88; above, 2P1D takes over. Prefill load follows sessions per prefill instance, so one
instance at C64 carries each 2P1D instance's C128 load, and at C88 its C176 load. The teammate predicted the 1P
crossover from the 2P sweep this way before running 1P at C88 (predicted ~28k at p90 42-45; measured 27,453 at 42.8).

### Single PP4 prefill ceiling
One PP4xTP1 prefill topped out at ~3.0 req/s (x ~130k tokens/request) on the teammate stack: C88 -> C112 gave +1.6 %
throughput with 94 % queued windows. That ceiling bounds 4+8 at ~29.5-31k/GPU regardless of decode width. On our later
tuned 4+4 stack the same instance type completed 3.21 req/s (pp-async-batch-depth 1 and PP comm overlap among the
differences; see `prefill-pp4-tp1`). The two req/s figures are not directly comparable: router, MTP depth and the
mean input length differ (~130k tokens/request on the teammate stack vs ~120k on ours).

### 4+4 vs 4+8 (one PP4 prefill, decode 4 or 8 GPUs)
4+4 C64 32,532 and C80 37,310 beat every 4+8 point per GPU (max 29,540 with R2, 31,088 with decode request balance) because 4+8 is prefill-bound while its decode
KV sits at ~18-30 %. 4+4 hits the decode KV ceiling near C80 (teammate kit); our later 4+4 stack moved the peak to C104.

### 2P(PP4)+1D(TP8) as the high-throughput end
38,392 at C176 with decode KV headroom and prefill queues at 44-59 %; C192 saturates both prefills. The teammate's
16-GPU analysis: no better ratio fits in 16 GPUs (3P + a 4-GPU decode would not hold the decode KV).

### Unrun 24-GPU shapes and P:D > 1 / DEP decode
2P8+1D8 and 4P4+1D8 (v0.5.19) and P:D > 1 with DEP decode stayed unmeasured. Published GB300 points with 12:8 (3 x PP4 +
DEP8) are the highest per-GPU GLM-5.2 numbers, and the 16:16 variant was lower per GPU: more decode was not better there.

## Open directions

GLM-5.2 numbers here are priors, not rules.

- Not tried / not isolated: P:D > 1 on the tuned 4+4 recipe and DEP decode (P28, status "not run"; topology fixed by
  the user); 1P(TP8)+1D; 2P(PP4)+1D at C128 with decode request balance; the 24-GPU 2P8+1D8 / 4P4+1D8 shapes (void);
  PP4 vs prefill MTP inside the 2P(PP4)+1D +7.7 % (confounded); which leg binds without PP comm overlap (llr44). No
  ratio comparison was replicated.
- Could flip on another model/hardware (inference): the 1P-vs-2P crossover moves with per-instance prefill capacity
  (TP4/DPA ~C88 vs PP4 C88-C112 here) and with tokens/request; a model with a smaller KV per token or a decode with
  more KV capacity shifts the 4+4 decode ceiling (C80 teammate kit, C104 our stack); GB300 12:8 + DEP8 beat 16:16
  per GPU, so "more decode" was not better there.
- If this lever stalls, consider structurally: decode layout (`decode-dpa-vs-dcp`, `case-dcp-decode-leg`, DEP/mori
  untested), prefill parallelism (`prefill-pp4-tp1`, `prefill-mtp-seed`), cache before ratio (`hicache`,
  `async-cpu-tier`, `context-resend-decode-radix`), routing (`router-r2-decode-demand`, `decode-admission-policy`),
  and placement (`shape-same-vs-cross-node`, `shape-4plus4-pp4-dpa4`).
- Cheap analysis before a GPU run on a new model:
  - Code: SGLang `layers/moe/utils.py` (a2a backend choice, line 41: mori / deepep) for DEP decode; the PD
    early-allocation path on decode (KV reserved at handshake; teammate's explanation, not code-checked here).
  - Upstream: InferenceX PR #4300 (GB300 12:8 DEP8 recipe), Infera PR #209 (ATOM 4:4 DCP4 kit), Infera PR #213
    (decode request balance); search `gh search issues/prs` for mori a2a with MXFP4 MoE on ROCm.
  - Metrics from existing runs: prefill queue fraction and req/s per instance (ceiling ~3.0-3.21 req/s for one PP4
    GLM-5.2 prefill), prefix GPU hit rate and instance imbalance, decode busiest-rank KV p90 and pre-allocation waits.
  - Decisive vs unnecessary (inference from R1/R2/R6): prefill queued > ~75 % with decode KV headroom makes a +1 prefill run decisive; decode KV
    full with prefill rarely queued makes it unnecessary (go to decode capacity instead). A low prefix hit after
    removing prefill points at cache, not the ratio.

## Sources

- Teammate report "2P(TP4)1D(TP8), sglang v0.5.22" (2026-10-20 .. 10-23): performance results, bottleneck analysis,
  1P(TP4)+1D(TP8) C32/C64/C88, PP4 C88/C112/C64/C32, 4+4 C64/C80, 2P(PP4)+1D C176/C192, Pareto shape analysis, decode
  request balance A/B.
- Teammate kit README (Infera PD example kit, inside pack-up llrepro-pp4-dpa4, 2026-10-24), "Reference numbers".
- Teammate result "3P(TP4)1D(TP8) on sglang v0.5.21" (2026-10-14/15), sections 0, 3.4, 4.11 and table C.
- Teammate experiment summary (2026-10-08) "unfinished" table and router-capacity campaign status (2026-09-29).
- Analysis pack-up atom-dynamo-vs-sglang (2026-10-23): REPORT sections 1, 3.1, 3.2, 5.3 (P28); Dynamo reader diff.
- Optimization ledger (OPT_LEDGER, 2026-10-28): rows 37, 37r, 37r2, 44 and section B (P28).
- Pack-up llrepro-c96-bottleneck (2026-10-26), "Bottleneck at C96".
