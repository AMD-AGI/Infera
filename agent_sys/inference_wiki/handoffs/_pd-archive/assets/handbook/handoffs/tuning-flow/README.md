# PD-AgentX tuning flow for a new model (ordered), incl. the objective per phase

## Purpose

What this node is: the ordered procedure that took GLM-5.2 PD-disaggregated AgentX serving from the first C40
pack-up (20,711 tok/s/chip, 2026-09-18) to the best stack (llr37 = the best-stack run, C104, mean of 3 = 48,204
tok/s/chip, 2026-10-27/28), written as a flow a new-model campaign can follow. It is the seed of the agent_sys task
`pd_agentx_tuning` (steps `intake_and_baseline` -> `tune_campaign`).

Transferability: **[agnostic]**. The steps, gates and decision rules do not depend on GLM-5.2; the numbers do. It
applies to any closed-loop, multi-turn, long-context agentic workload served with a prefill leg, a KV-transfer stage
and a decode leg (SGLang PD + Mooncake in our case).

The flow (each step has its own handoff; this node fixes the order and the objective of each phase):

1. **Agree the objective** of the phase (throughput only / latency SLO / correctness gate / publication rules) and
   write it into the brief. **Gate correctness with real MTP acceptance** before any simulated-acceptance perf run.
2. **Fix the measurement protocol and know the noise band** (duration, warm-up, fresh vs warm stack, replicate policy).
3. **Reproduce the strongest known recipe verbatim** on your nodes and use it as the differential reference.
4. **Concurrency sweep** of the reference (bracket the peak).
5. **Locate the binding stage** (queue states, Little's law, matched-load step time).
6. **Attack the binding stage**: capacity probe first, then the leg's levers, ranked by (probability x size) against the
   measured limiter; one variable per run; test each item at the operating point where its bottleneck binds.
7. **Re-sweep concurrency after a structural win or a large capacity / step-time change** (the peak moves); after small
   kept knobs, probe one point above the peak every few levers.
8. **Re-qualify correctness of the final stack** under real acceptance and report the garble-free envelope separately.

Takeaway for a new model: in the GLM-5.2 trajectory (Result A/B; our reading of the table, not a controlled comparison)
the largest jumps came from shape changes (cross-node legs, PP4 prefill, the teammate's 4+4 kit) and kernel work, while
single knobs gave ~1 % each; reproducing the strongest external kit first (37,392 vs the
teammate's 37,310) turned a config argument into a measured base, and one-variable stacking on it gave +28.9 % (to
48,204, mean of 3). But the perf phase ran with correctness waived: the same flags (checked on llr35, = llr37 at C96)
garble with real acceptance (teammate check, second-hand), and the settings with the two suspected garble flags removed
peak at 44,245 (single run, C88; output correctness of that run itself was not re-checked). Agree up front which of the
two numbers the phase is for.

## Tree position

- Parent handoff: `methodology` - Methodology: tuning flow, measurement discipline, bottleneck localization
  (area node; ancestors: `root` - PD-disaggregated AgentX throughput tuning knowledge tree).
- Child handoffs: none (leaf handoff).
- Sub-items covered inline: none in the tree; this handoff covers inline the 25 evidence atoms assigned to it, grouped
  below as "Sub-items" A-F (objective per phase, correctness gate, reproduce-first, per-round design, bring-up ladder,
  phase close-out).
- Cross-links (edges from tree.final.json, `relation -> node_id`):
  - `uses -> correctness-gates` (step 1 and step 8)
  - `uses -> warm-stack-protocol` (step 2)
  - `uses -> measurement-discipline` (step 2, every run)
  - `uses -> gap-analysis-vs-reference` (step 3)
  - `uses -> concurrency-sweep` (steps 4 and 7)
  - `uses -> bottleneck-localization` (step 5)
  - `uses -> idea-ranking-ledger` (step 6)
  - `uses -> campaign-process` (ledger, pack-up, agent teams around the whole flow)
  - `uses -> model-intake` (step 0: characterize the model before the first run)
- Incoming edges (other nodes -> this one): `model-intake` precedes, `measurement-discipline` used-by,
  `campaign-process` used-by, `hicache-size` constrained-by, `sim-acceptance-waiver` related, `bottleneck-history`
  case-of, `glm52-case-study` illustrates.
- Related (not edges of this node): `shape-4plus4-pp4-dpa4` (the stack the flow produced), `sim-acceptance-waiver`,
  `capacity-probe-truncation`, `matched-load-step-time`.

## How to run

`items/command` holds the commands in placeholder form (site-env layering, launch, guard, summary row, log reads).

The steps below are a guide, not a gate: adapt their order and depth to the model and the budget. The agent_sys checks
are a minimum bar (summary.json `status`, README sections, result/env items, no secrets); polishing trivia beyond them is
wasted effort. Firm rules are kept only where they protect safety or correctness (simulated acceptance, garble gates,
shared-host deletes).

**Analysis first when the next step is costly.** Before any GPU-hour run (a new lever, a shape change, a full AgentX
round), spend the cheap analysis listed in `## Open directions`: read the engine code path the lever acts on (LSP /
serena on the engine source), search upstream issues/PRs, and read the traces/logs/metrics of the runs you already
have. Run the experiment only when it can discriminate between named hypotheses. GLM-5.2 positives: the DCP pack fix
(send-boundary instrumentation found 91 % of send time in the GPU pack before any fix, see `dcp-pack-fix`), the
index_share fault (debug agent + disassembly + code read located an eager IDLE draft on stale indexer metadata, see
`index-share-maf`), the PP comm-overlap garble (bisect + code read of the chunk-KV send ordering, see `pp-comm-overlap`).
Negatives (user list, 2026-10-29): a withdrawn chunk-65536 "-9.8 %" attribution, a short-smoke +12 % that vanished, env
vars read nowhere (results void), a fused indexer 1.36-1.40x op speedup that was -1.5 % e2e.

### Step 0 - intake (see `model-intake`)
Write down per-rank weight dtypes, per-token KV cell (incl. index-K and draft KV), feature switches and silent config
defaults before the first launch.

### Step 1 - objective and correctness gate
- Write the objective of the phase into the brief, with its constraints. Phases used on GLM-5.2 (table in Result C):
  "> 23,000 tok/s/chip at C44 then C48" (2026-10-12), "throughput only, latency not a constraint" (2026-10-26),
  "perf phase ignores correctness" (2026-10-28); a teammate's publication phase used the InferenceX rules
  (Sub-item A). Re-read it when a run is proposed that serves a different objective.
- Correctness gate (see `correctness-gates`): run the decode with **real** MTP acceptance (`SGLANG_SIMULATE_ACC_LEN`
  unset) and known-answer probes that reach every prefill and decode rank, then restart the decode with simulated
  acceptance for the perf window. Do not use bitwise text equality as the gate (cold/cold outputs already differ across
  DP ranks); use program-generated answers.
- New stack bring-up: eager decode at low concurrency first, then CUDA graph, then a perf smoke, then full AgentX
  (Sub-item E).

### Step 2 - measurement protocol (see `measurement-discipline`, `warm-stack-protocol`)
- AgentX 3600 s, 10 warm-up requests per lane, fixed client commit and trace set; score = total tok/s over all P+D GPUs.
- Decide fresh vs warm: v0.5.21 rounds used "A1 fresh unscored -> flush both legs -> A2 scored"; the 4+4 campaign used
  one fresh deployment per point, A1 only, and replicated only the best.
- Measure the noise band on the reference config with >= 3 replicates (GLM-5.2: +-0.9 % at C80, +-1 % at C104).
  Treat smaller deltas as unresolved; replicate before keeping.
- Freeze an explicit baseline rule set and restate it whenever it changes (Sub-item D).

### Step 3 - reproduce the strongest known recipe (see `gap-analysis-vs-reference`)
Run the strongest external kit verbatim on your nodes (same image recipe, same site settings, only node addresses and
NICs changed). Accept it as reference when the score lands within the noise band of the published number and qps / ISL
match; then gap-analyze your own stack against it stage by stage before adding anything (Sub-item C).

### Step 4 - concurrency sweep (see `concurrency-sweep`)
Sweep from below the expected knee, step ~8 lanes (4 near the peak; GLM-5.2 values, adjust), bracket the peak on both sides, read qps, mean ISL,
TTFT and the decode prealloc-wait fraction with the score.

### Step 5 - locate the binding stage (see `bottleneck-localization`)
Order used (Sub-item D): (1) per-DP decode pool occupancy split running vs in-flight from logs + 5-s `/metrics`;
(2) code read of admission / retraction; (3) Little's-law residence per phase; (4) upstream PR map; (5) ranked lever
table with risk and setting method; (6) rounds whose telemetry separates their hypotheses.
Reading order per run (from a 2026-09-20 saturation analysis): (1) tok/s/chip, output throughput, records profiled;
(2) TTFT p50/p90 and error count; (3) effective prefill / decode concurrency; (4) aggregate vs per-user active decode
throughput; (5) theoretical vs actual cache hit and cache usage; (6) ITL last, labelled as conditioned on reaching
generation.

### Step 6 - attack it
- Start with the cheap analysis (code path, upstream issues/PRs, existing traces; see `## Open directions`) and write
  down the hypotheses the run should separate; skip the run if the analysis already decides it.
- Causal probe first when two legs could bind (`capacity-probe-truncation`).
- Rank candidate levers by (probability of a gain x expected size) against the measured limiter, not by their gain on
  someone else's stack; keep one ledger row per lever (`idea-ranking-ledger`).
- A first-order model "throughput ~ 1 / decode step" ranks decode-step levers and shows when a target is unreachable
  with them (Sub-item D).
- One variable per run against the named reference. What helped on GLM-5.2: a site file per run layered on the parent,
  a dryrun of the rendered launch (it catches env vars that nothing reads), and a guard that stops the client if the
  decode stops batching (saves machine time).
- Reserve part of the budget for exploratory runs. When about three consecutive kept-or-neutral one-knob runs each
  gain less than ~2x the noise band (GLM-5.2: < ~2 %), and in any case every ~5 scored runs, step back: re-locate the binding stage (step 5) and consider a structural option (see `## Open directions`).
- Test each lever at the operating point where its bottleneck binds (prefill levers where prefill binds, decode levers at
  the high-throughput point); accumulate gains, re-sweep later.

### Step 7 - re-sweep after a structural win or a large capacity / step-time change
After a structural win or a lever that changes KV capacity or step time a lot, re-run step 4 and step 5 (after small
kept knobs, keep stacking and probe one point above the peak every few levers; GLM-5.2 stacked nine kept or neutral
levers at C80, llr3 -> llr21, before sweeping C88 / C96): in a closed loop the queue moves to the
adjacent stage when one stage gets faster (Result B, llr3 -> llr7).

### Step 8 - re-qualify the final stack
Re-run the correctness gate of step 1 on the final stack under real acceptance. Report both numbers: the perf stack
(simulated acceptance) and the garble-free envelope (same flow, unsafe flags removed, its own concurrency peak). Tag
every lever with its publication compliance as you go (Sub-item A).

Decision rule (a default, adjust to the noise you measured): keep if the gain exceeds the noise band and survives a replicate, and qps / TTFT / stage
histograms move the same way (score ~ qps x mean ISL, the mix varies > 3 %); reject if worse beyond the band; otherwise
neutral (carry only if it frees a resource a later lever needs). Close each phase with an explicit open list.

## Result

All scores: AgentX total tok/s per GPU over all P+D GPUs (tok/s/chip), 3600 s, MTP/EAGLE with **simulated acceptance**
(`SGLANG_SIMULATE_ACC_LEN` 3.61 at EAGLE 5/1/6, 2.99 at K3 = EAGLE 3/1/4) unless stated: timing only, no correctness
claim. Single runs unless stated. Noise: +-0.9 % at C80 (3 runs each of two configs), +-1 % at C104 (3 replicates:
48,713 / 48,103 / 47,795); the closed-loop mix differs > 3 % between runs.

### A. Trajectory of the flow on GLM-5.2 (milestones)

| date | phase / step | run (label) | score | reference | delta | status | evidence |
|---|---|---|---|---|---|---|---|
| 2026-09-18 | first pack-up, 1P1D same-rail, C40 | - | 20,711 | - | - | info | experiment |
| 2026-10-12 | v0.5.21 same-node, warm protocol, objective "> 23,000 at C44 then C48" | q1 C48 (decode max_running 96, prefill mem 0.88) | 22,306 | e2g A2 C40 22,114 | +0.9 % | kept | experiment |
| 2026-10-21 | shape change: cross-node 1P1D P4D4 | g3x1 C56 | 25,524 / 25,376 | same-node C56 mean 21,289 | +14-20 % | kept | experiment |
| 2026-10-23 | shape change: PP4 prefill + DCP4 decode (user directive: PP for prefill imbalance) | ppdc2 C72 | 31,128 | DCP4 1P1D 25,197 | +23.5 % | kept | experiment |
| 2026-10-23 | step 3: reproduce the teammate's 4+4 kit (PP4 prefill + DPA4 decode) | llr1 C80 | 37,392 | teammate 37,310 | +0.2 % | base | experiment |
| 2026-10-24 | step 6: KF decode kernels, custom AR, top-k | llr7 C80 | 41,679 | llr3 37,743 | +10.4 % | kept | experiment |
| 2026-10-26 | step 7: re-sweep | llr24 C96 | 44,432 | llr23 C88 44,233 | +0.45 % | kept | experiment |
| 2026-10-26 | step 6: MTP K3 | llr27 C96 | 46,565 | llr24 44,432 | +4.8 % | kept | experiment |
| 2026-10-27 | step 7: re-sweep | llr37 C104 x3 | 48,204 (mean of 3) | C96 mean 47,897 | +0.6 % | kept (best) | experiment |
| 2026-10-28 | step 8: garble-free envelope (suspected garble flags removed; output not re-checked) | llr48 C88 | 44,245 | 48,204 | -8.2 % | open | experiment |

`items/result/trajectory.csv` has the same rows.

### B. One-variable stacking on the reproduced reference (step 6, 4+4 kit, cross-node)

llr = run id of the 4+4 reproduction campaign. C80 unless stated.

| run | one variable vs previous | score | delta | status |
|---|---|---|---|---|
| llr1 | reproduce the teammate's kit | 37,392 | base | base |
| llr3 | index_share_for_mtp_iteration true (both legs) | 37,743 | +0.9 % | kept |
| llr5 | KF decode kernels (sparse MLA, indexer, MoE; a kernel team's overlay) | 40,777 | +8.0 % | kept |
| llr6 | decode custom all-reduce | 40,937 | +0.4 % | kept |
| llr7 | decode `SGLANG_OPT_USE_TOPK_V2=false` (KF top-k engages) | 41,679 | +1.8 % | kept |
| llr11 | prefill `--pp-async-batch-depth 1` | 42,506 | +2.5 % | kept |
| llr13/14 | decode `--stream-interval 30`, `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8` | 43,043 | ~+1 % (noise level) | neutral-kept |
| llr21 | prefill `SGLANG_PP_COMM_OVERLAP=1` | 43,399 (mean of 3) | +1.7 % | kept (garble contributor, see Watch out) |
| llr23 / llr24 | C88 / C96 | 44,233 / 44,432 | +1.9 % / +0.5 % | kept |
| llr27 | MTP K3 (EAGLE 3/1/4) | 46,565 | +4.8 % | kept |
| llr29 | + draft MoE online FP8 | 47,014 | +1.0 % | kept |
| llr32 | + aiter BF16 GEMM retune (75 shapes) | 47,447 | +0.9 % | kept |
| llr33 | + decode mem 0.95 | 47,957 | +1.1 % | kept |
| llr35 / llr35r | + 2nd GEMM csv; replicate | 47,843 / 47,950 | neutral (spread +-0.1 %) | kept |
| llr37 (+ r, r2) | C104 | 48,713 / 48,103 / 47,795 (mean 48,204) | +0.6 % (mean vs C96 mean) | kept (best) |

Measured and not kept (same flow): decode radix + session affinity -4.0 %, graph capture 11 sizes -8.9 %,
pp-async-batch-depth 2 -1.5 %, Infera PR #209 MLA bmm configs +0.9 % (in noise), C112 -6.3 %, prefill chunk 16384 -2.2 %.

Step 5/7 evidence that the queue moves after a stage gets faster (llr3 -> llr7, C80): decode step p50 70.1 -> 50.5 ms,
running per rank 13.0 -> 10.5, prefill queue-req mean 1.17 -> 2.87, prefill pending-token mean 148k -> 367k, decode
transfer-req per rank 3.0 -> 4.5, prealloc frac>0 0.17 -> 0.24; score +10.4 % (qps +6.6 %). Prefill values are
the PP0 stage over ~43-min steady windows of the per-run bottleneck reads (the pack-up README summary line quotes
1.2 -> 2.2 and 148k -> 289k from another reduction; direction is the same). Mechanism not established.

Step 5 verdict at C96 (llr24): decode-bound (decode GPU 100 %, VRAM 286-288 / 288 GiB, KV usage 0.90, prealloc waits
59 % of the time; prefill GPU 61-81 %).

### C. Objective per phase (what the brief said, and what it cost)

| date | objective written into the brief | consequence |
|---|---|---|
| 2026-10-12 | score > 23,000 at C44, then C48; warm-stack protocol (A2 scored) | not reached: best 22,306 at C48 (C44 21,862, C52 21,418); limiter at C44-C52 was the prefill side (queue + KV send); decode max_running 96 needed (C48: one DP rank ran 18 > the old 16/DP cap) |
| 2026-10-22 | user directive: prefill load imbalance -> use PP on the prefill rather than tuning the router | ppdc2 31,128 at C72 (+23.5 % vs DCP4 1P1D 25,197); sweep C56 27,426 / C64 29,817 / C72 31,128 / C80 31,076 (single runs) |
| 2026-10-24 | order: (1) reproduce the teammate's 4+4 kit, (2) own e2e options one at a time, (3) kernels | llr1 37,392 -> llr7 41,679 |
| 2026-10-26 | throughput only, latency not a constraint, 4+4 topology fixed | concurrency pushed C80 -> C104; P:D ratio / DEP decode marked "NO: topology fixed at 4+4 (user)" in the ledger |
| 2026-10-28 | perf phase ignores correctness, after ~8 runs (llr44-llr48) went to a garble-free config | llr49 / llr48r cancelled; garble-free envelope left at single runs |
| 2026-10-27/28 (teammate, publication) | InferenceX rules (Sub-item A) | KF kernels, FP8 draft, mounted GEMM csvs, replaced model file, PP comm overlap and decode custom AR not usable for publication |

### D. Garble-free envelope (step 8; prefill `SGLANG_PP_COMM_OVERLAP` unset, decode custom AR off)

The two flags were removed because a teammate's bisect (second-hand) named them as the garble contributors; output
correctness of llr44-llr48 was not checked with real acceptance, so "garble-free" means "suspected flags removed".

| run | CONC | score | 1800-s KV-wait timeouts | note |
|---|---|---|---|---|
| llr44 (overlap off only) | 104 | 41,457 | 12 | -14.4 % vs C104 mean of 2 48,408 |
| llr45 / llr45r | 104 | 42,186 / 37,919 | 14 / 17 | -10 % replicate spread |
| llr46 | 96 | 42,543 | 5 | |
| llr48 | 88 | 44,245 | 1 | best garble-free, single run |
| llr47 | 112 | 39,475 | 21 | |
| reference llr37 / llr37r (overlap on) | 104 | 48,713 / 48,103 | 3 / 4 | |

Real-acceptance check of the llr35 stack (same flags as llr37, C96; a teammate, 2026-10-27, second-hand): 200-prompt probe 10 garbled; long-context
needle 13/64 at 16k and 2/16 at 86k vs 64/64 on the reference.

## Environment

Placeholder environment (details in `items/env/environment.md`): 1P1D PD on two 8-GPU MI355X (gfx950) nodes,
`<prefill-node> -> <decode-node>` over Mooncake RDMA (one ionic NIC per GPU), or both legs on one `<tuning-node>` (KV
over HIP IPC/XGMI) in the same-node phase. Model GLM-5.2-MXFP4 (`${MODEL_DIR}`). `${IMAGE}` = SGLang-based ROCm image +
local patches: sglang 0.5.21.dev20261008+g11b1fb21de (v0.5.21 phase), sglang 0.5.22.dev20261018+g8dee3f6bdb (image
rebuilt from Infera fdbafb60 `deploy/docker/Dockerfile.sglang`, 4+4 phase). Client: InferenceX AgentX agentic-coding
replay (InferenceX 918524ff) driven by AIPerf.

## Watch out

- **Simulated acceptance is not correctness.** Every perf number above used `SGLANG_SIMULATE_ACC_LEN`; the best stack
  garbles with real acceptance. Run the step-1 gate on every new stack and step 8 at the end; publish both numbers.
- **Objective drift costs machine time.** ~8 runs went to a garble-free config in a phase whose objective was throughput;
  and an "unsafe" lever can cost far more at the final operating point than it gained where it was tested (PP comm
  overlap: +1.7 % at C80, its removal -14.4 % at C104; mechanism not measured).
- **Single runs.** Most stacking steps are single runs; gains of +1-2 % are inside or at the edge of the +-1 % band
  (C104 single +1.7 % became +0.6 % on the mean of 3).
- **Multi-variable rounds are not attributable** (a DCP round that changed node, driver, debug agent, two knobs and code
  at once). Mark them as such.
- **Reproduction is not identity**: the rebuilt image had a different image ID and one patch applied at a +3 line offset;
  state such differences.
- **Mix drift**: score ~ qps x mean ISL; read qps, ISL, TTFT and stage histograms with the score.
- **Publication rules** can forbid the levers that gave the gain (monkey-patched kernels, draft quantization, mounted
  config files, engine patches, FLOP-reducing tricks); tag compliance per lever from the start.
- The queue moves upstream when the decode gets faster; re-locate the bottleneck after every structural win or large kept change.
- Open: second-hand items (teammate's staged plan, Pareto method, InferenceX rule reading) were not re-verified here.
- Full list: `items/watchout`.

## Open directions

GLM-5.2 numbers here are priors, not rules.
- Not tried / not isolated: P:D > 1 and DEP decode on our stack (topology fixed at 4+4 by the 2026-10-26 brief;
  teammate 2P1D won above ~C88, GB300 Dynamo 3xPP4 + DEP8 at 55-64K, see `shape-pd-ratio-instances`); the binding limit
  of the PP4+DCP4 plateau (C72-C80); the cause of the garble-free settings' KV-wait timeouts and -10 % replicate spread;
  why PP comm overlap costs -14.4 % at C104 (unmeasured); the mechanism of the queue move llr3 -> llr7; whether the
  Little's-law "KV send" residence is wire time or wait-for-ack; the 10-28 open list (llr51r, prefill mem 0.91, GEMM
  bucketed retune, verify-graph trace, HiCache load timing per PP stage, KF fused indexer port).
- Could flip on another model/hardware (inference): "shape changes and kernels beat knobs" rests on one trajectory and
  is our reading, not a controlled comparison; the final limiter (decode KV capacity) follows from GLM-5.2's KV cell and
  MI355X HBM; K3 vs K5 rests on simulated acceptance; the throughput ~ 1 / decode step model ignores prefill limits.
- If one-knob stacking stalls (several runs in the noise band): re-run step 5 and consider structure -
  `shape-pd-ratio-instances`, `deployment-shape`, `decode-dpa-vs-dcp`, `prefill-pp4-tp1`, `async-cpu-tier`,
  `context-resend-decode-radix`, and the open items in `case-open-items` / `idea-ranking-ledger`.
- Cheap analysis before a GPU run on a new model: (1) code read (LSP/serena) of the decode admission / prealloc /
  retraction path and of the lever's own entry point; confirm every env var and flag is read (a dryrun of the rendered
  launch plus a grep of the engine source). (2) Upstream: `gh search issues/prs` for the lever; GLM-5.2 examples were
  sglang PR #42553 (GTT HiCache), Infera PR #209 (ATOM recipe analysis; its MLA bmm configs +0.9 %, in noise), Infera
  PR #210 (reference v0.5.22 4+4 PD example kit; its Pareto points).
  (3) Existing logs/metrics: per-DP pool occupancy (running vs in-flight), Little's-law residence per phase, prealloc-wait
  fraction, KV usage, step time at matched load. Decisive vs unnecessary: if the lever's stage is not the binding one
  (e.g. RDMA at ~8 % of line rate) the run is unnecessary; if the first-order model predicts the target out of reach,
  move to a structural option; run only when two named hypotheses predict different stage histograms.

## Sub-items

### A. Objective per phase and publication rules
- Agree the objective function explicitly per phase (throughput vs latency SLO vs correctness gate) and write it into
  the brief; drift costs machine time (user 2026-10-26, 2026-10-28).
- Publication target InferenceX (teammate's reading of InferenceX main 7ca692b9, 2026-10-27/28, second-hand): only
  CI-produced results via recipe PRs; SGLang rules apply to Dynamo / Infera deployment layers: upstream lmsysorg image,
  no engine patches without a waiver, config first in the SGLang cookbook; fresh deployment per point; synthetic
  acceptance injected from a golden distribution (GLM-5.2 thinking_on K=5 -> 3.61, K=3 -> 2.99); agentic GSM8K eval
  >= 0.90 at the highest concurrency; DRAM budget 1,499 GB per 4-GPU server (`dram-utilization` 1.0); no FLOP-reducing
  tricks, draft at published precision, no monkey-patching or overwriting container files.
- Compliance of the llr37 stack (teammate's analysis, inference): not allowed - KF kernels via sitecustomize
  (monkeypatch), FP8 draft MoE (`SGLANG_GLM_NEXTN_MOE_PTPC=1`; NextN published BF16), aiter GEMM csvs mounted into the
  image (waiver), a replaced model file (engine patch), PP comm overlap and decode custom AR (garble, eval would fail);
  questionable - `index_share_for_mtp_iteration=true` (FLOP reduction); allowed - K3, decode mem 0.95,
  `--stream-interval 30`, `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8`, `--pp-async-batch-depth 1`, HiCache 250 GB/rank.
- (Teammate's analysis, second-hand.) The dashboard's default frontier uses E2E-normalized interactivity p90 (includes
  TTFT). Recomputing the teammate's 7
  published points on that axis, 1P1D balanced C88 (31,088) drops off the frontier (dominated by 4+4 C80 37,310); the
  lever becomes the TTFT tail (prefill queueing, shortest-prefill-first pushing long cold first turns back).
- Pareto construction (teammate, second-hand): tok/s/GPU vs interactivity p90, concurrency points roughly geometric
  (x0.7) from the throughput peak down, different topologies per segment (2P1D high end, 4+4 middle, 1P1D balanced at
  high interactivity), the curve as an envelope; after the first Pareto, each optimization measured once at its most
  sensitive point, gains accumulated, then a second Pareto.

### B. Correctness gate before perf (teammate's campaign, second-hand)
Each campaign point first ran the decode with real MTP acceptance and known-answer long-prefix probes covering all P and
D ranks (16/16 over 8 P and 8 D ranks; a 136-request answer check with cross-rank pairs: 0 transfer errors, one recurring
wrong answer unrelated to transfer), then restarted the decode with simulated acceptance 3.61. Limited probes are not a
full accuracy regression.

### C. Reproduce first, then gap-analyze
- llr1 reproduced the teammate's 4+4 C80 kit (PP4xTP1 prefill, DPA4 decode, router R2 on) on our nodes: 37,392 vs
  37,310 (+0.2 %), qps 2.557 vs 2.553, ISL 116.0k vs 115.9k (single run).
- Our own stack on the same nodes was ppda1 34,288; adding router R2 (decode-rank choice by demand) gave ppda3 36,543
  (TTFT p90 22.95 -> 10.04 s): the gap to the reference was almost all R2.

### D. Round design
- Diagnostic order (v0.5.21 capacity campaign): occupancy -> admission code -> Little's law -> PR map -> ranked levers ->
  rounds whose telemetry separates hypotheses. Little's-law split C40 vs C44 (warm): prefill queue 0.97 vs 2.26 s,
  forward 2.06 vs 3.05 s, KV send (in-flight) 2.95 vs 5.25 s; whether in-flight residence is wire time or wait-for-ack
  was not resolved.
- Baseline rule frozen 2026-10-20 (v0.5.21): GTT HiCache (sglang PR #42553, prefill `HSA_USERPTR_FOR_PAGED_MEM=0`,
  260 GB/rank), triton DSA, index_share true, decode custom AR on, decode tokenizer/detokenizer workers 4/4,
  `XFER_SHARD=dest` (env var of a local transfer-shard patch, see `sender-queue-shard`; renamed here), idlefix.
- Planning model (DCP4 same-node, 2026-10-21): throughput ~ 1 / decode step from r2 (17,053 at 66.5 ms/step) predicted
  custom AR alone ~62.7 ms -> ~18.1k; measured r4 (custom AR on) 18,321. None of the validated knobs reached 20k; the
  structural gap was the decode step (PD 66.5 ms vs mixed ~53 ms at matched N). The model ignores prefill limits.
- Ranking after an external review (28 ideas, none measured on our stack) leaned on llr7 facts: decode KV usage mean
  0.81-0.83 (>= 0.95 for 25-28 % of the time), decode step 51 ms, prefill PP stages 71-76 % busy with 88-101 ms CPU
  handshake gaps, RDMA 8 % of line rate. Order: graph capture set -> decode mem -> PP async depth -> decode radix ->
  stream interval -> CLIP 8 -> verify-graph breakdown -> INT4 quick reduce, K3.
- Matched-load step comparison (a teammate's DCP4 plan A, second-hand, 2026-10-23): DCP4 decode 30,903 vs DPA4 37,310
  at C80 (-17.2 %, rejected); at about equal load (52-53 running) the step was 92 ms (DCP4) vs 71 ms (DPA4), and DCP4 KV
  still bound (a rank > 0.9 for 66 % of the time); GSM8K 0.9712 / 0.9697 with real acceptance. Our own DCP4 runs stayed below DPA4 as well (25,197 vs 26,321).
- A teammate's staged plan (second-hand, partly superseded): reference -> router first-pick score -> decode radix ->
  decode affinity -> DSA backend -> P8D4 -> 2P1D -> 4P1D, one layer per stage, freezing the winner.

### E. Bring-up ladder for a new stack (DCP4 runbook, code-read)
(1) smoke with eager decode, no simulated acceptance (a one-number math prompt, one 32K random prompt, 16 new tokens);
(2) passkey 8K / 34K / 96K, each sent several times so the router spreads them over prefill ranks; (3) repeat with the
decode CUDA graph (capture can take ~30 min); (4) GSM8K vs a reference server; (5) perf smoke with simulated acceptance
3.61, AgentX C16 short window; (6) stress; (7) acceptance debugging only if needed. Keep eager steps at low concurrency:
the eager path built the page table at full width (later runtime OOM in the DCP decode).

### F. Close each phase with an open list
v0.5.21 phase close: same-node C56 RDMA vs HIP IPC control, index_share true vs false at matched load, a second G3
bring-up, cross-node C52. 4+4 phase close (2026-10-28, machines released): llr51r replicate (decode mem 0.96, 48,806
single), prefill mem 0.91, prefill GEMM bucketed retune, verify-graph trace, HiCache load timing per PP stage, KF fused
indexer port, decode re-tokenization.

### Using this flow as an agent task
The agent_sys package `pd_agentx_tuning` follows the task-from-history method (Infera PR #208): one large AI task whose
readme carries the method, split only where a GPU-expensive checkpoint or a separately consumed artefact exists (here:
`intake_and_baseline` -> `pd_baseline`, then `tune_campaign` -> `pd_lever_finding` / `pd_tuned_stack`).

## Sources

- Weekly report 2026-10-19..26 (main results, phases, stacking table).
- Optimization ledger (OPT_LEDGER, sections A, A2, B, F) and priority plan after the ATOM/Dynamo review (2026-10-24).
- Pack-up llrepro-pp4-dpa4 (2026-10-24): README results, notes section 3, results summary.
- Pack-ups llrepro-kf-ar-topk (2026-10-24, bottleneck tables), llrepro-c104-conc (2026-10-27, site files).
- Pack-up v0521-cap-c44c48 (2026-10-13): R3 capacity levers section 5, R2 occupancy logs, PLAN v1-v5, working process N1.
- Pack-up dcp4-pd (2026-10-22): t4 runbook steps, r5 plan section 3.
- Handoff tune.p4p4 (2026-10-22) section 5; project brief backups (status 10-23 .. 10-28, baseline rule 10-20).
- Teammate notes: InferenceX publish plan (2026-10-27, sections 0, 2, 3, 5.8), 2P1D v0.5.22 README (concurrency points),
  handoff 2026-10-24 section 1, DCP4 analysis 2026-10-22, correctness gates (router-capacity campaign b2/b4,
  b4-align), session-affinity follow-up plan.
- Infera PR #208 (agent_sys task-from-history skill).
