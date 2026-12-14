# Methodology: tuning flow, measurement discipline, bottleneck localization

## Purpose

What this node is: the **area overview** of the methodology branch of the PD-AgentX knowledge tree. It holds no lever
of its own; it groups five handoffs that together say *how* to run a throughput campaign on a prefill/decode
disaggregated (PD) deployment of a new model, independent of which levers end up paying:

| child handoff | one-line role |
|---|---|
| `model-intake` | characterize the model before the first run (dtype inventory, per-token KV cell, compute budget, feature switches, silent defaults) |
| `tuning-flow` | the ordered flow (steps 0-8) and the objective agreed per phase; seed of the agent_sys task `pd_agentx_tuning` |
| `measurement-discipline` | is a delta real: one variable per run, live-config proof, noise band and replicates, warm vs fresh protocol, multi-metric judgement, metric semantics |
| `bottleneck-localization` | name the binding PD stage: five queue states, Little's-law residence with closure, resource evidence, matched-load step time, "move it to confirm" |
| `campaign-process` | how the multi-week campaign is organised: ranked idea ledger, adversarial research, debug loop, agent teams, pack-up and upstream |

Where it applies: any closed-loop, multi-turn, long-context agentic workload (InferenceX AgentX here) served with a
prefill leg, a KV-transfer stage and a decode leg; any model, any parallel shape, any engine that exports per-stage
queue gauges and latency histograms. Transferability: **[agnostic]**. The GLM-5.2 numbers quoted below are examples
and do not transfer (they are GLM-5.2-MXFP4 on MI355X, SGLang + Mooncake, simulated MTP acceptance).

Takeaway for a new model (one paragraph): do the intake card first; agree and write the objective of the phase
(throughput only, latency SLO, correctness gate, publication rules) and gate correctness with **real** acceptance
before any simulated-acceptance perf run; measure the noise band with unchanged replicates; reproduce the strongest
known recipe verbatim and use it as the differential reference; sweep concurrency; locate the binding stage with
queue states plus resource evidence; attack only that stage, one variable per run proven by a launch-command token
diff and a live-config audit; keep a change only above the noise band and with qps / ISL / TTFT / stage histograms
agreeing; re-sweep and re-locate after a structural win or a large kept change (the queue moves); keep every idea in one ranked ledger; pack
up each milestone; re-qualify correctness of the final stack. On GLM-5.2 the campaign run along this flow (many levers; not attributable to the flow itself) took the reproduced reference
(llr1 = the teammate's 4+4 kit reproduced on our nodes, 37,392 tok/s/chip at C80) to the best stack (llr37 = best-stack
run, C104, mean of 3 = 48,204, +28.9 %), and the campaign as a whole from 20,711 (C40, 2026-09-18). The same flow also
showed its main hole: the perf phase waived correctness, and the best stack's flags garble under real acceptance
(teammate check, second-hand); the settings with the two suspected flags removed peaked at 44,245 (llr48, C88, single
run, output not re-checked).

## Tree position

- Parent handoff: `root` - PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on MI355X,
  SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip).
- This node: `methodology` (kind: area). Its own content is the decision guide, the comparison table and the
  cross-cutting lessons below.
- Child handoffs (read their README for content; ids exactly as in tree.final.json):
  - `model-intake` - Model intake: characterize a new model before tuning (dtype inventory, KV cell, compute budget,
    feature switches, silent defaults).
  - `tuning-flow` - PD-AgentX tuning flow for a new model (ordered), incl. the objective per phase.
  - `measurement-discipline` - Measurement discipline: is a delta real? (its own child handoff: `warm-stack-protocol`).
  - `bottleneck-localization` - Locate the binding PD stage (queue states, Little's law) (its own child handoffs:
    `capacity-probe-truncation`, `gap-analysis-vs-reference`, `bottleneck-history`).
  - `campaign-process` - Campaign process: idea ranking ledger, adversarial research, debug loop, agent teams, pack-up
    and upstream.
- Sub-items covered inline at this node: none (the area node has no non-handoff children). The fine-grained
  sub-items of the branch live inside the children: `one-variable-discipline`, `live-config-verification`,
  `noise-replicates`, `judge-beyond-score`, `metric-semantics` (in `measurement-discipline`);
  `matched-load-step-time`, `request-tracing` (in `bottleneck-localization`); `idea-ranking-ledger`,
  `research-adversarial-verify`, `debug-loop`, `agent-team-ops`, `packup-upstream` (in `campaign-process`).
- Cross-links of this node (edges in tree.final.json): none. Edges among the children (from their summaries):
  `model-intake precedes -> tuning-flow`; `tuning-flow uses -> model-intake, measurement-discipline,
  bottleneck-localization, campaign-process, idea-ranking-ledger, warm-stack-protocol, gap-analysis-vs-reference,
  concurrency-sweep, correctness-gates`; `measurement-discipline related -> bottleneck-localization`;
  `campaign-process related -> measurement-discipline`; `bottleneck-history case-of -> tuning-flow`.
- Main edges out of the branch: `bottleneck-localization skill -> llm-pd-bottleneck-finder`; `debug-loop skill ->
  iterative-debug-loop`; `packup-upstream skill -> experiment-result-packup, open-source-pr`;
  `model-intake feeds -> decode-kv-capacity, prefill-step-anatomy, decode-step-anatomy, memory-accounting`;
  `measurement-discipline related -> score-anatomy`.

## How to run

The branch is applied in the order of `tuning-flow`; the other four children are the instruments that each step
calls. `items/command` is a dispatcher that names the child command for every step (it calls the children's
`items/command` scripts under `${KB_DIR}` = `<handbook>/handoffs`, i.e. the skill directory's `handoffs/`, or
`$AGENT_SYS_TASK_PACKAGE/assets/handbook/handoffs` in a task run).

The tables and steps below are guidance, not gates. The checks in the task (summary fields, live audit, token diff)
are a minimum bar that saves tokens and GPU hours; polishing trivia beyond them is a waste. The hard lines are safety
(no deletion outside your own work dir, disk checks) and correctness (simulated acceptance is never correctness;
a knob counts only when the running process shows it). GLM-5.2 results are priors to test, not rules to follow.

### Decision guide (which child applies when, in what order, with its measured effect on GLM-5.2)

| order | when | child (part) | output worth having before moving on | measured effect / what it caught on GLM-5.2 | evidence |
|---|---|---|---|---|---|
| 0 | once per model, before run 1 | `model-intake` | intake card C1-C8: weight dtype per group (target vs draft), KV cell per pool, T and G of the decode shape, per-layer op table, feature flags as default / launcher / live | KV cell 55,224 B/token by arithmetic vs 55,228 measured (0.01 %) + 708 B/token draft pool; only target routed experts MXFP4 (draft experts, attention, indexer bf16); `index_share_for_mtp_iteration` true in config.json (an empty override meant ON); NextN draft silently lost shared-experts fusion | experiment + code-read |
| 1 | start of every phase | `tuning-flow` step 1 (+ `correctness-gates`) | objective written into the brief; real-acceptance correctness gate passed | objective drift cost ~8 runs (llr44-llr48) in a throughput phase; best-stack flags garble under real acceptance (llr35 check: 10 of 200 probe prompts garbled; needle 13/64 at 16k), second-hand | experiment + second-hand |
| 2 | once per stack / node pair / image, before the first A/B | `measurement-discipline` (`noise-replicates`, child `warm-stack-protocol`) | protocol fixed (fresh A1 vs warm A2, 3600 s); spread from 2-3 unchanged replicates | +-0.9 % at C80, +-1 % at C104 (48,713 / 48,103 / 47,795); identical argv on two nodes -9.3 %; warm A2 22,114 vs fresh A1 19,640 (+12.6 %) on one same-node stack | experiment |
| 3 | when a stronger external number exists | `tuning-flow` step 3 -> `bottleneck-localization` child `gap-analysis-vs-reference` | reference kit reproduced within the noise band (score, qps, ISL); stage-by-stage gap list | llr1 37,392 vs teammate 37,310 (+0.2 %), qps 2.557 vs 2.553; own stack ppda1 34,288 gap located in decode pre-allocation wait -> router R2 gave 36,543 (+6.6 %) | experiment |
| 4 | after the reference, and again after a structural win or a large capacity / step-time change | `tuning-flow` steps 4 / 7 (`concurrency-sweep`) + `bottleneck-localization` prealloc gauge | concurrency peak bracketed on both sides | best-stack peak at C104 (C96 47,897 mean, C104 48,204 mean, C112 45,668); prealloc-wait 0.35 / 0.58 / 0.73 / 0.90 at C96 / C104 / C108 / C112 | experiment |
| 5 | at every operating point | `bottleneck-localization` | five-state table, Little's-law residences with closure, two resource evidences, a "move it" confirmation | closure 0.05-0.28 s over 9 windows; capacity probe (child `capacity-probe-truncation`): prefill-only freed KV 25,905 vs 22,306 (+16.1 %), capped control 22,489 -> prefill KV capacity, not MoE compute; the binding stage differed at each of seven successive reads (child `bottleneck-history`) | experiment |
| 6 | for every candidate lever | `campaign-process` (`idea-ranking-ledger`, `research-adversarial-verify`) | ledger row; candidates ranked by probability x size against the measured limiter; research claims re-derived by a verifier | 10 of 14 runs sourced from external recipes or the teammate kit were rejected, neutral or failed (own count, depends on source tagging); 3 of 4 peer-kit env deltas were no-ops (greps, no runs); 4 decision-relevant research claims refuted before GPU time | experiment + code-read |
| 7 | every run | `measurement-discipline` (`one-variable-discipline`, `live-config-verification`, `judge-beyond-score`, `metric-semantics`) | site file = parent + one change; dryrun token diff; live audit (server args, container env, router config, per-rank engagement line); one summary row (score, qps, ISL, TTFT, TPOT, hits, stage p50/p90) | llr2 (decode mem 0.95): score -3.7 % but qps +2.4 %, TTFT p90 6.51 vs 10.14 s, ISL -6.0 %; no-op knobs found (env read nowhere, module path absent, presence-only getenv, renamed env) | experiment + code-read |
| 8 | when a run crashes, garbles or regresses | `campaign-process` (`debug-loop`) | written pass/fail target, known-good reference, one change per pass, >= 3 evidence sources | method; a single surviving config diff was not the cause in one case (non-deterministic defect) | experiment |
| 9 | each milestone | `campaign-process` (`packup-upstream`) | pack-up with seven essentials, cold-read sha256 check; upstream PR only with isolated evidence after a duplicate search | upstream round: 11 owned core PRs (5 ready, 6 draft) + 2 issues; 7 local patch families already covered upstream | experiment |
| 10 | end of the campaign | `tuning-flow` step 8 | final stack re-qualified with real acceptance; garble-free envelope measured at its own peak | perf stack 48,204 (C104, simulated acceptance) vs suspected-flags-removed settings 44,245 (C88, single, -8.2 %) | experiment + second-hand |

### Procedure (ordered)

0. Analyze before any costly run (every lever that costs GPU hours): name the competing hypotheses, then combine
   (a) a code read of the engine path (LSP / serena symbols), (b) an upstream search (`gh search issues/prs`,
   changelogs), (c) the run's own traces, logs and 5-s metrics. Book the GPU run only when its outcome can separate
   the named hypotheses. GLM-5.2 examples: send-path sub-timers showed the DCP pack at 91 % of send time before any
   fix (`dcp-pack-fix`); a one-knob bisect plus a code read located the index_share fault in a stale-metadata idle
   draft (`index-share-maf`); see `## Open directions` for the negative cases.
1. Intake (`model-intake`): fill the card; prove each feature flag from the running engine on both legs.
2. Objective and gate (`tuning-flow` step 1): write the phase objective and its constraints into the brief; run the
   correctness gate with `SGLANG_SIMULATE_ACC_LEN` unset; only then restart with simulated acceptance for timing.
3. Protocol and noise (`measurement-discipline`): fix window (3600 s), warm-up (10 requests per lane), fresh vs warm;
   2-3 unchanged replicates of the reference; write the spread into the ledger header.
4. Reference (`tuning-flow` step 3, `gap-analysis-vs-reference`): reproduce the strongest recipe verbatim; accept it
   when score, qps and ISL land within the band; gap-analyze your stack against it per stage before adding levers.
5. Sweep (`concurrency-sweep`): bracket the peak; read the decode pre-allocation-wait fraction with the score.
6. Localize (`bottleneck-localization`): five states, residences, closure, two resource evidences, confirm by moving
   it (one-leg probe, P:D change or concurrency step, prediction written first).
7. Rank and run (`campaign-process`, `measurement-discipline`): ledger row per idea, ranked against the measured
   limiter; one variable per run with dryrun + token diff + live audit; judge on the multi-metric row.
8. Re-sweep and re-localize after a structural win or a large kept change; debug loop on any crash, garble or
   regression. When about three consecutive kept-or-neutral one-knob runs each gain less than ~2x the noise band
   (GLM-5.2: < ~2 %), and every ~5 scored runs regardless, step back: re-diagnose the binding stage and weigh a
   structural option (see `## Open directions`); keep some budget for exploratory runs.
9. Pack up each milestone; upstream with isolated evidence.
10. Re-qualify correctness of the final stack; report the perf number and the garble-free envelope separately.

### Decision rule (shared by all children)

Keep a change if the gain exceeds the measured replicate spread at that operating point (GLM-5.2 4+4 stack: +-0.9 %
at C80, +-1 % at C104; two unchanged runs differed by up to 1.6 % pairwise, so a single-run delta below ~2 % is
unresolved until replicated) **and** it survives a replicate or qps / TTFT / stage histograms move the same way without
overlap; reject if worse beyond the spread; otherwise neutral (carry it only if it frees a resource a later lever
needs, and say so in the ledger). A reading of the bottleneck needs two direct evidences; a research or code-read
claim needs an independent re-derivation or a dry startup before it books GPU time.

## Result

This is an area node: no throughput number is attributed to it. Below are the headline results of the five children
(copied from their summaries) and the campaign context. All scores are AgentX total tok/s per GPU over all P+D GPUs
("tok/s/chip"), 3600 s, **simulated MTP acceptance** (`SGLANG_SIMULATE_ACC_LEN` 3.61 at EAGLE 5/1/6, 2.99 at K3 = EAGLE
3/1/4): timing only, no correctness claim.

### Headline results of the children

| child | headline metric | value | reference | delta | concurrency / shape | date | status | evidence | replicates |
|---|---|---|---|---|---|---|---|---|---|
| `model-intake` | per-token KV cell, decode main pool, per attention-DP rank | 55,228 B/token measured (114.51 GB / 2,226,368 tokens); + 708 B/token draft pool | 55,224 B/token arithmetic (MLA 576 B + DSA index-K 132 B, x 78 layers) | +0.01 % | startup log; decode TP4 / attention-DP4, fp8_e4m3 KV, page 64 | 2026-10-08 | method | experiment | n/a |
| `tuning-flow` | AgentX tok/s/chip of the flow's best stack | 48,204 (mean of 48,713 / 48,103 / 47,795) | llr1 37,392 (teammate kit reproduced; teammate 37,310) | +28.9 % | C80 -> C104; 4+4 cross-node PP4xTP1 prefill -> TP4/DP4 DP-attention decode, EAGLE K3, sim 2.99 | 2026-10-23 .. 10-28 | method (stack kept) | experiment | 3 at the best point |
| `measurement-discipline` | same-config replicate spread on the best stack | 48,713 / 48,103 / 47,795 (+-1 %; qps 3.19-3.21) | mean of 3 = 48,204 | +-1 % | C104, same 4+4 shape | 2026-10-28 | method | experiment | 3 |
| `measurement-discipline` (child `warm-stack-protocol`) | warm A2 vs fresh A1, same stack | 22,114 | 19,640 | +12.6 % | same-node P4D4 C40 | 2026-10-11 | method | experiment | 1 pair |
| `bottleneck-localization` | Little's-law closure: decode #running / lambda vs client (e2e - TTFT) | 0.05-0.28 s over 9 windows | client latency | n/a | C40/C44 same-node 1P1D P4D4, EAGLE 5/1/6, sim 3.61 | 2026-10-12 | method | experiment | 9 windows |
| `bottleneck-localization` (child `capacity-probe-truncation`) | prefill-only expert truncation (freed KV) vs baseline | 25,905 | q1 22,306 | +16.1 % (capped control 22,489, +0.8 %) | same-node C48 | 2026-10-13 | method | experiment | 1 |
| `bottleneck-localization` (child `gap-analysis-vs-reference`) | reproduction of the stronger reference | 37,392 | teammate 37,310 | +0.2 % | C80, 4+4 | 2026-10-23 | method | experiment | 1 |
| `campaign-process` | imported-idea outcomes | 10 of 14 imported runs rejected, neutral or failed; 3 of 4 peer env deltas no-ops; 4 research claims refuted | ranked plan vs llr7 41,679 | n/a | C80-C104, 4+4 (peer-kit audit: same-node P4D4) | 2026-09-18 .. 10-28 | method | experiment + code-read | mostly 1 |

### Campaign context (where the methodology was exercised)

| date | milestone (label) | score | reference | delta | status | evidence |
|---|---|---|---|---|---|---|
| 2026-09-18 | first pack-up, 1P1D P4D4 cross-node (same-rail RDMA), C40 | 20,711 | - | - | info | experiment |
| 2026-10-12 | q1 = v0.5.21 same-node, warm protocol, C48 | 22,306 | e2g A2 C40 22,114 | +0.9 % | kept (objective > 23,000 not reached) | experiment |
| 2026-10-21 | g3x1 = cross-node 1P1D P4D4, C56 | 25,524 / 25,376 | same-node C56 mean 21,289 | +14 to +20 % | kept | experiment |
| 2026-10-23 | ppdc2 = PP4 prefill + DCP4 decode, C72 | 31,128 | DCP4 1P1D 25,197 | +23.5 % | kept | experiment |
| 2026-10-23 | llr1 = reproduced teammate 4+4 kit, C80 | 37,392 | teammate 37,310 | +0.2 % | reference | experiment |
| 2026-10-24 | llr7 = + kernel-team decode kernels (KF), custom all-reduce, top-k | 41,679 | llr3 37,743 | +10.4 % | kept | experiment |
| 2026-10-26 | llr27 = + MTP K3 (EAGLE 3/1/4) | 46,565 | llr24 44,432 | +4.8 % | kept | experiment |
| 2026-10-27/28 | llr37 = best stack, C104, x3 | 48,204 (mean of 3) | C96 mean 47,897 | +0.6 % | kept (best) | experiment |
| 2026-10-28 | llr48 = suspected garble flags removed, C88 | 44,245 | llr37 mean 48,204 | -8.2 % | open (single run, output not re-checked) | experiment |

Our reading of the trajectory (inference, not a controlled comparison; see `tuning-flow`): the large steps came from
shape changes and kernel work, single knobs gave about 1 % each, and the methodology's job was to make those ~1 % steps
decidable against a +-1 % noise band.

Noise band and replicates: +-0.9 % at C80 (3 runs each of two configs), +-1 % at C104 (3 runs), +-0.1 % at C96 (2 runs)
on the same node pair; node-to-node with identical argv -9.3 %; closed-loop mean ISL moves > 3 % between runs. Most
other points are single runs.

## Environment

Placeholder form (details per child in their `items/env/environment.md`; summary in `items/env/environment.md`):
8-GPU AMD Instinct MI355X (gfx950) servers, one RDMA NIC per GPU; same-node phase on one `<tuning-node>` (prefill
GPU0-3, decode GPU4-7, KV over HIP IPC / XGMI), cross-node phases `<prefill-node> -> <decode-node>` over Mooncake RDMA.
Model GLM-5.2-MXFP4 at `${MODEL_DIR}`. `${IMAGE}` = SGLang-based ROCm image + local patches; upstream versions as
written in the sources: sglang 0.5.19.dev20260917+ga9fb1c3238 (intake findings), 0.5.21.dev20261008+g11b1fb21de
(same-node / cross-node v0.5.21 phase), 0.5.22.dev20261018+g8dee3f6bdb (4+4 phase; image rebuilt from Infera fdbafb60
`deploy/docker/Dockerfile.sglang`). Client: InferenceX AgentX replay (InferenceX 918524ff) via aiperf 0.12.0,
`--benchmark-duration 3600 --warmup-requests-per-lane 10 --random-seed 42`. Agent tooling: Infera PR #208 (agent_sys
skills / task-from-history).

## Watch out

- **Simulated acceptance is not correctness.** Every throughput number in this branch used `SGLANG_SIMULATE_ACC_LEN`.
  The best stack garbles under real acceptance (teammate check on llr35 = llr37 flags at C96, second-hand). A process
  that keeps levers on simulated numbers can build a stack whose correct variant is much slower: prefill PP comm overlap
  was +1.7 % at C80 (vs the llr14 config, 3 runs) and removing it cost -14.4 % at C104 (llr44 single run vs C104 mean
  of 2); different stacks and concurrencies, so the two numbers are not a load trend (mechanism not measured).
- **Single runs.** Most stacking steps are single runs; a +1-2 % single-run gain is at the edge of the band (C104
  single +1.7 % became +0.6 % on the mean of 3). llr51 (decode mem 0.96, 48,806) is unreplicated.
- **Node, image build and protocol are variables.** Identical argv on two nodes differed by -9.3 % (cause unknown);
  fresh vs warm differed by -3.6 .. +13.4 % same-node; 1800-s windows read ~6 % lower than 3600 s (teammate measurement, second-hand).
- **Closed loop.** score ~ qps x mean ISL and the mix is an output; TPOT moves with load; the queue moves upstream
  when decode gets faster. Re-measure the noise band and re-localize at every new operating point.
- **A knob in a script is not a knob in the process.** Several "proven" knobs were no-ops; empty overrides resolve to
  model defaults; the draft model class does not inherit the target's overrides.
- **Second-hand items** (teammate bisect of the garble flags, InferenceX rule reading, teammate tokenizer-plateau
  finding, staged plans) were not re-verified here.
- **The skill's worked example is another model** (`llm-pd-bottleneck-finder`); its numbers do not transfer, nor do
  any GLM-5.2 numbers here.
- Open: the binding limit of the PP4 + DCP4 plateau (C72-C80) was not measured; the node-to-node -9.3 % is
  unexplained; the garble-free envelope is single runs. Full list: `items/watchout`.

## Open directions

GLM-5.2 numbers here are priors, not rules. Not tried or not isolated around this branch:
- The binding limit of the PP4 + DCP4 plateau (C72-C80); the node-to-node -9.3 % with identical argv (a same-window
  A/B of two nodes would answer it); llr51 (48,806) unreplicated; decode 1800-s KV-wait timeouts (2-4 per run on the
  best stack at C104, 12-17 with PP comm overlap off; prefill-side cause untested).
- Knobs carried but never isolated (decode max_running 96 + mem 0.95 bundle, tokenizer workers 4, GTT HiCache 260,
  chunk 65536: A1 = baseline, A2 crashed); the two halves of the DCP pack fix (cached metadata vs priority stream).
- The garble-free envelope (37,919-44,245, single runs, 10 % replicate spread); a teammate patch (event recorded before
  middle-chunk sends) reported correct output at 48,360 with PP comm overlap on (second-hand, not re-run here).
Could flip (inference): the +-1 % band and "single knobs ~1 % each" belong to this stack and closed-loop workload; a
model bound by compute rather than KV capacity, an open-loop workload, or nodes with a different spread change the
replicate policy and which children pay most.
If one-knob tuning stalls (several runs inside the band), re-localize and weigh structural options; on GLM-5.2 the
large steps were shape and kernel changes (inference from the trajectory): `shape-pd-ratio-instances` (P:D > 1, DEP
decode untested here), `decode-dpa-vs-dcp`, `prefill-pp4-tp1`, `hicache`, `context-resend-decode-radix`.
Cheap analysis before any GPU run:
- Code read (LSP / serena): find where the knob is read and the path it gates, e.g. `scheduler_pp_mixin.py` /
  `process_prefill_chunk` (chunk-KV send ordering), `dcp_pack.py` `try_pack_dcp_src`, `eager_runner.py` idle-draft
  metadata. On GLM-5.2 two env knobs were read nowhere, one gated a path never called and one hook hit an absent
  module: those runs tested nothing.
- Upstream: `gh search issues/prs` before porting or filing; GLM-5.2: #45483 (idlefix), #42163 (room-hash sender
  shard, cf. `sender-queue-shard`), #46819 (draft upstream revision of the DCP pack fix), #46831, duplicates #45156 / #45337 / #45524.
- Traces / metrics: queue gauges + Little's law, prealloc-wait, send-path sub-timers, matched-load decode step p50.
- Unnecessary vs decisive: a kernel gain that does not move decode step p50 does not pay e2e (fused indexer 1.36x op,
  -1.5 % e2e, step 42.4 -> 43.1 ms); a fresh first run or short smoke is not a result (chunk-65536 "-9.8 %" withdrawn,
  control equally low; smoke +12 % vanished on swapped GPU halves). A run is decisive when it separates named hypotheses.

## Cross-cutting lessons

Each lesson is supported by at least two children (in brackets); all are model-agnostic.

1. **Prove from the running process, not from the launcher** (`model-intake` C8, `measurement-discipline`
   live-config-verification, `campaign-process` knob-applied): dump live server args and container env, require a
   per-rank engagement log line, resolve empty overrides to model defaults.
2. **Always have a differential reference** (`tuning-flow` step 3, `gap-analysis-vs-reference`, `debug-loop`):
   reproduce the strongest known recipe verbatim; debug against the last known-good; a single surviving diff is a
   candidate, not a cause.
3. **The noise band is the unit of decision** (`measurement-discipline`, `campaign-process`, `tuning-flow`): measure it
   before the first A/B, re-measure it at new operating points, replicate only near-best candidates.
4. **The closed loop moves the answer** (`bottleneck-localization`, `measurement-discipline`, `tuning-flow`): judge by
   qps, ISL, TTFT/TPOT and stage histograms; compare decode at matched load; re-sweep concurrency and re-localize after
   every kept lever.
5. **Rank by your own limiter** (`campaign-process`, `bottleneck-localization`, `tuning-flow` step 6): imported ideas
   are hypotheses; most did not transfer.
6. **Candidate is not cause** (`bottleneck-localization` two-evidence rule, `campaign-process` adversarial verify,
   `measurement-discipline` CORRECTION entries): write the prediction before the run; label claims measured / inferred
   / unknown; record corrections explicitly.
7. **Agree the objective and the correctness gate per phase** (`tuning-flow`, `campaign-process`): throughput-only and
   correctness-first phases need different runs; publish the perf number and the garble-free envelope separately.
8. **Characterize before tuning** (`model-intake`, `bottleneck-localization` request accounting): express KV capacity
   as requests at the workload ISL and write decode shapes (T, G) before choosing concurrency or kernels.

## Sub-items

None inline at this node (area node). Where each sub-item of the branch is written: see "Tree position".

## Sources

- Child handoffs `model-intake`, `tuning-flow`, `measurement-discipline`, `bottleneck-localization`,
  `campaign-process` (README and summary.json, 2026-10-29).
- Knowledge tree (final, 2026-10-29): node `methodology` and its example atoms (one-variable rule, five-state verdict,
  run-to-run noise, reproduce the external recipe first).
- Pack-ups llrepro-atomdyn-tune and llrepro-ppcomm-c88 (2026-10-25), notes and README results (noise band).
- PD bottleneck-finder skill text (five states, verdict rule).
- Project brief backups (core principles, status 10-23 .. 10-28).
