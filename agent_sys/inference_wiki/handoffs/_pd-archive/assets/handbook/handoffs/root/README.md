# PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on MI355X, SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip)

## Purpose

This is the entry of the PD-AgentX knowledge base. It was distilled from a six-week campaign (2026-09-18 .. 2026-10-28)
that raised GLM-5.2-MXFP4 (MoE + MLA + DSA sparse attention + NextN MTP draft) served with prefill/decode
disaggregation (SGLang PD, KV over Mooncake RDMA) on MI355X for the InferenceX AgentX agentic-coding replay from
**20,711 tok/s/chip at C40 (2026-09-18)** to **48,204 tok/s/chip at C104, mean of 3 (2026-10-27/28)**.

Audience: an engineer or an AI agent who must raise PD-disaggregated AgentX (closed-loop, multi-turn, long-context)
throughput on a **new** model. The tree is ordered like the serving pipeline (workload -> shape -> router -> prefill ->
KV transfer -> decode -> speculative decoding -> kernels -> memory), followed by correctness, methodology, tools, ops
and the GLM-5.2 case study. Every node carries a transferability tag: **[agnostic]** (applies to any model / engine),
**[arch:<class>]** (applies to models with that architecture feature: MoE, MLA, DSA, MTP, ...) or **[specific]**
(GLM-5.2 / MI355X / this image; use as prior or worked example only).

Transferability of this node: **[agnostic]** (the tree, the flow and the lessons); the numbers are [specific].

Takeaway for a new model, in one paragraph: treat the score as qps x mean ISL of a closed loop, fix the measurement
(noise band, one variable per run, live-config proof) before the first A/B, reproduce the strongest recipe you can get
whole and use it as the differential reference, then repeatedly locate the binding PD stage and attack it, re-sweeping
concurrency after every structural win. On GLM-5.2 the large steps were shape changes (cross-node legs +14-20 %, PP4
prefill, the 4+4 kit), decode routing by demand (+6.6 %), decode-step kernels (+8.0 % / +18.9 %) and MTP depth (+4.8 %);
most single serving knobs on a fixed shape stayed inside the ~1 % noise band. Every throughput number here used
**simulated MTP acceptance**, and the best stack **garbles under real acceptance**: gate correctness before and after
tuning, and report the correctness-safe envelope next to the perf number.

## Tree position

- Parent handoff: none (this is the root, `root`).
- Child handoffs (the 14 area nodes, ids exactly as in tree.final.json): `workload-concurrency`, `deployment-shape`,
  `router`, `prefill`, `kv-transfer`, `decode`, `spec-decoding`, `kernels`, `memory`, `correctness`, `methodology`,
  `tools`, `ops`, `glm52-case-study`; plus one non-PD contrast case `case-muse-agentx-colocated` (Muse Spark,
  colocated single instance; knowledge map section 2.15).
- Sub-items covered inline: none (the root has no non-handoff children; every area is its own handoff).
- Cross-links (edges of `root` in tree.final.json): none. The cross-links live on the area and leaf nodes.
- The full handoff tree (87 handoffs including this one) is in the section "The knowledge tree" below.

## How to run

"Running" the root means using the knowledge base on a new model. `items/command` holds the orientation commands
(list the tree, read each handoff's summary.json, the per-run summary row, the decision helper, the validator call).

Start every costly step (a GPU run of 1 h or more, a new shape, a kernel or engine patch) with the cheap analysis in
`## Open directions`: read the code path, search upstream issues / PRs, read the existing traces and stage counters,
and run only when the experiment can tell named hypotheses apart. The flow below is guidance, not a gate: adapt the
order to what the analysis shows, and step back to structural options when one-knob runs keep landing in the noise.

### The 8-step tuning flow (from `tuning-flow`; step 0 from `model-intake`)

| step | what | exit criterion (GLM-5.2 example) | read |
|---|---|---|---|
| 0 | Intake the model: per-rank weight dtypes, per-token KV cell incl. sparse-attention index-K and draft KV, feature switches, silent config defaults | computed KV cell matches the startup log (GLM-5.2: 55,224 B computed vs 55,228 B/token measured, + 708 B draft) | `model-intake` |
| 1 | Agree the objective of the phase (throughput only / latency SLO / publication rules) and **gate correctness with real MTP acceptance** before any simulated-acceptance perf run | written brief; gate PASS on the exact baseline config | `tuning-flow`, `correctness-gates` |
| 2 | Fix the measurement protocol and measure the noise band (duration, warm-up, fresh vs warm stack, >= 3 replicates) | band known (GLM-5.2: +-0.9 % at C80, +-1 % at C104; fresh stack 8-13 % slower than warm) | `measurement-discipline`, `warm-stack-protocol` |
| 3 | Reproduce the strongest known recipe verbatim on your nodes; use it as the differential reference and gap-analyze stage by stage | within noise of the published number with matching qps / ISL (37,392 vs 37,310) | `gap-analysis-vs-reference` |
| 4 | Concurrency sweep of the reference; bracket the peak | a lower and a higher point both below the peak | `concurrency-sweep` |
| 5 | Locate the binding PD stage (queue states, Little's law, prealloc-wait fraction, matched-load step time) | a verdict backed by stage counters plus a resource reading | `bottleneck-localization` |
| 6 | Attack it: analysis first (code path, upstream issues / PRs, traces; see Open directions), a causal capacity probe if two legs could bind, then that leg's levers ranked by (probability x size) against the measured limiter, one variable per run; keep some budget for structural / exploratory runs | ledger row per run: reference, one variable, score, qps, ISL, status | area handoffs (decision guide below), `campaign-process` |
| 7 | Re-sweep concurrency and re-localize after a structural win or a large capacity / step-time change | peak re-bracketed (GLM-5.2 peak moved C40/C48 -> C56 -> C72-C80 -> C96 -> C104; garble-free stack: <= C88) | `concurrency-sweep`, `bottleneck-history` |
| 8 | Re-qualify the final stack with real acceptance; report the perf number and the correctness-safe envelope separately | both numbers published (GLM-5.2: 48,204 perf vs 44,245 best "suspected flags removed" single run, output not re-checked) | `correctness-gates`, `best-stack-garble` |

Decision rule for every run (from `measurement-discipline` / `tuning-flow`): keep if the gain exceeds the measured band,
survives a replicate, and qps / TTFT / stage histograms move the same way (the closed-loop mix varies > 3 % between
runs); reject if worse beyond the band; otherwise neutral. Crashed or ops-disturbed runs are void, never averaged.

### Decision guide: which area applies when (symptom -> area, in pipeline order)

| symptom on the new model | area handoff | first child to read | largest measured effect on GLM-5.2 (simulated acceptance) |
|---|---|---|---|
| score moves but you cannot tell why; peak unknown | `workload-concurrency` | `concurrency-sweep` | peak moved C40 -> C104; C112 -6.3 % past the peak (vs the 48,713 single run; -5.3 % vs the 3-run mean 48,204); decode mem 0.95 scored -3.7 % with qps +2.4 % (mix) |
| first deployment, choosing legs / GPUs / P:D / same- vs cross-node | `deployment-shape` | `shape-same-vs-cross-node`, `shape-4plus4-pp4-dpa4` | cross-node +14.4 / +16.9 % vs same-node (C56, confounded by node pair, NUMA and ISL); 4+4 kit 37,392 -> 48,204 (+28.9 %, many levers) |
| one decode DP rank KV-full with a queue while others have room; TTFT spent in decode pre-allocation | `router` | `router-r2-decode-demand` | R2 +6.6 % (34,288 -> 36,543, C80) |
| prefill queue grows, prefill rank imbalance, prefix misses from eviction | `prefill` | `prefill-pp4-tp1`, `prefill-kv-capacity`, `prefill-spf` | PP4 x TP1: queue p90 13.74-15.85 s -> 0.14 s; +8.8 % bundled (27,426 vs 25,197); SPF +15.4 % (teammate, second-hand) |
| TTFT dominated by KV transfer, transfer failures, slow same-node copies | `kv-transfer` | `rail-pinning`, `cross-rank-fix`, `dcp-pack-fix`, `sender-queue-shard` | DCP pack fix +23.8 % (19,997 -> 24,753); cross-rank fix failures 51 -> 0, +5.6 % (teammate); RDMA at 8.2 % of line rate |
| decode GPU ~100 %, prealloc-wait in a large share of samples, KV ~0.9 | `decode` | `decode-step-anatomy`, `decode-dpa-vs-dcp` | DPA4 beat DCP4 (34,288 vs 31,076, C80, -9.4 % for DCP; bundle: decode mem, graph max, empty_cache also differed); coarse graph list -8.9 % |
| speculative decoding present (MTP / EAGLE) | `spec-decoding` | `acceptance-measurement`, `mtp-depth` | K5 -> K3 +4.8 % (44,432 -> 46,565); + FP8 draft 47,014; real K3 acceptance 2.605 vs simulated 2.99 |
| decode step dominated by a few ops; untuned GEMM fallbacks | `kernels` | `kf-decode-overlay`, `aiter-gemm-retune` | decode kernel overlay +18.9 % (34,288 -> 40,780) and +8.0 % (llr5, 40,777); GEMM retune +0.9 % |
| KV capacity binds on a leg; HSA out-of-resources aborts | `memory` | `decode-kv-capacity`, `allocator-empty-cache` | decode mem 0.93 -> 0.95 +1.1 % (47,447 -> 47,957); empty_cache patch +6.7 % under DCP, same-node, single sample across two nodes (25,941 -> 27,685) |
| garbled output, GPU memory faults, hangs | `correctness` | `correctness-gates`, `best-stack-garble` | price of the safe prefill setting -14.4 % at C104 (48,408 -> 41,457) |
| how to run the campaign, is a delta real, which stage binds | `methodology` | `tuning-flow`, `measurement-discipline`, `bottleneck-localization` | flow applied to the reproduced reference: 37,392 -> 48,204 (+28.9 %) |
| need analysis scripts, probes, run automation | `tools` | `analysis-toolkit` | (method; no score of its own) |
| bring-up, image, node, disk, preemption, same-node collisions | `ops` | `node-preflight`, `version-migration` | 26 of 34 rounds lost to preemption / cancellation in a 4-day stretch; a tag that silently pointed at a rebuild gave ~4x decode ITL (43-46.5 vs 9.9-11.8 ms, second-hand) |
| want the worked example / differential reference | `glm52-case-study` | `case-best-stack-llr37`, `case-llrepro-48k` | 20,711 -> 48,204 (+132.7 %, everything bundled) |

## Result

What the GLM-5.2 campaign measured. Score = InferenceX AgentX total (input including cache hits + output) tok/s divided
by all P+D GPUs (8), 3600 s, simulated MTP acceptance (3.61 at EAGLE 5/1/6 = K5, 2.99 at EAGLE 3/1/4 = K3); timing
only, no correctness claim. Run labels: `llrN` = runs of the 4+4 reproduction campaign; `llr37` = the best-stack run
(C104); `ppda1` = our PP4 prefill + DPA4 decode stack; `g3x1` = the cross-node P4D4 round with prefill weight offload G3;
`dcpxN` = DCP4-decode rounds; A1 / A2 = first / second benchmark on one stack.

### GLM-5.2 headline

| item | value | date | conc | shape | status | evidence |
|---|---|---|---|---|---|---|
| start | 20,711 tok/s/chip (simulated acceptance 3.61, decode custom AR on) | 2026-09-18 | C40 | cross-node 1P1D P4D4, TP4/DP4 DP-attention both legs, EAGLE 5/1/6, SGLang v0.5.19-based | info | experiment |
| best stack | **48,204 mean of 3** (48,713 / 48,103 / 47,795; spread about +-1 %), simulated acceptance 2.99 | 2026-10-27/28 | C104 | 4+4 cross-node: PP4 x TP1 prefill + TP4/DPA4 decode, EAGLE 3/1/4, SGLang v0.5.22-based | kept (not output-correct) | experiment |
| delta | +132.7 % (computed from the two numbers; config, acceptance, concurrency, nodes and kit all differ) | - | C40 -> C104 | - | info | inference |
| best single run | 48,806 (llr51 = llr37 + decode mem 0.96), +1.2 %, qps flat, never replicated | 2026-10-28 | C104 | same | open | experiment |
| best stack under real acceptance | garbles: 200-prompt probe 10 garbled; needle 13/64 at 16k (checked on llr35 = same flags at C96) | 2026-10-27 | C96 | same | open | second-hand (teammate) |
| price of the safe prefill setting | `SGLANG_PP_COMM_OVERLAP` off: 41,457 vs 48,408 (-14.4 %) | 2026-10-28 | C104 | same | measured | experiment |
| "suspected garble flags removed" envelope | best 44,245 (C88, single run); range 37,919-44,245 with 1-21 1800-s transfer timeouts per run; output not re-checked | 2026-10-28 | C88-C112 | same | open | experiment |
| race fix | teammate patch "v3" (PP chunk-KV wait): 48,360 at C104 (llr37 + v3) on the teammate's node pair; the real-acceptance gates passed on llr35 + v3; with the prefill pool capped at 300k tokens/stage a 200-prompt probe still had 4 garbled (open) | 2026-10-28 | C104 | same | fixed (residual open) | second-hand |

The simulated acceptance (2.99 at K3) is above the measured real accept length on AgentX-like prompts (K3 2.32-2.61,
K5 2.67-2.81 vs simulated 3.61), so the throughput numbers are not what the same stack would score with real
acceptance (`acceptance-measurement`).

### Headline results of the area handoffs (comparison)

| area | headline metric | reference | value | delta | conc | status | evidence |
|---|---|---|---|---|---|---|---|
| `workload-concurrency` | AgentX tok/s/chip, re-sweep | C96 mean of 2 47,897 | C104 mean of 3 48,204 | +0.6 % | C104 | method | mixed |
| `deployment-shape` | AgentX tok/s/chip, shape over the campaign | 1P1D P4D4 TP4/DPA both legs 20,711 (C40) | 4+4 PP4 prefill + DPA4 decode 48,204 (C104) | +132.7 % (bundled) | C40 -> C104 | method | mixed |
| `router` | AgentX tok/s/chip, R2 decode-demand pick | ppda1 34,288 | 36,543 | +6.6 % | C80 | kept | experiment |
| `prefill` | (no single headline) PP4 x TP1 prefill vs TP4/DPA prefill | dcpx11 25,197 | 27,426 (bundled with SPF, write_back, no offload) | +8.8 % | C56 | kept | experiment |
| `kv-transfer` | RDMA load at the 41.7k stack | line rate of 4 x 400 Gb/s | mean 16.35 GB/s = 8.2 % of line rate; retx / ack-timeout deltas 0 (one ~2-min window inside the profiled llr7r replicate, scored 38,935) | - | C80 | info | experiment |
| `decode` | completed req/s C80 -> C96 (decode-bound check) | 2.875 req/s | 2.941 req/s; decode GPU 100 %, KV 0.90-0.91, prealloc waits 0.57-0.61 | +2.3 % | C80 -> C96 | info | experiment |
| `spec-decoding` | AgentX tok/s/chip, K3 + FP8 draft | llr24 44,432 (K5) | 47,014 | +5.8 % (two runs) | C96 | kept | experiment |
| `kernels` | AgentX tok/s/chip, decode kernel overlay | ppda1 34,288 | 40,780 | +18.9 % | C80 | kept | experiment |
| `memory` | AgentX tok/s/chip, decode mem 0.93 -> 0.95 | llr32 47,447 | 47,957 | +1.1 % | C96 | kept | experiment |
| `correctness` | AgentX tok/s/chip, PP comm overlap off | llr37/llr37r mean 48,408 | 41,457 | -14.4 % | C104 | method | experiment |
| `methodology` | flow on the reproduced reference | llr1 37,392 (C80) | llr37 48,204 (C104, mean of 3) | +28.9 % (many levers) | C80 -> C104 | method | mixed |
| `tools` | (no score) | - | - | - | - | method | mixed |
| `ops` | (no score) | - | - | - | - | method | mixed |
| `glm52-case-study` | whole climb | 20,711 (C40) | 48,204 (C104) | +132.7 % (bundled) | C40 -> C104 | info | mixed |

Noise band and replicates: +-0.9 % at C80 (3 runs each of two configs), +-1 % at C104 (3 replicates), +-0.1 % at C96
(2 replicates); same-node band -3.6 / +2.5 % (3 nodes); node-to-node up to ~9-10 % with identical argv. Most other
numbers above are single runs.

### The 15 most transferable lessons (with their GLM-5.2 evidence)

| # | lesson [tag] | GLM-5.2 evidence | evidence class | read |
|---|---|---|---|---|
| 1 | The AgentX score is ~99 % input tokens of a closed loop: decompose every delta into qps x mean ISL and read TTFT with it; never judge by the score alone. [agnostic] | decode mem 0.95 on the kit: score -3.7 % while qps +2.4 %, TTFT p90 -36 % (ISL -6.0 %); mean ISL falls as concurrency rises | experiment | `workload-concurrency`, `measurement-discipline` |
| 2 | Concurrency is a first-class knob and its peak moves after every capacity or step change; bracket it and stop at the cliff. [agnostic] | peak C40 -> C104 over the campaign; C112 45,668 (-6.3 % vs the 48,713 single run; -5.3 % vs the 3-run mean 48,204; decode KV 0.95, prealloc-wait 0.90); C108 47,322 (-2.2 % vs the 2-run mean 48,408; -1.8 % vs the 3-run mean) | experiment | `concurrency-sweep` |
| 3 | Fix the shape before tuning knobs inside it; placement can change the KV transport itself. [agnostic] | same config split across two nodes: transfer p50 ~7.5 s -> ~1.1 s, +14.4 / +16.9 % (C56; confounded by node pair, NUMA and ISL); PP4 x TP1 prefill queue p90 13.74-15.85 s -> 0.14 s | experiment | `deployment-shape`, `prefill-pp4-tp1` |
| 4 | Reproduce the strongest available recipe verbatim, then gap-analyze stage by stage against it. [agnostic] | kit reproduced 37,392 vs 37,310 (teammate number second-hand); our own stack scored 34,288 (-8.1 %), the gap sat in the decode pre-allocation wait (3.6-7.5 s vs 1.0-1.7 s per DP rank, measured); count-based decode picks as its cause was inferred (equal 2,379 requests per rank); R2 then gave 36,543 | experiment / inference | `gap-analysis-vs-reference` |
| 5 | Locate the binding stage from queue states and Little's-law residences, confirm it with a resource reading, and re-locate after every win: the queue moves. [agnostic] | Little's-law residence closed within 0.05-0.28 s of client latency; llr3 -> llr7: decode step 70.1 -> 50.5 ms and the queue moved upstream (prefill queue-req mean 1.17 -> 2.87) | experiment | `bottleneck-localization`, `bottleneck-history` |
| 6 | When two legs could bind, run a causal one-leg capacity probe with a capped control before buying capacity. [agnostic logic, arch:MoE probe] | prefill-only expert truncation 25,905 (+16.1 % vs 22,306), decode-only +5.8 %, capped control 22,489 = baseline -> prefill KV capacity, not MoE compute | experiment | `capacity-probe-truncation` |
| 7 | Compute the wire budget first (KV cell x mean ISL x qps vs summed rail line rate); if it is far below line rate, diagnose KV transfer at the send boundary, not the wire. [agnostic method; "wire idle" is GLM-5.2-specific, MLA ~48 KB/token] | RDMA at 8.2 % of line rate; one active sender worker per DP (sharding +8.2 % under DCP); GPU pack was 91 % of send time (77.6 -> 0.6 ms/pack, +23.8 %) | experiment | `kv-transfer`, `dcp-pack-fix`, `sender-queue-shard` |
| 8 | Balance the KV-capacity-bound leg per request by demand; keep session locality where prefix reuse pays; never trade a large cached prefix for a small queue gain. [agnostic] | R2 +6.6 % (needs > 1 decode DP rank / instance; no-op on a single TP decode); prefill session affinity +12.1 % (teammate, second-hand); decode radix + affinity -4.0 % (per-rank imbalance measured; its causal link to the loss not isolated); R4 effective-work scoring -31.3 % output (teammate, second-hand) | experiment / second-hand | `router` |
| 9 | Decode-step kernels pay when they lower decode step p50 at the live verify shapes; verify engagement per rank and per forward mode, not the flag. [agnostic workflow] | overlay +18.9 % / +8.0 %; fused indexer live and bit-identical but -1.5 % despite a 1.36-1.40x op speedup; `TOPK_V2=false` was needed for the overlay top-k to engage (+1.8 %) | experiment | `kernels`, `kf-decode-overlay` |
| 10 | On a step-bound decode a shallower MTP depth can win, but the verdict depends on the acceptance you assume. [arch:MTP] | K3: step 55.3 -> 44.6 ms, +4.8 %, verify graph 10.5 -> 7.5 GB; rests on simulated 2.99 vs 3.61; real accept length lower for both | experiment | `mtp-depth`, `acceptance-measurement` |
| 11 | KV capacity is linear in mem-fraction until runtime headroom outside the pool runs out; buy headroom by shrinking graphs / collectives buffers, then raise the fraction. [agnostic rule] | ~54,700 tokens per 0.01 decode fraction on v0.5.19 (~61,600 on the 4+4 stack); 0.95 aborted (HSA out of resources) at K5 with overlay + custom AR, ran at K3 (+1.1 %); free memory after graph capture is a necessary guard, not a threshold (completed at 2.65-13.27 GB; aborted at 2.22-7.66 GB on DPA4 and 5.87-12 GB on DCP4, depending on kernel set, MTP depth, graph set and load) | experiment | `memory`, `decode-mem-fraction` |
| 12 | Simulated acceptance waives correctness; gate with real acceptance before and after tuning, and publish the safe envelope next to the perf number. [arch:MTP] | best stack garbles (10 of 200 prompts, second-hand); safe prefill setting costs -14.4 % at C104; safe-ish envelope peaks 44,245 at C88 | experiment / second-hand | `sim-acceptance-waiver`, `correctness-gates`, `best-stack-garble` |
| 13 | Throughput flags that reorder CPU/GPU work or share buffers (custom all-reduce, comm overlap, async depth) are correctness hazards: bisect one knob per round, MTP off and custom AR off first. [agnostic] | decode custom AR on the 09-18 v0.5.19 P4D4 stack with real acceptance: 0/16 coherent -> 8/8 with it off, while on the October stacks it gained only +0.2-0.4 % (+0.2 % teammate, second-hand); PP comm overlap = non-final chunk KV read before the stage finished (teammate RCA, second-hand) | experiment / second-hand | `custom-ar-garble`, `pp-comm-overlap` |
| 14 | One variable per run against a named reference, with a measured noise band and a replicate before keeping. [agnostic] | C104 replicates 48,713 / 48,103 / 47,795 (best single +1.1 % above the mean); fresh vs warm stack 19,640 vs 22,114 (+12.6 %); node-to-node ~9-10 % with identical argv | experiment | `measurement-discipline`, `warm-stack-protocol` |
| 15 | Prove every knob from the running process (live args, env, engagement log line); many "proven" knobs were no-ops. [agnostic] | Mooncake env vars `MC_DISABLE_HIP_TRANSPORT`, `MOONCAKE_DISABLE_HIP_DMABUF`, `MC_HIP_STREAM_PRIORITY` read nowhere (results void); an overlay module path absent; 3 of 4 peer-kit env deltas inert | code-read / experiment | `measurement-discipline`, `kv-transfer` |

Dense / standard-attention / no-MTP model: read the handbook's `references/model-intake.md` I9 first; lessons tagged [arch:MTP] /
[arch:MoE] / [arch:MLA] do not apply.

Two more cross-cutting observations (inference from this one campaign, labelled as such): most imported external ideas
did not transfer once ranked against our own limiter (28 ATOM / Dynamo candidates ranked, none previously measured on our
stack; of the 14 runs counted from them 4 were kept, 5 neutral, 4 rejected, 1 failed, a count sensitive to tagging choices;
`campaign-process`); and
infrastructure (version migration, preemption, image provenance, JIT caches, disks) cost more wall time than the
experiments (`ops`).

## The knowledge tree

Areas in pipeline order, each with its one-line summary and its child handoffs (nested ids are grandchildren). Sub-nodes
without a handoff of their own are covered inside the listed handoff.

| area handoff | summary | child handoffs |
|---|---|---|
| `workload-concurrency` | [agnostic] AgentX is a closed loop of multi-turn agentic sessions: ~99 % of scored tokens are input (prefix hit ~96 %), so the score behaves like qps x mean ISL. Concurrency is the first-class knob and its peak moves after every capacity or step change. | `concurrency-sweep` |
| `deployment-shape` | [agnostic choices, GLM numbers] Which legs exist, GPUs per leg, same- vs cross-node, TP/DP/PP layout, P:D ratio, PD vs aggregated. Shape changes gave the largest single steps (cross-node +14-20 %, PP4 prefill, 4+4 kit). | `shape-same-vs-cross-node`, `shape-pd-ratio-instances`, `shape-4plus4-pp4-dpa4` |
| `router` | [agnostic] KV-aware router picks a prefill rank and a decode DP rank. A balancing policy pays only when the balanced resource binds; never sacrifice prefix reuse. The 48k stack used kv-aware 20/2 + prefill session affinity + R1 + R2, DP-rank affinity off. | `router-r2-decode-demand` |
| `prefill` | [agnostic] In PD AgentX the prefill mostly serves cached prefixes (17.9M new vs 510.8M cached tokens/h). Its device KV / prefix capacity and its scheduling (PP, SPF, chunking, eviction) bound throughput until decode binds. | `prefill-pp4-tp1` (-> `pp-comm-overlap`), `prefill-spf`, `prefill-kv-capacity` (-> `offloaderv2`, `hicache` -> `hicache-evict-headroom`) |
| `kv-transfer` | [agnostic structure, Mooncake/ionic leaves specific] The whole context KV (~5-8 GB/request) is sent every turn. On GLM-5.2 wire bandwidth was never the limit (RDMA ~8 % of line rate); sender queueing, packing, event gating, NIC routing and same-node copy paths were. A larger KV cell (e.g. bf16 GQA) can make the wire bind: compute the wire budget first, then diagnose at the send boundary. | `rail-pinning`, `cross-rank-fix`, `same-node-hip-ipc`, `sender-queue-shard`, `dcp-pack-fix`, `context-resend-decode-radix` |
| `decode` | [agnostic] At C96+ the final stack is decode-bound (GPU 100 %, VRAM 287/288 GiB, KV ~0.90, prealloc-wait ~0.59). Levers: layout, collectives, graph set, admission, host overhead; KV capacity sits under memory; step kernels under kernels. | `decode-dpa-vs-dcp` (-> `dcp-on-pd-enablement`, `dcp-step-levers`), `decode-max-running-graph-bs`, `decode-admission-policy` (-> `prefill-complete-policy`), `decode-step-anatomy` |
| `spec-decoding` | [arch:MTP] MTP depth, draft precision, index sharing, PD wiring of the draft. Perf runs force the acceptance length (SGLANG_SIMULATE_ACC_LEN): comparisons are stable but it decides K and hides correctness. | `acceptance-measurement`, `mtp-depth`, `index-share-for-mtp`, `prefill-mtp-seed` |
| `kernels` | [specific tools, agnostic workflow] Decode-kernel overlays, attention backend choice, GEMM tuning, attention microkernels. Every e2e kernel win moved decode step p50; neutral changes did not. Verify engagement per shape and per forward mode. | `kf-decode-overlay`, `aiter-gemm-retune`, `sparse-mla-2gib` |
| `memory` | [agnostic] KV capacity per leg = mem-fraction minus weights, graphs and runtime headroom. Raising the fraction is linear in KV but can abort with HSA out-of-resources at runtime; free memory after graph capture is a guard, not a threshold (aborts seen at 2.22-7.66 GB on DPA4 and 5.87-12 GB on DCP4; completions at 2.65-13.27 GB). Several levers trade KV capacity against step time. | `decode-kv-capacity` (-> `decode-mem-fraction`), `allocator-empty-cache` |
| `correctness` | [agnostic] Garbling, GPU memory faults and hangs recurred. Throughput flags (custom AR, PP comm overlap, fused all-reduce) were repeat offenders, simulated acceptance hid them, and the 48.2k stack garbles under real acceptance. | `sim-acceptance-waiver`, `correctness-gates`, `custom-ar-garble`, `best-stack-garble`, `index-share-maf` |
| `methodology` | [agnostic] Grouping of five method handoffs: model intake, the ordered tuning flow, measurement discipline, bottleneck localization, campaign process. | `model-intake`, `tuning-flow`, `measurement-discipline` (-> `warm-stack-protocol`), `bottleneck-localization` (-> `capacity-probe-truncation`, `gap-analysis-vs-reference`, `bottleneck-history`), `campaign-process` |
| `tools` | [agnostic patterns, desensitize before reuse] Scripts and harness hooks that made the measurements and kept nodes busy; small, log-only where possible. | `analysis-toolkit` |
| `ops` | [platform specific, rules agnostic] Infrastructure cost more time than experiments: version migration, same-node collisions, image provenance, JIT caches, VRAM drain, preemption, disks/quotas, shell traps, shared-host safety. | `version-migration`, `same-node-colocation` (-> `samenode-pid-collision`), `image-provenance`, `runtime-patch-delivery`, `jit-cache-warmup`, `node-preflight`, `cluster-preemption`, `storage-host-limits`, `shell-harness-traps` |
| `glm52-case-study` | [specific] Phase-by-phase timeline with anchor numbers and stacks; each phase links to the component nodes it exercised. Use as worked example and differential reference, not as transferable numbers. | `case-v0519-start`, `case-v0521-samenode`, `case-crossnode-g3x1`, `case-dcp-decode-leg`, `case-llrepro-48k`, `case-best-stack-llr37`, `case-teammate-campaigns` |
| `case-muse-agentx-colocated` (case, not an area) | [specific, layout:colocated] Contrast case, not PD: Muse Spark MXFP4 + DFlash, one colocated SGLang instance (TP4/EP4, GPUs 0-3, one MI355X node). InferenceX #4881 47,866 tok/s/GPU reproduced, new base 50,634 (mean of 5), EP4 placement 51,003 (one run). Same reproduce-then-one-variable method as `case-llrepro-48k`; numbers not comparable with GLM-5.2 PD. | `muse-fooww-prefix-reuse`, `muse-ep4-expert-placement`, `muse-tp4-scratch-crash`, `muse-tp4-decode-step-anatomy` |

## How to use the handoffs with the pd_agentx_tuning task package

The agent_sys task package `pd_agentx_tuning` (Infera PR #208 format) turns the flow into two AI tasks:

| task | consumes | produces (kind) | knowledge it cites |
|---|---|---|---|
| `intake_and_baseline` | `MODEL_DIR`, `IMAGE`, `PREFILL_NODE`, `DECODE_NODE` (8 GPUs, 4 per leg) | `pd_baseline`: intake card, real-acceptance gate verdict, protocol + noise band, concurrency sweep, binding stage + evidence | steps 0-5: `model-intake`, `correctness-gates`, `measurement-discipline`, `warm-stack-protocol`, `concurrency-sweep`, `bottleneck-localization`, `node-preflight` |
| `tune_campaign` | `pd_baseline` | `pd_lever_finding` (one per lever family, this kind), `pd_tuned_stack` (final launch, replicated score, `correctness_status`, open items) | steps 6-8: the area handoffs via the stage -> lever table in its readme, `tuning-flow`, `best-stack-garble`, `case-best-stack-llr37` |

How an agent uses this knowledge base inside the tasks:
1. Read this README, then the area handoff of the stage the baseline found binding (decision guide above), then its
   child handoffs. Task readmes cite handoffs as `handoff:<node_id>`; `handoff:<node_id>` = `<handbook>/handoffs/<node_id>/`
   (README.md + items/; `<handbook>` = the skill directory, or `$AGENT_SYS_TASK_PACKAGE/assets/handbook` in a task run).
2. Use each handoff's `items/result/summary.json` (`headline`, `runs`, `knobs`, `lessons`, `glm52_specific`) as the
   prior for the lever ledger: rank by probability x size at YOUR binding stage, not by the GLM-5.2 gain.
3. Use each handoff's `items/command` as the knob / diagnostic template (placeholders `${MODEL_DIR}`, `${IMAGE}`,
   `${PREFILL_NODE}`, `${DECODE_NODE}`, `${WORK}`); its `## Watch out` before the first run.
4. Write the new findings as `pd_lever_finding` handoffs in the same layout (README sections Purpose / Tree position /
   How to run / Result / Environment / Watch out; `items/result/summary.json`; `items/env/environment.md`; executable
   `items/command`) and check them with `astk check --kind pd_lever_finding` (see `items/command`). The check is a
   minimum bar (README sections, result + env items, `status` in summary.json, no secrets); the layout above is a
   recommendation, and polishing trivia beyond the check is a waste of tokens.
5. Back up with `astk remote backup` (lands in the user's draft area of the knowledge repository); promote / release
   only on the user's own review.

## Environment

Placeholder environment of the source campaign (each handoff's `items/env/environment.md` has the exact one for its
runs; summary in `items/env/environment.md`):
- 2 x 8-GPU AMD Instinct MI355X servers (gfx950, 288 GiB HBM per GPU), one rail-isolated 400 Gb/s RoCEv2 NIC per GPU.
  Same-node phase: prefill GPU0-3 and decode GPU4-7 on one `<tuning-node>` (KV over HIP IPC / XGMI). Cross-node phases:
  `<prefill-node> -> <decode-node>`, 4 GPUs per leg, KV over Mooncake RDMA. Score denominator 8 GPUs.
- `${IMAGE}` = SGLang-based ROCm image + local patches, changing per phase: sglang 0.5.19.dev20260917+ga9fb1c3238
  (phase 1), 0.5.21.dev20261008+g11b1fb21de (phases 2-3), a v0.5.22-dev base with the DSA-DCP overlay `93034eba91`
  (phase 4), 0.5.22.dev20261018+g8dee3f6bdb rebuilt from Infera `fdbafb60` (phase 5). ROCm 7.2. Mooncake `faae8dd4`
  + port of Mooncake PR #4340, later + destination-local-rail and `MC_IB_TIMEOUT` patches. Infera Rust router + etcd
  v3.5.14.
- Model GLM-5.2-MXFP4 (`${MODEL_DIR}`), FP8 E4M3 KV cache.
- Client: InferenceX `918524ff` AgentX replay driven by AIPerf, 3600 s, 10 warm-up requests per lane.

## Watch out

- **Simulated acceptance is not correctness.** Every throughput number in this knowledge base forced the MTP accept
  count (`SGLANG_SIMULATE_ACC_LEN` 3.61 / 2.99). It is timing-only, it decided the MTP depth verdict, and it hid real
  garbling. Never chain the first real-acceptance number (12,157 on 09-18, different config) with the simulated start.
- **The 48,204 stack garbles under real acceptance** (teammate bisect, second-hand): prefill `SGLANG_PP_COMM_OVERLAP=1`
  (main cause) and `--pp-async-batch-depth 1` expose a PP non-final chunk-KV race; decode custom AR was a second suspect
  (short-prompt "bad start" garbles on 200 prompts, not reproduced on 1,319 prompts; the teammate inferred sampling
  noise; open). Removing overlap costs -14.4 % at C104. The teammate's v3 patch restored his gates; residual garbles
  with a capped prefill pool are open (second-hand). Use `best-stack-garble` before copying any of the stack.
- **Publication rules** (InferenceX, teammate's reading, second-hand) forbid the kernel overlay, the FP8 draft, mounted
  GEMM csvs and engine patches of the best stack (`case-best-stack-llr37`).
- **Numbers are GLM-5.2 / MI355X / this image only.** Deltas are priors, not expected gains; many steps were bundled
  (several variables per round) and many inherited kit knobs were never isolated on the final shape (`glm52-case-study`).
- **Single runs.** Most steps are single runs; gains of 1-2 % sit inside or at the edge of the +-1 % band (llr37 single
  +1.7 % became +0.6 % as a mean of 3; llr51 +1.2 % never replicated).
- **Mix drift.** The closed-loop mix differs > 3 % between runs; read qps and ISL with every score.
- **Operating-point dependence.** A lever's value changes with concurrency and MTP depth (PP comm overlap +1.7 % at C80
  vs -14.4 % when removed at C104; decode mem 0.95 aborted at K5 and ran at K3).
- **Second-hand results** (teammate campaigns, external references) are marked as such in every handoff and were not
  re-measured here.
- Open items at machine release (10-28) are listed in `glm52-case-study` (case-open-items): llr51 replicate, prefill mem
  0.91, bucketed prefill GEMM retune, verify-graph trace, HiCache load timing per PP stage, root cause of the 1800 s
  transfer timeouts.
- Full list: `items/watchout`.

## Open directions

GLM-5.2 results are priors, not rules; facts are from the cited child handoffs, "(inference)" marks the rest.
- **Not tried / not isolated:** P:D > 1 and DEP decode (`shape-pd-ratio-instances`); async CPU-tier KV loads, a larger
  decode prefix pool, P17 re-tokenization (Infera PR #209, ATOM recipe analysis, second-hand); many inherited kit knobs on the final shape; the
  release plan and the 1800-s transfer timeouts (`glm52-case-study`, case-open-items).
- **Where verdicts could flip (inference):** a larger KV cell (e.g. bf16 GQA) can make the wire bind (`kv-transfer`);
  DPA4 beat DCP4 in every matched GLM-5.2 comparison (the C80 PP4 pair was a bundle), but DCP4 held less KV because
  index-K (and other auxiliary buffers) was replicated per rank; upstream DCP PRs (sglang #44322, #45205, #42618) report large KV-capacity gains, so a
  KV-bound decode with sharded index-K may prefer DCP (`decode-dpa-vs-dcp`); MTP K3 rests on simulated 2.99 acceptance (`mtp-depth`);
  R2 is a no-op on a single TP decode; a dense / no-MTP model drops the [arch:*] lessons.
- **When knob-tuning stalls:** if about three consecutive kept-or-neutral one-knob runs each gain less than ~2x the
  noise band (GLM-5.2: < ~2 %; and every ~5 scored runs regardless; on GLM-5.2 most single serving knobs on a fixed
  shape did, e.g. llr29 / llr32 / llr33 +1.0 / +0.9 / +1.1 %, CLIP 8 llr14, stream-interval 30 llr13, decode mem 0.96 llr36 +0.04 %), step back:
  re-localize (`bottleneck-localization`) and consider a structural option - shape / P:D / instance count
  (`deployment-shape`), decode layout DPA / DCP / DEP (`decode-dpa-vs-dcp`), prefill parallelism (`prefill-pp4-tp1`),
  cache tiers (`prefill-kv-capacity`, `hicache`), decode prefix reuse (`context-resend-decode-radix`), MTP depth. Keep
  part of the GPU budget for such exploratory runs.
- **Cheap analysis before a GPU run:** (a) read the code path the knob drives (LSP / serena) and confirm the process
  reads it - three Mooncake env vars were read nowhere, results void (`kv-transfer`); (b) put log-only timers at the
  stage boundary - they found 91 % of send time in the GPU pack before any fix (`dcp-pack-fix`: `send_kvcache_dcp`,
  `disaggregation/common/dcp_pack.py`); (c) for garbles, bisect one knob and read the ordering code (`pp-comm-overlap`:
  `event_loop_pp_disagg_prefill`, `maybe_send_cached_prefix_chunk`; `index-share-maf`: debug agent + disassembly ->
  `EagerRunner._execute_idle`); (d) `gh search issues/prs` upstream for the symptom (our #45483 duplicated the open
  sglang #45156; #45484; Mooncake #4340); (e) read stage counters (prealloc-wait share, `kv_transfer_latency_ms`,
  decode step p50 at matched load). Skip the run if the knob is not read, its stage is not binding, or upstream already
  measured it on a like shape; run it when two named hypotheses predict opposite moves of one metric. Negative
  examples: "chunk 65536 -9.8 %" withdrawn (both runs were first runs), a +12 % short-smoke split vanished on swapped
  GPU halves, the fused indexer's 1.36-1.40x op speedup was -1.5 % e2e.

## Sources

- Child handoffs of this root (README and summary.json of each of the 14 area handoffs and of `tuning-flow`,
  `case-best-stack-llr37`, `glm52-case-study`).
- Knowledge tree final version (tree.final, 2026-10-29) and the handoff spec of this knowledge base.
- Pack-up 1p1d-samerail-c32-c40 (2026-09-18), README "Headline results" (20,711 at C40).
- Pack-up llrepro-c104-tail (2026-10-28), README and optimization ledger (C104 x3 = 48,204).
- Pack-up llrepro-c104-conc (2026-10-27), README (llr37 48,713; C112 45,668).
- Task package pd_agentx_tuning (main, intake_and_baseline, tune_campaign readmes) and the pd-agentx-tuning skill
  SKILL.md.
