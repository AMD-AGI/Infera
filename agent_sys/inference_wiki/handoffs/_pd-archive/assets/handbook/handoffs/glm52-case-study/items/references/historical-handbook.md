---
name: pd-agentx-tuning
description: Use when tuning or bringing up prefill/decode-DISAGGREGATED LLM serving (PD disaggregation, prefill/decode split, SGLang PD, Mooncake RDMA KV transfer) for an agentic, closed-loop, long multi-turn workload such as AgentX, and the goal is throughput (tok/s/chip, tok/s/GPU, qps) - including a NEW model bring-up for PD, choosing the deployment shape (P:D ratio, same- vs cross-node, TP/DP-attention/PP, DPA vs DCP decode), concurrency sweeps, KV transfer slowness or failures, prefill HiCache / prefix-cache capacity, decode KV capacity and mem-fraction, MTP/EAGLE speculative decoding depth and simulated acceptance, kernel overlays and GEMM retune, kernel-level profiling of a new model (decode bench tools, graph-mode attribution, operator worksets) and KernelForge kernel optimization, garbling or GPU faults found while tuning, and judging whether a measured delta is real. Distilled from GLM-5.2 on MI355X (20.7k -> 48.2k tok/s/chip). 中文触发词：PD 分离、预填充/解码分离、AgentX、智能体负载、吞吐调优、tok/s/chip、KV 传输、Mooncake、MTP/EAGLE 投机解码、DPA/DCP、HiCache、并发扫描、瓶颈定位、新模型 PD 上线、乱码排查、内核 profiling、算子提取、KernelForge、GEMM 调优。
---

# PD-AgentX tuning handbook

Start new kernel campaigns through the primary `agent-sys-kernel-forge` skill;
[skill discovery and composition](../../../../../forge-migration.md) explains how. The
`kf_kernel_optimization` parent task adds serving-specific inputs and acceptance,
preserving workset or native AKLR measurement authority. Embedded handoff
commands/results are historical; use their migration companions for new runs.

Distilled from a six-week campaign that raised GLM-5.2 PD-disaggregated serving on the AgentX workload from
**20,711 tok/s/chip (C40, 2026-09-18)** to **48,204 tok/s/chip (C104, mean of 3, 2026-10-28)** on MI355X with
SGLang PD + Mooncake RDMA. Use it to tune a NEW model faster: the flow, the decision tables and the measurement rules
transfer; the GLM-5.2 numbers are priors and worked examples, not targets.

Two caveats travel with every number in this skill:

- **All throughput numbers use simulated MTP acceptance** (`SGLANG_SIMULATE_ACC_LEN`, 3.61 for EAGLE 5/1/6, 2.99 for
  3/1/4). Simulation forces the accept count: it is timing-only and waives output correctness.
- **The 48,204 stack garbles under real acceptance** (a teammate's bisect, second-hand). Prefill
  `SGLANG_PP_COMM_OVERLAP=1` (main) and `--pp-async-batch-depth 1` each expose a PP chunk-KV race on prompts longer
  than one prefill chunk; the root cause was a missing stream-ordering gate, and a 2-hunk patch ("v3") restored
  correctness; its throughput cost is unmeasured (one teammate run of 48,360 on another node pair vs our 48,408 without
  v3; no same-node A/B; second-hand). Our own "two flags off" runs (overlap + decode
  custom AR off, async still on) peaked at 44,245 (single run, C88) and were never correctness-checked.
  See `handoff:best-stack-garble`, `handoff:pp-comm-overlap`.

## What this skill gives you

| You get | Where |
|---|---|
| The ordered tuning flow (steps 0-8, plus step 9 close-out) with exit criteria per step | `references/tuning-flow.md`, `handoff:tuning-flow` |
| A new-model intake checklist (dtype inventory, KV cell, capacity math, silent defaults, arch-gated levers) | `references/model-intake.md`, `handoff:model-intake` |
| How to find the binding PD stage, plus a symptom -> stage -> lever table | `references/bottleneck-diagnosis.md` |
| Every lever tried (kept / rejected / neutral / void / open) with its GLM-5.2 effect and risk | `references/levers-catalog.md` |
| Measurement discipline: is a delta real? | `references/measurement.md` |
| Correctness under perf tuning: gates, garble bisect, GPU-fault ladder | `references/correctness.md` |
| Ops pitfalls (version migration, images, JIT caches, preemption, shell traps) | `references/pitfalls-ops.md` |
| The full knowledge tree as a map with cross-links | `references/knowledge-map.md` |
| The GLM-5.2 case study, best-stack composition, rejected ledger, open items | `references/case-glm52.md` |
| Desensitized per-run analysis scripts and how to adapt them | `tools/`, `tools/README.md`, `references/tools.md` |
| Kernel-level method for a new model: decode bench tools, profiling, operator worksets, KernelForge, e2e A/B | `references/kernel-profiling-and-optimization.md`, section "Kernel-level task packages" below |
| GEMM retune for a new model (harvest -> tune -> merge / mount -> verify -> A/B; decode exact-M vs prefill bucketed) | `references/gemm-retune.md` |
| One handoff per big optimization / experiment / method (README + summary.json + command) | `handoff:<node_id>` (index: `references/knowledge-map.md` section 1b outline, [H] = handoff; usage: section "How to use the handoffs" below) |
| An agent_sys task package that runs this flow as two AI tasks | `pd_agentx_tuning` (below) |

## Labels used in this file

- `Cnn` (e.g. C104) = closed-loop client concurrency. `A1` / `A2` = fresh-stack run / warm second run.
- `4+4` = one PP4xTP1 prefill (4 GPUs) + one TP4/DPA4 EAGLE decode (4 GPUs) on two nodes (a teammate's kit).
- `DPA4` = TP4 decode with DP-attention 4; `DCP4` = decode context parallel 4 (`--dcp-size 4`, no DP-attention);
  `PP4` = prefill pipeline parallel 4.
- `K3` / `K5` = MTP draft depth, EAGLE 3/1/4 / 5/1/6.
- `R1` / `R2` = router policies: release prefill routing accounting at prefill completion / pick the decode rank by
  in-flight demand.
- `SPF` = shortest-prefill-first schedule policy; `KF` = the custom decode kernel overlay (`handoff:kf-decode-overlay`);
  `v3` = a teammate's PP chunk-wait patch (`handoff:pp-comm-overlap`, `items/code/pp-chunk-wait.patch`).
- "PP chunk-KV race" = a prefill-PP read of a chunk's KV before the stream that writes it has finished.
- "Golden AL" = a published per-model, per-depth acceptance length (here the InferenceX table for GLM-5.2 thinking on:
  K3 2.99, K4 3.33, K5 3.61), used as `SGLANG_SIMULATE_ACC_LEN` for comparability with that publication.
- `Infera PR #N` / `Infera #N` = a PR in the internal Infera repository (Infera PR #209 = another team's ATOM recipe
  analysis, second-hand); `sglang #N` = sgl-project/sglang; `fork PR #N` = a PR in the team's GLM-5.2 SGLang fork
  (e.g. fork PRs #50 / #51 / #54 in the kernel-level examples).
- `llrN`, `ppdaN`, `ppdcN`, `dcpxN`, `g3x1` = internal run ids (labels only). Full list: `references/knowledge-map.md`
  (ground rules) and `references/levers-catalog.md` (run-id glossary).

## Five facts that shape the whole campaign

1. **The score is mostly input.** AgentX is a closed loop; ~99 % of scored tokens are input (prefix hit ~96 %), so
   tok/s/chip behaves like qps x mean ISL, counted over ALL prefill + decode GPUs. TTFT inflation lowers qps directly,
   and mean ISL falls as concurrency rises. Always report qps and ISL next to the score.
   (`references/measurement.md`, node `score-anatomy`)
2. **The whole context KV is re-sent every turn.** By default the SGLang PD decode keeps no prefix cache
   (`--disaggregation-decode-enable-radix-cache` defaults to False), so prefill hits shrink neither decode KV nor
   transfer bytes (~5-8 GB per request on GLM-5.2). With EAGLE/MTP, SGLang v0.5.19 and v0.5.21 also reject the flag,
   while the v0.5.22-based image and upstream main after sglang #40857 (merged 2026-10-14) accept it with
   EAGLE/EAGLE3; stock SGLang rejects decode HiCache with MTP. Our one run of decode radix (+ decode session affinity) lost
   4.0 % through DP-attention rank imbalance; with a non-DPA (TP) decode that mechanism is absent and the lever is
   untested. (`handoff:context-resend-decode-radix`)
3. **Shape and stage-targeted fixes beat generic knobs.** Cross-node legs (+14-20 %), the PP4 prefill (+8.8 %,
   bundled) and reproducing a teammate's 4+4 kit gave large steps, and so did levers aimed at the measured binding
   stage (DCP pack fix +23.8 %, decode kernel overlay +8.0 % / +18.9 % on two stacks, router R2 +6.6 %, MTP K3
   +4.8 %); generic serving knobs mostly moved the score ~1 % or less (our reading of the trajectory, not a
   controlled comparison).
   (`handoff:shape-same-vs-cross-node`, `handoff:shape-4plus4-pp4-dpa4`)
4. **The peak concurrency moves after every capacity or step-time change** (C40/C48 -> C56 -> C72-C80 -> C96 -> C104),
   and past the knee the drop is a cliff. (`handoff:concurrency-sweep`)
5. **The binding stage moves after every structural win** (own phases: decode step -> KV send -> prefill device KV
   -> KV transfer -> prefill queue -> decode step + decode KV -> prefill queue, the last one second-hand). Re-diagnose; do not keep pushing the last bottleneck.
   (`handoff:bottleneck-history`)

## Working principles

Three principles shape how to use everything below. Where any other text here reads stricter, these win, except
for safety (shared hosts, deletions, secrets) and correctness (label simulated acceptance; gate the final stack).

1. **Keep exploring; GLM-5.2 results are priors, not rules.** A lever that paid or failed on GLM-5.2 paid or failed
   at one binding stage, on one shape and one model. Judge by marginal yield, not by band membership: when about
   three consecutive kept-or-neutral one-knob runs each gained less than ~2x the noise band (GLM-5.2: < ~2 %), or
   a first-order capacity estimate shows the current shape cannot reach the objective with the remaining knobs,
   stop turning knobs: re-diagnose the binding stage and weigh a structural option (deployment shape, P:D ratio /
   instance count, decode layout DPA / DCP / DEP, prefill parallelism, async CPU KV tier, decode prefix reuse, the
   open-items lists). Also re-diagnose and review structural options every ~5 scored runs, whether or not knobs
   still pay. Keep part of the run budget for exploratory runs. GLM-5.2: late one-knob runs mostly landed within
   about +-1 % (llr13 +0.9, llr14 +0.35, llr28 +0.9, llr31 -0.3, llr50 -0.4, llr51 +1.2 % unreplicated), and the
   kept llr29 / llr32 / llr33 gave +1.0 / +0.9 / +1.1 % each, which this trigger fires on. P:D > 1 and a DEP decode
   were never run because the user fixed the topology at 4+4; the async CPU tier was never run either (it was
   queued behind a HiCache load-time measurement, P26). Procedure: `references/tuning-flow.md` "When progress
   stalls" (where its trigger wording differs, this one applies).
2. **Validation is light: checks guide, they do not gate.** The task-package validators ask only for a minimum
   (findings: `summary.json` with `status`; baseline: `best` and `bottleneck`; tuned stack: `score_tok_s_chip` and
   `correctness_status`; items `result` and `env`; the README sections agent_sys requires; one `command` (or
   `script`) item, which agent_sys requires for a `reproducible` handoff; no secrets). Everything else (Tree position,
   extra keys, checklists in the references) is recommended structure; the baseline's `command` + site file are what
   tune_campaign relaunches from, so ship them. Use it
   where it saves a run or a misreading. Polishing trivia to satisfy a checklist is wasted budget.
3. **Analyze deeply before costly experiments.** Before a GPU run, combine code reading of the engine path (LSP /
   serena symbol tools), upstream research (`gh search issues` / `gh search prs`, changelogs) and the run's own
   traces, logs and metrics. Name the hypotheses and the result that would tell them apart; run only if the run can
   discriminate. Worked positives: send-boundary timers found the GPU pack at 91 % of send time before the DCP pack
   fix was written (`handoff:dcp-pack-fix`); the ROCm debug agent, code-object disassembly and a code read located
   the decode memory fault in an idle-rank draft path that read stale indexer metadata (`handoff:index-share-maf`);
   a teammate's bisect plus a code read of the chunk-KV send ordering explained the PP comm-overlap garble
   (`handoff:pp-comm-overlap`, second-hand). Worked negatives: a "chunk 65536 costs -9.8 %" attribution withdrawn as
   a first-run artefact (`handoff:prefill`); a short-smoke "+12 %" that vanished on swapped GPU halves; envs read
   nowhere in the image, which voided runs; a fused indexer with a 1.36-1.40x op speedup that scored -1.5 % end to
   end (`handoff:kf-decode-overlay`). Procedure: `references/tuning-flow.md` "Analysis gate before each experiment";
   toolbox per stage: `references/bottleneck-diagnosis.md` section 12.

## If your model is dense / standard (GQA) attention / no MTP

Several headline GLM-5.2 wins do not apply to such a model: the KF kernel overlay (sparse MLA / DSA indexer / MoE kernels), MTP K3 and FP8 draft ([arch:MTP]), index_share
([arch:DSA+MTP]), the expert-truncation capacity probe ([arch:MoE]). The DCP
pack fix and DCP step levers ([layout:DCP]; GLM-5.2 numbers are MLA/DSA) apply only if kv_heads < attn_TP and your
engine supports DCP for your attention backend (`references/model-intake.md` I9). OffloaderV2 was used on the GLM-5.2 prefill only;
check whether your engine supports it for your model. Start with the levers below, still in the flow order (sweep,
locate the binding stage, then that stage's levers). "Untested" means no GLM-5.2 run speaks to it.

- First, from `references/model-intake.md` I3/I4, compute (a) decode KV capacity in requests at your ISL for every
  candidate decode layout and (b) wire bytes per second = per-token KV cell x ISL x qps (the whole context is re-sent
  each turn, fact 2) vs the summed rail line rate. A large GQA cell can make decode KV or the wire the first binding
  stage; then KV dtype and decode radix (the doors below) become first-order candidates, untested here.

| Lever | Still applies? | GLM-5.2 evidence (simulated acceptance; one variable unless stated) |
|---|---|---|
| Concurrency sweep, re-sweep after each change | yes [agnostic] | peak moved C40 -> C104 (`handoff:concurrency-sweep`) |
| Placement: same- vs cross-node legs | yes; re-measure | cross-node +14-20 % on the ROCm/Mooncake HIP-IPC path (`handoff:shape-same-vs-cross-node`) |
| PP prefill | measured only against an imbalanced DP-attention prefill; vs a plain-TP prefill untested: A/B it if `prefill_queue` binds, not a default | queue p90 13.7-15.9 s -> 0.14 s, +8.8 % bundled (`handoff:prefill-pp4-tp1`) |
| Prefill HiCache + write policy | yes [agnostic] | write_back +19.3 % prefill-bound (second-hand), +0.1 % with prefill slack (`handoff:hicache`) |
| SPF | yes, prefill-queue-bound | +15.4 % (second-hand); starvation tail (`handoff:prefill-spf`) |
| Router R1 | yes, prefill-bound | +5.44 % (second-hand, P8D8) (`levers-catalog.md` router) |
| Router R2 | only with a DPA decode or several decode instances | +6.6 % (`handoff:router-r2-decode-demand`) |
| Sender transfer-queue shard | when the shard key is constant (DP1/TP decode, affinity) | +8.2 % on a DCP (DP1) decode (`handoff:sender-queue-shard`) |
| Rail pinning / cross-rank fix | rail-isolated fabrics | failures 51 -> 0, +5.6 % (second-hand) (`handoff:rail-pinning`, `handoff:cross-rank-fix`) |
| Decode layout (TP vs DP-attention vs decode replicas) | untested for GQA; check engine DP-attention support for the model class (exercised only on MLA here), then A/B TP4 vs DPA4 vs N replicas of TP(4/N) behind the router, recording per-rank KV tokens | DPA4 beat DCP4 on GLM-5.2 [layout:DCP] (`handoff:decode-dpa-vs-dcp`); per-rank GQA cell: `references/model-intake.md` I3 |
| Wire-bound KV transfer | possible with a large KV cell; not seen on GLM-5.2 | RDMA averaged ~8 % of line rate on the 4+4 stack (`references/bottleneck-diagnosis.md` wire check) |
| Decode mem fraction + allocator empty_cache | yes [agnostic] | 0.93 -> 0.95 +1.1 %; empty_cache +6.7 % (DCP4 decode, other node, mem 0.85 -> 0.88 in the same step: not single-variable) (`handoff:decode-mem-fraction`, `handoff:allocator-empty-cache`) |
| Decode max-running / graph-bs caps | yes [agnostic SGLang] | enabler for C48; coarse capture list -8.9 % (`handoff:decode-max-running-graph-bs`) |
| Decode tokenizer workers | when the decode frontend CPU is at 100 % | +13.6 % (second-hand, CPU-bound); neutral when not CPU-bound |
| GEMM retune | yes on ROCm/aiter; on other GPUs use the engine's GEMM tuning path (untested here). With full attention the decode attention reads every resident KV token, so its share grows with context: profile the step at the workload ISL and rank attention kernels / backend / KV dtype next to GEMMs (`references/model-intake.md` I6) | +0.9 % on GLM-5.2, single run (weak prior here) (`handoff:aiter-gemm-retune`) |
| Decode custom all-reduce | yes, with a correctness gate | +0.4 % on a DPA4 decode; a TP decode's all-reduce share is model-specific: read it from your step profile before ranking; garbled on two GLM-5.2 stacks (`handoff:custom-ar-garble`) |

Doors closed on GLM-5.2 that may be open for you (untested here): decode radix cache (without EAGLE on any base; with EAGLE/EAGLE3 on bases after sglang #40857; fact 2), decode
HiCache, KV cache dtype (e.g. FP8 KV for a BF16-KV GQA model), page size (`references/levers-catalog.md`, memory:
closed on GLM-5.2 for [arch:MLA/DSA/MTP] reasons). Not covered by this KB: an external draft model (EAGLE3, n-gram)
for a model without an MTP head. See also `references/model-intake.md` I9.

## The tuning flow (short form; full form in `references/tuning-flow.md`)

| # | Step | Exit criterion | Read | Handoffs |
|---|---|---|---|---|
| 0 | **Model intake**: per-rank weight dtypes, per-token KV cell (incl. sparse-attention index-K and draft KV), capacity per 0.01 mem-fraction, feature switches and config defaults that silently enable features | written intake sheet; capacity predicted, then confirmed in the startup log | `model-intake.md` | `model-intake`, `dcp-on-pd-enablement` |
| 1 | **Agree the objective of the phase** (throughput only / latency SLO / publication rules such as upstream image + DRAM budget) and **gate correctness with real acceptance** before any simulated run. Measure real acceptance per K on AgentX-like inputs (`handoff:acceptance-measurement` steps 1, 4). Set `SGLANG_SIMULATE_ACC_LEN` per K to a published golden AL only for comparability with that publication; otherwise use the measured real value per K (where a handoff, e.g. `spec-decoding` step 2 or `mtp-depth`, says "golden value for perf runs", read it as this rule). Record both. Baseline K = the model's default depth; compare K values later (step 6, decode step) as scored runs, each arm simulated at its own measured real accept length, and note the real K-ratio next to the simulated one (GLM-5.2: golden 3.61 / 2.99 at K5 / K3 vs real AgentX-like K5 2.67-2.81 / K3 2.32-2.61, offline, 40 synthetic prompts; real K3/K5 ratio 0.87-0.93 vs 0.828 simulated, `correctness.md`; the served PD readings 2.57-2.59 ran with the prefill lacking the EAGLE args and are not a clean measure, `handoff:acceptance-measurement`) | objective written in the brief; gate passed or failure recorded; simulated value and its source recorded | `tuning-flow.md`, `correctness.md` | `tuning-flow`, `correctness-gates`, `acceptance-measurement` |
| 2 | **Nodes, image, measurement protocol and noise band** (node preflight, image provenance, window length, warm-up, fresh vs warm stack, replicate policy) | preflight clean; protocol frozen; replicate spread known at the operating point | `measurement.md` | `measurement-discipline`, `warm-stack-protocol`, `node-preflight`, `image-provenance`, `rail-pinning` |
| 3 | **Reproduce the strongest known recipe verbatim** and use it as the differential reference | within noise of the published number (GLM-5.2: 37,392 vs 37,310) | `tuning-flow.md` | `gap-analysis-vs-reference`, `shape-4plus4-pp4-dpa4` |
| 4 | **Concurrency sweep** of the reference, from below the knee, bracketing the peak | peak and the next point above it measured | `tuning-flow.md` | `concurrency-sweep` |
| 5 | **Locate the binding stage** (queue states, Little's law, prealloc-wait fraction, matched-load step time), then read the engine code of that stage and search upstream issues/PRs for it (principle 3) | verdict + evidence; confirmed by moving the bottleneck | `bottleneck-diagnosis.md` (section 12 toolbox) | `bottleneck-localization`, `bottleneck-history`, `capacity-probe-truncation` |
| 6 | **Attack the binding stage**: capacity probe first, then that leg's levers ranked by probability x size; before each run pass the analysis gate (named hypotheses + the discriminating result); one variable per run, tested where its bottleneck binds; keep some runs for exploration (principle 1) | each lever kept / rejected with a named reference and replicate status | `levers-catalog.md`, `bottleneck-diagnosis.md`, `tuning-flow.md` (analysis gate) | per lever (table below) |
| 7 | **Re-sweep concurrency** after a structural win or a large capacity / step-time change (after small knobs, probe one point above the peak every few levers); when about three kept-or-neutral one-knob runs in a row each gain less than ~2x the noise band, and every ~5 scored runs regardless, **step back** to a structural option (principle 1) | new peak bracketed; or a structural option chosen with its rationale | `tuning-flow.md` ("When progress stalls") | `concurrency-sweep`, `shape-pd-ratio-instances`, `decode-dpa-vs-dcp` |
| 8 | **Re-qualify correctness of the final stack** with real acceptance; report the garble-free envelope separately | gate verdict on the exact final config | `correctness.md` | `best-stack-garble`, `sim-acceptance-waiver` |
| (9) | **Close the phase** (pack-up, open list; listed in `tuning-flow.md`, outside steps 0-8 of the handoff) | pack-up verified by a cold read | `tuning-flow.md` | `campaign-process` |

### Kernel-level work in the flow

- **GEMM retune is an early, cheap step for any new model.** From the first PD runs (steps 2-4) grep both legs' logs
  for aiter `not found tuned config` (a16w16 GEMMs) and `using 2stage default` (fused MoE, older aiter only: newer
  aiter misses silently, see `references/gemm-retune.md` 4b; quantized linears and experts use other tables, so a zero
  a16w16 count is not coverage); if hot GEMMs fall back to a `torch` default, retune them offline and mount the
  csv as one variable (decode: exact M; prefill: padded-M buckets after a spot-check). GLM-5.2: decode csv #1 +0.9 %
  (n=1, inside the ~1 % spread; step p50 down on all four ranks), csv #2 neutral, prefill exact tuning < 0.3 %
  (second-hand). Re-harvest after every operating-point change.
  `references/gemm-retune.md`.
- **Kernel-level work comes after step 5 says decode or prefill compute binds** (GPU ~95-100 % busy inside the
  forward, the other legs with slack). Then: choose / build a decode bench tool, profile at the live batch (time from
  graph ON, shapes from an eager twin, count kernels per graph launch first), extract an operator workset weighted by
  the live batch distribution, run KernelForge on the operators whose share x plausible speedup clears the noise band,
  integrate through a gated overlay with an engagement audit, and keep a kernel only if the live step p50 and the score
  move in a one-variable A/B. Op speedup did not transfer by itself on GLM-5.2 (exact 1.36x fused indexer: -1.5 % end
  to end; a 2.39x DCP indexer on synthetic inputs made the decode slower; the kept bundle gave +8.0 % / +18.9 %).
  `references/kernel-profiling-and-optimization.md`; task packages in "Kernel-level task packages" below.

## Decision entry points: symptom -> where to go

Skip handoffs whose `[arch:]` tag your model lacks (`references/model-intake.md` I9); `[specific]` gains are priors only.

| Symptom (measured) | Likely stage | Go to | Handoffs (GLM-5.2 effect) |
|---|---|---|---|
| Prefill queue p90 of many seconds, decode KV not full; DP-attention prefill ranks imbalanced | prefill scheduling | `bottleneck-diagnosis.md`, `levers-catalog.md` (prefill) | `prefill-pp4-tp1` (queue p90 13.7-15.9 s -> 0.14 s), `prefill-spf` (+15.4 %, second-hand) |
| Score orders with prefill device KV; GPU prefix hit falls with load | prefill KV capacity | `levers-catalog.md` (prefill, memory) | `prefill-kv-capacity`, `capacity-probe-truncation`, `offloaderv2`, `hicache` |
| PP0 scheduler blocked in event sync inside eviction | HiCache write fence | `levers-catalog.md` | `hicache-evict-headroom` (+2.6-3.0 %, second-hand) |
| Decode prealloc-wait fraction ~0.5-0.6, one decode DP rank KV-full while others have room | decode placement | `levers-catalog.md` (router) | `router-r2-decode-demand` (+6.6 %, 34,288 -> 36,543) |
| Decode KV usage >= ~0.9 and requests wait for decode KV on every rank | decode KV capacity | `levers-catalog.md` (decode, memory) | `decode-kv-capacity`, `decode-mem-fraction`, `decode-admission-policy` (rejected), `prefill-complete-policy` (rejected) |
| Decode GPU ~100 %, decode KV ~0.9+, prefill not saturated | decode step / decode KV | `levers-catalog.md` (decode, spec, kernels, memory), `kernel-profiling-and-optimization.md`, `gemm-retune.md` | `decode-mem-fraction`, `mtp-depth` [arch:MTP] (K3 +4.8 %), `kf-decode-overlay` [specific GLM-5.2 kernels; pattern agnostic] (+8.0 % on the kit, +18.9 % on ppda1), `aiter-gemm-retune` [aiter/ROCm; workflow agnostic] (+0.9 %), `decode-max-running-graph-bs` |
| KV transfer p50 of seconds while per-rail NIC tx is far below line rate (GLM-5.2: 2.5-3.9 of ~38 GB/s) | sender side (queueing, packing) | `bottleneck-diagnosis.md`, `tools.md` (send-boundary instrumentation) | `sender-queue-shard` [agnostic; constant shard key] (+8.2 % on a DCP decode), `dcp-pack-fix` [layout:DCP] (+23.8 %) |
| Transfers fail / time out / 503 on a rail-isolated fabric | NIC routing | `levers-catalog.md` (KV transfer) | `rail-pinning`, `cross-rank-fix` (failures 51 -> 0, +5.6 %, second-hand) |
| Same-node P and D, transfer ~7x slower than cross-node | same-node copy path | `levers-catalog.md` (shape) | `shape-same-vs-cross-node` (+14-20 % cross-node), `same-node-hip-ipc` |
| Score falls but ITL/TPOT improve, prefix hit collapses, 1800 s KV-wait timeouts appear | past saturation | `bottleneck-diagnosis.md` | `concurrency-sweep` |
| First run on a fresh stack below a warm second run (same-node: 7.6-12.6 %); low-C points erratic ("cold/warm drift") | protocol / draft-KV seed | `measurement.md`, `correctness.md` | `warm-stack-protocol`, `prefill-mtp-seed` |
| Considering DCP for the decode, or DCP decode slower than expected | decode layout | `levers-catalog.md` (decode) | `decode-dpa-vs-dcp` (DPA4 won: 26,321 vs 25,197 at C56; 34,288 vs 31,076 at C80 with a PP4 prefill, a bundle with decode mem / graph / empty_cache changes), `dcp-on-pd-enablement`, `dcp-step-levers`, `dcp-pack-fix` (all DCP items [layout:DCP], see `model-intake.md` I9) |
| Mid-run abort `HSA_STATUS_ERROR_OUT_OF_RESOURCES`, no torch OOM | runtime headroom | `levers-catalog.md` (memory), `pitfalls-ops.md` | `decode-mem-fraction`, `allocator-empty-cache` |
| Output garbles with real acceptance | correctness | `correctness.md` | `best-stack-garble`, `custom-ar-garble`, `pp-comm-overlap` |
| GPU memory access fault after tens of minutes under load | correctness / fault | `correctness.md` | `index-share-maf` (idle-path fix; upstream equivalent sglang #45156, ours #45483 closed as duplicate) |
| A knob shows no effect at all | knob never reached the process | `measurement.md` (live config verification) | node `live-config-verification` |
| Engine upgrade breaks bring-up | ops | `pitfalls-ops.md` | `version-migration` |
| One node slower or failing while an identical node serves; decode ITL several x a known-good build of the same tag | node / image | `pitfalls-ops.md`, `measurement.md` | `node-preflight`, `image-provenance` |
| Warm-up looks hung for tens of minutes (JIT build, graph capture, weight load) | ops | `pitfalls-ops.md` | `jit-cache-warmup` |
| Same-node legs die at RCCL/IPC init | ops (PID namespace) | `pitfalls-ops.md` | `samenode-pid-collision` |
| A kernel change looks big in a short smoke | measurement | `measurement.md` (kernel A/B), `kernel-profiling-and-optimization.md` (sections 4.4-4.5) | `kf-decode-overlay`, `decode-step-anatomy` |

## Rules that decided whether a delta was real

| Rule | What it means in practice | GLM-5.2 evidence | Read |
|---|---|---|---|
| **One variable vs a named reference** | One site/env file per run layered on its parent; dryrun the rendered launch and token-diff argv/env against the reference's LIVE command; mark multi-variable comparisons non-attributable; record corrections in a ledger | Identical argv on another node or image build is not single-variable (node-to-node up to ~9-10 %) | `measurement.md` |
| **Know the noise band; replicate before keeping** | Treat deltas < ~1-2 % as unresolved; opposite-sign single replicates mean no effect; replicate the best, not everything | Same node-pair replicates ±0.8-1.6 % (C80), ±1 % (C104); same-node C40 range warm 2.0 %, fresh ~5 %; teammate ~±3.5 % per run | `measurement.md`, `handoff:warm-stack-protocol` |
| **Fixed protocol** | Same window, warm-up and stack state for both arms | Same-node: fresh first run 7.6-12.6 % below a warm second run (cross-node pairs mixed, -2.5..+2.0 %); an "image gain" (+5.1 %) was warm vs fresh (fresh vs fresh -6.6 %); 1800 s windows read ~6 % lower than 3600 s | `handoff:warm-stack-protocol` |
| **Judge beyond the score** | Read qps, mean ISL, TTFT/TPOT quantiles, prefix-hit parity, stage histograms; the closed-loop mix varies > 3 % | Decode mem 0.95: score -3.7 % with qps +2.4 % and TTFT p90 -36 % (shorter mix, not a bad point) | `measurement.md` |
| **Verify the live config and the engaged code path** | Check `/get_server_info` / server_args line, container env, router startup Config, per-rank "patched/active" log lines | Several "proven" knobs were no-ops: env read nowhere, presence-only getenv, overlay module path absent; a router env name absent from one build's binary (inference) | `measurement.md`, `levers-catalog.md` |
| **Compare step time at matched load** | In a closed loop a faster upstream raises decode batch; bin step time by the busiest DP rank's running count | Cross-node TPOT 12.5 -> 15.7 ms with identical per-step cost | `bottleneck-diagnosis.md` |
| **Correctness waiver is labelled, never implied** | Simulated-acceptance results are timing-only; state it next to every number; never present acceptance as correctness | 48,204 stack garbles; "two flags off" runs 37.9-44.2k, not correctness-checked; v3 patch 48,360 (second-hand) | `correctness.md`, `handoff:sim-acceptance-waiver` |
| **Mechanisms need a code read or an experiment** | Otherwise write "mechanism not established"; label inferences and second-hand (teammate) results | A remembered "26k" turned out to be another config | `measurement.md`, `handoff:campaign-process` |
| **Stack throughput is not patch evidence** | For upstream PRs re-measure the narrowed change in isolation | The +23.8 % pack fix was a no-wait variant; the upstream revision keeps the wait and has only a microbenchmark, no serving number | `handoff:campaign-process`, `handoff:dcp-pack-fix` |

## GLM-5.2 anchor points (simulated acceptance; tok/s/chip)

| Date | Point | Score | Handoff |
|---|---|---|---|
| 09-18 | 1P1D P4D4 cross-node, TP4/DP4 DPA both legs, EAGLE 5/1/6, custom AR on, C40 | 20,711 | `case-v0519-start` |
| 10-21 | g3x1 (v0.5.21 stack moved from same-node to cross-node, rail i<->i, OffloaderV2 G3), C56 | 25,524 | `case-crossnode-g3x1` |
| 10-23 | ppda1 (PP4xTP1 prefill + DPA4 decode), C80; +R2 = 36,543 | 34,288 | `case-dcp-decode-leg` |
| 10-23 | llr1 (teammate 4+4 kit reproduced; teammate 37,310) | 37,392 | `case-llrepro-48k` |
| 10-26 | llr24 (+ index_share, kernel overlay, custom AR, TOPK_V2=false, pp-async 1, PP comm overlap), C96 | 44,432 | `case-llrepro-48k` |
| 10-28 | llr37 (best stack = + K3, FP8 draft, GEMM retune, decode mem 0.95), C104, mean of 3 | 48,204 | `case-best-stack-llr37` |

Full table, rejected ledger and open items: `references/case-glm52.md`.

Contrast case, **not PD** (colocated single SGLang instance; Muse Spark MXFP4 + DFlash, simulated AL 4.05; InferenceX
total tok/s per GPU over the colocated GPUs; not comparable with the GLM-5.2 numbers above):

| Date | Point | Score | Handoff |
|---|---|---|---|
| 11-10..11-12 | InferenceX #4881 TP4/EP4 C40 reproduced (published 47,866) -> + reclaim0 + FOOWW new base (mean of 5) -> + EP4 placement (one run) | 47,442 / 48,011 -> 50,634 -> 51,003 | `case-muse-agentx-colocated` |

## How to use the handoffs

- **Where:** `handoff:<node_id>` = `<handbook>/handoffs/<node_id>/` (README.md + items/). `<handbook>` is this
  skill's directory (e.g. `~/.claude/skills/pd-agentx-tuning` when installed as a Claude Code skill); inside a task
  run it is `$AGENT_SYS_TASK_PACKAGE/assets/handbook`. An id with no `<handbook>/handoffs/<id>/` dir is an inline
  sub-node: read it in its parent handoff's README (Sub-items); `references/knowledge-map.md` names the parent.
  The canonical published copies are also in the team knowledge repo (agent_sys `astk remote`; `<publisher>` = the
  account that published this package): handoffs under `<publisher>/draft/handoffs/pdx-<node_id>/content/` (published names carry a `pdx-` prefix), the task
  package (with this handbook inside) under `<publisher>/draft/tasks/pd_agentx_tuning/`; refresh from there with
  `astk remote sync`. This is the source to refresh from, not the path to read.
- **Kernel-level examples:** `handoff:<id>` with one of the 26 kernel-level ids (`references/knowledge-map.md`
  section 4, e.g. `handoff:workset-glm52-decode`) is a kbk example handoff, published as
  `<publisher>/draft/handoffs/kbk-<id>/content/` and shipped inside its kernel-level task package at
  `$AGENT_SYS_TASK_PACKAGE/assets/examples/<id>/`; it is not under `<handbook>/handoffs/`. The kbk and PD-AgentX id
  sets do not overlap. Kernel-level handoffs of content type `code` (`decode_bench_tool`, `operator_workset`) have
  README sections Purpose / Interface / Boundary and `items/codes/`.
- **Layout:** `README.md` (Purpose, Tree position, How to run, Result, Environment, Watch out, Sources),
  `items/result/summary.json`, `items/command` (placeholder bash: `${MODEL_DIR}`, `${IMAGE}`, `${PREFILL_NODE}`,
  `${DECODE_NODE}`, `${WORK}`; faithful to what ran, not necessarily runnable as-is), `items/env`, optional
  `items/watchout` and `items/code/*.patch`.
- **Read order:** `summary.json` first - `status` (kept / rejected / neutral / void / open / fixed / info / method),
  `evidence` (experiment / code-read / second-hand / inference / mixed), `transferability`, `headline`, `lessons`,
  `glm52_specific`; then `Watch out`; then the numbers.
- **Transferability tags:** `[agnostic]` applies to any PD agentic serving; `[arch:<class>]` only if the new model has
  that feature (MoE, MLA, DSA, MTP); DCP is a deployment layout: DCP items are tagged `[layout:DCP]` (MLA, or GQA with
  kv_heads < attn_TP; engine support required; `references/model-intake.md` I3/I9) - older drafts wrote `[arch:MLA]` or
  `[arch:MLA-DCP]` for the same scope; `[layout:colocated]` holds for a single-instance engine where prefill and decode share GPUs (the Muse
  contrast case; on PD, re-test on the leg that has the same mechanism); `[specific]` is GLM-5.2 / ROCm /
  Mooncake-ionic / cluster detail - use as a hint, re-measure.
- **Tree position** in each README gives parent, children and cross-links; `references/knowledge-map.md` shows the
  whole tree. Area nodes (`workload-concurrency`, `deployment-shape`, `router`, `prefill`, `kv-transfer`, `decode`,
  `spec-decoding`, `kernels`, `memory`, `correctness`, `methodology`, `tools`, `ops`, `glm52-case-study`) group the
  leaves. Each area has an overview handoff (`handoff:<area-id>`) that orders its leaves, and `handoff:root` orders
  the areas; start there. The colocated Muse Spark contrast case `case-muse-agentx-colocated` (not PD; children
  `muse-fooww-prefix-reuse`, `muse-ep4-expert-placement`, `muse-tp4-scratch-crash`, `muse-tp4-decode-step-anatomy`)
  hangs off `root`, knowledge map section 2.15. All 87 handoffs, including the 15 overviews, are under
  `<handbook>/handoffs/`.

## The agent_sys task package `pd_agentx_tuning`

Runs this flow as two AI leaves (Infera PR #208 format); the skill is shipped to the agents as the handbook
(`$AGENT_SYS_TASK_PACKAGE/assets/handbook/`, the path the leaf briefs read; the whole skill directory, `handoffs/`
included, is copied there when the package is built).

| Leaf | Does | Writes (kind) | Checked `summary.json` keys (minimum) | Recommended extra keys |
|---|---|---|---|---|
| `intake_and_baseline` | steps 0-5: intake, correctness gate, baseline PD deployment, protocol + noise band, sweep, bottleneck verdict | `pd_baseline` | `best`, `bottleneck` | `model`, `shape`, `concurrency_sweep`, `best.score_tok_s_chip`, `best.concurrency`, `bottleneck.stage`, `bottleneck.evidence` |
| `tune_campaign` | steps 6-8: one lever per run, re-sweep, final correctness | `pd_lever_finding` (one handoff: the headline lever; other levers, rejected ones included, as `## Sub-items` entries + `items/result/ledger.csv` rows) | `status` | `node_id`, `title`, `parent`, `transferability`, `evidence`; README `## Tree position` |
| | | `pd_tuned_stack` | `score_tok_s_chip`, `correctness_status` | `shape`, `concurrency`, `replicates` (list), `open_items` |

Every kind checks items `result` and `env`, no placeholders and no secrets (plus the README sections agent_sys
requires). agent_sys also requires a `command` (or `script`) item with the executable bit; keep it short and
faithful to what ran, and do not spend runs polishing it. The extra keys are recommended, not checked: add them when
they help the next reader reproduce or resume.

```bash
ASTK=<agent_sys>/tools/skill/lib/astk.py          # the astk CLI from Infera PR #208
PKG=<path>/pd_agentx_tuning
$ASTK show "$PKG"                                  # static check of the package
$ASTK run-init --run "$RUN" --package "$PKG" \
  --var model_dir=... --var image=... --var prefill_node=... --var decode_node=...
$ASTK workflow --run "$RUN"                        # emit the Workflow script for the leaf graph
$ASTK check --package "$PKG" --kind pd_lever_finding --content <content dir> \
  --var model_dir=x --var image=x                  # pre-check one finding before sealing
$ASTK remote backup ...                            # upload to <user>/draft in the knowledge repo
```

## Kernel-level task packages

Five independent agent_sys packages (Infera PR #208 format) carry the kernel-level work of
`references/kernel-profiling-and-optimization.md` and `references/gemm-retune.md` for a new model. Each is one AI task
with one output kind (every kind is checked for no placeholders and no secrets; content type `reproducible` kinds
also need `items/result/summary.json` with `status`; content type `code` kinds (`decode_bench_tool`,
`operator_workset`) carry README Purpose / Interface / Boundary and `items/codes/` by convention, not by the checker),
ships its GLM-5.2 examples at `$AGENT_SYS_TASK_PACKAGE/assets/examples/<id>/`, and is published as
`<publisher>/draft/tasks/<package>/` (examples as `kbk-<id>`). They feed the `decode step` / `kernels` levers of
`pd_agentx_tuning` and use this handbook as optional input. Their briefs and examples cite this handbook's handoffs as
`pdx:<id>` (= `handoff:<id>` here) and kernel-level examples as `handoff:<id>`.

| Package | Output kind | Does | Examples (parent first) |
|---|---|---|---|
| `decode_bench_tool_build` | `decode_bench_tool` (code) | build or adapt decode bench / profiling tools for a new model (fake-input decode server, per-op micro-bench, in-process whole-step bench) and prove them against the real server | `decode-bench-tools-overview`, `tool-fake-input-decode`, `tool-perop-microbench`, `tool-inprocess-step-bench` |
| `kernel_profiling` | `kernel_profile`, `decode_bench_sweep` | profile decode (and prefill) at kernel / op level with the bench tools and on the live PD server; rank ops per phase; ISL / batch sweeps | `kernel-profiling-overview`, 4 profiles, 7 sweeps |
| `operator_workset_extraction` | `operator_workset` (code) | turn a profile into an operator workset: live-batch shape distribution, references, tolerances, harness | `workset-glm52-decode` |
| `kf_kernel_optimization` (KernelForge) | `kernel_campaign_result` | one operator through KernelForge, back into the engine via a gated overlay, engagement audit, one-variable e2e verdict | `kf-overlay-integration`, six `kf-campaign-*` |
| `gemm_retune` | `gemm_tuned_configs` | harvest untuned GEMM shapes from live logs, tune offline (aiter tuner), merge / mount, verify engagement, e2e A/B; decode exact-M vs prefill bucketed | `gemm-retune-decode`, `gemm-retune-prefill-bucketed` |

A sixth, separately published package covers the live-server rung with a different tracer:

| Package | Output kind | Does | Example |
|---|---|---|---|
| `calibprof_server_profile` | `calibprof_server_profile` (reproducible) | build the team-calibrated rocprofiler-sdk fork (jiejingzhangamd/rocm-systems, ROCm 7.2 branch) in the serving image, smoke it, trace a bounded window of decode steps of the live server (json-tool + `sitecustomize.py` window hook, nothing traced during graph capture), per-rank per-phase per-kernel table with gates (full rank set, unassigned time <= 5 %, causality 0) | `muse-calibprof-tp4-c40-v180p1` (Muse TP4 C40, 1106 / ROCm 7.2 / MI355X: live VERIFY graph fully visible, 1,095 graph-replayed kernels per step, no `DEBUG_CLR_GRAPH_PACKET_CAPTURE` set) |

Relation to `kernel_profile`: same question (where does a live decode step spend GPU time, per phase), different
instrument. `kernel_profiling` uses torch/Kineto windows and an eager twin for identity; `calibprof_server_profile`
attributes every dispatch, including graph replays, to its launching HIP call and the enclosing forward, so it needs
no eager twin. Its kind is separate because its gates (rank set, duration-based unassigned share, causality) are
specific to that tracer. Published as `<publisher>/draft/tasks/calibprof_server_profile/` and
`<publisher>/draft/handoffs/muse-calibprof-tp4-c40-v180p1/` (not a `kbk-` example; not counted in the 26).

Typical order on a new model: `gemm_retune` early (cheap); then, once step 5 says compute binds,
`decode_bench_tool_build` -> `kernel_profiling` -> `operator_workset_extraction` -> `kf_kernel_optimization`. The same
`astk` commands as above apply (`--kind` = the package's output kind).

## Reference index

| File | Read when | Contents | Key handoffs |
|---|---|---|---|
| `references/tuning-flow.md` | starting a campaign; at each step boundary | steps 0-8 plus step 9 close-out, with goal, actions, knobs, measurements, exit criteria, traps, GLM-5.2 numbers; bottleneck history as worked example | `tuning-flow`, `bottleneck-history`, `gap-analysis-vs-reference`, `concurrency-sweep` |
| `references/model-intake.md` | before the first launch on a new model | dtype inventory, KV cell, capacity math, compute budget, silent defaults, draft-head overrides, arch-gated levers, DCP porting pointer | `model-intake`, `dcp-on-pd-enablement`, `index-share-for-mtp` |
| `references/measurement.md` | before every A/B; when a delta is small or surprising | score anatomy, workload drift, protocol, noise, one-variable discipline, live config checks, judge beyond score, metric traps, kernel A/B | `warm-stack-protocol`, `concurrency-sweep` |
| `references/bottleneck-diagnosis.md` | step 5, and after every structural win | request lifecycle states, gauges, Little's law, verdict rule, matched-load step, capacity probes, saturation signatures, symptom -> lever table | `capacity-probe-truncation`, `bottleneck-history` |
| `references/levers-catalog.md` | step 6: choosing and ranking levers | every lever by area: knobs, applies-when, GLM-5.2 result, status, transferability, risk | all lever handoffs |
| `references/correctness.md` | step 1, step 8, any garble or fault | waiver, real acceptance, gates, garble bisect, GPU-fault ladder, three cases, pre-publication checklist | `correctness-gates`, `best-stack-garble`, `custom-ar-garble`, `index-share-maf`, `sim-acceptance-waiver`, `acceptance-measurement` |
| `references/pitfalls-ops.md` | bring-up, upgrades, unattended runs | symptom -> cause -> fix for migration, colocation, images, patches, JIT, preflight, teardown, preemption, disks, shell, shared hosts, automation | `version-migration`, `samenode-pid-collision` |
| `references/tools.md` + `tools/README.md` | analysing a run; instrumenting a stage | shipped scripts (per-run summary, decode/PP0 stats, time series, score recompute, argv diff, run wrapper/guard) and unshipped tool patterns | `analysis-toolkit` |
| `references/kernel-profiling-and-optimization.md` | step 5 says decode or prefill compute binds; a new model needs a kernel-level picture; before any KernelForge campaign | decode bench tool families (comparison, equivalence checks), profiling (bench vs live, graph-mode attribution, per-phase split, comm share, ROCm profiler visibility incl. the `DEBUG_CLR_GRAPH_PACKET_CAPTURE` conflict), operator workset (8-step recipe, live batch model), KernelForge loop, overlay integration, e2e A/B, GLM-5.2 lessons, the 5 task packages | `kernels`, `decode-step-anatomy`, `kf-decode-overlay`; kbk `decode-bench-tools-overview`, `kernel-profiling-overview`, `workset-glm52-decode`, `kf-overlay-integration` |
| `references/gemm-retune.md` | first PD runs of any new model; after any operating-point change | harvest -> tune -> check -> merge / mount -> verify -> A/B; decode exact-M vs prefill bucketed; aiter merge / lookup / padded-M facts with file:line; results; traps; open items | `aiter-gemm-retune`; kbk `gemm-retune-decode`, `gemm-retune-prefill-bucketed` |
| `references/knowledge-map.md` | looking for a topic or its neighbours | every tree node with tag, takeaway, handoff id; cross-link edges; the 26 kernel-level examples (section 4) | all |
| `references/case-glm52.md` | wanting a worked example or a prior | five phases, best-stack composition per leg + router, rejected ledger, open items, external recipes and their ranking | `case-*` handoffs |

## Working rules for agents using this skill

- Write a prediction before each run; record kept, rejected and neutral results alike (a rejected lever is a finding).
- Never compare across a correctness-waiver boundary (simulated vs real acceptance) or across topologies without
  per-GPU denominators that count every P and D GPU (TP x PP x instances).
- When a section here and a handoff disagree, the handoff (with its sources) wins; report the disagreement.
