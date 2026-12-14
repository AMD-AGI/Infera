# PD-AgentX tuning flow for a new model (ordered)

Current campaign procedure: [Hyperloom Forge and external AKLR KB](../../../../../forge-migration.md).
Use `agent-sys-kernel-forge` for new runs; historical tables retain original revisions.

Load this reference when you start, resume or re-plan a throughput campaign for a prefill/decode-disaggregated (PD)
deployment serving the AgentX agentic workload (closed loop, multi-turn, long context, heavy prefix reuse). It gives
the steps in order. Each step lists its goal, actions, commands/knobs, what to measure, the exit criterion, the
typical traps, the GLM-5.2 example numbers and the handoffs that hold the evidence.

The procedure is **[agnostic]**. The numbers are **[specific]** to GLM-5.2-MXFP4 on MI355X with SGLang
v0.5.19/v0.5.21/v0.5.22-based images (`${IMAGE}` = SGLang-based ROCm image + local patches) and Mooncake RDMA.
Do not carry them to another model as targets.

Citation convention: `handoff:<node_id>` = `<handbook>/handoffs/<node_id>/` (README.md + items/; `<handbook>` = the
skill directory, or `$AGENT_SYS_TASK_PACKAGE/assets/handbook` inside a task run). Ids written as plain `<node_id>` without the prefix are tree nodes without
their own handoff (inline sub-nodes: read them in the parent handoff's README Sub-items; `references/knowledge-map.md`
names the parent. Area nodes have overview handoffs and are cited as `handoff:<area-id>`).

## Conventions used in every number below

| item | value |
|---|---|
| score | AgentX total tok/s per GPU over **all** P+D GPUs (tok/s/chip); a PP stage counts as GPUs (TP x PP) |
| window | 3600 s scored, 10 warm-up requests per lane (InferenceX 918524ff AgentX replay driven by AIPerf) |
| acceptance | MTP/EAGLE with **simulated** acceptance (`SGLANG_SIMULATE_ACC_LEN` 3.61 at EAGLE 5/1/6, 2.99 at K3 = EAGLE 3/1/4). Timing only, never correctness |
| noise | +-0.9 % at C80, +-1 % at C104 (3 replicates each on the 4+4 stack). The closed-loop mix (mean ISL) differs > 3 % between runs |
| runs | single runs unless marked "mean of N"; teammate measurements are marked **second-hand** |
| run labels | internal run ids (llr37, g3x1, ppdc2, q1 ...) are labels; each is explained at first use |

Trajectory in one line: 20,711 (C40, 2026-09-18) -> 48,204 (mean of 3, C104, 2026-10-27/28) on GLM-5.2. The
48,204 stack **garbles under real acceptance** (teammate check on the llr35 flags, second-hand); its garble-free
twin's best measured point was 44,245 (C88, single run, output not re-checked; C80 was not run, so the peak is not
bracketed from below). Source: `handoff:tuning-flow` Result A, `handoff:concurrency-sweep`.

## The flow at a glance

| step | name | goal | exit criterion | main handoffs |
|---|---|---|---|---|
| 0 | Model intake | know weights, KV bytes/token, feature switches before the first launch | intake card written; every switch proven from the running engine | `handoff:model-intake` |
| 1 | Objective + correctness gate | agree what the phase optimizes; prove the stack is output-correct under real acceptance | objective in the brief; gate passes on every P and D rank | `handoff:correctness-gates`, `handoff:sim-acceptance-waiver` |
| 2 | Nodes, image, measurement protocol, noise band | make numbers comparable and know their noise | preflight clean; protocol frozen; noise band measured (>= 3 replicates) | `handoff:node-preflight`, `handoff:rail-pinning`, `handoff:image-provenance`, `handoff:warm-stack-protocol`, `handoff:analysis-toolkit` |
| 3 | Reproduce the strongest known recipe; gap-analyze | turn "their config vs ours" into a measured differential reference | reproduction within noise (score, qps, mean ISL); the differing stage named | `handoff:gap-analysis-vs-reference` |
| 4 | Concurrency sweep | find the peak of the reference | peak bracketed on both sides, best point replicated | `handoff:concurrency-sweep` |
| 5 | Locate the binding stage | name the leg/stage that limits the score at the operating point | one stage queued or saturated while the others have slack; confirmed by a one-leg probe where ambiguous | `handoff:bottleneck-history`, `handoff:capacity-probe-truncation` |
| 6 | Attack the binding stage | raise the score with levers of that stage, one variable per run | lever kept only if gain > noise band and survives a replicate | lever map below |
| 7 | Re-sweep and re-diagnose | the peak and the binding stage move after every structural win | new peak bracketed; binding stage re-read | `handoff:concurrency-sweep`, `handoff:bottleneck-history` |
| 8 | Re-qualify the final stack | report a correct number next to the fast one | gate re-run on the final stack; garble-free envelope measured at its own peak | `handoff:best-stack-garble`, `handoff:correctness-gates` |
| 9 | Close the phase | make it reproducible and resumable | pack-up verified by a cold read; open list written | `handoff:campaign-process` |

Loop: steps 5 -> 6 -> 7 repeat until the objective is met or the open list is empty. A shape change (placement,
PP/DP layout, P:D ratio) is a step-6 lever with a large effect and always triggers step 7 and a new step-1 gate.
Two practices run through the loop: the **analysis gate before each experiment** and the **step-back procedure when
progress stalls** (both below, after step 9). The exit criteria in this file are guidance for a sound result, not
paperwork: meet their intent and move on.

---

## Step 0 - Model intake

| field | content |
|---|---|
| goal | Write a one-page intake card before the first PD benchmark: real precision per weight group, bytes per token in every KV pool (main, index-K, draft), per-layer compute shapes, which features run where (MLA, sparse-attention indexer, MTP/NextN, MoE + shared expert), and every silent default |
| actions | Read `config.json` and the quantization config per tensor group; compute the per-token KV cell; turn each pool size into "requests at the workload's ISL"; list feature switches and their source (checkpoint default, launcher override, engine default) |
| commands / knobs | Read `server_args=ServerArgs(...)` in each engine log; grep the startup log for capture lists, KV pool tokens per rank, fusion decisions; on the first PD runs also grep both legs' logs for aiter `not found tuned config` (GEMM fallbacks at the operating point: the cheap early retune, `references/gemm-retune.md`) |
| measure | KV tokens per rank per leg; free memory after graph capture; which kernels the hot shapes hit |
| exit criterion | Card written; every switch value proven from the **running engine**, not from the launcher |
| traps | A checkpoint advertised as MXFP4 quantized only the routed target experts (attention, indexer, draft MoE, dense MLP stayed bf16). The checkpoint default `index_share_for_mtp_iteration = true` meant an empty override was ON while earlier runs forced it OFF. The NextN draft class silently lost shared-experts fusion |
| GLM-5.2 example | Main KV cell 55,224 B per token on v0.5.19/v0.5.21 (MLA 576 B + index-K 132 B, x 78 layers) plus a 708 B draft pool on decode; 47,700 B per token logged on the v0.5.22-based stack (index-K elided; gain never measured as a single variable, `handoff:decode-kv-capacity`). Kernel exposure check: a second-hand single-GPU microbench found the Triton sparse-MLA prefill kernel ~38 % slower once the per-layer KV pool tensor exceeds 2 GiB (production prefill pool ~6.2 GB per layer per rank; no end-to-end run, `handoff:sparse-mla-2gib`); each turn re-ships the whole context (~143k tok x 55 KB ~ 7.9 GB, ledger arithmetic; measured `kv_transfer_total_mb` avg 7.3-8.1 GB per request at C48-C64 same-node) |
| handoffs | `handoff:model-intake`, `handoff:index-share-for-mtp`, `handoff:context-resend-decode-radix`, `handoff:decode-kv-capacity`, `handoff:sparse-mla-2gib` |

## Step 1 - Objective and correctness gate

| field | content |
|---|---|
| goal | Agree the objective of the phase (throughput only / latency SLO / correctness gate / publication rules) and write it into the brief. Prove the stack is correct under **real** MTP acceptance before any simulated-acceptance perf run |
| actions | (a) Write the objective and its constraints into the brief, and re-read it before proposing a run. (b) Run the decode with `SGLANG_SIMULATE_ACC_LEN` unset, run known-answer probes that reach every prefill and decode rank, then restart the decode with simulated acceptance for the perf window. (c) For a new stack use the bring-up ladder below. (d) No speculative decoding: there is no simulated-acceptance waiver, every perf run produces real output; gate G1-G5 on the perf config itself (drop the accept-length bar), optionally scan a sample of perf-run responses with the G4 garble classifier; the simulated-vs-real comparison rule does not apply (logical branch; not exercised in the GLM-5.2 campaign, which always ran MTP) |
| commands / knobs | `correctness_gate()` in `handoff:tuning-flow` items/command; probe set in `handoff:correctness-gates` |
| measure | known-answer pass count per rank; `finish_reason` distribution (classify `length` runaways first); long-context needle pass rate; GSM8K (publication gate >= 0.90 at the highest concurrency, second-hand rule reading) |
| exit criterion | Gate passes on all ranks with prompts longer than the prefill chunk and longer than the sparse-attention threshold (the indexer top-k recorded in intake I1; 2048 on GLM-5.2: shorter prompts never exercise selection); objective written |
| traps | Simulated acceptance forces the accept count and never looks at content: a simulated run cannot see a correctness bug. Bitwise text equality is not a gate (cold/cold outputs differ across DP ranks); use program-generated answers. lm-eval GSM8K (0.9697) did not see the best-stack corruption. Objective drift costs runs: 6 completed runs (llr44-llr48 incl. llr45r) plus 2 queued and cancelled (llr48r, llr49) went to a garble-free config during a throughput-only phase |
| GLM-5.2 example | Real-acceptance check of the llr35 flags (= llr37 flags at C96, second-hand): 10 of 200 probes garbled; needle 13/64 at 16k and 2/16 at 86k vs 64/64 on the reference. Phase objectives used: "> 23,000 at C44 then C48" (10-12, not reached: 22,306), "throughput only" (10-26), "perf phase ignores correctness" (10-28) |
| handoffs | `handoff:correctness-gates`, `handoff:sim-acceptance-waiver`, `handoff:best-stack-garble`, `handoff:custom-ar-garble`, `handoff:acceptance-measurement` |

Bring-up ladder for a new stack (from the DCP4 runbook, `handoff:tuning-flow` Sub-item E):

| # | stage | note |
|---|---|---|
| 1 | smoke, eager decode, no simulated acceptance | one-number math prompt, one 32K random prompt, 16 new tokens |
| 2 | passkey 8K / 34K / 96K, each sent several times | the router spreads them over prefill ranks |
| 3 | repeat with the decode CUDA graph | capture took ~30 min on the DCP path |
| 4 | GSM8K vs a reference server | |
| 5 | perf smoke with simulated acceptance (3.61), AgentX C16 short window | |
| 6 | stress | |
| 7 | acceptance debugging only if needed | |

Keep eager steps at low concurrency: on the GLM-5.2 DCP path the eager decode built the page table at full width
(later runtime OOM). For an engine version bump, first get a relaxed config to pass, then restore the target config
one hypothesis group at a time (`handoff:version-migration`: 5 failed full-target rounds, then 27 debug rounds to
pass).

## Step 2 - Nodes, image, measurement protocol, noise band

| field | content |
|---|---|
| goal | Make every later number comparable and know how large a real difference must be |
| actions | (a) Node preflight before every bring-up: GPUs idle twice 60 s apart, no foreign containers / KFD processes / port listeners, no uncorrectable / deferred ECC and no large or growing correctable count (a small static count: record it and re-read ECC after an outlier score), disk space, image id, kernel caches, byte-verified RDMA transfer per rail. (b) Pin the image by what is inside (engine `+g<commit>`, aiter / Mooncake commits, native library hashes, RootFS DiffIDs). If the two nodes or two runs differ in content, that is a variable: record it and do not compare across it. A different image ID with identical content (docker load re-ID) is not a mismatch. (c) Measure the transfer path per GPU/rail before the engine (rail reachability matrix). (d) Fix the protocol: window, warm-up, fresh vs warm stack, replicate policy. (e) Measure the noise band on the reference with >= 3 replicates |
| commands / knobs | `DURATION=3600`, `WARMUP_PER_LANE=10`, `CONC=<n>`; one site file per run; dryrun of the rendered argv; liveness guard that stops the client if the decode stops batching (`guard()` in `handoff:tuning-flow` items/command) |
| measure | A1 (fresh) vs A2 (after `POST /flush_cache` on both legs) vs restarted-stack score; replicate spread; cold bring-up time per stage (weight load, JIT, graph capture) |
| exit criterion | Preflight clean on both nodes; one protocol frozen and written; noise band known |
| traps | A state effect masqueraded as a version gain: "v0.5.21 beats v0.5.19" (+5.1 %) was a warm A2 vs a fresh run; fresh vs fresh it was -6.6 % for the target config. `/flush_cache` did not reset the effect, a restart did. Unaligned comparisons lie by more than any lever (a teammate's aligned 3600 s run scored +21.47 % over its own 1200 s run, second-hand). Node health: a run on a GPU later showing 13.2 M correctable ECC errors was voided. Cold JIT/graph time can exceed a short preemption-exempt window. Co-locating both legs on one node needs every per-process identity made disjoint (PIDs, port blocks, IPC mode, cache dirs): a PID-namespace collision was misread as an "RCCL init race" for ~2.5 weeks |
| GLM-5.2 example | A1 19,335-20,371 vs A2 21,681-22,114 (+7.6 % to +12.6 % per pair, same-node v0.5.21). After the teammate's prefill-MTP fix (second-hand), the 4+4 campaign ran fresh A1-only rounds and replicated only the best (spread +-0.1 % to +-1 % at C80-C104) |
| handoffs | `handoff:measurement-discipline`, `handoff:node-preflight`, `handoff:rail-pinning`, `handoff:cross-rank-fix`, `handoff:same-node-colocation`, `handoff:samenode-pid-collision`, `handoff:image-provenance`, `handoff:runtime-patch-delivery`, `handoff:jit-cache-warmup`, `handoff:warm-stack-protocol`, `handoff:prefill-mtp-seed`, `handoff:analysis-toolkit`, `handoff:shell-harness-traps`, `handoff:storage-host-limits`, `handoff:cluster-preemption` |

Per-run read list (have these tools before the first tuning run, `handoff:analysis-toolkit`): one summary row
(score, qps, mean ISL, TTFT p50/p90, TPOT, cache hits, per-stage histogram percentiles, errors); a steady-window
per-rank queue readout of both legs; 10-min series of queues and ISL; a `server_args` differ.

## Step 3 - Reproduce the strongest known recipe, then gap-analyze

| field | content |
|---|---|
| goal | Replace "their config vs ours" with a measured differential reference on your own nodes |
| actions | (a) Align measurement knobs: window, warm-up, client commit, trace set, scoring denominator, simulated acceptance, caps not under test. (b) Run the reference kit verbatim; rebuild its image from the same Dockerfile at the same commit; compare image IDs on both nodes; change only site values (node addresses, GPUs, NICs, work dir); record every unavoidable diff. (c) Decompose the gap stage by stage before diffing configs |
| commands / knobs | `stage_diff.py` (per-stage, per-role, per-DP-rank count and mean from two `/metrics` snapshots), `prealloc_attrib.py` (attribution of prealloc-queued samples), `argdiff.py` (two `server_args` lines) in `handoff:gap-analysis-vs-reference` items/code |
| measure | score ratio vs completed-request ratio; mean ISL; TTFT mean/p90 vs e2e - TTFT; per-stage means per DP rank (prefill queue, forward, transfer_kv, `decode_bootstrap`, `decode_transferred`); per-rank request counts |
| exit criterion | Reproduction accepted when score and qps are within the noise band and mean ISL within ~1 % (rule of thumb); the gap is "located" when one stage accounts for the TTFT/e2e difference and the others are equal within noise |
| traps | Reproduction is not identity (rebuilt image ID differed; one patch landed at a +3 line offset). Result JSON metadata can be wrong (listed pp=1 for PP4 runs): trust `server_args`. Verify feature switches in the running binary (router env names differ per build; read the router startup Config line). Analysis drafts contain errors: keep an adversarial verifier pass and label claims VERIFIED / INFERRED / unknown |
| GLM-5.2 example | llr1 (= the teammate's 4+4 kit run unchanged on our nodes) 37,392 vs 37,310 (+0.2 %), qps 2.557 vs 2.553, ISL 116.0k vs 115.9k. Our own 4+4 stack ppda1 34,288: decode step, prefill queue/forward and transfer equal; the gap sat in `decode_bootstrap` (3.69 / 7.45 / 5.20 / 3.60 s per DP rank vs 1.19 / 0.96 / 1.65 / 1.22 s); each decode rank had received exactly 2,379 requests (count-based pick). R2 (decode pick by in-flight input demand) alone: ppda3 36,543 (+6.6 %, TTFT p90 22.95 -> 10.04 s) |
| handoffs | `handoff:gap-analysis-vs-reference`, `handoff:router-r2-decode-demand`, `handoff:case-llrepro-48k`, `handoff:case-teammate-campaigns` |

When merging two tuned stacks, audit your own items as (measured gain? absent from the reference? applicable to its
shape?). On GLM-5.2 no own item cleanly qualified against llr7 (`handoff:gap-analysis-vs-reference` Sub-item D).

## Step 4 - Concurrency sweep of the reference

| field | content |
|---|---|
| goal | Find where the reference peaks before tuning anything at a fixed concurrency |
| actions | Start at or below the last known peak; step +8 lanes (+4 near the knee); continue until the score drops on at least one point above the best; one fresh deployment per point (or state the cache-carryover confound of a one-deployment sweep); replicate the best point and its neighbours |
| commands / knobs | client `CONC`; check that decode `--max-running-requests` and `--cuda-graph-max-bs` (`--cuda-graph-max-bs-decode`) do not cap the sweep (under DP attention every global cap is divided by the DP size) |
| measure | score, qps, mean ISL, TTFT p50/p90, TPOT, error count, number of `Decode transfer failed ... timed out after 1800.0s` lines, decode KV usage, decode prealloc-wait fraction, prefill batches/s, prefix GPU/CPU hit (`bneck_prealloc.py` in `handoff:concurrency-sweep` items/code) |
| exit criterion | Peak bracketed on both sides; best point replicated (n >= 2-3); adopt the highest replicated score, the lower of two points inside the band |
| traps | A sweep whose lowest point is its best has not found the maximum. Past the knee the drop is a cliff, and ITL/TPOT **improve** (survivors decode in small batches): never read ITL as a capacity signal. A cap that binds does not error; it looks like saturation. Mean ISL falls as CONC rises, so part of a "gain" can be a lighter mix (score ~ qps x mean ISL). Count the 1800-s timeouts |
| GLM-5.2 example | Empirical peak marker on this stack family: decode prealloc-wait fraction ~0.5-0.6 at the peak, falling score beyond ~0.7 (C96 0.35 / C104 0.58 / C108 0.73 / C112 0.90 on the K3 stack). Collapse example (v0.5.19 P4D4, t2f; one deployment for all points, so the prefix cache carried over): C40 19,799 -> C56 14,676 -> C72 8,764 -> C96 3,028, server GPU hit 93.9 % -> 11.5 % while ITL fell 13.58 -> 11.08 ms |
| handoffs | `handoff:concurrency-sweep` (incl. inline `saturation-signatures`), `handoff:decode-max-running-graph-bs` |

## Step 5 - Locate the binding stage

| field | content |
|---|---|
| goal | Name the leg and stage that limits the score at the operating concurrency |
| actions | Over the steady window (GLM-5.2: skip 10 min, drop the last 3 min) compute per leg: busy fraction, queue states, Little's-law residence, matched-load step time. The leg whose queue is non-empty most of the time, or whose GPU is ~95-100 % busy while the other has slack, is the candidate. Confirm with a one-leg capacity or speed probe plus a control when two legs could bind |
| commands / knobs | signal table below; `read_run()` in `handoff:tuning-flow` items/command; Little's law: residence = mean(sum over DP ranks of a gauge) / lambda, lambda = profiled ok requests / duration |
| measure | see the signal table |
| exit criterion | One stage named with evidence from at least two signals; ambiguous cases settled by a probe |
| traps | Do not name a bottleneck from TTFT shares or throughput alone: two GLM-5.2 readings were withdrawn once busy fractions and matched-load step times were added. "More running -> slower steps" had the causality reversed. Improving a non-binding stage does not raise a closed-loop score (C40: decode generation per DP was ~328-344 tok/s whatever TTFT did) |
| GLM-5.2 example | See the worked example below (P0-P7). Capacity probe: prefill-only 8 experts 25,905 (+16.1 % vs 22,306), prefill-only 128 experts 25,297 (+13.4 %), decode-only 8 experts 23,591 (+5.8 %), capped control 22,489 (+0.8 %) -> prefill device KV binds (non-faithful arms, single runs, four nodes) |
| handoffs | `handoff:bottleneck-history`, `handoff:capacity-probe-truncation`, `handoff:decode-step-anatomy`, `handoff:analysis-toolkit`, `handoff:bottleneck-localization`; tree nodes `matched-load-step-time`, `request-tracing` |

Signals to read, per leg, at the operating concurrency (SGLang names; from `handoff:bottleneck-history`):

| signal | where | what it says |
|---|---|---|
| decode busy fraction / GPU use | decode step times vs wall; `rocm-smi` 1-s probe | ~0.93-1.0 = decode is the service bottleneck |
| decode step ms vs busiest-rank running | `Decode batch` log lines | matched-load step cost; separates slower steps from more load |
| decode `#prealloc-req` frac>0, `token usage` | `Decode batch` lines | decode KV binds when prealloc-wait is high and usage ~0.9+ |
| decode `#transfer-req` | `Decode batch` lines | requests whose KV is still arriving |
| prefill `#queue-req`, `#pending-token`, share of bins with a queue | `Prefill batch` lines (PP0 for a PP prefill) | prefill service binds when its queue is non-empty most of the time |
| prefill `#bootstrap-req` | `Prefill batch` lines | prefill waiting for the decode to allocate (decode backpressure) |
| prefill `#inflight-req` and residence | `Prefill batch` lines; `num_prefill_inflight_queue_reqs` gauge | KV send in flight (last chunk sent -> transfer Success) |
| stage histograms | `/metrics` `per_stage_req_latency_seconds{stage=prefill_transfer_kv_cache}`, `queue_time_seconds`, `kv_transfer_total_mb`, decode `kv_transfer_alloc` | per-request stage time and bytes |
| Little's-law residence | gauges / lambda | splits TTFT into queue / forward / KV send; validate: #running / lambda == e2e - TTFT within ~0.2 s |

Diagnostic order used in the v0.5.21 capacity campaign: (1) per-DP decode pool occupancy split running vs in-flight;
(2) code read of admission / retraction; (3) Little's-law residence per phase; (4) upstream PR map; (5) ranked lever
table with risk; (6) rounds whose telemetry separates their hypotheses. Reading order for a saturated point: score,
output throughput, completed requests -> TTFT p50/p90 and errors -> effective prefill vs decode concurrency ->
aggregate vs per-user decode throughput -> theoretical vs actual cache hit -> ITL last.

## Step 6 - Attack the binding stage

| field | content |
|---|---|
| goal | Raise the score with levers of the binding stage, one variable per run, against a named reference |
| actions | (a) Rank candidate levers by (probability of a gain x expected size) against the **measured** limiter, not by their gain on someone else's stack; one ledger row per lever. (b) One site file per run layered on its parent; dryrun + argv diff must show exactly the intended change; guarded launch. (c) Test each lever at the operating point where its bottleneck binds. (d) Keep / reject by the decision rule. (e) Tag each lever with its correctness risk and publication compliance as you go |
| commands / knobs | `write_child_site()` / `run_one()` in `handoff:tuning-flow` items/command; lever map below |
| measure | score, qps, mean ISL, TTFT, TPOT, decode step p50, the binding stage's own counters (they must move the same way as the score) |
| exit criterion | Kept only if the gain exceeds the noise band and survives a replicate, and qps / TTFT / stage histograms agree; rejected if worse beyond the band; otherwise neutral (carry only if it frees a resource a later lever needs) |
| traps | Most imported knobs did not transfer (our own count: 10 of 14 runs sourced from external recipes or the teammate kit were rejected, neutral or failed; source tags are mixed, read as "most", not a rate). Multi-variable rounds are not attributable. A "throughput ~ 1 / decode step" model ranks decode levers but ignores prefill limits. A lever that is unsafe can cost far more at the final point than it gained where tested (PP comm overlap +1.7 % at C80; its removal -14.4 % at C104). A score drop can hide a better point (decode mem 0.95 on llr2: -3.7 % score, qps +2.4 %, TTFT p90 -36 %, mean ISL -6 %). A kernel only helps on calls that reach it (five silent bypasses on GLM-5.2) |
| GLM-5.2 example | One-variable stacking on the reproduced kit, C80 unless stated (`handoff:tuning-flow` Result B): llr1 37,392 -> llr3 index_share 37,743 (+0.9 %) -> llr5 decode kernels 40,777 (+8.0 %) -> llr6 decode custom AR 40,937 (+0.4 %) -> llr7 `SGLANG_OPT_USE_TOPK_V2=false` 41,679 (+1.8 %) -> llr11 `--pp-async-batch-depth 1` 42,506 (+2.5 %) -> llr13/14 decode `--stream-interval 30` + `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8` 43,043 (~+1 %, noise level; config mean 42,689) -> llr21 `SGLANG_PP_COMM_OVERLAP=1` mean of 3 43,399 (+1.7 % vs the llr14 config mean) -> C88/C96 44,233 / 44,432 -> llr27 MTP K3 46,565 (+4.8 %) -> llr29 FP8 draft MoE 47,014 (+1.0 %) -> llr32 GEMM retune 47,447 (+0.9 %) -> llr33 decode mem 0.95 47,957 (+1.1 %) -> llr37 C104 mean of 3 48,204 |
| handoffs | `handoff:case-llrepro-48k`, `handoff:case-best-stack-llr37`, `handoff:campaign-process` (ledger, adversarial verify, debug loop); tree node `idea-ranking-ledger` |

Measured and not kept on the same flow: decode radix + session affinity -4.0 %, graph capture 11 sizes -8.9 %,
`--pp-async-batch-depth 2` -1.5 %, Infera PR #209 MLA bmm configs +0.9 % (in noise), C112 -6.3 %, prefill chunk 16384
-2.2 % (`handoff:tuning-flow` Result B).

### Lever map by binding stage (GLM-5.2 evidence)

Use the row whose signature matches step 5. Numbers are GLM-5.2, single runs unless stated, simulated acceptance.
Skip levers whose tag your model lacks (`model-intake.md` I9; SKILL.md "If your model is dense / standard (GQA)
attention / no MTP"). Tags: [agnostic], [arch:MTP], [arch:DSA], [arch:MoE], [layout:DCP]; untagged
in-row items follow the row tag. The order here is not a plan: rank by expected gain at your measured binding stage
per GPU-hour, and put at least one structural or untried row ("When progress stalls") into the first ranked batch.

| binding stage (signature) | tag | levers tried on GLM-5.2 (unordered; GLM-5.2 effect is a prior for YOUR ranking) | measured effect | correctness / compliance flags | handoffs |
|---|---|---|---|---|---|
| KV transfer dominates TTFT (inflight residence and `prefill_transfer_kv_cache` grow with C; same-node) | [agnostic] | move the legs to two nodes over RDMA rail i <-> rail i | +14.4 to +19.2 % (A2 vs the same-node A2 band mean 21,289; g3x1 A2 25,376 = +19.2 %, g4x1 A2 24,362 = +14.4 %; cross-node mean ISL 4-7 % lower, not normalised); transfer_kv p50 ~7.5 s -> ~1.1 s | none found | `handoff:shape-same-vs-cross-node`, `handoff:same-node-hip-ipc`, `handoff:sender-queue-shard` |
| transfer fan-out of a new decode layout (each prefill rank sends to every decode rank) | [layout:DCP] (pack fix included) | transfer-queue shard + pack fix, then a same-stack control of the old layout | DCP4 19,691 -> 25,197 (C56); DPA4 control 26,321 (DCP4 still -4.3 %) | - | `handoff:decode-dpa-vs-dcp`, `handoff:case-dcp-decode-leg`, `handoff:dcp-pack-fix`, `handoff:dcp-on-pd-enablement`, `handoff:dcp-step-levers` |
| prefill device KV / prefix-cache capacity (score orders with prefill KV; GPU hit rises with it) | [agnostic]; OffloaderV2 [arch:MoE] | prefill `--mem-fraction-static`, host tier (HiCache), weight offload | capacity probe up to +16.1 % (non-faithful); prefill mem 0.90 23,127; OffloaderV2 not separable from noise; HiCache 50 GB/rank scored -9.1 % vs a 450 GB/rank reference (node and image build also differed: says size matters, not that bigger helps) | host-DRAM budget (benchmark limit 1,499 GB per 4-GPU server, second-hand rule reading) | `handoff:prefill-kv-capacity`, `handoff:capacity-probe-truncation`, `handoff:hicache`, `handoff:offloaderv2` |
| prefill queue (TP/DP-attention prefill, rank imbalance; queue p90 tens of seconds) | [agnostic] (SGLang PP) | PP4 x TP1 prefill; shortest-prefill-first; `--pp-async-batch-depth 1`; `SGLANG_PP_COMM_OVERLAP=1`; eviction headroom; larger host tier | queue p90 13.74 s (dcpx11, TP4/DPA prefill, same v0.5.22 DCP4 stack) -> 0.14 s (ppdc1; confounded with SPF / write_back / no offload); SPF +15.4 % (teammate 2P1D, second-hand); async depth 1 +2.5 %; comm overlap +1.7 %; eviction headroom +3.0 / +2.6 % (teammate, second-hand) | comm overlap and async depth expose a PP chunk-KV race (garble) without the teammate's chunk-wait patch v3; SPF has no aging (TTFT max 685 s), and the teammate's +15.4 % run was later found to rely on uninitialised draft KV (second-hand) | `handoff:prefill-pp4-tp1`, `handoff:prefill-spf`, `handoff:pp-comm-overlap`, `handoff:hicache-evict-headroom`; tree node `pp-async-batch-depth` |
| decode admission (TTFT in `decode_bootstrap`, uneven per rank, equal request counts per rank) | [agnostic] (Infera router) | router R2 (decode pick by in-flight input demand); per-rank running cap above the busiest rank's peak | R2 +6.6 % (34,288 -> 36,543); max running 64 -> 96 needed at C48 same-node (a rank ran 18 > 16/rank) | R2 amplifies a fast-failing decode rank. Rejected on GLM-5.2: a custom decode in-flight KV cap and late allocation (`--disaggregation-decode-allocation-policy prefill_complete`: sign flipped fresh vs warm, -5.6 % / +4.4 %; teammate 2P1D -4.0 %, second-hand). Measure running vs in-flight KV holders and retractions (0 in every v0.5.21 run checked) before touching admission | `handoff:router-r2-decode-demand`, `handoff:decode-max-running-graph-bs`, `handoff:decode-admission-policy`, `handoff:prefill-complete-policy` |
| decode step (decode GPU ~100 %, step time sets TPOT; verify graph dominates the step) | mostly [arch:*]; GEMM retune, custom AR [agnostic] | [arch:DSA+MoE] decode kernels at the real verify row counts; [specific] top-k path gating (set the switch so YOUR top-k kernel engages); [arch:MTP] MTP depth; [arch:MTP+MoE] draft quantization; [agnostic] GEMM retune of untuned shapes; [arch:DSA+MTP] index_share (hazard: decode memory access fault on idle DP ranks without the idle-path fix, `handoff:index-share-maf`); [agnostic, correctness-gated] custom all-reduce (gain measured on a DPA4 decode; on a TP decode read the all-reduce share from the step profile) | kernels +8.0 % (llr3 -> llr5; +18.9 % on ppda1 -> ppda2); TOPK_V2=false +1.8 % (only lets the overlay's top-k engage; without the overlay a teammate saw TOPK_V2=true +8.6 %, aggregated, second-hand); K5 -> K3 +4.8 % (step p50 55.3 -> 44.6 ms); FP8 draft +1.0 %; GEMM +0.9 %; index_share +0.9 %; custom AR +0.4 % | custom AR garbles (decode); kernels never had an end-to-end correctness run; KF overlay, FP8 draft, mounted GEMM csvs not allowed for publication (second-hand) | `handoff:kf-decode-overlay`, `handoff:mtp-depth`, `handoff:aiter-gemm-retune`, `handoff:index-share-for-mtp`, `handoff:decode-step-anatomy`, `handoff:custom-ar-garble` |
| decode KV capacity (prealloc-wait ~0.5+, token usage ~0.9) | [agnostic]; K3 [arch:MTP] | decode `--mem-fraction-static` (after freeing graph memory, e.g. by K3); graph batch set; R2 | mem 0.95 +1.1 % (llr33, failed at K5 earlier); mem 0.96 llr51 48,806 (+1.2 %, single, unreplicated); 11-size graph capture -8.9 % | `HSA_STATUS_ERROR_OUT_OF_RESOURCES` at high fractions: guard the run | `handoff:decode-kv-capacity`, `handoff:decode-mem-fraction`, `handoff:decode-max-running-graph-bs`, `handoff:allocator-empty-cache` |
| client concurrency below the peak (all legs have slack) | [agnostic] | concurrency sweep | C96 -> C104 +0.6 % (mean vs mean) | timeouts rise with C | `handoff:concurrency-sweep` |
| shape (one leg idles at the target concurrency) | [agnostic] | P:D ratio / instance count | one prefill instance +27.7 % per GPU over two at C64; one PP4 prefill tops out ~3.0 req/s (teammate, second-hand) | P:D > 1 and DEP decode never run on our stack | `handoff:shape-pd-ratio-instances`, `handoff:shape-4plus4-pp4-dpa4` |
| KV transfer, wire-bound (NIC bytes near line rate, not the send boundary) | [agnostic] | fewer bytes per turn: decode radix cache (row below), smaller KV cache dtype; more rails per rank | untested on GLM-5.2 (its wire ran at ~8 % of line rate) | - | `handoff:kv-transfer`, `handoff:context-resend-decode-radix` |
| decode layout (dense / GQA attention) | [agnostic] | first check that the engine supports DP attention for this model class (the KB exercised DPA only on an MLA model); A/B within 4 decode GPUs, the first decode A/B for a GQA model (the baseline takes TP4): TP4 vs DPA4 (if supported) vs N decode replicas of TP(4/N) behind the router (needs the weights to fit at TP(4/N), intake I2); record per-rank KV tokens (kv_heads < TP replicates KV); with > 1 replica, R2 and decode balancing become applicable | untested on GLM-5.2 | - | `handoff:decode`, `model-intake.md` I3 |
| decode KV capacity / KV transfer (no MTP, or MTP on a base after sglang #40857) | [agnostic] | decode radix cache (`--disaggregation-decode-enable-radix-cache`) with a non-DPA decode; KV cache dtype (e.g. FP8 KV for a BF16-KV model) | untested: closed on GLM-5.2 for MTP / DSA reasons (decode radix + session affinity -4.0 % there) | KV dtype changes numerics: re-run the correctness gate | `handoff:context-resend-decode-radix`, `handoff:decode-kv-capacity` |
| decode step (no draft head) | [agnostic] | external draft model or n-gram speculative decoding | not covered by this KB | measure real acceptance first and apply the simulated-acceptance waiver rules | `handoff:acceptance-measurement`, `handoff:sim-acceptance-waiver` |

Kernel and GEMM levers in depth (decode step or prefill compute binding): the end-to-end kernel method - decode bench
tools, profiling at the live batch with graph-mode attribution, operator worksets, KernelForge, overlay integration
and the one-variable e2e A/B - is in `references/kernel-profiling-and-optimization.md`; the GEMM retune procedure
(decode exact-M, prefill bucketed, aiter merge / lookup facts) is in `references/gemm-retune.md`. Both list the
kernel-level example handoffs (published as `kbk-<id>`) and the five kernel-level task packages.

## Step 7 - Re-sweep and re-diagnose after every structural win

| field | content |
|---|---|
| goal | Re-find the peak and the binding stage after a structural win or a kept change that moves the binding stage's counters (new shape or layout, a large capacity or step-time gain, removal of an unsafe flag) |
| actions | Re-run step 4 around the old peak, then step 5 at the new peak; re-test prefill-side ideas that were "non-binding" while decode was saturated (and vice versa). After small kept knobs (within ~2 noise bands), keep stacking at the current point and probe one point above the peak (+4-8 lanes) every few kept levers; do the full bracket when that probe wins (GLM-5.2 stacked nine kept or neutral levers at C80, llr3 -> llr21, before sweeping C88 / C96) |
| commands / knobs | client `CONC` (one fresh deployment per point); `bneck_prealloc.py` (`handoff:concurrency-sweep` items/code) and `read_run()` (`handoff:tuning-flow` items/command) on old and new reference |
| measure | same as steps 4 and 5; compare the stage counters of the new and old reference at the same concurrency |
| exit criterion | New peak bracketed (replicate only the point you will report); binding stage re-named with evidence |
| traps | The queue moves to the adjacent stage when one stage gets faster: a lever that sped up the decode lengthened the prefill queue. Record a lever that showed nothing on a non-binding stage as "non-binding at this point", not "rejected forever". Single-run gains shrink on replication (C104 +1.7 % single -> +0.6 % mean of 3) |
| GLM-5.2 example | llr3 -> llr7 at C80: decode step p50 70.1 -> 50.5 ms, running/rank 13.0 -> 10.5, prefill queue-req mean 1.17 -> 2.87, prefill pending tokens 148k -> 367k (PP0 stage; another reduction of the same runs gives 1.2 -> 2.2 and 148k -> 289k, same direction), decode transfer-req/rank 3.0 -> 4.5, prealloc frac>0 0.17 -> 0.24; score +10.4 % (qps +6.6 %). Mechanism of the shift not established. Peak moved C40/C48 -> C56 -> C72-C80 -> C96 -> C104; the garble-free stack moved it back to <= C88 |
| handoffs | `handoff:concurrency-sweep`, `handoff:bottleneck-history` |

## Step 8 - Re-qualify the final stack

| field | content |
|---|---|
| goal | Report the fast number and the correct number side by side |
| actions | Re-run the step-1 gate on the final stack under real acceptance, with prompts longer than the prefill chunk. If it fails, bisect in rounds (remove the dominant cause first, re-test the other suspects on the cleaned base). Measure the garble-free twin at its own concurrency peak |
| commands / knobs | `correctness_gate()` (`handoff:tuning-flow` items/command); probe set and pass thresholds in `handoff:correctness-gates` / `handoff:best-stack-garble` items/command; unset `SGLANG_SIMULATE_ACC_LEN` on the decode |
| measure | gate pass counts; garble-free score at its peak; 1800-s timeout counts; run-to-run spread of the safe stack |
| exit criterion | Both numbers reported with their status; every kept lever tagged with correctness and publication compliance |
| traps | Only multi-chunk prompts broke on GLM-5.2. "Garble-free" runs that only removed suspected flags are not verified correct. The safe stack was unstable run to run and had more timeouts (correlation only) |
| GLM-5.2 example | Best stack llr37 mean of 3 48,204 (C104). Garble-free settings (PP comm overlap off, decode custom AR off; pp-async 1 kept; output of these runs not re-checked): llr48 C88 44,245 (-8.2 %; C80 not run), llr46 C96 42,543, llr45 / llr45r C104 42,186 / 37,919 (-10 % spread), llr47 C112 39,475; timeouts 1 / 5 / 14-17 / 21 vs 2-4 with overlap on. A teammate's chunk-wait patch v3 restored correctness with overlap kept; its throughput cost is unmeasured (one teammate run of 48,360 on another node pair vs our 48,408 without v3; no same-node A/B; second-hand) |
| handoffs | `handoff:best-stack-garble`, `handoff:pp-comm-overlap`, `handoff:custom-ar-garble`, `handoff:correctness-gates`, `handoff:case-best-stack-llr37` |

## Step 9 - Close the phase

| field | content |
|---|---|
| goal | Make the phase reproducible by a stranger and resumable by the next agent |
| actions | Pack the milestone (spec, env, exact commands, patches, results) and verify it by a cold read (sha256, re-derived numbers); write the open list; upstream fixes only with isolated evidence (simulated-acceptance throughput is never patch evidence) |
| commands / knobs | pack-up "seven essentials" and the cold-read verification by a second agent (`handoff:campaign-process`) |
| measure | scores re-read from the source JSONs match the results table; deltas recomputed; scripts sha256-identical to the originals; secret scan |
| exit criterion | Pack-up verified; open list with the next one-variable runs and their references |
| traps | An unreplicated best single run is an open item, not the result (llr51 48,806 at decode mem 0.96 stayed unreplicated at phase close); second-hand items not re-verified must stay labelled as such in the pack-up |
| GLM-5.2 example | 4+4 phase close (2026-10-28): llr51r replicate (decode mem 0.96), prefill mem 0.91, prefill GEMM bucketed retune, verify-graph trace, HiCache load timing per PP stage, fused-indexer kernel port, decode re-tokenization |
| handoffs | `handoff:campaign-process`, `handoff:tuning-flow` Sub-item F |

---

## Analysis gate before each experiment

A fresh AgentX point held both legs' nodes for ~1 h 50 min on GLM-5.2 (bring-up + warm-up + 3600 s window). Before spending
that, spend minutes on analysis that may decide the question or sharpen it. Write a few lines (in the ledger row),
not a form:

| # | write down | how (tools) |
|---|---|---|
| 1 | the observation that motivates the run: which stage counter, histogram or trace | `references/bottleneck-diagnosis.md` sections 2 and 12; `handoff:analysis-toolkit` |
| 2 | the code path the lever acts on and whether it engages for your config | LSP / serena on the engine source: find the symbol, its references and callers (e.g. `send_kv_chunk`, `pop_preallocated`, `PrefillAdder`, `evict_for_alloc`); confirm the env var / flag is read where you think; confirm the kernel is reached by your shapes |
| 3 | what upstream already knows | `gh search issues --repo sgl-project/sglang "<symptom words>"`, `gh search prs --repo sgl-project/sglang "<module or function>"` (also `kvcache-ai/Mooncake`, `ROCm/aiter`), `gh pr view <n>`, release notes of the engine version you run |
| 4 | named hypotheses, including "no effect" and "measurement artefact" | e.g. H1 sender queueing, H2 pack kernel, H3 wire |
| 5 | the prediction of each hypothesis and the result that tells them apart; what result would make the run unnecessary | if the cheap analysis already decides, skip the run or run a cheaper discriminator (microbench, log-only timers, a short instrumented run read for its counters, not its score) |

Replicates, concurrency points and pure re-measurements need no gate. Keep the gate short; its purpose is to stop
runs that cannot discriminate, not to produce documents.

GLM-5.2 cases (`references/measurement.md`, handoffs named):

| case | what the analysis did | outcome |
|---|---|---|
| DCP pack fix (`handoff:dcp-pack-fix`) | log-only timers at the send boundary split queue / pack / post: the GPU pack was 91 % of send time (77.6 ms per pack vs 0.66 ms kernel on an idle GPU) | one targeted fix: pack 77.6 -> 0.6 ms, +23.8 % |
| index_share memory fault (`handoff:index-share-maf`) | knob bisect across nodes, ROCm debug agent (kernel + pc), code-object disassembly, call-site guards, code read | idle-rank eager draft read stale indexer metadata; 4-line fix; upstream search found an equivalent PR (sglang #45156; ours #45483 closed as duplicate: search first) |
| PP comm-overlap garble (`handoff:pp-comm-overlap`) | correctness bisect plus a code read of the chunk-KV send ordering (teammate, second-hand) | a chunk-wait gate (v3) restored correctness; its throughput cost is unmeasured (48,360 is one teammate run on another node pair vs our 48,408 without v3; no same-node A/B) (second-hand) |
| chunk 65536 "-9.8 %" (`handoff:prefill`) | attribution made from a first-run pair, no replicate of the reference | withdrawn: the reference replicate scored the same |
| short-smoke "+12 %" (`references/measurement.md` section 11) | 300-600 s smoke read as a score | vanished on swapped GPU halves |
| envs read nowhere (`references/measurement.md` section 6) | no code grep before the run | runs void; a code grep would have caught them in minutes |
| fused indexer 1.36-1.40x op (`handoff:kf-decode-overlay`) | op microbench only, no share-of-step bound | -1.5 % e2e; bound the gain by the op's share of the step first |

## When progress stalls (step back)

Trigger (rule of thumb, judged by marginal yield, not by band membership): about three consecutive kept-or-neutral
one-variable runs that each gained less than ~2x the noise band (step 2; GLM-5.2: < ~2 %), or a first-order capacity
estimate (item 2 below) showing the current shape cannot reach the objective with the remaining knobs. Also step back on
a schedule: re-diagnose and review the structural options every ~5 scored runs, whether or not knobs still pay. On
GLM-5.2 the trigger fires after llr29 / llr32 / llr33 (+1.0 / +0.9 / +1.1 %). Then:

1. Stop queueing knobs of the same leg. Re-run step 5 at the current operating point: the binding stage moved seven
   times on GLM-5.2 (`handoff:bottleneck-history`), and a knob of the previous stage cannot pay.
2. Estimate each leg's capacity per GPU (prefill req/s per prefill GPU, decode output rate per decode GPU,
   `references/measurement.md` section 1) and ask which structural change raises the binding leg's capacity per GPU.
3. Pick a structural option from the table, pass the analysis gate, and run it as an exploratory run against the
   current best.
4. Keep an exploration budget (suggestion, not a measured optimum: roughly one run in four or five) for options that
   are not the current top-ranked knob. Label them "exploration" in the ledger; one negative exploratory run is a data
   point at one operating point, not a closed door.

| structural option | when it is a candidate | GLM-5.2 status | handoffs |
|---|---|---|---|
| placement (same- vs cross-node legs, rails) | KV path slow, transfer stage dominates TTFT | cross-node +14-20 % (kept) | `handoff:shape-same-vs-cross-node`, `handoff:deployment-shape`, `handoff:rail-pinning` |
| P:D ratio / instance count | one leg idles while the other queues | teammate (second-hand): 1P(TP4)+1D(TP8) +27.7 %/GPU over 2P1D at C64, but one prefill saturated near C88 and 2P1D won above it; P:D > 1 never run on our 4+4 (topology fixed by the user) | `handoff:shape-pd-ratio-instances` |
| P:D within the GPU budget by instance width | prefill_queue binds and the weights fit at width 4/N (intake I2 / I5), or decode balance / KV binds | never run: split a leg into N instances of width 4/N behind the router (prefill 2 x TP2 / PP2; decode N x TP(4/N) or DP-attention replicas); compare per-GPU leg capacity first (item 2) | `handoff:shape-pd-ratio-instances`, `handoff:capacity-probe-truncation` |
| weight precision of the target model | decode KV binds, or a narrower instance does not fit | never run: a lower-precision checkpoint frees HBM for KV and can make a narrower instance fit; it changes numerics, so it needs the correctness gate, an accuracy check and the publication rules (precision may be fixed); record it as an open item if not allowed | `handoff:model-intake` |
| decode layout: DPA / DCP / DEP / N TP replicas | decode step or decode KV binds | DPA4 beat DCP4; DEP decode never run (an external 12:8 DEP8 recipe on other hardware reached 63,647, not comparable) | `handoff:decode-dpa-vs-dcp`, `handoff:dcp-on-pd-enablement`, `handoff:shape-pd-ratio-instances` |
| prefill parallelism (PP vs TP / DP-attention) | prefill queue, rank imbalance | PP4 x TP1 kept (bundle); PP vs plain TP never measured | `handoff:prefill-pp4-tp1` |
| host / async CPU KV tier | prefill prefix capacity binds; load-back on the critical path | HiCache kept; async CPU tier (node `async-cpu-tier`) never run | `handoff:hicache`, `handoff:hicache-evict-headroom` |
| decode prefix reuse (decode radix) | wire or decode KV binds; no MTP or MTP on a base after sglang #40857; a non-DPA decode | one run -4.0 % (DPA rank imbalance); open elsewhere | `handoff:context-resend-decode-radix` |
| speculative depth / draft | decode step binds | K5 -> K3 +4.8 % (simulated acceptance) | `handoff:mtp-depth`, `handoff:spec-decoding` |
| kernel work on the dominant op | decode step binds and one op family dominates the step profile | overlay +8.0 % / +18.9 % | `handoff:decode-step-anatomy`, `handoff:kf-decode-overlay`; method `references/kernel-profiling-and-optimization.md` |
| open items not yet run | any | list at machine release | `references/levers-catalog.md` section 12, `references/case-glm52.md`, `handoff:campaign-process` |

---

## Decision rules (apply to every run)

| rule | detail | source |
|---|---|---|
| one variable | every run = parent site + one change; argv diff shows exactly that change | `handoff:tuning-flow` |
| keep | gain > noise band, survives a replicate, qps / TTFT / stage histograms move the same way | `handoff:tuning-flow` |
| reject | worse beyond the band | `handoff:tuning-flow` |
| neutral | inside the band; carry only if it frees a resource a later lever needs | `handoff:tuning-flow` |
| judge beyond the score | score ~ qps x mean ISL; read qps, ISL, TTFT, stage histograms | `handoff:gap-analysis-vs-reference`, tree node `score-anatomy` |
| spend GPU time on the binding leg | levers of a non-binding leg are recorded "non-binding at this point" | `handoff:bottleneck-history` |
| re-sweep | after a structural win or a large capacity / step-time change; small knobs: probe one point above the peak periodically | `handoff:concurrency-sweep` |
| correctness | real-acceptance gate before the perf phase and on the final stack; never chain a speedup across a simulated and a real-acceptance number | `handoff:correctness-gates`, `handoff:case-v0519-start` |
| analysis gate | before a costly run: code path, upstream issues/PRs, traces; named hypotheses and the discriminating result | section "Analysis gate before each experiment" |
| step back | ~3 kept-or-neutral one-variable runs in a row each gaining < ~2x the noise band, or every ~5 scored runs -> re-diagnose and weigh a structural option; keep an exploration budget | section "When progress stalls" |

---

## Worked example: GLM-5.2, re-diagnosing after every structural win

The binding stage was read at seven successive points and changed between consecutive points. Every row is a
measurement; the "what moved it" column is the next change made, not a proven cause. Source:
`handoff:bottleneck-history` (phases P0-P7; machine-readable `items/result/phases.csv`).

| phase | date | shape / point | binding stage (as measured) | key evidence | what moved it | evidence class |
|---|---|---|---|---|---|---|
| P0 | 2026-09-23 | teammate P8D8, C80, v0.5.19 | prefill service / queue (heavy-tail misses at 4K chunk per rank) | P waiting mean 14.97, P queue mean 5.576 s vs D allocation 0.034 s; misses >= 32K were 3.44 % of requests but 41.58 % of miss tokens | chunk / scheduling studies (teammate) | second-hand |
| P1 | 2026-10-11 | same-node 1P1D P4D4 (TP4/DP4 attention on both legs), C40 | decode step cost | decode busy 0.93-0.96 per DP; step ~23-26 ms + ~3.0-3.5 ms per request on the busiest rank; admission never bound | earlier "prefill/transfer is the critical path" reading withdrawn | experiment |
| P2 | 2026-10-12 | same, C40 -> C44 | KV send (inflight) residence grows the most (TTFT reading) | KV send 2.95 -> 5.25 s; decode transfer-queue residence 4.54 -> 8.19 s; +4 lanes gave +3 % lambda | - | experiment |
| P3 | 2026-10-13 | same, C48 (q1 recipe) | prefill device KV (prefix-cache capacity) | score orders with prefill KV: 22,306 -> 25,905 (+16.1 %) when the prefill pool grew +50.8 %; capped control +0.8 % | prefill memory / HiCache / offload work | experiment (non-faithful arms) |
| P4 | 2026-10-19 | same-node P4D4 (pf90 / OffloaderV2 configs), C48-C64 | KV transfer stage dominates TTFT | inflight 5.7 s (C48) -> 14.9 s (C56) -> 23.0 s (C64); 7.3-8.1 GB per request | move to cross-node RDMA | experiment |
| P5 | 2026-10-21/23 | cross-node 1P1D P4D4, C56 | TP4/DP-attention prefill queue | prefill queue_time p90 18.66 s (g3x1), transfer stage avg 1.18 s | PP4 x TP1 prefill: queue p90 0.14 s on a v0.5.22 DCP4-decode stack (vs 13.74 s for the TP4/DPA prefill on that stack) | experiment (confounded) |
| P6 | 2026-10-24/26 | cross-node 4+4 PP4 prefill + DPA4 decode, C80 -> C96 | decode compute + decode KV | C96: decode GPU 100 %, KV mean 0.90, prealloc-wait 0.59; prefill GPU 61-81 % | decode kernels, MTP K3, decode mem | experiment |
| P7 | 2026-10-27/28 | best stack (llr37) + the teammate's PP chunk-wait patch v3, C104 | prefill queue again | prefill queue non-empty in 82 % of bins; prefill knobs moved the score +2.6..+4.6 % | eviction headroom, larger host tier (teammate) | second-hand |

Run labels: g3x1 = our v0.5.21 cross-node best (OffloaderV2 group 3); q1 = same-node recipe with decode max running 96
and prefill mem 0.88; pf90 = prefill mem 0.90; llr = run of the 4+4 reproduction campaign; llr37 = the best-stack run.

The same history as a score trajectory (`handoff:tuning-flow` Result A, `items/result/trajectory.csv`):

| date | flow step | run | C | score | vs reference | status |
|---|---|---|---|---|---|---|
| 2026-09-18 | first pack-up, 1P1D same-rail | - | 40 | 20,711 | - | info |
| 2026-10-12 | warm protocol, objective > 23,000 | q1 | 48 | 22,306 | +0.9 % vs C40 22,114 | kept |
| 2026-10-21 | shape: cross-node 1P1D P4D4 | g3x1 | 56 | 25,524 / 25,376 | +19.2 % (A2 25,376 vs same-node C56 A2 band mean 21,289) | kept |
| 2026-10-23 | shape: PP4 prefill + DCP4 decode | ppdc2 | 72 | 31,128 | +23.5 % vs DCP4 1P1D 25,197 (C56; several prefill changes at once, confounded) | kept |
| 2026-10-23 | step 3: reproduce the teammate's 4+4 kit | llr1 | 80 | 37,392 | +0.2 % vs 37,310 | base |
| 2026-10-24 | step 6: decode kernels, custom AR, top-k | llr7 | 80 | 41,679 | +10.4 % vs llr3 37,743 | kept |
| 2026-10-26 | step 7: re-sweep | llr24 | 96 | 44,432 | +0.45 % vs C88 44,233 | kept |
| 2026-10-26 | step 6: MTP K3 | llr27 | 96 | 46,565 | +4.8 % | kept |
| 2026-10-27 | step 7: re-sweep (mean of 3) | llr37 | 104 | 48,204 | +0.6 % vs C96 mean 47,897 | best |
| 2026-10-28 | step 8: garble-free envelope | llr48 | 88 | 44,245 | -8.2 % | open |

What the re-diagnosis taught (observations from the table; mechanisms mostly not established):

| lesson | GLM-5.2 evidence | handoff |
|---|---|---|
| The limit moves between consecutive concurrencies on the same stack | P1 (C40 decode step) -> P2 (C44 KV send) -> P3 (C48 prefill KV) | `handoff:bottleneck-history` |
| Moving to cross-node RDMA turned a transfer-bound system into a prefill-queue-bound one | P4 -> P5 (prefill config also changed: not a clean A/B) | `handoff:shape-same-vs-cross-node` |
| Making the decode faster moves the queue upstream into prefill | P6 llr3 -> llr7, and again P6 -> P7 at C104 | `handoff:bottleneck-history` |
| Where tested, the queued leg responded to its own knobs | P3 one-leg probe; P7 prefill knobs +2.6..+4.6 % (second-hand) | `handoff:capacity-probe-truncation` |
| Readings get withdrawn when busy fractions or matched-load step times are added | P1 superseded the "prefill/transfer critical path" reading | `handoff:bottleneck-history` |
| The largest jumps came from shape changes and kernel work; single knobs gave ~1 % each (our reading of the table, not a controlled comparison) | cross-node +14.4 to +19.2 % (A2 vs A2), PP4 prefill + DCP4 +23.5 % vs DCP4 1P1D, kernels +8.0 %; most serving knobs inside the ~1 % band | `handoff:tuning-flow`, `handoff:case-best-stack-llr37` |
| A new decode layout must win end to end at its own best concurrency, not on TPOT | DCP4 faster per request but -4.3 % vs DPA4 on the same stack; at C80 31,076 (DCP4) vs 34,288 (DPA4; bundle: decode mem, graph max and empty_cache also differed) | `handoff:case-dcp-decode-leg` |

Phase-by-phase narratives: `handoff:case-v0519-start` (bring-up, transfer, first garble root cause),
`handoff:case-v0521-samenode` (warm protocol, prefill capacity push to 23,771), `handoff:case-crossnode-g3x1`
(placement change, 25.5k), `handoff:case-dcp-decode-leg` (DCP4 trial, PP4 prefill, DPA4 verdict),
`handoff:case-llrepro-48k` (reproduce then stack to 48.2k), `handoff:case-best-stack-llr37` (composition of the best
stack), `handoff:case-teammate-campaigns` (parallel second-hand campaigns the 4+4 kit came from).

## Traps index (most expensive first)

| trap | cost on GLM-5.2 | handoff |
|---|---|---|
| Simulated acceptance hid a garbling stack | best stack not deliverable; safe twin -8.2 % at its own peak | `handoff:best-stack-garble`, `handoff:sim-acceptance-waiver` |
| Unaligned measurement or fresh-vs-warm comparison | +21.47 % from alignment alone (second-hand); a fake +5.1 % version gain | `handoff:gap-analysis-vs-reference`, `handoff:warm-stack-protocol` |
| Tuning at an inherited concurrency | peak moved five times; past the knee -6.3 % for +8 lanes (best stack) | `handoff:concurrency-sweep` |
| Naming the bottleneck from TTFT shares | two readings withdrawn | `handoff:bottleneck-history` |
| Caps divided by DP size binding silently | a rank ran 18 > 16/rank cap at C48 | `handoff:decode-max-running-graph-bs` |
| Feature switch not reaching the process | index_share default ON vs forced OFF for weeks; router env unimplemented in one build | `handoff:model-intake`, `handoff:gap-analysis-vs-reference` |
| Multi-variable rounds | a DCP round changed node, driver, debug agent, two knobs and code at once: not attributable | `handoff:tuning-flow` |
| Objective drift | 6 completed runs (llr44-llr48 incl. llr45r) plus 2 queued and cancelled (llr48r, llr49) spent on a garble-free config in a throughput phase | `handoff:tuning-flow` |
| Publication rules forbid the winning levers | KF kernels, FP8 draft, mounted GEMM csvs, engine-file patch not allowed (second-hand rule reading) | `handoff:tuning-flow` Sub-item A |

Open (not measured): what binds the PP4 + DCP4 plateau at C72-C80; the prefill-side cause of the 1800-s timeouts;
whether P2 inflight residence is wire time or wait-for-decode-ack; the teammate's staged plan, Pareto method and
InferenceX rule reading were not re-verified here.
