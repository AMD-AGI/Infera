# Knowledge map for AgentX serving experiments

Current campaign procedure: [Hyperloom Forge and external AKLR KB](../../forge-migration.md).
Use `agent-sys-kernel-forge` for new runs; historical tables retain original revisions.

Start with the [serving optimization workflow](../../../../../workflows/serving-optimization/README.md) for procedure and the evidence index for measured precedents.

| Layout or question | Index |
|---|---|
| PD-disaggregated SGLang (GLM-5.2) | [Case-study handoff](../../../../glm-5-2/glm52-case-study/README.md), section 2.14 and the PD pipeline nodes below |
| Aggregated SGLang and vLLM (Muse) | [Campaign, experiment branches and source packups](muse-evidence-index.md), section 2.15 |
| Kernel and profiler examples | Section 4, including the independent profiling tasks |
| Packaging a new experiment | [Evidence contract and task](evidence-contract.md) |

The original PD graph is retained below. Aggregated case links use the same evidence tree while preserving their layout and workload boundaries.

**Ground rules for the historical PD campaign.**
- Origin: GLM-5.2 (MoE + DSA sparse attention + MLA + NextN MTP) on MI355X, SGLang PD + Mooncake RDMA, AgentX closed-loop
  workload. Score = tok/s/chip over all prefill + decode GPUs. 2026-09-18 C40 20,711 -> 2026-10-28 C104 48,204 (mean of 3).
- All throughput numbers use **simulated MTP acceptance**; they are not correctness evidence. The 48k stack garbles under
  real acceptance (`handoff:best-stack-garble`).
- "Teammate" results are second-hand (another engineer's runs, not re-measured by us unless stated).
- The AgentX request mix differs > 3 % between runs (`workload-characterization`), so a single-run delta of a few % is not
  conclusive; replicate counts are given where they exist (`handoff:measurement-discipline`).
- Labels used below (internal run / item ids, kept only as labels):
  - Runs: `llr37` = the best stack run (48,204 mean of 3, C104; best single 48,713); `llr51` = llr37 + decode mem 0.96
    (48,806, single run); `g3x1` = cross-node 1P1D P4D4 with OffloaderV2 G3 (25,524 / 25,376 at C56); `dcpx11` = best
    DCP4-decode run before PP4 prefill (25,197); `q1` = same-node C48 reference (decode max_running 96 + prefill mem 0.88,
    22,306); `pf90` = q1 + prefill mem 0.90 (23,127); `x128p` / `x8p` = synthetic expert-truncation probe arms (prefill
    keeps 128 / 8 of 256 routed experts; see `capacity-probe-truncation`).
  - `Cnn` = closed-loop client concurrency; `A1` / `A2` = fresh-stack run / warm second run (`warm-stack-protocol`);
    `K3` / `K5` = MTP depth (EAGLE 3/1/4 / 5/1/6); `R1`-`R4` = router policies (`router` area); `E1`/`E2`/`E4` =
    teammate prefill experiments (eviction headroom / no write fence / no early send); `P17`, `P26` = ids in the ranked
    external-idea list (`idea-ranking-ledger`); `D17` = an id in the local patch inventory.
- Section 2.15 indexes aggregated experiments under their own engine, draft, topology and measurement contracts.
  Read the [aggregated case index](muse-evidence-index.md) for the complete campaigns.

## 0. Legend

| Column | Meaning |
|---|---|
| Node | Node id, exactly as in `tree.final.json`. `└` marks a child of the row above's subtree (depth >= 3). |
| Kind | `area` (grouping), `direction` (a big tuning direction), `knob` (one flag/env/parameter), `item` (a concrete change or finding), `method` (how to measure/decide), `pitfall` (trap), `tool` (script/probe), `case` (what happened, with run ids), `root`. |
| Tag | Transferability: `agnostic` (holds for any model on PD), `arch:<class>` (holds for models with that architecture feature: MoE, DSA, MLA, MTP; DCP is a layout, and DCP rows are tagged layout:DCP = MLA, or GQA with kv_heads < attn_TP, engine support required; see `model-intake.md` I9), `layout:colocated` (holds for a single-instance engine where prefill and decode share GPUs; on PD, re-test on the leg that has the same mechanism; used only in section 2.15), `specific` (GLM-5.2 / MI355X / this software stack only; in section 2.15: Muse Spark / 1106 image). Mixed tags such as "agnostic rule, specific values" mean the rule transfers and the numbers do not. |
| Takeaway | The node summary from the tree (numbers are GLM-5.2 measurements). |
| Handoff | `handoff:<id>` = a handoff package exists (open `<handbook>/handoffs/<id>/`; `<handbook>` = the skill directory, or `$AGENT_SYS_TASK_PACKAGE/assets/handbook` inside a task run). `(overview)` = overview handoff of the root or an area. `-` = no handoff of its own: the node is covered by its nearest ancestor handoff. |

The historical graph contains 168 nodes, 224 edges and 87 bundled handoffs. The later aggregated campaign adds ten
standalone records indexed in section 2.15. The PD overviews are marked `(overview)` in the area headers.

## 1. Area index (pipeline order, then cross-cutting)

| Section | Area id | Title | Nodes below | Handoffs below |
|---|---|---|---|---|
| 2.1 | `workload-concurrency` | Workload and concurrency (closed-loop AgentX) | 4 | 1 |
| 2.2 | `deployment-shape` | Deployment shape and topology | 8 | 3 |
| 2.3 | `router` | Router and request placement | 7 | 1 |
| 2.4 | `prefill` | Prefill leg | 20 | 7 |
| 2.5 | `kv-transfer` | KV transfer (Mooncake over RDMA / HIP IPC) | 11 | 6 |
| 2.6 | `decode` | Decode leg | 14 | 7 |
| 2.7 | `spec-decoding` | Speculative decoding (EAGLE / NextN MTP) | 6 | 4 |
| 2.8 | `kernels` | Kernels and kernel configs | 10 | 3 |
| 2.9 | `memory` | GPU memory budget and KV capacity | 6 | 3 |
| 2.10 | `correctness` | Correctness under performance tuning | 10 | 5 |
| 2.11 | `methodology` | Methodology: tuning flow, measurement discipline, bottleneck localization | 21 | 9 |
| 2.12 | `tools` | Tools (log-only analysis, probes, run automation, kernel and transfer instrumentation) | 8 | 1 |
| 2.13 | `ops` | Operations: bring-up, images, nodes, hygiene | 12 | 10 |
| 2.14 | `glm52-case-study` | GLM-5.2 case study: the 20.7k -> 48.2k climb | 11 | 7 |
| 2.15 | `case-muse-agentx-colocated` | Muse Spark AgentX, aggregated SGLang campaign, including later TP4 and upstream validation | 10 | 10 |
| 2.15 | `case-muse-agentx-vllm` | Muse Spark AgentX, aggregated vLLM campaign | 3 | 3 |

Suggested entry points for a new model (from the tree's `uses` / `precedes` / `feeds` edges, section 3.6):
`model-intake` -> `tuning-flow` -> (`warm-stack-protocol`, `correctness-gates`, `concurrency-sweep`, `bottleneck-localization`,
`gap-analysis-vs-reference`, `idea-ranking-ledger`, `measurement-discipline`, `campaign-process`). `model-intake` feeds
`decode-kv-capacity`, `prefill-step-anatomy`, `decode-step-anatomy` and `memory-accounting`.

## 1b. Outline (ids only, [H] = bundled handoff, [S] = standalone handoff)

```
root (root) [H]
  workload-concurrency (area) [H]
    score-anatomy (method)
    workload-characterization (method)
    concurrency-sweep (knob) [H]
      saturation-signatures (pitfall)
  deployment-shape (area) [H]
    shape-baseline-1p1d-dpa (item)
    shape-same-vs-cross-node (direction) [H]
    shape-tp-width (item)
    shape-pd-ratio-instances (direction) [H]
    shape-pd-vs-aggregated (direction)
      prefill-delayer-agg (knob)
    shape-4plus4-pp4-dpa4 (item) [H]
    gpu-nic-numa-selection (knob)
  router (area) [H]
    router-kv-aware-recipe (item)
    router-dp-rank-affinity (knob)
    router-prefill-session-affinity (knob)
    router-r1-guard-release (knob)
    router-r2-decode-demand (direction) [H]
    router-rejected-scores (pitfall)
    router-ab-method (method)
  prefill (area) [H]
    prefill-pp4-tp1 (direction) [H]
      pp-integration-pitfalls (pitfall)
      pp-async-batch-depth (knob)
      pp-comm-overlap (knob) [H]
      pp-lockstep-bubbles (item)
    prefill-scheduling (direction)
      prefill-spf (knob) [H]
      prefill-chunk-size (knob)
    prefill-kv-capacity (direction) [H]
      prefill-mem-fraction (knob)
      offloaderv2 (direction) [H]
        offload-is-shuffled (pitfall)
        offload-ratio-h2d (knob)
      hicache (direction) [H]
        hicache-size (knob)
        hicache-write-policy (knob)
        hicache-evict-headroom (knob) [H]
        hicache-host-pool (pitfall)
        async-cpu-tier (item)
    prefill-step-anatomy (item)
  kv-transfer (area) [H]
    rail-pinning (item) [H]
    cross-rank-fix (direction) [H]
    mooncake-ionic-limits (pitfall)
    same-node-hip-ipc (item) [H]
    sender-queue-shard (knob) [H]
    transfer-event-gating (knob)
    dcp-fanout-rails (knob)
    dcp-pack-fix (item) [H]
    context-resend-decode-radix (direction) [H]
    transfer-metric-semantics (pitfall)
    transfer-timeouts (pitfall)
  decode (area) [H]
    decode-dpa-vs-dcp (direction) [H]
      dcp-on-pd-enablement (method) [H]
      dcp-step-levers (knob) [H]
      dcp-memory-overheads (pitfall)
      dp2-dcp2-hybrid (item)
    decode-collectives (knob)
    decode-dp-balance (item)
    decode-max-running-graph-bs (knob) [H]
    decode-bound-diagnosis (item)
    decode-admission-policy (direction) [H]
      prefill-complete-policy (knob) [H]
      runshare-inflight-cap (item)
    decode-frontend-cpu (knob)
    decode-step-anatomy (item) [H]
  spec-decoding (area) [H]
    acceptance-measurement (method) [H]
    mtp-depth (knob) [H]
    draft-quantization (knob)
    index-share-for-mtp (knob) [H]
    prefill-mtp-seed (pitfall) [H]
    spec-cache-interactions (pitfall)
  kernels (area) [H]
    kf-decode-overlay (direction) [H]
      topk-v2-gating (knob)
      fused-indexer (item)
    dsa-backend-choice (knob)
    aiter-gemm-retune (method) [H]
    sparse-mla-2gib (item) [H]
    moe-kernel-roofline (item)
    triton-config-pitfalls (pitfall)
    kernel-profiling-graphs (method)
    kernel-ab-protocol (method)
  memory (area) [H]
    decode-kv-capacity (direction) [H]
      decode-mem-fraction (knob) [H]
      decode-capacity-closed-doors (pitfall)
    hsa-oor-headroom (pitfall)
    allocator-empty-cache (item) [H]
    memory-accounting (method)
  correctness (area) [H]
    sim-acceptance-waiver (pitfall) [H]
    correctness-gates (method) [H]
    custom-ar-garble (case) [H]
    best-stack-garble (case) [H]
    index-share-maf (case) [H]
    gpu-fault-localization (method)
    garble-bisect-method (method)
    collective-backend-hazards (pitfall)
    idle-padding-rank-faults (pitfall)
    unresolved-faults (pitfall)
  methodology (area) [H]
    model-intake (method) [H]
    tuning-flow (method) [H]
    measurement-discipline (method) [H]
      one-variable-discipline (method)
      live-config-verification (method)
      noise-replicates (method)
      warm-stack-protocol (method) [H]
      judge-beyond-score (method)
      metric-semantics (pitfall)
    bottleneck-localization (direction) [H]
      capacity-probe-truncation (method) [H]
      matched-load-step-time (method)
      gap-analysis-vs-reference (method) [H]
      request-tracing (method)
      bottleneck-history (case) [H]
    campaign-process (method) [H]
      idea-ranking-ledger (method)
      research-adversarial-verify (method)
      debug-loop (method)
      agent-team-ops (method)
      packup-upstream (method)
  tools (area) [H]
    analysis-toolkit (tool) [H]
    node-probes (tool)
    transfer-instrumentation (tool)
    rdma-preflight-tools (tool)
    decode-bench-tools (tool)
    kernel-overlay-tool (tool)
    run-automation (tool)
    run-supervision (tool)
  ops (area) [H]
    version-migration (method) [H]
    same-node-colocation (pitfall) [H]
      samenode-pid-collision (case) [H]
    image-provenance (pitfall) [H]
    runtime-patch-delivery (method) [H]
    jit-cache-warmup (pitfall) [H]
    node-preflight (method) [H]
    vram-teardown (pitfall)
    cluster-preemption (pitfall) [H]
    storage-host-limits (pitfall) [H]
    shell-harness-traps (pitfall) [H]
    shared-host-safety (pitfall)
  glm52-case-study (area) [H]
    case-v0519-start (case) [H]
    case-v0521-samenode (case) [H]
    case-crossnode-g3x1 (case) [H]
    case-dcp-decode-leg (case) [H]
    case-llrepro-48k (case) [H]
    case-best-stack-llr37 (case) [H]
    case-teammate-campaigns (case) [H]
    case-rejected-ledger (case)
    case-open-items (case)
    case-external-references (case)
      dcp-upstream-landscape (item)
  case-muse-agentx-colocated (case) [H]
    muse-fooww-prefix-reuse (knob) [H]
    muse-ep4-expert-placement (item) [H]
    muse-tp4-scratch-crash (pitfall) [H]
    muse-tp4-decode-step-anatomy (item) [H]
    muse-tp8-kv-topology (experiment) [S]
    muse-tp8-sdma-baseline (experiment) [S]
    muse-tp8-kernel-composition (experiment) [S]
    muse-tp4-c58-operating-point (experiment) [S]
    muse-tp4-prefill-pipeline (experiment) [S]
    muse-tp4-c58-public-sweep (experiment) [S]
  case-muse-agentx-vllm (case) [S]
    muse-vllm-exact-prefill (experiment) [S]
    muse-vllm-swa-replay (experiment) [S]
    muse-vllm-host-tier-stalls (experiment) [S]
```

## 2. Node tables by area

### 2.1 `workload-concurrency` — Workload and concurrency (closed-loop AgentX)

Area tag: [agnostic]. AgentX is a closed loop of multi-turn agentic sessions: ~99 % of scored tokens are input (prefix hit ~96 %), so the score behaves like qps x mean ISL. Concurrency is the first-class knob and its peak moves after every capacity or step change. Handoff: `handoff:workload-concurrency` (overview).

| Node (depth) | Title | Kind | Tag | Takeaway | Handoff |
|---|---|---|---|---|---|
| `score-anatomy` | Score anatomy: tok/s/chip ~ qps x mean ISL; closed-loop lambda = C/(gap+TTFT+decode) | method | agnostic | tok/s/GPU = (input incl. cache hits + output) / wall / all P+D GPUs. TTFT inflation lowers qps directly and mean ISL falls as concurrency rises. Throughput identity: prefill GPU fraction x req/s per prefill GPU x tokens/request. Always report qps and ISL next to the score. | - |
| `workload-characterization` | Characterize the agentic workload: ISL tail, in-run drift, warm-up, mix variance | method | agnostic | AgentX ISL p50 ~72k, p99 ~674k; ISL drifts ~100k -> 150-170k within a 1 h run, so the decode batch shrinks while KV stays full. Warm-up requests are max_tokens=1 (no decode batch lines for ~19 min). The mix differs > 3 % between runs. | - |
| `concurrency-sweep` | Concurrency sweep; re-sweep after every stack change | knob | agnostic | Peak moved C40/C48 (same-node) -> C56 (cross-node) -> C72-C80 (PP4+DCP4) -> C96 -> C104 (K3 stack, 48,204 mean of 3); C112 -6.3 %; the garble-free stack peaks at C88. Sweep from below the knee and bracket the peak: past it the drop is a cliff. | `handoff:concurrency-sweep` |
| &nbsp;&nbsp;└ `saturation-signatures` | Saturation / collapse signatures past the knee | pitfall | agnostic | Past saturation prefill queue and decode KV held by not-yet-generating requests feed each other: prefix hit collapses (93.9 % -> 11.5 %), requests burn the 1800 s KV wait, failures skew to long ISL, and ITL/TPOT IMPROVE (survivors decode in small batches). Prealloc-wait fraction ~0.5-0.6 marks the peak. Never read ITL as a capacity signal. | - |

### 2.2 `deployment-shape` — Deployment shape and topology

Area tag: [agnostic choices, GLM numbers]. Which legs exist, GPUs per leg, same- vs cross-node, TP/DP/PP layout, P:D ratio, PD vs aggregated. Shape changes gave the largest single steps (cross-node +14-20 %, PP4 prefill, 4+4 kit). Handoff: `handoff:deployment-shape` (overview).

| Node (depth) | Title | Kind | Tag | Takeaway | Handoff |
|---|---|---|---|---|---|
| `shape-baseline-1p1d-dpa` | Baseline: 1P1D P4D4 / P8D8 with TP+DP-attention on both legs | item | specific | Starting shape: 1P1D, TP4/DP4 DPA per leg, EAGLE 5/1/6, prefill HiCache: C40 = 20,711 (simulated acceptance). Repo baseline was 2P1D P8D8. Same-node v0.5.21 P4D4 reached 22,114 at C40 under the warm protocol. | - |
| `shape-same-vs-cross-node` | Same-node vs cross-node legs: the KV path decides | direction | agnostic principle, MI355X numbers | Same-node KV rides HIP IPC/XGMI and ran ~7x slower in production (transfer p50 ~7.5 s vs ~1.1 s). Splitting the same config across two nodes over RDMA rail i<->i gave +14-20 % (25,524 / 25,376 at C56). TPOT rose 12.5 -> 15.7 ms only because more requests decode concurrently. | `handoff:shape-same-vs-cross-node` |
| `shape-tp-width` | TP width per leg: wider TP does not raise per-chip throughput | item | agnostic | TP8 P8D8 did not beat P4D4 per chip at matched per-GPU load (uncontrolled); agg TP8/DP8 was 74 % of agg TP4. P8D4 was decode-KV-bound until P-only affinity, graph bs 64, decode mem 0.90 and R2 took it to +2.4 % over P8D8 on 12 vs 16 GPUs (teammate). Prefer narrow replicated instances. | - |
| `shape-pd-ratio-instances` | P:D ratio and instance count (1P1D, 2P1D, 3P1D, P:D>1, DEP decode) | direction | agnostic | Teammate: one PP4 prefill instance suffices up to ~C88, 2P1D wins above it; 2P(PP4)+1D C176 38,392; 1P(TP4)+1D(TP8) dominates 2P1D mid-range. GB300 Dynamo reaches 55-64K with 3xPP4 prefill + DEP8 decode (12:8). P:D > 1 and DEP decode stayed untested on our stack. | `handoff:shape-pd-ratio-instances` |
| `shape-pd-vs-aggregated` | PD vs aggregated (DPA) serving for agentic traffic | direction | agnostic | PD duplicates and re-sends the whole context KV every turn (no decode radix under EAGLE). Aggregated TP4+DPA4 reached 31,605-32,228/GPU but a prefill on one rank stalls the others (1,606 eager steps vs 984 if aligned); prefill delayer cap 120 + mem 0.90 best; session affinity off cost -70 %. | - |
| &nbsp;&nbsp;└ `prefill-delayer-agg` | Prefill delayer, DP spec-prefill coordination, prefill max-running | knob | agnostic, mostly aggregated | Teammate agg: delayer cap 20 -4.5 %, 120 + mem 0.90 best (32,228); DP spec/prefill coordination no net gain and OOR crashes; piggyback patch is a TTFT trade-off. On PD, prefill max-running 16 was rejected. | - |
| `shape-4plus4-pp4-dpa4` | Best shape: 4+4 PP4xTP1 prefill + TP4/DPA4 EAGLE decode, cross-node | item | specific shape, agnostic recipe | Teammate kit (C80 37,310) reproduced at 37,392, then stacked one variable at a time to 48,713 single / 48,204 mean of 3 at C104 (llr37). The decode is the binding leg at C96+. | `handoff:shape-4plus4-pp4-dpa4` |
| `gpu-nic-numa-selection` | GPU subset, NIC and NUMA selection per node | knob | agnostic rule, MI355X specifics | GPU_n <-> NIC_n is NUMA-local, so use a single-NUMA quad. Route around node defects (foreign pod, dead NIC). HIP ordinal != SMI card index: map by PCI address. Two prefill workers per node need chunk rescale, isolated ports/IPC/caches and a NIC map by physical index. | - |

### 2.3 `router` — Router and request placement

Area tag: [agnostic]. KV-aware router picks a prefill rank and a decode DP rank. A balancing policy pays only when the balanced resource binds; never sacrifice prefix reuse. The 48k stack used kv-aware 20/2 + prefill session affinity + R1 + R2, DP-rank affinity off. Handoff: `handoff:router` (overview).

| Node (depth) | Title | Kind | Tag | Takeaway | Handoff |
|---|---|---|---|---|---|
| `router-kv-aware-recipe` | KV-aware routing recipe and what it actually does per leg | item | agnostic | Prefill overlap weight 20, decode 2. Without decode KV events the decode pick is effectively request-count round robin (all 21,151 D picks had zero blocks). With one prefill worker, R1 and session affinity cannot change the pick. | - |
| `router-dp-rank-affinity` | PD DP-rank affinity (prefill rank i -> decode rank i) | knob | agnostic | Needed on rail-isolated fabrics before the cross-rank Mooncake fix (503 instead of silently crossing). Must be OFF for asymmetric layouts (PP prefill with one DP rank, DCP decode). The env was unimplemented in one router binary and unwired in the router container: verify from the startup Config line. | - |
| `router-prefill-session-affinity` | Prefill session affinity (pin sessions where reuse pays) | knob | agnostic | Teammate: --session-affinity prefill +12.1 % (3P1D), +2.15 % / TTFT -14 % at P8D8; affinity off in aggregated serving -70 %. Pinning decode sessions creates persistent hot ranks (-4 % on our stack). | - |
| `router-r1-guard-release` | R1: release prefill routing accounting at prefill completion | knob | agnostic | Hold the prefill guard only until the prefill response is drained, not until decode finishes: +5.44 % at P8D8 C80 (teammate, P queue 4.9 -> 2.7 s), noise elsewhere, kept. Unlock, eviction, GPU-free and guard release are four different events. | - |
| `router-r2-decode-demand` | R2: pick the decode DP rank by in-flight input/KV demand | direction | agnostic | Count-based decode picks left one DP rank KV-full with a queue while others had room; the gap to the reference was TTFT spent in decode pre-allocation. R2 (--decode-input-demand): +6.6 % on our PP4 stack (34,288 -> 36,543), +9.3 % at P8D4 (node-confounded), 0 % at P8D8. It amplifies a fast-failing decode rank. | `handoff:router-r2-decode-demand` |
| `router-rejected-scores` | Rejected prefill scoring policies (R4 effective work, Dynamo first score, tiered directory) | pitfall | agnostic | In high prefix-reuse traffic never trade a large cached prefix for a small queue gain: R4 -31 % output with misses doubled; Dynamo-style first score -2.45 %; R3 tiered cache 0 decision changes in shadow mode; decode hit credit no gain; fuller P batches not better. | - |
| `router-ab-method` | Router policy A/B protocol (shadow mode, same binary + switch) | method | agnostic | Screen a policy offline and in shadow mode (log the candidate pick without dispatching); A/B with the same binary and a switch, restart P/D every round, declare the primary metric beforehand, test exactly-once accounting; calibrate request weight from a step-time regression. | - |

### 2.4 `prefill` — Prefill leg

Area tag: [agnostic]. In PD AgentX the prefill mostly serves cached prefixes (17.9M new vs 510.8M cached tokens/h). Its device KV / prefix capacity and its scheduling (PP, SPF, chunking, eviction) bound throughput until decode binds. Handoff: `handoff:prefill` (overview).

| Node (depth) | Title | Kind | Tag | Takeaway | Handoff |
|---|---|---|---|---|---|
| `prefill-pp4-tp1` | PP4 x TP1 prefill instead of TP4/DP4-attention prefill | direction | agnostic mechanism; evidence only vs an imbalanced DP-attention prefill (PP vs plain TP never measured) | TP4/DPA prefill was queue-bound (queue p90 13.7-15.9 s) with rank imbalance; one PP4xTP1 instance (layers 20/20/20/18, chunk 8192) cut it to 0.14 s and became the base of 37-48k. One request's chunks are not pipelined; one PP4 instance tops out ~3 req/s. | `handoff:prefill-pp4-tp1` |
| &nbsp;&nbsp;└ `pp-integration-pitfalls` | PP integration pitfalls (embed hidden size, affinity, denominators, overlap schedule) | pitfall | agnostic SGLang PP | Non-first stages crash reading embed_tokens (use config.hidden_size); one PP DP rank needs router DP-rank affinity off; per-GPU score must count TP*PP; overlap schedule forced off for PP>1; prefill_complete rejected for pp>1; result JSON mislabels topology. | - |
| &nbsp;&nbsp;└ `pp-async-batch-depth` | --pp-async-batch-depth | knob | agnostic SGLang PP | Depth 1: +2.5 % (PP0 1.74 -> 1.99 batch/s, TTFT p90 -16 %), +7.2 % when prefill-bound (teammate). Depth 2 worse (prefill_forward p50 +22 %). Async depth exposes the same PP chunk-KV race as comm overlap. | - |
| &nbsp;&nbsp;└ `pp-comm-overlap` | SGLANG_PP_COMM_OVERLAP=1 (PP tensor comm on a dedicated stream) | knob | agnostic SGLang PP | Mean +1.7 % at C80 (TTFT p90 9-10 -> 6.6-7 s); removing it costs -14.4 % at C104. It is the main garble cause under real acceptance: a non-final chunk's KV is RDMA-read before the stage finishes. Teammate patch v3 fixes the race (perf cost unmeasured: one 48,360 run on another node pair). SKIP_PURE_CHUNKED_OUTPUT_COMM asserts with prefill MTP. | `handoff:pp-comm-overlap` |
| &nbsp;&nbsp;└ `pp-lockstep-bubbles` | PP lockstep ring and inter-step CPU bubbles | item | agnostic SGLang PP | Stages 52-76 % busy; ~155-222 ms idle before each step vs ~236-263 ms GPU busy, from PP recv/sync, HiCache write fences and an early-send .cpu()/memcpy. Stalls propagate backward around the ring. Layer split 19/19/20/20 gave -1 %; decoupling the ring (E4 no early send) is open. | - |
| `prefill-scheduling` | Prefill scheduling: policy, chunk size, delayer | direction | agnostic | How prefill picks and slices work. Heavy-tail miss requests at small per-rank chunks cause head-of-line blocking; --chunked-prefill-size is global and divided by DP size. | - |
| &nbsp;&nbsp;└ `prefill-spf` | Shortest-prefill-first schedule policy | knob | agnostic | --schedule-policy shortest-prefill-first: +15.4 % (teammate 2P1D, 30,659 -> 35,377) with TTFT max 685 s (starvation grows with C; hrrn fallback). Kept in the PP4 bundle. One long cold request can own 49 % of busy time. Do not reserve prefill share for short requests without accounting for the decode KV it pins. | `handoff:prefill-spf` |
| &nbsp;&nbsp;└ `prefill-chunk-size` | Chunked-prefill size | knob | agnostic, values specific | PP4: 8192 best (16384 -> 8192 +3.1 % teammate; 16384 -2.2 % and 4096 neutral on our stack; KV-transfer latency tracks the PP iteration period). DPA 4K -> 8K/rank -4.5 %. 65536 crashed (HSA OOR) and its '-9.8 %' attribution was withdrawn. | - |
| `prefill-kv-capacity` | Prefill device KV / prefix-cache capacity as the lever | direction | agnostic for high prefix-reuse | At same-node C48 the score ordered with prefill device KV per DP (2.43M -> 22.3k, 2.54M -> 23.1k, 3.3-3.7M -> 25-26k, the last two synthetic expert-truncation arms): GPU hit 0.84 -> 0.95, TTFT 12 -> 5-6 s. Expanding prefill KV at P8D8 was neutral (teammate): the lever is regime-specific. Queue -> eviction -> miss amplifies at overload. | `handoff:prefill-kv-capacity` |
| &nbsp;&nbsp;└ `prefill-mem-fraction` | Prefill --mem-fraction-static | knob | agnostic method | 0.85 -> 0.88 (+7.4 % KV) -> 0.90 (23,127, best same-node real-model score) -> 0.92 (A1 23,003, A2 lost). Post-pool free = avail x (1 - frac); ~10.5-13 GiB never used at 0.88; runtime peak sits above the pool. 0.91 on the 48k stack prepared, not run. | - |
| &nbsp;&nbsp;└ `offloaderv2` | OffloaderV2: stream MoE expert weights from host to buy prefill KV | direction | arch:MoE | Every G-th MoE layer's routed experts live on pinned host (K=1 spread); ~1.0-1.15 GB/layer/rank all went to KV (+6.9 % G8 ... +32.9 % G2). C48 G4 23,771 (within noise of pf90); cross-node G3 beat G4 by 2-4 % (25,524). Gain vs no-offload never isolated; dropped on the PP4 prefill. | `handoff:offloaderv2` |
| &nbsp;&nbsp;&nbsp;&nbsp;└ `offload-is-shuffled` | Weight re-materialization drops kernel-dispatch attributes (is_shuffled) | pitfall | arch:MoE, aiter specific | aiter picks preshuffled MXFP4 MoE kernels via a Python attribute that .to('cuda') copies lose; a 6-line create_device_tensor patch fixes it (upstream PR #45484). General lesson: offload/reload paths must preserve tensor attributes kernels dispatch on. Post-load pinning disputed. | - |
| &nbsp;&nbsp;&nbsp;&nbsp;└ `offload-ratio-h2d` | Offload ratio, H2D bandwidth gate and constraints | knob | arch:MoE | Raise the ratio through G with K=1 (K>1 leaves no copy-hiding window). H2D 45-46 GB/s solo, 17.8-19 GB/s with concurrent D2H predicted a 25 % cap, yet 1/3 and 1/2 ran fine e2e. Only cpu mode at TP>1, TBO bypasses the hook, transient onload buffers sit outside mem-fraction, prefetch step 2 neutral. | - |
| &nbsp;&nbsp;└ `hicache` | Prefill HiCache (host KV tier) | direction | agnostic | Host tier extends prefix capacity: 450 -> 50 GB/rank cost -9.1 % (node/build confounded). On the final stack write policy and eviction mechanics mattered more than size. DSA indexer host pool adds ~23 % on top of --hicache-size. | `handoff:hicache` |
| &nbsp;&nbsp;&nbsp;&nbsp;└ `hicache-size` | HiCache host size and DRAM budget | knob | agnostic | 450 > 360 GB/rank at C44; 50 GB -9.1 %; GTT path limited to 260 GB/rank. Teammate: HC500 +3.2 % on the 48k stack but violates the InferenceX DRAM budget; HiCache on vs off at C80 gave output +0.99 % / TTFT p90 -25.9 %. Host hits are not free (load-back). | - |
| &nbsp;&nbsp;&nbsp;&nbsp;└ `hicache-write-policy` | HiCache write policy and IO backend | knob | agnostic | Teammate: write_back +19.3 % (2P1D C176); on our PP4 stack at C56 neutral vs write_through. write_through_selective -4.8 % at C48 and collapse at C64 (8,681). prefill_complete forces write_back. io backend direct / page_first_direct collapsed the prefill to 0.21 batch/s. | - |
| &nbsp;&nbsp;&nbsp;&nbsp;└ `hicache-evict-headroom` | Eviction headroom (E1) and the write-back fence | knob | agnostic SGLang HiCache | PP0 scheduler blocked ~35 % in hipEventSynchronize inside evict_for_alloc (write fence waits on the running forward). E1 SGLANG_EVICT_HEADROOM_TOKENS=524288: evictions 1.16 -> 0.11/step, beat 381 -> 328 ms, 48,360 -> 49,807 / 49,631 (+2.6-3.0 %, teammate). E2 (no write fence) prepared, unmeasured. | `handoff:hicache-evict-headroom` |
| &nbsp;&nbsp;&nbsp;&nbsp;└ `hicache-host-pool` | Host pool registration: >256 GiB chunking MAF, GTT pool cap | pitfall | specific ROCm/SGLang | A pool >256 GiB is registered in chunks while JIT kernels translate only the base pointer -> prefill MAF; fix SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512 (no-model repro at 420 GiB). GTT pool (PR #42553) capped at MemTotal/2 node-wide -> 260 GB/rank. PR #37152 widening never A/B'd. | - |
| &nbsp;&nbsp;&nbsp;&nbsp;└ `async-cpu-tier` | Asynchronous CPU KV tier / HiCache load timing (open) | item | agnostic idea, open | ATOM's 48.2K relied partly on an async Mooncake Store CPU tier. Our HiCache L2 load timing under PP (P26) is unmeasured; Mooncake Store reads into HBM land as zeros on some hosts (second-hand); host-full TTFT bursts near run end. | - |
| `prefill-step-anatomy` | Where prefill time goes (step anatomy, miss decomposition) | item | arch:DSA+MoE | PP0 step: MoE 23 %, DSA indexer 22 %, sparse MLA 19 %, scheduler IO 17 %; per stage ~8,190 new + ~105k cached tokens; beat grows with cached prefix (367 -> 438 ms). Misses 3.64 % = growth 2.22 + first-seen 1.17 + evicted 0.24. Prefill GPU only ~54 % busy: gaps, not kernels, first-order. | - |

### 2.5 `kv-transfer` — KV transfer (Mooncake over RDMA / HIP IPC)

Area tag: [agnostic structure, Mooncake/ionic leaves specific]. The whole context KV (~5-8 GB/request) is sent every turn. On GLM-5.2 (MLA, ~48 KB/token) wire bandwidth was never the limit (RDMA ~8 % of line rate); sender queueing, packing, event gating, NIC routing and same-node copy paths were. A larger KV cell (e.g. bf16 GQA) can make the wire bind: compute the wire budget (cell x ISL x qps vs summed rail line rate) first; if it is far below line rate, diagnose at the send boundary. Handoff: `handoff:kv-transfer` (overview).

| Node (depth) | Title | Kind | Tag | Takeaway | Handoff |
|---|---|---|---|---|---|
| `rail-pinning` | Same-rail NIC pinning on rail-isolated fabrics | item | agnostic for rail-isolated RDMA | Rails are physically isolated (NIC_k reaches only NIC_k) and Mooncake picks HCAs independently at each end. Fix: per-GPU JSON --disaggregation-ib-device map keyed by container-local index, explicit MC_TE_FILTERS (ANDed with the device list), MC_GID_INDEX=1 on IPv6-only rails, rail id from GID not NIC order, router DP-rank affinity. | `handoff:rail-pinning` |
| `cross-rank-fix` | Cross-rank transfer failures: dest-local rail, dest-pinned HCA, MC_IB_TIMEOUT=18 | direction | agnostic RCA, Mooncake fix | Teammate RCA: cross-NUMA 56/1350 failures vs 0/1438 same-NUMA; the receive NIC drops frames under PCIe write back-pressure (cross-socket writes, multi-NIC fan-in), then one failed session is blacklisted and cascades. Three Mooncake patches: failures 51 -> 0, +5.6 %, enabling every affinity-off shape. ~20 residual ACK timeouts/1200 s open. | `handoff:cross-rank-fix` |
| `mooncake-ionic-limits` | Mooncake / ionic limits and no-op env vars | pitfall | specific Mooncake/ionic | MC_MAX_MR_SIZE=1 GiB (ionic EINVAL on 2 GiB MRs); one QP per endpoint (two QPs hung, second-hand); DMABUF per cluster; never MC_DISABLE_HIP=1 or MC_USE_HIP_IPC=0 same-node. MC_DISABLE_HIP_TRANSPORT, MOONCAKE_DISABLE_HIP_DMABUF, MC_HIP_STREAM_PRIORITY are read nowhere, so their results are void. | - |
| `same-node-hip-ipc` | Same-node KV over HIP IPC/XGMI and its unexplained slowness | item | specific ROCm/Mooncake | Mooncake prefers HIP IPC (priority hip 4 > rdma 2); cross-device RDMA on one host silently moves nothing. Production transfers ran 2.62 GiB/s per Mooncake call (4.89 GiB/s median per copy on the GPU, clean batches) vs 57-63 GB/s idle microbench at production geometry; peer copies stall behind long kernels on shared HW queues; cause open. Mooncake PR #4340 fixes interior-registration misplacement. | `handoff:same-node-hip-ipc` |
| `sender-queue-shard` | Sender transfer-queue sharding (one active worker per DP) | knob | agnostic SGLang PD | 4 FIFO queues x 1 worker sharded by sum of destination ports -> each prefill DP used ONE worker (constant key under a DP1 decode). Hashed room: same-node transfer avg 9.98 -> 2.16 s and +7.5 % but TPOT +1.7 ms, not adopted; under DCP kept (+8.2 %, 19,691 -> 21,302). | `handoff:sender-queue-shard` |
| `transfer-event-gating` | Chunk event gating and layer-group parallel sends | knob | agnostic SGLang PD | Recording the non-final chunk event at launch (not after batch N+1) removed an over-wait: TTFT improved, no score gain because the run was decode-bound. Layer-group parallel transfer no gain. Under PP, non-final sends must be gated on the forward stream (D17) — the same hazard as the PP comm-overlap race. | - |
| `dcp-fanout-rails` | Fan-out rails: one prefill rank -> all decode ranks | knob | agnostic for DCP/PP fan-out | Under DCP each prefill rank sends to all 4 decode ranks, 3 of 4 off-rail: both legs register all four NICs and the sender posts on the receiver-pinned HCA (rebuilt Mooncake); DPA fan-out serializes peers. | - |
| `dcp-pack-fix` | DCP pack fix: cached device metadata + priority stream (+23.8 %) | item | layout:DCP under PD | With a DCP4 decode transfer p50 was 21.3 s vs 1.0 s while the wire was idle; boundary instrumentation found the GPU pack was 91 % of send time (pageable H2D + default-stream wait). Fix: 77.6 -> 0.6 ms/pack, 19,997 -> 24,753 (+23.8 %). Upstream revision keeps the producer wait, so the gain does not transfer; no-wait correctness under PP open. | `handoff:dcp-pack-fix` |
| `context-resend-decode-radix` | Whole-context re-send each turn; decode radix / prefix reuse | direction | agnostic idea, blocked by MTP here | Decode radix and decode HiCache are rejected with EAGLE on v0.5.19/v0.5.21 (decode radix with EAGLE/EAGLE3 is accepted on v0.5.22-based images and after sglang #40857, merged 2026-10-14), so prefill hits do not shrink decode KV or transfer bytes. Teammate opt-in patch (SGLANG_EXPERIMENTAL_DECODE_RADIX_SPEC=1) works; on our stack radix + session affinity cut transfer MB p50 864 -> 45 but unbalanced DP ranks (-4 %). DSA indexer state is still sent in full. | `handoff:context-resend-decode-radix` |
| `transfer-metric-semantics` | What transfer metrics measure (and when transfer is exonerated) | pitfall | agnostic | kv_transfer_latency includes PP consensus wait (~1.5 s floor = ~4 PP iterations); 'inflight' = last-chunk enqueue -> Success poll; decode transfer wait includes prefill queue + compute. Never derive bandwidth from waits. Transfer is exonerated when the sender's outbound queue stays shallow. A per-block model was refuted by real ~9 MiB blocks. | - |
| `transfer-timeouts` | 1800 s KVPoll.WaitingForInput timeouts, wedges, stale links | pitfall | agnostic SGLang/Mooncake | Timeouts rise with concurrency and with PP overlap off (garble-free stack 37.9-42.5k unstable); prefill-side cause unmeasured. A decode-only restart leaves stale prefill->decode sessions: restart peers and smoke-test transfer. A rail error after a peer abort is an effect. Count timeouts in every run. | - |

### 2.6 `decode` — Decode leg

Area tag: [agnostic]. At C96+ the final stack is decode-bound (GPU 100 %, VRAM 287/288 GiB, KV ~0.90, prealloc-wait ~0.59). Levers: layout, collectives, graph set, admission, host overhead; KV capacity sits under memory; step kernels under kernels. Handoff: `handoff:decode` (overview).

| Node (depth) | Title | Kind | Tag | Takeaway | Handoff |
|---|---|---|---|---|---|
| `decode-dpa-vs-dcp` | Decode layout: DP-attention (DPA4) vs decode context parallel (DCP4) | direction | layout:DCP (measured on MLA) | With transfer fixed DPA4 still won: 26,321 vs 25,197 on the same v0522 stack; with PP4 prefill 34,288 vs 31,076 at C80 (TPOT 20.0 vs 23.5 ms; bundle: decode mem, graph max and empty_cache also differed; DCP4 sweep best 31,128 at C72). DCP step ~30 % slower at equal load (55.5 vs 41.9 ms at N=24) with less KV than expected (index-K replicated). In PD decode radix is off, so DCP's mixed-mode capacity win (3.1x KV -> 93 % hit) does not apply. Choose by decode output rate, not TPOT. | `handoff:decode-dpa-vs-dcp` |
| &nbsp;&nbsp;└ `dcp-on-pd-enablement` | Porting DCP to a new DSA/MLA model under PD (checklist) | method | layout:DCP; port specifics arch:DSA | Upstream rejects DSA DCP + PD; ROCm main with --dcp-size>1 crashes or garbles fluently. Enumerate per-token state as sharded vs replicated; token plan p -> rank p % W; relayout the sharded MTP draft KV; scoped launch-guard relaxation; flags never to pass; attn_tp % dcp == 0 unenforced; CPU fail-first tests, then eager -> graph -> perf ladder. | `handoff:dcp-on-pd-enablement` |
| &nbsp;&nbsp;└ `dcp-step-levers` | DCP decode step levers (custom AR, kv_b BF16 q-rep, split indexer, a2a) | knob | arch:MLA/DSA | Fixed-batch decodebench: custom AR on -3.5..-3.9 ms/step (costs ~14 GiB/GPU); KEEP_KV_B_BF16 q-proj replication -1.6..-1.7 ms; split indexer with Triton radix merge -4.4..-9.1 ms at 200K (+0.5-1.5 ms at 34K; torch merge shelved); keep the a2a merge backend. Trace: RCCL 17.8, indexer logits 15.6 of 70.6 ms. | `handoff:dcp-step-levers` |
| &nbsp;&nbsp;└ `dcp-memory-overheads` | DCP memory overheads and OOR aborts | pitfall | layout:DCP; GLM numbers MLA/DSA | Index-K replicated per DCP rank (~17 GiB/GPU; sharding prepared, not built), draft KV counted x4, custom AR 14 GiB, graph page tables sized for 1M context; decode mem 0.90/0.92 aborts with HSA OOR; pack buffers allocated after KV sizing. | - |
| &nbsp;&nbsp;└ `dp2-dcp2-hybrid` | DP2 x DCP2 hybrid decode (rejected) | item | layout:DCP | Decode step parity at 34K, -6 % at 131K; three DP-padding bugs with attn_tp>1 + ROCm + MTP fixed with a fault-localization ladder; mixed-mode cache collapse and PD graph-mode garbling (unbisected) remain. | - |
| `decode-collectives` | Decode collectives under DP attention (custom AR, quick reduce, dp-lm-head) | knob | agnostic idea, ROCm results | DPA pays one all-gather + reduce-scatter per layer (13.4-13.7 % of verify with custom AR off). Custom AR on: +0.4 %, TPOT -4.8 % but a repeat garble source. INT4 quick reduce and local control broadcast neutral; dp-lm-head -3.1 %; base image sets lossy QuickReduce INT8. | - |
| `decode-dp-balance` | Decode DP lockstep, padding and rank imbalance | item | agnostic DP-attention | DP ranks step in lockstep, padding to the busiest rank (busiest/mean 1.4-1.6) snapped to a captured bs; interactivity p90 is set by the busiest rank. Relieved by router demand/request-weight balancing; idle padding ranks are also a fault source. | - |
| `decode-max-running-graph-bs` | Decode max-running and CUDA-graph capture set | knob | agnostic SGLang | --max-running-requests is global / DP size and clamps per-rank graph capture. 64 -> 96 (16 -> 24/DP) needed at C44+. Set max-running = graph max to avoid eager full-width DSA buffers. A coarse 11-size capture list cost -8.9 % (padding). Graph bs does not change KV (sized before capture) but its memory limits mem-fraction; cap 80 OOM at K5, neutral at K3. | `handoff:decode-max-running-graph-bs` |
| `decode-bound-diagnosis` | When is the decode the limiter? | item | agnostic | Not at same-node C44 (prealloc 0, per-DP max 0.87) nor at P8D8 C80. It was at C40 by step cost (busy 0.93-0.96) and at C96 on the final stack (KV >= 0.95 for 23-28 % of time, prealloc-wait 0.59). Peak decode KV usage 0.99 alone did not mean decode-bound. | - |
| `decode-admission-policy` | Decode admission / allocation policy (runshare cap, prefill_complete) — rejected | direction | agnostic SGLang PD | Under 'early' allocation decode KV is pinned through prefill queue + compute + transfer. Capping in-flight KV: runshare v1 -3.8 % (HOL), v2 no gain at C56/C64. prefill_complete (late allocation) needs write_back on both legs, hit an attn-DP validation bug, was inconsistent; teammate measured ~0 (whole-KV transfer enters the critical path). | `handoff:decode-admission-policy` |
| &nbsp;&nbsp;└ `prefill-complete-policy` | Late decode allocation: --disaggregation-decode-allocation-policy prefill_complete (rejected) | knob | agnostic SGLang PD | Decode sends BOOTSTRAP and reserves no KV until the prefill finishes; the prefill parks finished requests and holds their KV. Must be set on both legs, forces prefill HiCache write_back, supports only full-attention/DSA pools, and v0.5.21 validation rejects DP attention (reads dp_size after the deprecation rewrite; one-line fix). Same-node A/B vs early: inconsistent sign, both >10 % below q1; C64 10,480; teammate ~0 (whole-KV transfer enters the critical path). Upstream +26.8 % claim holds only on a decode-KV-capped mixed workload. | `handoff:prefill-complete-policy` |
| &nbsp;&nbsp;└ `runshare-inflight-cap` | 'runshare' decode in-flight KV cap (Track B): running requests keep >= 50 % of decode KV (rejected) | item | agnostic SGLang PD | Local patch capping prealloc/transfer KV so running requests keep >= 50 % of the decode pool. v1 (FIFO break on block) -3.8 % at C40 warm (head-of-line); v2 (skip non-fitting + 5 s anti-starvation) no gain at C56/C64. The cap fires constantly during AgentX warm-up (max_tokens=1). A functional smoke must reach the cap (64 x ~231k-token burst). | - |
| `decode-frontend-cpu` | Decode frontend / host CPU (tokenizer workers, stream interval, D2H syncs) | knob | agnostic | Teammate: decode TokenizerManager at 101 % CPU was the 3P1D plateau; --tokenizer-worker-num 4 +13.6 % (neutral on our stacks). Stream-interval 30 and CLIP 8 noise; DP-controller busy-poll fix neutral; per-step .item() D2H syncs in EAGLE verify prep (>= 0.86 ms) and re-tokenization (P17) open. | - |
| `decode-step-anatomy` | Decode step anatomy and operator cost model | item | arch:MTP+MoE+DSA | One EAGLE iteration = draft decode xK -> TARGET_VERIFY -> DRAFT_EXTEND (verify/extend run on the prefill attention backend). Verify <= 42.3 of a 50.9 ms step. At B=4/rank, ISL 110K: routed MoE 35.5 %, sparse MLA 18.4 %, RCCL 13.4 %, o_proj 10 %, DSA indexer ~9.8 %; only the indexer (21 of 78 layers) scales with context. | `handoff:decode-step-anatomy` |

### 2.7 `spec-decoding` — Speculative decoding (EAGLE / NextN MTP)

Area tag: [arch:MTP]. MTP depth, draft precision, index sharing, PD wiring of the draft. Perf runs force the acceptance length (SGLANG_SIMULATE_ACC_LEN): comparisons are stable but it decides K and hides correctness. Handoff: `handoff:spec-decoding` (overview).

| Node (depth) | Title | Kind | Tag | Takeaway | Handoff |
|---|---|---|---|---|---|
| `acceptance-measurement` | Real vs simulated acceptance; measuring acceptance | method | arch:MTP | Simulation forces the accept COUNT: timing-only. Accept length is input-driven (2.51 freeform to 4.46 memorized). Real AgentX-like: K5 2.67-2.81 / K3 2.32-2.61 vs sim 3.61 / 2.99. Accept length != rate; read the gauge only on ranks whose counters moved; use it as a PD wiring check. | `handoff:acceptance-measurement` |
| `mtp-depth` | MTP depth K3 (EAGLE 3/1/4) vs K5 (5/1/6) | knob | arch:MTP | K3: step 55.3 -> 44.6 ms, 44,432 -> 46,565 (+4.8 %), verify graph 10.5 -> 7.5 GB, which later enabled decode mem 0.95. Rests on simulated values (2.99 vs 3.61); real acceptance is lower for both. K can be chosen per concurrency; cross-engine depth comparisons mix acceptance and token accounting. | `handoff:mtp-depth` |
| `draft-quantization` | Draft (NextN) MoE precision: online FP8 PTPC vs MXFP4 | knob | arch:MTP+MoE | SGLANG_GLM_NEXTN_MOE_PTPC=1 (draft experts online FP8): +1.4 % K5, +1.0 % K3 (47,014) but disables draft shared-expert fusion; MXFP4 draft neutral with lower acceptance; the NextN draft had silently lost shared-expert fusion (fix neutral); BF16 draft MoE had no tuner candidates. Re-collect untuned GEMM shapes after changing draft precision. | - |
| `index-share-for-mtp` | index_share_for_mtp_iteration (reuse DSA top-k across draft steps) | knob | arch:DSA+MTP | Model default TRUE ('{}' override = ON); disabled for months as a fault workaround. After the idle-backend fix: +0.9 %, TPOT -3.4 % on the 4+4 kit; neutral on DCP and in aggregated runs. Must match on both legs. | `handoff:index-share-for-mtp` |
| `prefill-mtp-seed` | PD + MTP: the prefill must carry the decode's EAGLE flags (draft KV seed) | pitfall | arch:MTP under PD | Without EAGLE on the prefill the decode draft reads uninitialized/stale prompt KV and the first draft step runs eager; one seedless request sends the whole batch's draft to eager (k_scatter 15-170x slower, 'cold/warm drift'). Fix = prefill MTP (34,582 cold == warm; low-C points +17-46 %). Under DCP the seed is not remapped to local slots (open). | `handoff:prefill-mtp-seed` |
| `spec-cache-interactions` | Spec decoding vs decode caches: decode radix cache and decode HiCache blocked by EAGLE/MTP (owner of the fact) | pitfall | agnostic SGLang PD, arch:MTP | Owner of the fact: with EAGLE/NextN MTP the PD decode leg runs with radix cache disabled on SGLang v0.5.19/v0.5.21 (the campaign used an opt-in topk-1 patch; the v0.5.22-based image and upstream main after sglang #40857, merged 2026-10-14, accept EAGLE/EAGLE3) and decode HiCache is rejected together with MTP, so every turn re-sends the whole context KV. The PD arg hook runs before NEXTN->EAGLE normalization; decode HiCache on top of radix -4.5 % (teammate); host-receive unusable for MLA/DSA. Upstream issues report EAGLE lowering multi-turn prefix reuse. | - |

### 2.8 `kernels` — Kernels and kernel configs

Area tag: [specific tools, agnostic workflow]. Decode-kernel overlays, attention backend choice, GEMM tuning, attention microkernels. Every e2e kernel win moved decode step p50; neutral changes did not. Verify engagement per shape and per forward mode. Handoff: `handoff:kernels` (overview). Kernel-level method for a new model: `references/kernel-profiling-and-optimization.md` and `references/gemm-retune.md`; the kbk example handoffs behind these nodes are in section 4.

| Node (depth) | Title | Kind | Tag | Takeaway | Handoff |
|---|---|---|---|---|---|
| `kf-decode-overlay` | Custom decode kernel overlay (sparse MLA, indexer logits/top-k, MoE) | direction | specific gfx950/GLM, pattern agnostic | Mounted via a sitecustomize post-import hook, shape-gated with per-kernel env switches: +18.9 % on our PP4+DPA4 stack (TPOT 14.2 ms), +8.0 % on the reproduced kit (40,777). Engages only on a non-DCP EP1 decode with TARGET_VERIFY <= 128 rows; a kernel reached from a non-verify mode faulted the GPU. e2e correctness not run. | `handoff:kf-decode-overlay` |
| &nbsp;&nbsp;└ `topk-v2-gating` | SGLANG_OPT_USE_TOPK_V2 decides which top-k kernel runs | knob | specific | The kit default silently routed top-k away from the overlay; TOPK_V2=false let the overlay top-k engage: +1.8 % (41,679). Teammate aggregated: TOPK_V2=true +8.6 %. Inert on the DCP split-indexer path. Assert the live value. | - |
| &nbsp;&nbsp;└ `fused-indexer` | Fused DSA decode indexer (gfx950, rows <= 48) | item | arch:DSA, gfx950 | v0.5.21 built-in fused indexer +0.9 %. The overlay fused indexer was first a no-op (target module absent); once engaged (rows 4..48; warm-up CHECK identical slot sets 48/48, rows=48 only) it gave -1.5 % e2e despite a 1.36-1.40x op speedup. SGLANG_DSA_FUSE_TOPK=0 costs ~2.9x TPOT. | - |
| `dsa-backend-choice` | DSA attention backend (triton vs tilelang) | knob | arch:DSA, MI355X | Triton DSA on P and D: +5.94 % total, TTFT p50 -24 % (teammate P8D8); triton for MI355X MXFP4 TP4, tilelang for TP8 (cookbook). TileLang JIT stalls ~11 s per new bucket on all DP ranks. aiter DSA prefill backend OOMs on long prompts (64 GiB logits). Pinned images may reject requested backends. | - |
| `aiter-gemm-retune` | Retune untuned GEMM shapes harvested from the live log | method | aiter specific, workflow agnostic | Grep 'not found tuned config' (M,N,K) from the decode log -> untuned csv -> tune offline -> mount into model_configs -> verify the merge. Decode csv #1 (75 shapes) +0.9 %, csv #2 (49 FP8-draft shapes) neutral. Prefill has 3,523 arbitrary-chunk-M shapes; exact tuning < 0.3 % (teammate); bucketed retune open. | `handoff:aiter-gemm-retune` |
| `sparse-mla-2gib` | Triton sparse MLA slow path when the KV pool tensor > 2 GiB | item | arch:DSA, Triton/ROCm | The prefill sparse MLA is ~38 % slower with the production pool (0.3 GB pool 3.71 ms vs 6.2 GB 5.12 ms; no buffer loads past 2 GiB). Config sweeps cannot beat autotune; chunked-view and tile-base workarounds fail, are slower or wrong. Fix (per-segment launches + LSE combine) not implemented. | `handoff:sparse-mla-2gib` |
| `moe-kernel-roofline` | MoE kernel share and roofline | item | arch:MoE, MI355X numbers | Routed MoE ~35 % of verify; gemm1 ~2x gemm2; MXFP4 op bytes-bound ~6.7 TB/s with <= 1.10x left; EP4 vs TP4 under DCP open. Check header-level byte accounting before expecting MoE kernel wins. | - |
| `triton-config-pitfalls` | Hand-tuned Triton configs and JIT kernel switches | pitfall | specific Triton/ROCm | A hand-built absorb-bmm config aborted Triton LLVM at M=256 (logged M=2174 misled; one-process-per-case sweep found it). Per-M MLA bmm configs: microbench faster, e2e neutral. Triton CPU-interpreter tests passed a kernel that failed on GPU. JIT grouped-topk garbled on v0.5.21 (0/48): evaluate tiny-kernel switches at kernel level. | - |
| `kernel-profiling-graphs` | Kernel attribution under CUDA/HIP graphs | method | agnostic, ROCm tools | Take the time ranking in the deployment's graph mode and shapes from an eager twin at the same bs; verify graph replay by execution counts ('graph ON' ran eager once). The verify graph proved unprofilable with our settings (torch profiler 0 records, kineto 1 of 20 launches, rocprofv3 attach empty); a teammate made it visible with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` set before process start (1,937 kernels per step, collection-only, second-hand; `handoff:profile-e2e-live-server`). ROCm traces carry fake late end timestamps. A profiled run is not a score (-6.6 %). | - |
| `kernel-ab-protocol` | How to A/B a kernel change | method | agnostic | Decode-only mount, one variable, read TPOT + step p50 + score (~3 % spread). Use a fixed-batch engine-internal decodebench with swapped GPU halves; short smokes misled (+12 % vanished). Never profile beside another job (RCCL share inflated to 45-70 %). Count eager NCCL calls to detect silent graph fallback. | - |

### 2.9 `memory` — GPU memory budget and KV capacity

Area tag: [agnostic]. KV capacity per leg = mem-fraction minus weights, graphs and runtime headroom. Raising the fraction is linear in KV but can abort with HSA out-of-resources at runtime; free memory after graph capture is a necessary guard, not a threshold (aborts seen at 2.22-7.66 GB on DPA4 and 5.87-12 GB on DCP4; completions at 2.65-13.27 GB on DPA4). Several levers trade KV capacity against step time (custom AR memory, graph set, MTP width). Handoff: `handoff:memory` (overview).

| Node (depth) | Title | Kind | Tag | Takeaway | Handoff |
|---|---|---|---|---|---|
| `decode-kv-capacity` | Decode KV capacity: sizing and what binds it | direction | agnostic method | Per-token KV cell from model geometry (GLM-5.2: 55,224 B MLA+index-K + 708 B draft); capacity model = step-weighted KV per running request (~207k tokens); measure decode-solo. Decode allocates the full input KV at prealloc and holds it while waiting for prefill; prefill hits do not shrink it. | `handoff:decode-kv-capacity` |
| &nbsp;&nbsp;└ `decode-mem-fraction` | Decode --mem-fraction-static | knob | agnostic rule, specific values | Linear: ~54,700 tokens (~2.86 GB) per 0.01. 0.93 aborted after five clean runs (0.92 robust); 0.95 VOID at K5 (OOR) and +1.1 % only after K3 + FP8 draft freed memory; 0.96 best single 48,806 at C104 (+1.2 %, unreplicated, qps flat). On the kit 0.95 scored -3.7 % with qps +2.4 % (shorter mix, not a bad point). | `handoff:decode-mem-fraction` |
| &nbsp;&nbsp;└ `decode-capacity-closed-doors` | Decode KV capacity: closed doors in PD | pitfall | arch:MLA/DSA/MTP | Closed on the v0.5.19/v0.5.21 images: decode HiCache, FP4 KV, page size, max-total-tokens, DSA index-K elision (+15.5-15.8 % blocked under PD; the v0.5.22-based stack logs the elided 47,700 B cell). Graph max bs does not change KV. MTP off frees +7.3 % but loses speculation. ATOM got more via util 0.94 + mbt 2048 + shared comm groups; non-expert FP8 not adopted. | - |
| `hsa-oor-headroom` | HSA_STATUS_ERROR_OUT_OF_RESOURCES: runtime headroom outside the KV pool | pitfall | specific ROCm, agnostic rule | Mid-run aborts with no torch OOM: decode mem 0.95 with KF + custom AR (2.22 GB free after capture), 0.93 under heavier load (7.66 GB), graph cap 80 at K5 (5.85 GB), DCP decode 0.90/0.92 (5.87-12 GB). Runs also completed at 2.65-13.27 GB, so free-after-capture is a necessary guard, not a threshold; the safe value moves with kernel set, MTP depth, graph set and load. Prefill OOR comes from scratch allocations outside the PyTorch allocator. | - |
| `allocator-empty-cache` | Caching-allocator reserve growth and the all-rank empty_cache patch | item | agnostic PyTorch | A memlog showed reserved +15.7 GiB vs allocated +0.8 GiB on DCP decode. torch.cuda.empty_cache on all ranks when free < 6 GiB allowed decode mem 0.88 (27,685 vs 25,941/25,433 at 0.85); 0.92 stable but slower (unexplained). Allocator env knobs had no effect. DPA port unrun. | `handoff:allocator-empty-cache` |
| `memory-accounting` | Memory and capacity accounting before running | method | agnostic | Size from safetensors headers by category (routed experts 358.59 GiB; 1.21 GB per MoE layer per GPU), then confirm in the startup log (weights, max_total_num_tokens, avail after pool) with decode-only startup probes. Post-pool free = avail x (1 - frac). max_running sizes slots, not KV; KV prealloc hides weight savings. | - |

### 2.10 `correctness` — Correctness under performance tuning

Area tag: [agnostic]. Garbling, GPU memory faults and hangs recurred. Throughput flags (custom AR, PP comm overlap, fused all-reduce) were repeat offenders, simulated acceptance hid them, and the 48.2k stack garbles under real acceptance. Handoff: `handoff:correctness` (overview).

| Node (depth) | Title | Kind | Tag | Takeaway | Handoff |
|---|---|---|---|---|---|
| `sim-acceptance-waiver` | Simulated acceptance waives correctness | pitfall | arch:MTP | SGLANG_SIMULATE_ACC_LEN (3.61 K5 / 2.99 K3) forces the accept count: output garbled by design, smokes prove only that KV moved, and it can mask a real decode bug. 'Forced < real mean so conservative' is wrong. A healthy 4.6 h run was once torn down after a garbled probe. Correctness waived for the perf phase (user 10-28). | `handoff:sim-acceptance-waiver` |
| `correctness-gates` | Correctness gates with real acceptance | method | agnostic | Before switching to simulated perf runs: known-answer KV gate across ranks, GSM8K, needle 8k-256k, 5-fact 100k, 128 x 16k long-context probe, concurrency 1 and 64, prompts longer than the chunk, a capped prefill pool (--max-total-tokens 300000) to force eviction/reload, reasoning-aware garble probe. Check finish_reason first; humans classify coherence. | `handoff:correctness-gates` |
| `custom-ar-garble` | Case: decode custom all-reduce garbles the MTP path | case | agnostic lesson, ROCm specifics | v0.5.19 TP4/DP4: first token right, then degenerate (accept 1.25). A single-variable loop (MTP off clean -> custom AR off clean -> AR fusion off still garbled) isolated decode custom AR. Teammate root cause: aiter CustomAllreduce registers graph-pool tensors at capture; copy-in fix exists. PD decode custom AR gains only +0.2-0.4 %. | `handoff:custom-ar-garble` |
| `best-stack-garble` | Case: the 48k stack garbles under real acceptance | case | agnostic lesson | Teammate bisect: main cause is prefill SGLANG_PP_COMM_OVERLAP (and pp-async), a PP non-final chunk-KV race; decode custom AR adds short-prompt garbles; 200-prompt probe 10 garbled. Overlap off costs -14.4 % at C104; garble-free envelope 38-44k (peak C88 44,245), unstable with 1800 s timeouts. Patch v3 fixes the race (48,360 in one teammate run on another node pair; cost unmeasured). | `handoff:best-stack-garble` |
| `index-share-maf` | Case: index_share decode memory access fault | case | arch:DSA+MTP, method agnostic | Decode MAF 23-100 min into load: 5 faults ON vs 0 OFF in ~11.5 h. Knob bisect + ROCm debug agent + SGPR map located a coop_topk_kernel over-read; guards armed at init with synchronous eager checks. Root cause: an eager IDLE DP-padding draft initialized the wrong attention backend (stale indexer metadata). Additive idle-batch fix (ours sglang #45483, closed as duplicate of the upstream equivalent #45156): 0 MAF on 3 nodes. | `handoff:index-share-maf` |
| `gpu-fault-localization` | GPU memory-access-fault localization ladder | method | ROCm tools, agnostic logic | Discriminator reruns -> AMD_SERIALIZE_KERNEL=3 -> ROCm debug agent in lean mode (~1.00x; names kernel and pc, but aborted perf runs on one driver) -> code-object disassembly + register map for buffer widths -> guards armed before graph capture. No-model micro-repros. A dead rank looks like a hang; KFD node != HIP index; HBM ECC looks like MAF. | - |
| `garble-bisect-method` | Garble bisect method | method | agnostic | Read the signature (first token right, later degenerate -> decode side); turn MTP off first; max_tokens 1/3/8 ladder separates prefill from decode; 2x2 designs; remove-one from failing / add-one to clean; compare against last known-good; re-bisect after the dominant cause is fixed. Rank-periodic failures (period = dp_size) point to rank-indexed state. Low acceptance alone cannot explain wrong text. | - |
| `collective-backend-hazards` | Collective-backend and cross-rank agreement hazards (hangs) | pitfall | agnostic | A prefill hang came from ranks in different all-reduce backends (QuickReduce vs RCCL), fixed by QuickReduce off. Deferred KV release must happen in unison across attn-TP ranks (decode cancel hang); its fix adds a gloo all-reduce per poll. The base image sets lossy QuickReduce INT8. | - |
| `idle-padding-rank-faults` | Idle / DP-padding ranks are a repeated fault source | pitfall | agnostic DP-attention | Eager IDLE draft step with stale indexer metadata (index_share MAF), three DP-padding bugs with attn_tp>1 + MTP, DP2xDCP2 crash fixes, DSA indexer fault under EAGLE. Test idle/padded ranks explicitly. | - |
| `unresolved-faults` | Open correctness / fault items | pitfall | specific | Still open: a prefill MAF at 0xfffffffff000 (~1 per 17-19 instance-hours); earlier-image fused DSA indexer fault; 180 empty-content errors on x128p; small constant InvalidInferenceResultError counts (warm-up = a single <think> token); a 40.95 % OSL shortfall in the first real-acceptance run; garble under load unreproduced. | - |

### 2.11 `methodology` — Methodology: tuning flow, measurement discipline, bottleneck localization

Area tag: [agnostic]. Area node with its own overview handoff (`handoff:methodology`) grouping five handoffs: model-intake (characterize a new model first), tuning-flow (the ordered flow and the objective per phase; seed of the agent_sys task), measurement-discipline (is a delta real: one variable, noise band, warm protocol, live config, multi-metric judgement), bottleneck-localization (binding PD stage), campaign-process (idea ledger, adversarial research, debug loop, agent teams, pack-up/upstream). Handoff: `handoff:methodology` (overview; the five handoffs in the table carry the detailed content).

| Node (depth) | Title | Kind | Tag | Takeaway | Handoff |
|---|---|---|---|---|---|
| `model-intake` | Model intake: characterize a new model before tuning (dtype inventory, KV cell, compute budget, feature switches, silent defaults) | method | agnostic checklist, GLM-5.2 values as example | Before the first run, write down: per-rank weight dtype inventory (target experts vs draft experts vs attention/indexer), per-token KV cell incl. sparse-attention index-K and draft KV (GLM-5.2: 55,224 B + 708 B draft), per-layer compute budget and module shapes, which DSA/MLA/MTP/MoE features run on which layers, draft-head config overrides (e.g. NextN losing shared-experts fusion), and model config defaults that silently enable features (index_share_for_mtp_iteration true in config.json). For DCP, follow the porting checklist. | `handoff:model-intake` |
| `tuning-flow` | PD-AgentX tuning flow for a new model (ordered), incl. the objective per phase | method | agnostic | 1) Agree the objective; correctness gate with real acceptance. 2) Fix measurement protocol and noise band. 3) Reproduce the strongest known recipe and use it as differential reference. 4) Concurrency sweep. 5) Locate the binding stage. 6) Attack it (capacity probe, then the leg's levers), one variable per run, test each item where its bottleneck binds. 7) Re-sweep concurrency after every change. 8) Re-qualify correctness of the final stack. The objective is agreed per phase (throughput-only vs latency/correctness constraints, publication rules such as InferenceX: upstream image, DRAM budget, e2e-normalized interactivity, eval >= 0.90) and written into the brief; report the garble-free envelope separately. | `handoff:tuning-flow` |
| `measurement-discipline` | Measurement discipline: is a delta real? | method | agnostic | One variable per run against a stated reference; verify the live engine config, not the launch script; know the run-to-run noise band and replicate before keeping; use a warm-stack protocol; judge by qps, ISL, TTFT/TPOT and stage histograms, not the score alone; know what each metric actually measures. | `handoff:measurement-discipline` |
| &nbsp;&nbsp;└ `one-variable-discipline` | One variable per run vs a named reference (dryrun + token diff + ledger) | method | agnostic | One site.env per run layered on its parent; dryrun the rendered launch and token-diff argv/env against the proven run's live command (not its README). Mark multi-variable comparisons non-attributable; same argv on another node or image build is not single-variable. Queue races and inherited plain assignments break single-variable claims. Record corrections explicitly. | - |
| &nbsp;&nbsp;└ `live-config-verification` | Verify the knob reached the process and the code path engaged | method | agnostic | Audit /get_server_info and the server_args line, docker inspect env, the router startup Config, per-rank 'patched/active on N layers' lines. Several 'proven' knobs were no-ops: env read nowhere, presence-only getenv (=0 still enables), overlay module path absent, model default already set, env name differing per build. A Cmd-only snapshot cannot prove env state. | - |
| &nbsp;&nbsp;└ `noise-replicates` | Noise floor and replicate policy | method | agnostic | Replicates on the same node pair (cross-node 4+4) ±0.8-1.6 % (C80), ±1 % (C104); warm ~2 %, fresh ~5 %; teammate ±3.5 %; node-to-node up to ~9-10 % with identical argv. Opposite-sign single replicates mean no effect. Treat < ~1-2 % as unresolved; replicate only the best. | - |
| &nbsp;&nbsp;└ `warm-stack-protocol` | Fresh vs warm stack protocol (A1 fresh, flush, A2 scored) | method | agnostic | The first run on a fresh stack was ~8-13 % slower; the '22,114 v0.5.21 gain' was protocol, not image. Part of the cold effect may be the uninitialized-draft-KV seed problem (teammate inference). Later A1-only fast rounds with only the best replicated. 1800 s windows read ~6 % lower than 3600 s. | `handoff:warm-stack-protocol` |
| &nbsp;&nbsp;└ `judge-beyond-score` | Judge a change by qps, ISL, TTFT/TPOT, hit rates and stage histograms | method | agnostic | The closed-loop mix varies > 3 %, so a lower score can hide higher qps (decode mem 0.95: -3.7 % score, qps +2.4 %, TTFT p90 -36 %). Check prefix-hit parity, report stage quantiles (means hid shifts), output and total tok/s with completions, matched request pairs, and read saturation in order. | - |
| &nbsp;&nbsp;└ `metric-semantics` | Metric and gauge semantics traps | pitfall | agnostic, SGLang examples | pending_prealloc_token_usage is never assigned; decode gauges refresh only on decode batches; resident KV ~100 % is not exhaustion (used vs evictable); is_cuda_graph read 0 while counters showed 100 %; v0.5.22 changed hit-counter semantics; per-GPU denominators and result-JSON topology lie under PP/DCP; an idle rank reports accept 0. | - |
| `bottleneck-localization` | Locate the binding PD stage (queue states, Little's law) | direction | agnostic | Five pipeline states and the verdict rule: the queue grows upstream of the bottleneck. Little's-law residence from 5-s /metrics closes within 0.2 s; prealloc-wait fraction is the decode-saturation gauge. Confirm by moving the bottleneck. A claim needs TTFT segmentation plus process CPU/resource evidence. | `handoff:bottleneck-localization` |
| &nbsp;&nbsp;└ `capacity-probe-truncation` | Causal capacity probe: synthetic expert truncation on one leg + capped control | method | arch:MoE probe, agnostic logic | Free weight HBM on ONE leg (keep 8 or 128 of 256 routed experts) plus a control arm capping KV back: prefill-only expert8 25,905 (+16 %), decode-only +5.8 %, capped control 22,489 (= baseline 22,306) -> prefill KV capacity, not MoE compute. Throughput-only; numbers do not transfer; check provenance (a remembered '26k' was another config). | `handoff:capacity-probe-truncation` |
| &nbsp;&nbsp;└ `matched-load-step-time` | Matched-load decode step time (busiest-rank binning) | method | agnostic | In a closed loop faster upstream stages raise decode running counts, so raw TPOT comparisons reverse causality. Bin the median step by the busiest DP rank's running requests (cross-node TPOT 12.5 -> 15.7 ms had identical per-step cost). Compare layouts by decode output rate (running x accept / step); decode step p50 is the cheap attribution metric. | - |
| &nbsp;&nbsp;└ `gap-analysis-vs-reference` | Reproduce the stronger reference, then gap-analyze stage by stage | method | agnostic | Reproduce an external kit verbatim on your nodes (37,392 vs 37,310) and use it as the differential reference; split TTFT by stage per DP rank and compare per-rank request counts and stage histograms. The 34,288 vs 37,310 gap was decode pre-allocation wait from count-based DP picks. Align measurement knobs first (alignment alone moved 16,891 -> 20,517). | `handoff:gap-analysis-vs-reference` |
| &nbsp;&nbsp;└ `request-tracing` | PD request lifecycle and request-level tracing | method | agnostic, SGLang names | Prefill Bootstrap -> Waiting -> Inflight; decode Prealloc -> Transfer -> Waiting -> Running. Join ReqTimeStats/OTLP spans by client RID, cross-check against queue gauges, diff 150 s engine histograms to locate plateaus (found the tokenizer plateau), pair matched requests across runs. | - |
| &nbsp;&nbsp;└ `bottleneck-history` | How the binding stage moved during the campaign | case | pattern agnostic | C40 same-node: decode step -> C48: prefill device KV -> same-node C44+: KV send largest TTFT phase -> DPA prefill queue (fixed by PP4) -> C96 4+4: decode step + KV -> C104: prefill queue non-empty 63-82 % of bins. Making decode faster moved the queue upstream: re-diagnose after every structural win. | `handoff:bottleneck-history` |
| `campaign-process` | Campaign process: idea ranking ledger, adversarial research, debug loop, agent teams, pack-up and upstream | method | agnostic | How a multi-week tuning campaign is run: a ranked idea ledger (tried / not tried / todo) kept current; research claims verified adversarially before they drive runs; non-trivial failures debugged in an explicit loop against a known-good reference; agent teams with supervision and guards; every milestone packed up reproducibly and patches sent upstream. | `handoff:campaign-process` |
| &nbsp;&nbsp;└ `idea-ranking-ledger` | Rank imported ideas against the measured limiter; keep a master ledger | method | agnostic | Rank external recipe ideas (ATOM 48.2K, Dynamo GB300 55-64K: 28 candidates) by probability x size against the measured bottleneck; most external knobs did not transfer; audit peer env deltas (3 of 4 were no-ops). One ledger row per optimization: tried / not tried / todo with run id and result. | - |
| &nbsp;&nbsp;└ `research-adversarial-verify` | Research workflows with adversarial verification before GPU time | method | agnostic | Parallel code+data readers, then an adversarial verifier and a completeness critic flipped key claims (per-rank cap binding, false 'best TTFT' evidence, sender/receiver misattribution). Research still missed a validation bug only the run exposed. Write predictions before testing; label claims measured/inferred/unknown. | - |
| &nbsp;&nbsp;└ `debug-loop` | Debug loop for bring-up, crash and regression | method | agnostic | Written pass/fail target, one change per pass, >= 3 evidence sources, mandatory differential reference (peer kit, last known-good). Choose the strategy by experiment cost; per-iteration records indexed by one working_process file; let each expensive run test several hypotheses; log wrong turns (single surviving diffs, unresolved defaults). | - |
| &nbsp;&nbsp;└ `agent-team-ops` | Running the campaign with agent teams | method | agnostic | Leader polls, records a first sighting, intervenes if unresolved at the next poll; teammates in long sleeps miss mail; briefs state writable files and blocked behaviour (incl. delete rules); check report timestamps; subagents write stray files; round orchestrators: disk check -> launch -> A1 -> stop. | - |
| &nbsp;&nbsp;└ `packup-upstream` | Pack-up, desensitization and upstreaming | method | agnostic | Pack-ups: copy never move, seven reproduction essentials, cold-read verification by sha256. Upstream PRs: isolated evidence (stack throughput is not patch evidence), duplicate search first, re-measure the narrowed change, CI/DCO gates. Handoffs (PR #208 format) replace hosts/paths/names with placeholders; validators strict on structure, never on exact numbers. | - |

### 2.12 `tools` — Tools (log-only analysis, probes, run automation, kernel and transfer instrumentation)

Area tag: [agnostic patterns, desensitize before reuse]. Scripts and harness hooks that made the measurements and kept nodes busy. Each is small, log-only where possible, and re-usable for a new model. Handoff: `handoff:tools` (overview).

| Node (depth) | Title | Kind | Tag | Takeaway | Handoff |
|---|---|---|---|---|---|
| `analysis-toolkit` | Per-run analysis toolkit (llsum, bneck, qseries, isl_series, jsonl_score, argdiff, extract_pd_stats) | tool | agnostic | llsum: one row per run (score, qps, ISL, TTFT, TPOT, hits); bneck: steady-state per-rank decode / PP0 stats from scheduler lines; qseries/isl_series: 10-min buckets; jsonl_score: recompute the score when result JSON is lost; argdiff: server_args diff; extract_pd_stats for queue-state verdicts. | `handoff:analysis-toolkit` |
| `node-probes` | 1-s node probes and /metrics sampler | tool | agnostic | 1-s probes of RDMA hw counters per rail, per-core CPU, rocm-smi and top -H revealed RDMA at 8 % of line rate, DP-controller busy-polling, a single-threaded tokenizer at 100 %, PPT-throttled prefill GPUs. A 5-s /metrics sampler per DP rank feeds Little's-law residence. | - |
| `transfer-instrumentation` | KV transfer instrumentation at the send boundary | tool | agnostic method, SGLang/ROCm tools | When the wire is idle, time each sender sub-step: per-shard enqueue/dequeue/wait/bytes log in conn.py, LD_PRELOAD shim on hipMemcpyAsync, py-spy of sender threads, NIC hw counters. Found the one-worker shard and the 91 % pack time. | - |
| `rdma-preflight-tools` | RDMA preflight and RCA tools | tool | agnostic method, ionic tools | Pinned-NIC probe; byte-verified GPU-memory transfer on every rail in both directions; full cross-rank (not diagonal-only) matrix; rail id from GID 2nd hextet; HCA counter capture and ACK-timeout classifier. Before blaming hardware look for a cheap contradiction (CPU-DRAM RDMA over the same NICs passed -> config). | - |
| `decode-bench-tools` | Engine-internal decode bench and kernel/shape tables | tool | agnostic pattern | Decode-only internal bench (TpModelWorker + EAGLEWorker) at fixed batch/ISL with GPU-half swaps; kernel -> op -> shape tables split by spec phase; module shape recorder; eager NCCL counter to detect silent graph fallback. | - |
| `kernel-overlay-tool` | Drop-in kernel/patch overlay via sitecustomize import hooks | tool | agnostic pattern | Decode-only mounted sitecustomize + PYTHONPATH, per-kernel env switches, shape- and forward-mode-gated, self-checking, fail-safe, per-rank 'patched' log line. Pitfalls: non-verify call faulted the GPU; target module path absent -> silent no-op. | - |
| `run-automation` | Run wrapper, harness hooks and run queue | tool | agnostic pattern | One-point run wrapper (wait idle -> up -> bench -> save -> stop); role-scoped PREFILL_/DECODE_ EXTRA_ARGS/ENV/MOUNTS hatches enabling per-leg bisects; minimal hooks on a borrowed kit (empty = unchanged); run queue + stop file to keep nodes busy (a 2.5 h idle incident happened); bench validator cross-checking the live service. | - |
| `run-supervision` | Unattended run supervision (guards, patrols, hang watch) | tool | agnostic | A node-side guard stops the client if decode stops batching or logs a fatal error (arm after warm-up); a dead scheduler still serves /metrics; patrols must check progress (tot in/out), not only grep errors; counter-based hang watch with py-spy/rocgdb capture; py-spy watcher on long warm-ups; keep supervision in the remote job. | - |

### 2.13 `ops` — Operations: bring-up, images, nodes, hygiene

Area tag: [platform specific, rules agnostic]. Infrastructure cost more time than experiments: version migration, same-node collisions, image provenance, JIT caches, VRAM drain, preemption, disks/quotas, shell traps, shared-host safety. Handoff: `handoff:ops` (overview).

| Node (depth) | Title | Kind | Tag | Takeaway | Handoff |
|---|---|---|---|---|---|
| `version-migration` | Engine version migration: relax, then step back | method | agnostic method | v0.5.19 -> v0.5.21 failed 5 ways (blocking ZMQ KV-events push wedge, Triton LLVM abort, decode and prefill MAFs, hold expiry). Method: E1 relaxed / E2 target config pair; restore one group at a time (27 rounds); no-model micro-repros with predicted control/trigger/fix arms; always-on diagnostics; re-cut runtime mounts; run modified engines as read-only overlays on a pinned image. Fresh-vs-fresh upgrade +0.1 %. | `handoff:version-migration` |
| `same-node-colocation` | Same-node P and D containers: PID, port and IPC collisions | pitfall | specific ROCm | The 'RCCL init race' was PID collisions: ROCr @hsa<pid> abstract socket at export and CLR same-PID guard (201) at import -> offset decode PIDs by 30000 (--pid host denied). Keep IPC mode identical on both legs, port stride 256 (DPA +233 ports), fixed ports < 30000, start-gate leg 2 on /health. | `handoff:same-node-colocation` |
| &nbsp;&nbsp;└ `samenode-pid-collision` | Case: the same-node 'RCCL init race' was a PID-namespace collision (ROCr @hsa<pid> socket, CLR same-PID guard) | case | specific ROCm, agnostic method | Two co-located legs: one leg died at RCCL/IPC init. Plain RCCL/torch probes passed; a /proc/net/unix @hsa<pid> census and a socket-squat test proved the export-side collision, the CLR same-PID guard (201) the import side. Fix: offset decode PIDs by 30000 (--pid host denied on the cluster); --pid host + default IPC also validated. 'Swapping GPU sets fixed it' was retracted. Upstream ROCm issue drafted, not posted. | `handoff:samenode-pid-collision` |
| `image-provenance` | Image provenance: in-image commits, not tags | pitfall | agnostic container practice | A silently rebuilt tag caused a 4x decode ITL regression (10-12 -> 43-47 ms). The 'v0.5.21' image was main + a 353-line local diff. docker load re-IDs images per node, breaking JIT caches keyed by image ID: compare RootFS DiffIDs and hash libs; distinguish baked from mounted patches. | `handoff:image-provenance` |
| `runtime-patch-delivery` | Delivering engine patches: runtime mounts, overlays, kit hooks | method | agnostic | Prefer bind-mounted single-file patches (diff-checked as additive against the image file) or a read-only git-archive overlay over rebuilds. Never mount single files over a whole-branch overlay (silent revert); base-config mount lists can overwrite yours. Idempotent class-anchored appliers for image layers. | `handoff:runtime-patch-delivery` |
| `jit-cache-warmup` | JIT caches, graph capture time and warm-up hangs | pitfall | specific ROCm/aiter | Cold CUDA-graph capture / JIT takes 22-35 min per launch; a stack killed mid-JIT leaves an aiter lock that deadlocks the next warm-up; keep JIT caches per role / GPU slot / image ID and seed with cp -an; Triton cache is container-private; TMPDIR on NFS breaks HIP code-object unbundling. | `handoff:jit-cache-warmup` |
| `node-preflight` | Node preflight and health | method | agnostic | Check ssh, docker, idle GPUs (two readings), foreign containers, HBM ECC (shows up as a MAF), disk, and the RDMA preflight per rail. amdgpu 6.16 nodes hung in SDMA weight load (HSA_ENABLE_SDMA=0). | `handoff:node-preflight` |
| `vram-teardown` | Teardown: VRAM release lag and GPU-idle gates | pitfall | specific ROCm | After large pinned HiCache pools VRAM reclaim takes 10-65 min (non-monotonic) and blocks new KFD processes (even rocminfo hangs). Gate relaunch on per-GPU VRAM with two consecutive checks; a KFD-PID gate never passes with a monitoring agent. | - |
| `cluster-preemption` | Cluster allocation and preemption | pitfall | cluster specific, rules agnostic | Burst QoS needs --gres and cancels at 20 min, shorter than a 25-35 min bring-up (26 of 34 rounds lost once). Hold jobs must exec sleep infinity; preempted containers stay 'Up' with dead engines; stop containers before MaxWall; job-bound container guard. | `handoff:cluster-preemption` |
| `storage-host-limits` | Disks, quotas and login-host limits | pitfall | cluster specific, rules agnostic | A full node disk took a node down for days; an NFS quota hit corrupted bench output (NUL lines, lost JSON): write runs to node-local disk and rsync. Login hosts evict > 4 GB: run drivers detached on the compute node. Some nodes mount NFS read-only. | `handoff:storage-host-limits` |
| `shell-harness-traps` | Shell and harness traps | pitfall | agnostic | A bare } inside ${VAR:=...} truncates JSON; :- vs - swallows empty values; pkill/pgrep -f matches its own shell; editing a running script or a queued site file runs stale code; inherited plain assignments clear overrides; grep -c exits non-zero; 'fault' matches 'default'; hard-coded durations halve rates. | `handoff:shell-harness-traps` |
| `shared-host-safety` | Shared-host safety: never touch others' work | pitfall | agnostic | Exclusive nodes can still carry foreign containers and loops; stopping a colleague's container is irreversible. Scope teardown to task-owned, prefix-guarded containers (logs saved first, no -v). Never delete outside your own dir; never write a recursive delete with a variable target. | - |

### 2.14 `glm52-case-study` — GLM-5.2 case study: the 20.7k -> 48.2k climb

Area tag: [specific]. Phase-by-phase timeline with anchor numbers and stacks; each phase links to the component nodes it exercised. Use as worked example and differential reference, not as transferable numbers. Many steps were bundled and are not attributable individually. Handoff: `handoff:glm52-case-study` (overview).

| Node (depth) | Title | Kind | Tag | Takeaway | Handoff |
|---|---|---|---|---|---|
| `case-v0519-start` | Phase 1 (09-18..09-23): v0.5.19 starting point, garble root cause, first sweeps | case | specific | C40 20,711 (simulated, custom AR on) vs the first real-acceptance run 12,157 at a different config (must not be chained). Same-rail pinning made transfer work; decode custom AR found to garble MTP; P4D4 and P8D8 sweeps collapsed past C40/C112; same-node triton + index_share reached 21,032. | `handoff:case-v0519-start` |
| `case-v0521-samenode` | Phase 2 (10-09..10-19): v0.5.21 same-node capacity push to 23.8k | case | specific | 27-round bring-up; warm protocol 22,114 at C40; q1 (decode max_running 96 + prefill mem 0.88) C48 22,306; expert truncation proved prefill KV binds; pf90 23,127; OffloaderV2 G4 23,771. Runshare, prefill_complete and selective write_through rejected. | `handoff:case-v0521-samenode` |
| `case-crossnode-g3x1` | Phase 3 (10-19..10-22): transfer instrumentation, index_share MAF fix, cross-node g3x1 25.5k | case | specific | Sender sharding found (+7.5 %, not adopted); index_share MAF root-caused (idle-batch fix; ours #45483 closed as duplicate of upstream #45156); new-rule stack (GTT HiCache 260 GB, index_share + idlefix, custom AR, tok/detok 4/4) same-node band mean 21,289; cross-node rail i<->i + OffloaderV2 G3 + is_shuffled 25,524 / 25,376 at C56. Several carried knobs never isolated. | `handoff:case-crossnode-g3x1` |
| `case-dcp-decode-leg` | Phase 4 (10-21..10-23): DCP4 decode leg, transfer fixes, PP4 prefill, verdict DPA4 | case | specific | Changing only the decode to DCP4 first gave 19,691 (transfer p50 21.3 s). Hashed shard + pack fix + graph trim reached 25,197 but DPA4 on the same stack gave 26,321. PP4 prefill + DCP4 reached 31,128 at C72 (27,426 at C56); PP4 + DPA4 34,288 at C80. GMU above 0.85 needed the empty_cache patch. | `handoff:case-dcp-decode-leg` |
| `case-llrepro-48k` | Phase 5 (10-23..10-28): reproduce the 4+4 kit, stack one variable at a time to 48.2k | case | specific | Kit reproduced 37,392 -> index_share +0.9 % -> KF overlay +8 % -> custom AR -> TOPK_V2=false +1.8 % (41,679) -> pp-async 1 +2.5 % -> PP comm overlap +1.7 % -> C88/C96 (44,432) -> K3 +4.8 % -> FP8 draft +1 % -> GEMM retune +0.9 % -> decode mem 0.95 +1.1 % -> C104: 48,204 mean of 3. Then the real-acceptance garble reckoning. | `handoff:case-llrepro-48k` |
| `case-best-stack-llr37` | Best stack llr37 (48,204 mean of 3 at C104) and its composition | case | specific | 4+4 cross-node: PP4xTP1 prefill (chunk 8192, HiCache, SPF, pp-async 1, PP comm overlap) + TP4/DPA4 decode (EAGLE 3/1/4, FP8 draft, KF kernels, custom AR, TOPK_V2=false, mem 0.95, GEMM csvs); router kv-aware + P affinity + R1 + R2. Not output-correct under real acceptance; for InferenceX publication the KF overlay, FP8 draft, mounted GEMM csvs and engine patches are not allowed. | `handoff:case-best-stack-llr37` |
| `case-teammate-campaigns` | Parallel teammate campaigns (09-21..10-28, second-hand) | case | specific, second-hand | Cross-rank Mooncake fix; router R1/R2/session affinity; Triton DSA; tokenizer workers +13.6 %; SPF +15.4 %; write_back +19.3 %; prefill MTP seed; PP4 4+4 C80 37,310; custom-AR capture root cause; PP chunk-KV race patch; eviction headroom +2.8 %. These are the sources the final stack inherited. | `handoff:case-teammate-campaigns` |
| `case-rejected-ledger` | Rejected and neutral items ledger | case | specific, priors for a new model | Radix + session affinity -4.0 %, graph 11 sizes -8.9 %, pp-async 2, HiCache io direct, chunk 4096/16384, dp-lm-head -3.1 %, KF fused indexer -1.5 %, INT4 quick reduce, detok 4, DP-controller poll; many best-stack knobs never isolated. | - |
| `case-open-items` | Open items and next plan at machine release (10-28) | case | specific | llr51 (decode mem 0.96) replicate, prefill mem 0.91, bucketed prefill GEMM retune, verify-graph trace (C4 DPA gather), HiCache async load timing (P26), KF update, re-tokenization (P17), E2 no-write-fence, E4 no early send, sparse MLA >2 GiB fix; root causes of transfer timeouts and of the garble. | - |
| `case-external-references` | External reference recipes (Infera PR #209 ATOM recipe analysis, GB300 Dynamo, cookbook) | case | specific, second-hand | ATOM 48.2K input tok/s/GPU at C112 (PP4 prefill + TP4/DCP4 decode, K3, larger decode pool, async CPU tier, decode prefix reuse); GB300 Dynamo 55-64K (3xPP4 prefill + DEP8 decode, 12:8); vendor cookbook recipes. Rank imported ideas against own measured bottlenecks; most did not transfer. | - |
| &nbsp;&nbsp;└ `dcp-upstream-landscape` | Upstream / SOTA DCP references (dated 10-21, second-hand) | item | layout:DCP; DSA DCP references | SGLang DSA DCP merged only for CUDA; ROCm triton PR #44322, sharded index-K #42618; ATOM shards index-K, sends owner-only and projects before merge; a GLM cookbook removed its DCP option (~10 % below non-DCP). | - |

### 2.15 Aggregated AgentX campaigns

The [Muse evidence index](muse-evidence-index.md) contains both engine campaigns, the expanded experiment branches, dates, measurement contracts and packup provenance. The earlier 1106 C40 checkpoint is preserved in [case-muse-agentx-colocated](../handoffs/case-muse-agentx-colocated/README.md). Its later children report the local C58 operating point and the separate public-image C58 sweep. The vLLM case (source evidence ID `pdx-case-muse-agentx-vllm`) keeps exact and approximate results distinct.

Across layouts, use the same reference reproduction and re-sweep procedure. Transfer, admission and cache levers depend on the effective engine path.

## 3. Cross-links (important edges)

Edges as recorded in `tree.final.json` (relation from the source node's point of view; some pairs are recorded in both
directions and appear twice). The note column is filled where the takeaway behind the edge is short and measured; empty
means see both nodes.

### 3.1 Causes, hazards, blockers

| From | Relation | To | Why it matters |
|---|---|---|---|
| `pp-comm-overlap` | causes | `best-stack-garble` | PP non-final chunk KV is RDMA-read before the stage finishes; teammate bisect names it the main garble cause (second-hand). Removing it costs -14.4 % at C104. |
| `best-stack-garble` | caused-by | `pp-comm-overlap` | Inverse of the row above; patch v3 (teammate) fixes the race (48,360 in one run on another node pair; cost unmeasured). |
| `pp-async-batch-depth` | hazard | `best-stack-garble` | Async depth exposes the same PP chunk-KV race as comm overlap. |
| `decode-collectives` | hazard | `custom-ar-garble` | Decode custom AR: +0.4 %, TPOT -4.8 %, but a repeat garble source. |
| `spec-cache-interactions` | blocks | `context-resend-decode-radix` | With EAGLE/NextN MTP the PD decode runs radix-off, so every turn re-sends the whole context KV. |
| `context-resend-decode-radix` | blocked-by | `spec-cache-interactions` | Inverse of the row above; teammate opt-in patch exists (SGLANG_EXPERIMENTAL_DECODE_RADIX_SPEC=1). |
| `index-share-maf` | unblocks | `index-share-for-mtp` | Idle-backend fix (ours #45483, closed as duplicate of upstream #45156) removed the decode MAF that had kept index share off for months. |
| `index-share-for-mtp` | unblocked-by | `index-share-maf` | After the fix: +0.9 %, TPOT -3.4 % on the 4+4 kit. |

### 3.2 Prerequisites and enablers

| From | Relation | To | Why it matters |
|---|---|---|---|
| `shape-same-vs-cross-node` | requires | `rail-pinning` | Cross-node over a rail-isolated fabric needs rail i <-> rail i pinning. |
| `prefill-pp4-tp1` | requires | `router-dp-rank-affinity` | One PP DP rank: router DP-rank affinity must be OFF (asymmetric layout). |
| `prefill-pp4-tp1` | requires | `prefill-mtp-seed` | Prefill MTP seeds the decode draft KV; without it seedless requests drive the draft to eager. |
| `rail-pinning` | requires | `router-dp-rank-affinity` | Before the cross-rank fix, affinity kept rank i -> rank i on its own rail. |
| `dcp-fanout-rails` | requires | `cross-rank-fix` | Fan-out sends 3 of 4 transfers off-rail; needs the dest-local / dest-pinned HCA patches. |
| `prefill-complete-policy` | requires | `hicache-write-policy` | prefill_complete forces prefill HiCache write_back. |
| `cross-rank-fix` | enables | `prefill-pp4-tp1` | Three Mooncake patches: failures 51 -> 0, +5.6 %, enabling every affinity-off shape (second-hand RCA). |
| `cross-rank-fix` | enables | `decode-dpa-vs-dcp` | DCP decode needs every prefill rank to reach every decode rank. |
| `cross-rank-fix` | enables | `dcp-fanout-rails` | Same as above for the fan-out rail registration. |
| `mtp-depth` | enables | `decode-mem-fraction` | K3 shrank the verify graph 10.5 -> 7.5 GB, which later enabled decode mem 0.95. |
| `draft-quantization` | enables | `decode-mem-fraction` | FP8 draft experts freed memory; 0.95 gave +1.1 % only after K3 + FP8 draft. |
| `decode-mem-fraction` | enabled-by | `mtp-depth` | Inverse of mtp-depth -> enables. |
| `decode-mem-fraction` | enabled-by | `draft-quantization` | Inverse of draft-quantization -> enables. |
| `concurrency-sweep` | depends-on | `bottleneck-localization` | The peak moved after every capacity or step change (C40/C48 -> C104); re-sweep after each. |
| `shape-pd-ratio-instances` | depends-on | `router-r2-decode-demand` |  |
| `decode-dpa-vs-dcp` | depends-on | `context-resend-decode-radix` | DCP's mixed-mode capacity win (3.1x KV -> 93 % hit) needs decode radix, which is off in PD. |
| `router-r2-decode-demand` | pays-only-if | `decode-bound-diagnosis` | R2: +6.6 % on the PP4 stack, 0 % at P8D8; a balancing policy pays only when the balanced resource binds. |
| `decode-mem-fraction` | bounded-by | `hsa-oor-headroom` | 0.95 VOID at K5 (OOR); free memory after graph capture is a necessary guard, not a threshold (aborts at 2.22-7.66 GB on DPA4, 5.87-12 GB on DCP4; completions at 2.65-13.27 GB). |
| `hicache-size` | constrained-by | `tuning-flow` | HC500 +3.2 % (teammate) but violates the InferenceX DRAM budget. |
| `draft-quantization` | triggers | `aiter-gemm-retune` | Changing draft precision creates new untuned GEMM shapes; re-collect them. |

### 3.3 Trade-offs and interactions

| From | Relation | To | Why it matters |
|---|---|---|---|
| `router-prefill-session-affinity` | trades-off | `context-resend-decode-radix` |  |
| `context-resend-decode-radix` | trades-off | `router-r2-decode-demand` | Radix + session affinity cut transfer MB p50 864 -> 45 but unbalanced DP ranks (-4 %). |
| `context-resend-decode-radix` | trades-off | `decode-dp-balance` | Same experiment: reuse vs DP balance. |
| `decode-collectives` | trades-off | `decode-mem-fraction` |  |
| `decode-kv-capacity` | traded-off-by | `mtp-depth` |  |
| `decode-kv-capacity` | traded-off-by | `decode-collectives` |  |
| `decode-admission-policy` | interacts | `decode-kv-capacity` | Early allocation pins decode KV through prefill queue + compute + transfer. |
| `hicache-evict-headroom` | stacks-with | `hicache-size` |  |
| `router-r2-decode-demand` | relieves | `decode-dp-balance` | DP ranks step in lockstep padded to the busiest rank (busiest/mean 1.4-1.6). |
| `decode-dp-balance` | relieved-by | `router-r2-decode-demand` | Inverse of the row above. |

### 3.4 How levers were found / measured / verified

| From | Relation | To | Why it matters |
|---|---|---|---|
| `capacity-probe-truncation` | found | `prefill-kv-capacity` | Expert-truncation probe + capped control arm: prefill KV capacity, not MoE compute, was binding. |
| `capacity-probe-truncation` | found | `offloaderv2` | Motivated buying prefill KV by offloading expert weights. |
| `gap-analysis-vs-reference` | found | `router-r2-decode-demand` | The 34,288 vs 37,310 gap was decode pre-allocation wait from count-based DP picks. |
| `transfer-instrumentation` | found | `sender-queue-shard` | Per-shard enqueue/dequeue logging found one active worker per DP. |
| `transfer-instrumentation` | found | `dcp-pack-fix` | Boundary timing found the GPU pack was 91 % of send time. |
| `router-r2-decode-demand` | found-by | `gap-analysis-vs-reference` |  |
| `prefill-kv-capacity` | found-by | `capacity-probe-truncation` |  |
| `sender-queue-shard` | found-by | `transfer-instrumentation` |  |
| `dcp-pack-fix` | found-by | `transfer-instrumentation` |  |
| `score-anatomy` | measured-by | `judge-beyond-score` |  |
| `shape-same-vs-cross-node` | measured-by | `matched-load-step-time` |  |
| `prefill-kv-capacity` | measured-by | `bottleneck-localization` |  |
| `decode-dpa-vs-dcp` | measured-by | `matched-load-step-time` |  |
| `decode-step-anatomy` | measured-by | `kernel-profiling-graphs` |  |
| `rail-pinning` | verified-by | `rdma-preflight-tools` |  |
| `runshare-inflight-cap` | verified-by | `correctness-gates` |  |
| `kf-decode-overlay` | verified-by | `live-config-verification` |  |
| `rdma-preflight-tools` | verifies | `rail-pinning` |  |
| `mtp-depth` | validated-by | `acceptance-measurement` |  |
| `kf-decode-overlay` | informed-by | `decode-step-anatomy` |  |
| `prefill-mtp-seed` | explains | `warm-stack-protocol` | Seedless requests caused the 'cold/warm drift' (k_scatter 15-170x slower). |
| `shape-same-vs-cross-node` | explained-by | `same-node-hip-ipc` | The same-node HIP IPC path is the slow KV path the cross-node move avoided; the cause of its slowness is open. |
| `same-node-hip-ipc` | motivates | `shape-same-vs-cross-node` | Same-node KV ran ~7x slower (transfer p50 ~7.5 s vs ~1.1 s); cross-node gave +14-20 %. |
| `transfer-event-gating` | lesson | `bottleneck-history` |  |
| `case-best-stack-llr37` | caveat | `best-stack-garble` | The 48,204 best stack garbles under real acceptance. |

### 3.5 Supersession and composition

| From | Relation | To | Why it matters |
|---|---|---|---|
| `prefill-pp4-tp1` | supersedes | `offloaderv2` | OffloaderV2 was dropped on the PP4 prefill. |
| `router-dp-rank-affinity` | superseded-by | `cross-rank-fix` | After the fix, affinity-off shapes work on the rail-isolated fabric. |
| `offloaderv2` | superseded-by | `prefill-pp4-tp1` | Inverse of the row above. |
| `shape-4plus4-pp4-dpa4` | composed-of | `prefill-pp4-tp1` | Best shape = PP4xTP1 prefill ... |
| `shape-4plus4-pp4-dpa4` | composed-of | `decode-dpa-vs-dcp` | ... + TP4/DPA4 EAGLE decode (DPA won over DCP). |
| `dcp-pack-fix` | part-of | `case-dcp-decode-leg` |  |
| `shape-4plus4-pp4-dpa4` | history | `case-llrepro-48k` |  |
| `decode-dpa-vs-dcp` | history | `case-dcp-decode-leg` |  |

### 3.6 Methodology and tool wiring

| From | Relation | To | Why it matters |
|---|---|---|---|
| `kf-decode-overlay` | uses | `kernel-overlay-tool` |  |
| `kernel-ab-protocol` | uses | `decode-bench-tools` |  |
| `tuning-flow` | uses | `correctness-gates` |  |
| `tuning-flow` | uses | `warm-stack-protocol` |  |
| `tuning-flow` | uses | `gap-analysis-vs-reference` |  |
| `tuning-flow` | uses | `concurrency-sweep` |  |
| `tuning-flow` | uses | `bottleneck-localization` |  |
| `tuning-flow` | uses | `idea-ranking-ledger` |  |
| `tuning-flow` | uses | `measurement-discipline` |  |
| `tuning-flow` | uses | `campaign-process` |  |
| `tuning-flow` | uses | `model-intake` |  |
| `debug-loop` | uses | `gpu-fault-localization` |  |
| `debug-loop` | uses | `garble-bisect-method` |  |
| `version-migration` | uses | `debug-loop` |  |
| `node-preflight` | uses | `rdma-preflight-tools` |  |
| `measurement-discipline` | used-by | `tuning-flow` |  |
| `campaign-process` | used-by | `tuning-flow` |  |
| `kernel-overlay-tool` | used-by | `kf-decode-overlay` |  |
| `decode-bound-diagnosis` | method | `bottleneck-localization` |  |
| `decode-frontend-cpu` | method | `bottleneck-localization` |  |
| `custom-ar-garble` | method | `garble-bisect-method` |  |
| `index-share-maf` | method | `gpu-fault-localization` |  |
| `analysis-toolkit` | serves | `bottleneck-localization` |  |
| `analysis-toolkit` | serves | `judge-beyond-score` |  |
| `node-probes` | serves | `bottleneck-localization` |  |
| `decode-bench-tools` | serves | `kernel-ab-protocol` |  |
| `decode-step-anatomy` | feeds | `kf-decode-overlay` |  |
| `model-intake` | feeds | `decode-kv-capacity` |  |
| `model-intake` | feeds | `prefill-step-anatomy` |  |
| `model-intake` | feeds | `decode-step-anatomy` |  |
| `model-intake` | feeds | `memory-accounting` |  |
| `model-intake` | precedes | `tuning-flow` |  |
| `glm52-case-study` | illustrates | `tuning-flow` |  |
| `bottleneck-history` | case-of | `tuning-flow` |  |
| `model-intake` | pointer | `dcp-on-pd-enablement` |  |
| `case-external-references` | ranked-by | `idea-ranking-ledger` |  |

### 3.7 Case studies -> levers they exercised

| From | Relation | To | Why it matters |
|---|---|---|---|
| `case-v0519-start` | exercised | `rail-pinning` |  |
| `case-v0519-start` | exercised | `custom-ar-garble` |  |
| `case-v0519-start` | exercised | `concurrency-sweep` |  |
| `case-v0521-samenode` | exercised | `version-migration` |  |
| `case-v0521-samenode` | exercised | `prefill-kv-capacity` |  |
| `case-v0521-samenode` | exercised | `offloaderv2` |  |
| `case-v0521-samenode` | exercised | `decode-admission-policy` |  |
| `case-crossnode-g3x1` | exercised | `sender-queue-shard` |  |
| `case-crossnode-g3x1` | exercised | `index-share-maf` |  |
| `case-crossnode-g3x1` | exercised | `shape-same-vs-cross-node` |  |
| `case-dcp-decode-leg` | exercised | `decode-dpa-vs-dcp` |  |
| `case-dcp-decode-leg` | exercised | `dcp-pack-fix` |  |
| `case-dcp-decode-leg` | exercised | `allocator-empty-cache` |  |
| `case-dcp-decode-leg` | exercised | `prefill-pp4-tp1` |  |
| `case-llrepro-48k` | exercised | `shape-4plus4-pp4-dpa4` |  |
| `case-llrepro-48k` | exercised | `kf-decode-overlay` |  |
| `case-llrepro-48k` | exercised | `mtp-depth` |  |
| `case-llrepro-48k` | exercised | `best-stack-garble` |  |
| `case-llrepro-48k` | exercised | `gap-analysis-vs-reference` |  |
| `case-teammate-campaigns` | exercised | `cross-rank-fix` |  |
| `case-teammate-campaigns` | exercised | `router-r2-decode-demand` |  |
| `case-teammate-campaigns` | exercised | `hicache-evict-headroom` |  |
| `case-muse-agentx-colocated` | exercised | `gap-analysis-vs-reference` | Why the published TP4 point beat the earlier TP8 stack (colocated). |
| `case-muse-agentx-colocated` | exercised | `measurement-discipline` | Same-node pairs, live-config proof, short-window detection (colocated). |
| `case-muse-agentx-colocated` | exercised | `concurrency-sweep` | Closed loop: C48 +0.6 % / C56 -5.1 % on the FOOWW-off TP4 control; C112 / C128 at TP8 (colocated). |

### 3.8 External skills referenced

| From | Relation | To | Why it matters |
|---|---|---|---|
| `bottleneck-localization` | skill | skill `llm-pd-bottleneck-finder` |  |
| `debug-loop` | skill | skill `iterative-debug-loop` |  |
| `packup-upstream` | skill | skill `experiment-result-packup` |  |
| `packup-upstream` | skill | skill `open-source-pr` |  |
| `version-migration` | skill | skill `iterative-debug-loop` |  |
| `cluster-preemption` | skill | skill `machine-pool` |  |

### 3.9 Related (undirected see-also links)

| Node | See also |
|---|---|
| `workload-characterization` | `warm-stack-protocol` |
| `saturation-signatures` | `transfer-timeouts` |
| `shape-same-vs-cross-node` | `same-node-colocation`, `samenode-pid-collision` |
| `shape-tp-width` | `router-r2-decode-demand` |
| `shape-pd-ratio-instances` | `idea-ranking-ledger` |
| `shape-pd-vs-aggregated` | `context-resend-decode-radix` |
| `prefill-delayer-agg` | `shape-pd-vs-aggregated` |
| `gpu-nic-numa-selection` | `rail-pinning` |
| `router-dp-rank-affinity` | `rail-pinning` |
| `pp-comm-overlap` | `transfer-event-gating` |
| `pp-lockstep-bubbles` | `hicache-evict-headroom` |
| `prefill-chunk-size` | `transfer-metric-semantics` |
| `prefill-mem-fraction` | `memory-accounting` |
| `offloaderv2` | `memory-accounting` |
| `hicache-write-policy` | `decode-admission-policy` |
| `hicache-evict-headroom` | `pp-lockstep-bubbles` |
| `hicache-host-pool` | `vram-teardown` |
| `prefill-step-anatomy` | `sparse-mla-2gib`, `aiter-gemm-retune` |
| `mooncake-ionic-limits` | `live-config-verification` |
| `same-node-hip-ipc` | `same-node-colocation`, `samenode-pid-collision` |
| `sender-queue-shard` | `dcp-pack-fix` |
| `transfer-event-gating` | `pp-comm-overlap` |
| `dcp-fanout-rails` | `decode-dpa-vs-dcp` |
| `dcp-pack-fix` | `decode-dpa-vs-dcp` |
| `transfer-metric-semantics` | `metric-semantics` |
| `transfer-timeouts` | `best-stack-garble` |
| `decode-dpa-vs-dcp` | `dcp-pack-fix`, `dcp-fanout-rails` |
| `dcp-on-pd-enablement` | `dcp-pack-fix`, `model-intake` |
| `dcp-step-levers` | `kernel-ab-protocol` |
| `dcp-memory-overheads` | `hsa-oor-headroom` |
| `dp2-dcp2-hybrid` | `gpu-fault-localization` |
| `decode-dp-balance` | `idle-padding-rank-faults` |
| `decode-max-running-graph-bs` | `hsa-oor-headroom` |
| `decode-admission-policy` | `hicache-write-policy` |
| `prefill-complete-policy` | `transfer-timeouts` |
| `acceptance-measurement` | `sim-acceptance-waiver` |
| `sparse-mla-2gib` | `prefill-step-anatomy` |
| `triton-config-pitfalls` | `correctness-gates` |
| `kernel-ab-protocol` | `matched-load-step-time` |
| `hsa-oor-headroom` | `decode-max-running-graph-bs` |
| `allocator-empty-cache` | `hsa-oor-headroom` |
| `sim-acceptance-waiver` | `acceptance-measurement`, `tuning-flow` |
| `custom-ar-garble` | `decode-collectives` |
| `best-stack-garble` | `transfer-timeouts` |
| `idle-padding-rank-faults` | `decode-dp-balance` |
| `model-intake` | `index-share-for-mtp`, `draft-quantization`, `moe-kernel-roofline` |
| `measurement-discipline` | `bottleneck-localization`, `score-anatomy` |
| `warm-stack-protocol` | `prefill-mtp-seed` |
| `judge-beyond-score` | `score-anatomy` |
| `metric-semantics` | `transfer-metric-semantics` |
| `campaign-process` | `measurement-discipline` |
| `same-node-colocation` | `same-node-hip-ipc`, `shape-same-vs-cross-node`, `samenode-pid-collision` |
| `samenode-pid-collision` | `debug-loop`, `shape-same-vs-cross-node`, `same-node-hip-ipc`, `same-node-colocation` |
| `dcp-upstream-landscape` | `decode-dpa-vs-dcp` |

### 3.10 Colocated Muse contrast case (section 2.15) -> PD tree and within

The historical C40 edges below link the aggregated SGLang case into the PD tree by analogy. The later SGLang and vLLM records list their additional edges in the [Muse evidence index](muse-evidence-index.md). The 3 `exercised` edges of `case-muse-agentx-colocated`
are listed in section 3.7.

| From | Relation | To | Why it matters |
|---|---|---|---|
| `case-muse-agentx-colocated` | related | `case-llrepro-48k` | Same reproduce-then-stack method, on GLM-5.2 PD. |
| `case-muse-agentx-colocated` | related | `shape-pd-vs-aggregated` | A measured aggregated / colocated data point. |
| `muse-fooww-prefix-reuse` | analogue-of | `prefill-kv-capacity` | On a hybrid-SWA model the prefix cache is also bounded by retained SWA windows. |
| `muse-fooww-prefix-reuse` | related | `hicache` | Host SWA pool resizes were the less efficient route to the same effect. |
| `muse-fooww-prefix-reuse` | related | `shape-pd-vs-aggregated` | On PD only the prefill leg sees this lever. |
| `muse-ep4-expert-placement` | exercised-in | `case-muse-agentx-colocated` |  |
| `muse-ep4-expert-placement` | related | `muse-tp4-decode-step-anatomy` | Where the ~1.4 ms EP wait inside the all-reduce was found. |
| `muse-ep4-expert-placement` | analogue-of | `decode-step-anatomy` |  |
| `muse-ep4-expert-placement` | related | `sweep-tp4-ep4-dpa` | Same TP4/EP4 shape on a GLM-5.2 decode leg (EP dimension, not placement). |
| `muse-tp4-scratch-crash` | analogue-of | `hsa-oor-headroom` | Same abort signature; here removed by an env, not by headroom. |
| `muse-tp4-scratch-crash` | related | `decode-mem-fraction` |  |
| `muse-tp4-scratch-crash` | related | `allocator-empty-cache` |  |
| `muse-tp4-scratch-crash` | related | `muse-fooww-prefix-reuse` | The lever first wrongly blamed for the crash. |
| `muse-tp4-scratch-crash` | related | `case-muse-agentx-colocated` |  |
| `muse-tp4-decode-step-anatomy` | analogue-of | `decode-step-anatomy` | Same method on the GLM-5.2 PD decode leg; different model, layout, metric. |
| `muse-tp4-decode-step-anatomy` | feeds | `muse-ep4-expert-placement` | The EP-imbalance wait (1.39 ms/step) that the placement removed in-server. |
| `muse-tp4-decode-step-anatomy` | related | `concurrency-sweep` |  |
| `muse-tp4-decode-step-anatomy` | related | `kernel-ab-protocol` | Predicted savings below ~1 % e2e were not run as e2e A/Bs. |

## 4. Kernel-level knowledge (kbk examples)

26 example handoffs distilled from the GLM-5.2 kernel-level work (decode bench tools, profiling, operator worksets,
KernelForge campaigns, GEMM retune), one per instance of the five kernel-level task packages (see the [historical handbook](../handoffs/glm52-case-study/items/references/historical-handbook.md), "Kernel-level
task packages"). Each is published in the team knowledge repo as
`<publisher>/draft/handoffs/kbk-<id>/content/` and shipped inside its package at
`$AGENT_SYS_TASK_PACKAGE/assets/examples/<id>/`. Cited here and in the references as `handoff:<id>` (the ids do not
overlap with the PD-AgentX ids above). Method pages: `references/kernel-profiling-and-optimization.md`,
`references/gemm-retune.md`. Same ground rules as above: simulated acceptance, teammate results second-hand, GLM-5.2
numbers are priors.

### 4.1 Outline (parent first; PD-AgentX anchor in brackets)

```
decode-bench-tools-overview            [tools / decode-bench-tools]
  tool-fake-input-decode
  tool-perop-microbench                (teammate's tool, second-hand)
  tool-inprocess-step-bench
kernel-profiling-overview              [kernels / kernel-profiling-graphs, decode-step-anatomy]
  profile-ep8-c256-decode
  profile-pr51-50-54-c256
  profile-decode-side-prefill-shapes
  profile-e2e-live-server
  sweep-tp4-ep4-dpa
  sweep-tp4-noep-dpa
  sweep-tp4-highconc-ep
  sweep-tp8-ep8-vs-ep1
  sweep-isl-300k-fraction-c64
  sweep-isl-500k-fraction-c48
  sweep-heterogeneous-isl-batch
  workset-glm52-decode                 [decode-step-anatomy]
  gemm-retune-prefill-bucketed         (sibling of gemm-retune-decode)
kf-overlay-integration                 [kf-decode-overlay, kernel-overlay-tool]
  kf-campaign-sparse-mla
  kf-campaign-indexer
  kf-campaign-moe-mxfp4                [moe-kernel-roofline]
  kf-campaign-fused-indexer            [fused-indexer]
  kf-campaign-dcp-sparse
  kf-campaign-dcp-indexer
gemm-retune-decode                     [aiter-gemm-retune]
```

### 4.2 Index

Kind = the package's output kind (`code` content: `decode_bench_tool`, `operator_workset`). Status as in each
handoff's `summary.json` (the in-process bench is a `code` handoff without one).

| Id | Title | Kind / package | Parent | Status | Takeaway |
|---|---|---|---|---|---|
| `decode-bench-tools-overview` | Decode bench / profiling tools: which of the three tool families answers which question (overview) | `decode_bench_tool` / `decode_bench_tool_build` | top of the package; PD anchor `tools` | method | Outermost tool that answers, innermost that attributes; calibrate inner vs outer at >= 3 batch sizes (in-process vs fake server: TPOT within 1 % at C16-C24, +22-24 % apart at C4/C8); grep requested vs executed backend in every run. |
| `tool-fake-input-decode` | Tool 1: fake-input decode through the real SGLang server (fake KV transfer backend + `--fake-prefill` client) | `decode_bench_tool` / `decode_bench_tool_build` | `decode-bench-tools-overview` | method | Real decode server at exact ISL/OSL/C without prefill; costs fake-only patches for every field the fake handoff leaves empty; gate headlines on raw per-request data and server logs; no fake-vs-real PD A/B exists. |
| `tool-perop-microbench` | Tool 2: per-operator decode/prefill micro-bench inside SGLang (a teammate's, AKLR repo) | `decode_bench_tool` / `decode_bench_tool_build` | `decode-bench-tools-overview` | info (second-hand) | Module inputs captured from one real forward, each op replayed in its own graph with cold weights; bench step vs server median ITL +5.2 / +6.6 %; real weights required for value-dependent ops; one `model_bench.py` per model. |
| `tool-inprocess-step-bench` | Tool 3: in-process whole-step decode bench (TpModelWorker + EAGLEWorkerV2, synthetic KV, simulated acceptance) | `decode_bench_tool` / `decode_bench_tool_build` | `decode-bench-tools-overview` | code (no summary) | Whole speculative iteration under the engine's graphs at fixed (C, L), ~6 min per point warm; bit-exact accept / iteration gates; graph ON + eager twin profiling; the tool behind most profiles, sweeps and the workset. |
| `kernel-profiling-overview` | Kernel profiling overview: where to profile (bench vs live), graph-mode attribution via an eager twin, per-phase split, communication share, ROCm profiler visibility | `kernel_profile` / `kernel_profiling` | top of the package; PD anchor `kernels` | method | Time from graph ON, shapes from an eager twin; count kernels per `hipGraphLaunch` first (whole phases went missing offline and live); communication as its own line; profile at the live batch; a profiled run is not a score (-6.6 %). |
| `profile-ep8-c256-decode` | Kernel profile: GLM-5.2 decode TP8/EP8/DPA C=256 ISL70k/OSL10k (in-process bench) | `kernel_profile` / `kernel_profiling` | `kernel-profiling-overview` | info | target_verify 90.1 %; communication 23.6 %; DSA sparse attention 24.4 %; graph OFF wall +42.3 % with kernel time -2.4 %; generic kernel names decomposed by launch signature. |
| `profile-pr51-50-54-c256` | Kernel profile: TP8/EP1/DPA C=256 decode with candidate kernel PRs #51/#50/#54 - backend gate, ceiling, deltas | `kernel_profile` / `kernel_profiling` | `kernel-profiling-overview` | method | Activation gate (requested `flydsl` ran TileLang), reachable ceiling (#50 0.31 % of device time), ABBA n=3 (#51 -0.96 % TPOT); #54 aborts at capture. |
| `profile-decode-side-prefill-shapes` | Decode-side prefill (TARGET_VERIFY / DRAFT_EXTEND_V2) operator shapes on the PD decode leg: shape recorder, graph-ON x eager join, replay-gate fix | `kernel_profile` / `kernel_profiling` | `kernel-profiling-overview` | method | Verify 33.1 ms / iteration at B=4/rank, ISL 110K; MoE gemm1 20.6 %, sparse-MLA split-K 12.4 %, RCCL 13.4 % of verify; eager verify 1.56x slower; draft-decode graph invisible. |
| `profile-e2e-live-server` | E2E profiling on the live PD server: torch/kineto windows, stack sampling, node probes, boundary shims, fault tools, and the verify-graph visibility problem | `kernel_profile` / `kernel_profiling` | `kernel-profiling-overview` | method | Cheap counters first, boundary instrumentation second, traces last; live verify graph 0 kernels with defaults, 1,937 per step with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` (teammate, second-hand; conflicts with the offline-bench rule, untested there). |
| `sweep-tp4-ep4-dpa` | TP4 / EP4 decode sweep, DP attention off vs on, C = 4..24 (in-process bench) | `decode_bench_sweep` / `kernel_profiling` | `kernel-profiling-overview` | info | DPA off -14.57 % TPOT at C4 -> +2.90 % at C24. |
| `sweep-tp4-noep-dpa` | TP4 / EP1 / DP-attention decode sweep, C=4..48, with a same-node EP4 control | `decode_bench_sweep` / `kernel_profiling` | `kernel-profiling-overview` | kept | EP1 -13.32 % at C4 (6.2456 ms). |
| `sweep-tp4-highconc-ep` | TP4 / DP-attention high-concurrency decode sweep: EP off vs on, C=64/96/128 (+ C>=160 infeasible) | `decode_bench_sweep` / `kernel_profiling` | `kernel-profiling-overview` | info | EP off faster in 6/6 pairs (-0.490 .. -2.547 %). |
| `sweep-tp8-ep8-vs-ep1` | TP8 DP-attention decode sweep: EP8 vs EP1 at C=48..320, and its link to the C=256 kernel profiles | `decode_bench_sweep` / `kernel_profiling` | `kernel-profiling-overview` | open | EP1 faster at 9/10 points (-12.62 % at C48 -> -1.17 % at C320). |
| `sweep-isl-300k-fraction-c64` | 300K-ISL fraction sweep at C=64 (TP8/EP1/DPA) | `decode_bench_sweep` / `kernel_profiling` | `kernel-profiling-overview` | open | 0 % -> 100 % long requests: 11.9839 -> 12.7757 ms (+6.61 %). |
| `sweep-isl-500k-fraction-c48` | 500K-ISL fraction sweep at C=48 (TP8/EP1/DPA), another node | `decode_bench_sweep` / `kernel_profiling` | `kernel-profiling-overview` | info | 0 % -> 100 %: 10.4832 -> 11.6401 ms (+11.04 %); not comparable with the C64 table; shuffled order, determinism gate. |
| `sweep-heterogeneous-isl-batch` | Heterogeneous-ISL batches in the in-process decode bench: feature, F1-F4 findings, verification runs | `decode_bench_sweep` / `kernel_profiling` | `kernel-profiling-overview` | kept | Ragged-ISL batches supported; accept gate bit-equal between ragged and uniform. |
| `workset-glm52-decode` | GLM-5.2 decode operator workset (phase 2): profile -> distribution-weighted operator workset | `operator_workset` / `operator_workset_extraction` | `kernel-profiling-overview` | method | 8-step recipe; 13 definitions / 80 workloads; assumed batch ~9/rank vs live 4.6-5.4; MoE reference 13 dB vs production; communication 17.1 % not a kernel; shares do not carry across batch sizes. |
| `kf-overlay-integration` | KF kernels back into SGLang: the sitecustomize overlay, its e2e A/B results, and an overview of the six GLM-5.2 campaigns | `kernel_campaign_result` / `kf_kernel_optimization` | top of the package; PD sibling `kf-decode-overlay` | kept | Gated import-hook overlay, engagement audit, one-variable e2e (+18.9 % / +8.0 %, TPOT -24 %); op speedup did not decide e2e value; KF loop as it ran vs example 03; catalog and upstream route. |
| `kf-campaign-sparse-mla` | KF campaign: decode sparse MLA (Triton `triton_sparse_mla_fwd`, 64-head fp8, MTP verify rows) | `kernel_campaign_result` / `kf_kernel_optimization` | `kf-overlay-integration` | kept | 3.165x on the driver; graph vs eager timing mode 3.1-3.6x vs 1.07-1.42x; gate from the incumbent's precision (25 dB); upstream PR stores bf16 partials. |
| `kf-campaign-indexer` | KF campaign: DSA indexer logits + top-2048 (gluon paged-MQA logits + sgl-kernel top-k, MTP verify rows 60-84) | `kernel_campaign_result` / `kf_kernel_optimization` | `kf-overlay-integration` | kept | 3.153x; score-based 60 dB gate (30 dB admits recall ~0.85); engaged only at rows 60..120 because a dispatcher sent rows <= 48 elsewhere; needs `TOPK_V2=false`. |
| `kf-campaign-moe-mxfp4` | KernelForge campaign: GLM-5.2 MXFP4 routed MoE (a4w4, EP1 decode), with the roofline directive | `kernel_campaign_result` / `kf_kernel_optimization` | `kf-overlay-integration` | kept | 1.105x; workset oracle 13 dB fixed to bit-exact; measured stream ceiling ~6.7 TB/s left <= ~1.10x over iter 8 (not consumed); steering a stalled campaign. |
| `kf-campaign-fused-indexer` | KF campaign: gfx950 fused decode DSA indexer (rows <= 48) - exact 1.33-1.40x op, no e2e gain | `kernel_campaign_result` / `kf_kernel_optimization` | `kf-overlay-integration` | neutral | Module-path no-op first (llr22), then -1.5 % live at K3 (cause not established); the ~1.4 % share of the step predicted no measurable gain; integrated != best. |
| `kf-campaign-dcp-sparse` | KF campaign: DCP4 decode sparse MLA (Triton split-K over owned slots + LSE, 64 all-gathered heads) | `kernel_campaign_result` / `kf_kernel_optimization` | `kf-overlay-integration` | open | 1.691x op; TPOT -2.5 % on another node, inside the ~3 % spread; a DPA overlay was a no-op on DCP. |
| `kf-campaign-dcp-indexer` | KF campaign: DCP4 split indexer - 2.39x on synthetic driver inputs, slower and inexact in-model | `kernel_campaign_result` / `kf_kernel_optimization` | `kf-overlay-integration` | rejected | Synthetic data hid an 8,192-candidate selector cap; real-input capture and replay predicted the e2e regression (indexer-only TPOT 19.44 -> 21.51 ms). |
| `gemm-retune-decode` | Decode GEMM retune from live-log fallbacks (aiter BF16 a16w16): csv #1 75 shapes +0.9 %, csv #2 49 FP8-draft shapes neutral | `gemm_tuned_configs` / `gemm_retune` | PD `aiter-gemm-retune` | kept | Harvest -> tune -> check -> mount -> verify -> A/B; aiter merge / lookup / padded-M code read; duplicate keys raise at start-up; ~1 % lever on GLM-5.2. |
| `gemm-retune-prefill-bucketed` | Prefill GEMM retune by padded-M buckets: 3,523 untuned exact-M shapes -> 38 gl=1 tuner rows (plan, not run) | `gemm_tuned_configs` / `gemm_retune` | `kernel-profiling-overview` (sibling `gemm-retune-decode`) | open | Collapse arbitrary prefill M onto gl=1 buckets (38 -> 22 after dedupe); spot-check M = chunk first: a teammate's exact tune found the default family already (< 0.3 %, second-hand). |

### 4.3 Cross-links to the PD-AgentX tree

| kbk example | Relation | PD-AgentX node | Why it matters |
|---|---|---|---|
| `kernel-profiling-overview` | extends | `kernel-profiling-graphs` | The graph-attribution method with the ROCm visibility table and the packet-capture conflict. |
| `profile-decode-side-prefill-shapes`, `workset-glm52-decode` | measure | `decode-step-anatomy` | The bs=4 profile and the distribution-weighted workset behind the step anatomy. |
| `decode-bench-tools-overview` | extends | `decode-bench-tools` | Three tool families compared; calibration evidence between them. |
| `kf-overlay-integration` | extends | `kf-decode-overlay`, `kernel-overlay-tool` | Integration mechanics, campaign overview, catalog and upstream route behind the overlay lever. |
| `kf-campaign-fused-indexer` | details | `fused-indexer` | The -1.5 % e2e result (unexplained) and the time-share arithmetic that bounded any gain below the noise band. |
| `kf-campaign-moe-mxfp4` | details | `moe-kernel-roofline` | The measured stream ceiling and the roofline directive. |
| `gemm-retune-decode`, `gemm-retune-prefill-bucketed` | detail | `aiter-gemm-retune` | Full procedure, aiter file:line facts, decode exact-M vs prefill buckets. |
| `profile-e2e-live-server` | uses | `analysis-toolkit`, `node-probes`, `transfer-instrumentation` | The live-server method ladder L0-L8 builds on these tools. |

### 4.4 Calibrated rocprofiler fork on a live server (separate package, not a kbk example)

| id | Title | Kind / package | Parent | Status | Takeaway |
|---|---|---|---|---|---|
| `muse-calibprof-tp4-c40-v180p1` | Muse TP4 C40 (1106 image, ROCm 7.2.0, MI355X) traced with the team-calibrated rocprofiler-sdk fork: 4 ranks x 20 VERIFY steps | `calibprof_server_profile` / `calibprof_server_profile` | sibling of `profile-e2e-live-server` | info | Live VERIFY graph fully visible without `DEBUG_CLR_GRAPH_PACKET_CAPTURE` (1,095 graph-replayed kernels per step, 20/20 steps, all with `graph_exec_id`); 0 unattributed, 0 causality violations; VERIFY 36.2 ms/step at bs ~20: MoE MXFP4 12.0, dense 7.2, full attn 7.2, AR 4.6 ms. Not a profiler A/B against Kineto. |

Cross-links: `extends` -> `kernel-profiling-graphs` (a third answer to the graph-visibility problem of
`kernel-profiling-overview` / `profile-e2e-live-server`); `measures` -> `case-muse-agentx-colocated` (the decode-step
anatomy of the Muse case, re-measured with this tracer).
