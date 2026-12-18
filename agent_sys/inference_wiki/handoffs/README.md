# Handoffs and examples

Each entry records the observed result and points to the original evidence.
Consult the environment, comparison boundary and validation before applying
the result. Multiple tasks and workflows can reuse the same handoff.
Browse the [model casebooks](by-model/README.md) for a decision-oriented
entry or use native ASTK search with the exact handoff ID.

Historical PD and kernel records use source-era `pdx:<id>` and `handoff:<id>`
references. Find the corresponding public entry at
`agent_sys/inference_wiki/handoffs/<id>/README.md` in the Infera checkout.
Some standalone artifacts retain their `pdx-<id>` directory names. The former
PD `tools` handoff is [misc](misc/README.md). Use the linked primary evidence
for the original payload and experiment conditions.

## Analysis

| Handoff ID | Evidence |
| --- | --- |
| [`analysis-toolkit`](analysis-toolkit/README.md) | Per-run analysis toolkit (llsum, bneck, qseries, isl_series, jsonl_score, argdiff, extract_pd_stats) |
| [`bottleneck-localization`](bottleneck-localization/README.md) | Locate the binding PD stage (queue states, Little's law) |
| [`dsv41-c320-load-shapes`](dsv41-c320-load-shapes/README.md) | DeepSeek-V4.1-Flash C320 load and workset shapes |
| [`dsv41-calibprof-c320-decode`](dsv41-calibprof-c320-decode/README.md) | dsv41-calibprof-c320-decode: calibrated rocprofiler window of the DeepSeek-V4.1-Flash SGLang 1.0 PD D engine at AgentX c320 (MI355X) |
| [`gap-analysis-vs-reference`](gap-analysis-vs-reference/README.md) | Reproduce the stronger reference, then gap-analyze stage by stage |
| [`kernel-profiling-overview`](kernel-profiling-overview/README.md) | Kernel profiling overview: where to profile (bench vs live), graph-mode attribution via an eager twin, per-phase split, communication share, and what each ROCm profiler can see — decision guide and index |
| [`pdx-muse-tp4-prefill-pipeline`](pdx-muse-tp4-prefill-pipeline/README.md) | Muse SGLang prefill pipeline stalls and separate collapse |
| [`profile-decode-side-prefill-shapes`](profile-decode-side-prefill-shapes/README.md) | Decode-side "prefill" shapes: operator shapes and hot-op ranking of TARGET_VERIFY / DRAFT_EXTEND_V2 on the PD decode leg (GLM-5.2) |
| [`profile-e2e-live-server`](profile-e2e-live-server/README.md) | E2E profiling on the live PD server: torch/kineto windows, stack sampling, node probes, boundary shims, fault tools, and the verify-graph visibility problem |
| [`profile-ep8-c256-decode`](profile-ep8-c256-decode/README.md) | Kernel profile: GLM-5.2 decode, TP8 / EP8 / DP-attention, C=256, ISL 70k / OSL 10k (in-process bench) |
| [`profile-pr51-50-54-c256`](profile-pr51-50-54-c256/README.md) | Kernel profile: TP8 / EP1 / DP-attention / C=256 decode with three candidate kernel PRs (#51, #50, #54) — backend gate, ceiling, deltas |
| [`sweep-heterogeneous-isl-batch`](sweep-heterogeneous-isl-batch/README.md) | Heterogeneous-ISL batches in the in-process decode bench: feature, F1-F4 findings, verification runs (GLM-5.2) |
| [`sweep-isl-300k-fraction-c64`](sweep-isl-300k-fraction-c64/README.md) | 300K-ISL fraction sweep at C=64 with the in-process decode bench (GLM-5.2, TP8 / EP1 / DP-attention) |
| [`sweep-isl-500k-fraction-c48`](sweep-isl-500k-fraction-c48/README.md) | 500K-ISL fraction sweep at C=48 (TP8 / EP1 / DP-attention) with the in-process decode bench |
| [`sweep-tp4-ep4-dpa`](sweep-tp4-ep4-dpa/README.md) | TP4 / EP4 decode sweep, DP attention off vs on, C = 4..24 (in-process decode bench, GLM-5.2) |
| [`sweep-tp4-highconc-ep`](sweep-tp4-highconc-ep/README.md) | TP4 / DP-attention high-concurrency decode sweep: EP off (ep1) vs EP on (ep4), C = 64 / 96 / 128 (+ C >= 160 infeasibility) |
| [`sweep-tp4-noep-dpa`](sweep-tp4-noep-dpa/README.md) | TP4 / EP1 (no expert parallel) / DP-attention decode sweep, C=4..48, with a same-node EP4 control (GLM-5.2, in-process bench) |
| [`sweep-tp8-ep8-vs-ep1`](sweep-tp8-ep8-vs-ep1/README.md) | TP8 DP-attention decode sweep: EP8 vs EP1 at C=48..320, and its link to the C=256 kernel profiles |

## End-to-end serving

| Handoff ID | Evidence |
| --- | --- |

## In-process and synthetic benchmarks

| Handoff ID | Evidence |
| --- | --- |
| [`decode-bench-tools-overview`](decode-bench-tools-overview/README.md) | Decode bench / profiling tools: which of the three tool families answers which question (overview) |
| [`dsv41-decode-bench-tool-nightly`](dsv41-decode-bench-tool-nightly/README.md) | DSv4.1-Flash decode bench tools (tool3 whole-step, tool2 per-op) ported to SGLang 1.0 nightly 5d521f0d2a, MI355X |
| [`tool-fake-input-decode`](tool-fake-input-decode/README.md) | Tool 1: fake-input decode through the real SGLang server (fake KV transfer backend + `--fake-prefill` client) |
| [`tool-inprocess-step-bench`](tool-inprocess-step-bench/README.md) | Tool 3: in-process whole-step decode bench (TpModelWorker + EAGLEWorkerV2, synthetic KV, simulated acceptance) |
| [`tool-perop-microbench`](tool-perop-microbench/README.md) | Tool 2: per-operator decode/prefill micro-bench inside SGLang (a teammate's, AKLR repo) — second-hand, code-read only |

## Auxiliary checks and reports

| Handoff ID | Evidence |
| --- | --- |
| [`correctness-gates`](correctness-gates/README.md) | Correctness gates with real acceptance |
| [`model-intake`](model-intake/README.md) | Model intake: characterize a new model before tuning (dtype inventory, KV cell, compute budget, feature switches, silent defaults) |
| [`node-preflight`](node-preflight/README.md) | Node preflight and health |
| [`misc`](misc/README.md) | Miscellaneous diagnostics and instrumentation from the PD handbook |

## KernelForge and workset evidence

| Handoff ID | Evidence |
| --- | --- |
| [`aiter-gemm-retune`](aiter-gemm-retune/README.md) | Retune untuned GEMM shapes harvested from the live log |
| [`dsv41-c320-aklr-integration`](dsv41-c320-aklr-integration/README.md) | DeepSeek-V4.1-Flash C320 AKLR contribution and dispatch |
| [`dsv41-c320-workset-parity`](dsv41-c320-workset-parity/README.md) | DeepSeek-V4.1-Flash C320 graph-bucket parity |
| [`dsv41-decode-kf-campaign`](dsv41-decode-kf-campaign/README.md) | dsv41-decode-kf-campaign: DSv4.1-Flash decode KernelForge rounds 1-3, overlay integration, c320 AgentX e2e on the nightly and AKLR 0.5.23 images, AKLR submission (MI355X) |
| [`dsv41-decode-worksets-kfcap`](dsv41-decode-worksets-kfcap/README.md) | DSv4.1-Flash decode operator worksets (5 ops, real-routing / real-indexer capture kfcap_v3121), SGLang 1.0 nightly PD D engine, MI355X |
| [`dsv41-gemm-retune-nightly`](dsv41-gemm-retune-nightly/README.md) | DSv4.1-Flash PD decode GEMM retune on SGLang 1.0 nightly (aiter Triton MXFP8 W32X32 tiles, MI355X): no step gain, REJECTED |
| [`gemm-retune-decode`](gemm-retune-decode/README.md) | Decode GEMM retune from live-log fallbacks (aiter BF16 a16w16): csv #1 75 shapes +0.9 %, csv #2 49 FP8-draft shapes neutral |
| [`gemm-retune-prefill-bucketed`](gemm-retune-prefill-bucketed/README.md) | Prefill GEMM retune by padded-M buckets: 3,523 untuned exact-M shapes -> 38 gl=1 tuner rows (GLM-5.2, plan, not run) |
| [`kf-campaign-dcp-indexer`](kf-campaign-dcp-indexer/README.md) | KF campaign: DCP4 split indexer (owned-page logits + local top-2048 + all_gather merge) — 2.39x synthetic, slower in-model |
| [`kf-campaign-dcp-sparse`](kf-campaign-dcp-sparse/README.md) | KF campaign: DCP4 decode sparse MLA (Triton split-K over owned slots + LSE, 64 all-gathered heads) |
| [`kf-campaign-fused-indexer`](kf-campaign-fused-indexer/README.md) | KF campaign: gfx950 fused decode DSA indexer (rows <= 48) - exact 1.33-1.40x operator, no end-to-end gain |
| [`kf-campaign-indexer`](kf-campaign-indexer/README.md) | KF campaign: DSA indexer logits + top-2048 (gluon paged-MQA logits + sgl-kernel top-k, MTP verify rows) |
| [`kf-campaign-moe-mxfp4`](kf-campaign-moe-mxfp4/README.md) | KernelForge campaign: GLM-5.2 MXFP4 routed MoE (a4w4, EP1 decode), with the roofline directive |
| [`kf-campaign-sparse-mla`](kf-campaign-sparse-mla/README.md) | KF campaign: decode sparse MLA (Triton `triton_sparse_mla_fwd`, 64-head fp8, MTP verify rows) |
| [`workset-glm52-decode`](workset-glm52-decode/README.md) | GLM-5.2 decode operator workset (phase 2): profile -> distribution-weighted operator workset |
