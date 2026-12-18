# Canonical handoffs by model

Generated from the canonical Handoff pages by `utils/route.py build-index`.

## deepseek-v4-1-flash

11 recorded handoffs.

| Handoff ID | Evidence | Purpose |
| --- | --- | --- |
| [`dsv41-c320-aklr-integration`](deepseek-v4-1-flash/dsv41-c320-aklr-integration/README.md) | DeepSeek-V4.1-Flash C320 AKLR contribution and dispatch | kernel-forge |
| [`dsv41-c320-baseline`](deepseek-v4-1-flash/dsv41-c320-baseline/README.md) | DeepSeek-V4.1-Flash SGLang PD AgentX C320 baseline |  |
| [`dsv41-c320-load-shapes`](deepseek-v4-1-flash/dsv41-c320-load-shapes/README.md) | DeepSeek-V4.1-Flash C320 load and workset shapes | analysis |
| [`dsv41-c320-reintegration`](deepseek-v4-1-flash/dsv41-c320-reintegration/README.md) | DeepSeek-V4.1-Flash C320 Forge reintegration and MX_QK guard |  |
| [`dsv41-c320-workset-parity`](deepseek-v4-1-flash/dsv41-c320-workset-parity/README.md) | DeepSeek-V4.1-Flash C320 graph-bucket parity | kernel-forge |
| [`dsv41-calibprof-c320-decode`](deepseek-v4-1-flash/dsv41-calibprof-c320-decode/README.md) | dsv41-calibprof-c320-decode: calibrated rocprofiler window of the DeepSeek-V4.1-Flash SGLang 1.0 PD D engine at AgentX c320 (MI355X) | analysis |
| [`dsv41-decode-bench-tool-nightly`](deepseek-v4-1-flash/dsv41-decode-bench-tool-nightly/README.md) | DSv4.1-Flash decode bench tools (tool3 whole-step, tool2 per-op) ported to SGLang 1.0 nightly 5d521f0d2a, MI355X | inprocess |
| [`dsv41-decode-kf-campaign`](deepseek-v4-1-flash/dsv41-decode-kf-campaign/README.md) | dsv41-decode-kf-campaign: DSv4.1-Flash decode KernelForge rounds 1-3, overlay integration, c320 AgentX e2e on the nightly and AKLR 0.5.23 images, AKLR submission (MI355X) | kernel-forge |
| [`dsv41-decode-worksets-kfcap`](deepseek-v4-1-flash/dsv41-decode-worksets-kfcap/README.md) | DSv4.1-Flash decode operator worksets (5 ops, real-routing / real-indexer capture kfcap_v3121), SGLang 1.0 nightly PD D engine, MI355X | kernel-forge |
| [`dsv41-gemm-retune-nightly`](deepseek-v4-1-flash/dsv41-gemm-retune-nightly/README.md) | DSv4.1-Flash PD decode GEMM retune on SGLang 1.0 nightly (aiter Triton MXFP8 W32X32 tiles, MI355X): no step gain, REJECTED | kernel-forge |
| [`pdx-router-prefill-affinity`](deepseek-v4-1-flash/pdx-router-prefill-affinity/README.md) | Prefill affinity and router metadata eviction |  |

## glm-5-2

110 recorded handoffs.

| Handoff ID | Evidence | Purpose |
| --- | --- | --- |
| [`acceptance-measurement`](glm-5-2/acceptance-measurement/README.md) | Real vs simulated acceptance; measuring acceptance | analysis |
| [`aiter-gemm-retune`](glm-5-2/aiter-gemm-retune/README.md) | Retune untuned GEMM shapes harvested from the live log | kernel-forge |
| [`allocator-empty-cache`](glm-5-2/allocator-empty-cache/README.md) | Caching-allocator reserve growth and the all-rank empty_cache patch |  |
| [`analysis-toolkit`](glm-5-2/analysis-toolkit/README.md) | Per-run analysis toolkit (llsum, bneck, qseries, isl_series, jsonl_score, argdiff, extract_pd_stats) | analysis |
| [`best-stack-garble`](glm-5-2/best-stack-garble/README.md) | Case: the 48k stack garbles under real acceptance |  |
| [`bottleneck-history`](glm-5-2/bottleneck-history/README.md) | How the binding stage moved during the campaign |  |
| [`bottleneck-localization`](glm-5-2/bottleneck-localization/README.md) | Locate the binding PD stage (queue states, Little's law) | analysis |
| [`campaign-process`](glm-5-2/campaign-process/README.md) | Campaign process: idea ranking ledger, adversarial research, debug loop, agent teams, pack-up and upstream | analysis |
| [`capacity-probe-truncation`](glm-5-2/capacity-probe-truncation/README.md) | Causal capacity probe: synthetic expert truncation on one leg + capped control |  |
| [`case-best-stack-llr37`](glm-5-2/case-best-stack-llr37/README.md) | Best stack llr37 (48,204 mean of 3 at C104) and its composition |  |
| [`case-crossnode-g3x1`](glm-5-2/case-crossnode-g3x1/README.md) | Phase 3 (10-19..10-22): transfer instrumentation, index_share MAF fix, cross-node g3x1 25.5k |  |
| [`case-dcp-decode-leg`](glm-5-2/case-dcp-decode-leg/README.md) | Phase 4 (10-21..10-23): DCP4 decode leg, transfer fixes, PP4 prefill, verdict DPA4 |  |
| [`case-llrepro-48k`](glm-5-2/case-llrepro-48k/README.md) | Phase 5 (10-23..10-28): reproduce the 4+4 kit, stack one variable at a time to 48.2k |  |
| [`case-teammate-campaigns`](glm-5-2/case-teammate-campaigns/README.md) | Parallel teammate campaigns (09-21..10-28, second-hand) | analysis |
| [`case-v0519-start`](glm-5-2/case-v0519-start/README.md) | Phase 1 (09-18..09-23): v0.5.19 starting point, garble root cause, first sweeps |  |
| [`case-v0521-samenode`](glm-5-2/case-v0521-samenode/README.md) | Phase 2 (10-09..10-19): v0.5.21 same-node capacity push to 23.8k |  |
| [`cluster-preemption`](glm-5-2/cluster-preemption/README.md) | Cluster allocation and preemption | auxiliary |
| [`concurrency-sweep`](glm-5-2/concurrency-sweep/README.md) | Concurrency sweep; re-sweep after every stack change |  |
| [`context-resend-decode-radix`](glm-5-2/context-resend-decode-radix/README.md) | Whole-context re-send each turn; decode radix / prefix reuse |  |
| [`correctness`](glm-5-2/correctness/README.md) | Correctness under performance tuning | analysis |
| [`correctness-gates`](glm-5-2/correctness-gates/README.md) | Correctness gates with real acceptance | auxiliary |
| [`cross-rank-fix`](glm-5-2/cross-rank-fix/README.md) | Cross-rank transfer failures: dest-local rail, dest-pinned HCA, MC_IB_TIMEOUT=18 | analysis |
| [`custom-ar-garble`](glm-5-2/custom-ar-garble/README.md) | Case: decode custom all-reduce garbles the MTP path |  |
| [`dcp-on-pd-enablement`](glm-5-2/dcp-on-pd-enablement/README.md) | Porting DCP to a new DSA/MLA model under PD (checklist) |  |
| [`dcp-pack-fix`](glm-5-2/dcp-pack-fix/README.md) | DCP pack fix: cached device metadata + priority stream (+23.8 %) |  |
| [`dcp-step-levers`](glm-5-2/dcp-step-levers/README.md) | DCP decode step levers (custom AR, kv_b BF16 q-rep, split indexer, a2a) |  |
| [`decode`](glm-5-2/decode/README.md) | Decode leg |  |
| [`decode-admission-policy`](glm-5-2/decode-admission-policy/README.md) | Decode admission / allocation policy (runshare cap, prefill_complete) — rejected |  |
| [`decode-bench-tools-overview`](glm-5-2/decode-bench-tools-overview/README.md) | Decode bench / profiling tools: which of the three tool families answers which question (overview) | inprocess |
| [`decode-dpa-vs-dcp`](glm-5-2/decode-dpa-vs-dcp/README.md) | Decode layout: DP-attention (DPA4) vs decode context parallel (DCP4) |  |
| [`decode-kv-capacity`](glm-5-2/decode-kv-capacity/README.md) | Decode KV capacity: sizing and what binds it |  |
| [`decode-max-running-graph-bs`](glm-5-2/decode-max-running-graph-bs/README.md) | Decode max-running and CUDA-graph capture set |  |
| [`decode-mem-fraction`](glm-5-2/decode-mem-fraction/README.md) | Decode --mem-fraction-static |  |
| [`decode-step-anatomy`](glm-5-2/decode-step-anatomy/README.md) | Decode step anatomy and operator cost model |  |
| [`deployment-shape`](glm-5-2/deployment-shape/README.md) | Deployment shape and topology |  |
| [`gap-analysis-vs-reference`](glm-5-2/gap-analysis-vs-reference/README.md) | Reproduce the stronger reference, then gap-analyze stage by stage | analysis |
| [`gemm-retune-decode`](glm-5-2/gemm-retune-decode/README.md) | Decode GEMM retune from live-log fallbacks (aiter BF16 a16w16): csv #1 75 shapes +0.9 %, csv #2 49 FP8-draft shapes neutral | kernel-forge |
| [`gemm-retune-prefill-bucketed`](glm-5-2/gemm-retune-prefill-bucketed/README.md) | Prefill GEMM retune by padded-M buckets: 3,523 untuned exact-M shapes -> 38 gl=1 tuner rows (GLM-5.2, plan, not run) | kernel-forge |
| [`glm52-case-study`](glm-5-2/glm52-case-study/README.md) | GLM-5.2 case study: the 20.7k -> 48.2k climb |  |
| [`glm52-dpa-kernel-e2e`](glm-5-2/glm52-dpa-kernel-e2e/README.md) | GLM-5.2 DPA kernel overlay and measured serving comparison |  |
| [`glm52-p8d8-gem-kv`](glm-5-2/glm52-p8d8-gem-kv/README.md) | GLM-5.2 P8D8 GEM-backed KV and RDMA accounting |  |
| [`hicache`](glm-5-2/hicache/README.md) | Prefill HiCache (host KV tier) |  |
| [`hicache-evict-headroom`](glm-5-2/hicache-evict-headroom/README.md) | Eviction headroom (E1) and the write-back fence |  |
| [`image-provenance`](glm-5-2/image-provenance/README.md) | Image provenance: in-image commits, not tags | auxiliary |
| [`index-share-for-mtp`](glm-5-2/index-share-for-mtp/README.md) | index_share_for_mtp_iteration (reuse DSA top-k across draft steps) |  |
| [`index-share-maf`](glm-5-2/index-share-maf/README.md) | Case: index_share decode memory access fault |  |
| [`jit-cache-warmup`](glm-5-2/jit-cache-warmup/README.md) | JIT caches, graph capture time and warm-up hangs |  |
| [`kernel-profiling-overview`](glm-5-2/kernel-profiling-overview/README.md) | Kernel profiling overview: where to profile (bench vs live), graph-mode attribution via an eager twin, per-phase split, communication share, and what each ROCm profiler can see — decision guide and index | analysis |
| [`kernels`](glm-5-2/kernels/README.md) | Kernels and kernel configs |  |
| [`kf-campaign-dcp-indexer`](glm-5-2/kf-campaign-dcp-indexer/README.md) | KF campaign: DCP4 split indexer (owned-page logits + local top-2048 + all_gather merge) — 2.39x synthetic, slower in-model | kernel-forge |
| [`kf-campaign-dcp-sparse`](glm-5-2/kf-campaign-dcp-sparse/README.md) | KF campaign: DCP4 decode sparse MLA (Triton split-K over owned slots + LSE, 64 all-gathered heads) | kernel-forge |
| [`kf-campaign-fused-indexer`](glm-5-2/kf-campaign-fused-indexer/README.md) | KF campaign: gfx950 fused decode DSA indexer (rows <= 48) - exact 1.33-1.40x operator, no end-to-end gain | kernel-forge |
| [`kf-campaign-indexer`](glm-5-2/kf-campaign-indexer/README.md) | KF campaign: DSA indexer logits + top-2048 (gluon paged-MQA logits + sgl-kernel top-k, MTP verify rows) | kernel-forge |
| [`kf-campaign-moe-mxfp4`](glm-5-2/kf-campaign-moe-mxfp4/README.md) | KernelForge campaign: GLM-5.2 MXFP4 routed MoE (a4w4, EP1 decode), with the roofline directive | kernel-forge |
| [`kf-campaign-sparse-mla`](glm-5-2/kf-campaign-sparse-mla/README.md) | KF campaign: decode sparse MLA (Triton `triton_sparse_mla_fwd`, 64-head fp8, MTP verify rows) | kernel-forge |
| [`kf-decode-overlay`](glm-5-2/kf-decode-overlay/README.md) | Custom decode kernel overlay (sparse MLA, indexer logits/top-k, MoE) |  |
| [`kf-overlay-integration`](glm-5-2/kf-overlay-integration/README.md) | KF kernels back into SGLang: the sitecustomize overlay, its e2e A/B results, and an overview of the six GLM-5.2 campaigns |  |
| [`kv-transfer`](glm-5-2/kv-transfer/README.md) | KV transfer (Mooncake over RDMA / HIP IPC) |  |
| [`measurement-discipline`](glm-5-2/measurement-discipline/README.md) | Measurement discipline: is a delta real? |  |
| [`memory`](glm-5-2/memory/README.md) | GPU memory budget and KV capacity |  |
| [`methodology`](glm-5-2/methodology/README.md) | Methodology: tuning flow, measurement discipline, bottleneck localization | analysis |
| [`misc`](glm-5-2/misc/README.md) | Miscellaneous diagnostics and instrumentation | auxiliary |
| [`model-intake`](glm-5-2/model-intake/README.md) | Model intake: characterize a new model before tuning (dtype inventory, KV cell, compute budget, feature switches, silent defaults) | auxiliary |
| [`mtp-depth`](glm-5-2/mtp-depth/README.md) | MTP depth K3 (EAGLE 3/1/4) vs K5 (5/1/6) |  |
| [`node-preflight`](glm-5-2/node-preflight/README.md) | Node preflight and health | auxiliary |
| [`offloaderv2`](glm-5-2/offloaderv2/README.md) | OffloaderV2: stream MoE expert weights from host to buy prefill KV |  |
| [`ops`](glm-5-2/ops/README.md) | Operations: bring-up, images, nodes, hygiene | auxiliary |
| [`pp-comm-overlap`](glm-5-2/pp-comm-overlap/README.md) | SGLANG_PP_COMM_OVERLAP=1 (PP tensor comm on a dedicated stream) |  |
| [`prefill`](glm-5-2/prefill/README.md) | Prefill leg |  |
| [`prefill-complete-policy`](glm-5-2/prefill-complete-policy/README.md) | Late decode allocation: --disaggregation-decode-allocation-policy prefill_complete (rejected) |  |
| [`prefill-kv-capacity`](glm-5-2/prefill-kv-capacity/README.md) | Prefill device KV / prefix-cache capacity as the lever |  |
| [`prefill-mtp-seed`](glm-5-2/prefill-mtp-seed/README.md) | PD + MTP: the prefill must carry the decode's EAGLE flags (draft KV seed) |  |
| [`prefill-pp4-tp1`](glm-5-2/prefill-pp4-tp1/README.md) | PP4 x TP1 prefill instead of TP4/DP4-attention prefill |  |
| [`prefill-spf`](glm-5-2/prefill-spf/README.md) | Shortest-prefill-first schedule policy |  |
| [`profile-decode-side-prefill-shapes`](glm-5-2/profile-decode-side-prefill-shapes/README.md) | Decode-side "prefill" shapes: operator shapes and hot-op ranking of TARGET_VERIFY / DRAFT_EXTEND_V2 on the PD decode leg (GLM-5.2) | analysis |
| [`profile-e2e-live-server`](glm-5-2/profile-e2e-live-server/README.md) | E2E profiling on the live PD server: torch/kineto windows, stack sampling, node probes, boundary shims, fault tools, and the verify-graph visibility problem | analysis |
| [`profile-ep8-c256-decode`](glm-5-2/profile-ep8-c256-decode/README.md) | Kernel profile: GLM-5.2 decode, TP8 / EP8 / DP-attention, C=256, ISL 70k / OSL 10k (in-process bench) | analysis |
| [`profile-pr51-50-54-c256`](glm-5-2/profile-pr51-50-54-c256/README.md) | Kernel profile: TP8 / EP1 / DP-attention / C=256 decode with three candidate kernel PRs (#51, #50, #54) — backend gate, ceiling, deltas | analysis |
| [`rail-pinning`](glm-5-2/rail-pinning/README.md) | Same-rail NIC pinning on rail-isolated fabrics | analysis |
| [`root`](glm-5-2/root/README.md) | PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on MI355X, SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip) | analysis |
| [`router`](glm-5-2/router/README.md) | Router and request placement |  |
| [`router-r2-decode-demand`](glm-5-2/router-r2-decode-demand/README.md) | R2: pick the decode DP rank by in-flight input/KV demand |  |
| [`runtime-patch-delivery`](glm-5-2/runtime-patch-delivery/README.md) | Delivering engine patches: runtime mounts, overlays, kit hooks | auxiliary |
| [`same-node-colocation`](glm-5-2/same-node-colocation/README.md) | Same-node P and D containers: PID, port and IPC collisions | auxiliary |
| [`same-node-hip-ipc`](glm-5-2/same-node-hip-ipc/README.md) | Same-node KV over HIP IPC/XGMI and its unexplained slowness | analysis |
| [`samenode-pid-collision`](glm-5-2/samenode-pid-collision/README.md) | Case: the same-node 'RCCL init race' was a PID-namespace collision (ROCr @hsa<pid> socket, CLR same-PID guard) | auxiliary |
| [`sender-queue-shard`](glm-5-2/sender-queue-shard/README.md) | Sender transfer-queue sharding (one active worker per DP) |  |
| [`shape-4plus4-pp4-dpa4`](glm-5-2/shape-4plus4-pp4-dpa4/README.md) | Best shape: 4+4 PP4xTP1 prefill + TP4/DPA4 EAGLE decode, cross-node |  |
| [`shape-pd-ratio-instances`](glm-5-2/shape-pd-ratio-instances/README.md) | P:D ratio and instance count (1P1D, 2P1D, 3P1D, P:D>1, DEP decode) |  |
| [`shape-same-vs-cross-node`](glm-5-2/shape-same-vs-cross-node/README.md) | Same-node vs cross-node legs: the KV path decides |  |
| [`shell-harness-traps`](glm-5-2/shell-harness-traps/README.md) | Shell and harness traps |  |
| [`sim-acceptance-waiver`](glm-5-2/sim-acceptance-waiver/README.md) | Simulated acceptance waives correctness |  |
| [`sparse-mla-2gib`](glm-5-2/sparse-mla-2gib/README.md) | Triton sparse MLA slow path when the KV pool tensor > 2 GiB |  |
| [`spec-decoding`](glm-5-2/spec-decoding/README.md) | Speculative decoding (EAGLE / NextN MTP) |  |
| [`storage-host-limits`](glm-5-2/storage-host-limits/README.md) | Disks, quotas and login-host limits | auxiliary |
| [`sweep-heterogeneous-isl-batch`](glm-5-2/sweep-heterogeneous-isl-batch/README.md) | Heterogeneous-ISL batches in the in-process decode bench: feature, F1-F4 findings, verification runs (GLM-5.2) | analysis |
| [`sweep-isl-300k-fraction-c64`](glm-5-2/sweep-isl-300k-fraction-c64/README.md) | 300K-ISL fraction sweep at C=64 with the in-process decode bench (GLM-5.2, TP8 / EP1 / DP-attention) | analysis |
| [`sweep-isl-500k-fraction-c48`](glm-5-2/sweep-isl-500k-fraction-c48/README.md) | 500K-ISL fraction sweep at C=48 (TP8 / EP1 / DP-attention) with the in-process decode bench | analysis |
| [`sweep-tp4-ep4-dpa`](glm-5-2/sweep-tp4-ep4-dpa/README.md) | TP4 / EP4 decode sweep, DP attention off vs on, C = 4..24 (in-process decode bench, GLM-5.2) | analysis |
| [`sweep-tp4-highconc-ep`](glm-5-2/sweep-tp4-highconc-ep/README.md) | TP4 / DP-attention high-concurrency decode sweep: EP off (ep1) vs EP on (ep4), C = 64 / 96 / 128 (+ C >= 160 infeasibility) | analysis |
| [`sweep-tp4-noep-dpa`](glm-5-2/sweep-tp4-noep-dpa/README.md) | TP4 / EP1 (no expert parallel) / DP-attention decode sweep, C=4..48, with a same-node EP4 control (GLM-5.2, in-process bench) | analysis |
| [`sweep-tp8-ep8-vs-ep1`](glm-5-2/sweep-tp8-ep8-vs-ep1/README.md) | TP8 DP-attention decode sweep: EP8 vs EP1 at C=48..320, and its link to the C=256 kernel profiles | analysis |
| [`tool-fake-input-decode`](glm-5-2/tool-fake-input-decode/README.md) | Tool 1: fake-input decode through the real SGLang server (fake KV transfer backend + `--fake-prefill` client) | inprocess |
| [`tool-inprocess-step-bench`](glm-5-2/tool-inprocess-step-bench/README.md) | Tool 3: in-process whole-step decode bench (TpModelWorker + EAGLEWorkerV2, synthetic KV, simulated acceptance) | inprocess |
| [`tool-perop-microbench`](glm-5-2/tool-perop-microbench/README.md) | Tool 2: per-operator decode/prefill micro-bench inside SGLang (a teammate's, AKLR repo) — second-hand, code-read only | inprocess |
| [`tuning-flow`](glm-5-2/tuning-flow/README.md) | PD-AgentX tuning flow for a new model (ordered), incl. the objective per phase | analysis |
| [`version-migration`](glm-5-2/version-migration/README.md) | Engine version migration: relax, then step back |  |
| [`warm-stack-protocol`](glm-5-2/warm-stack-protocol/README.md) | Fresh vs warm stack protocol (A1 fresh, flush, A2 scored) |  |
| [`workload-concurrency`](glm-5-2/workload-concurrency/README.md) | Workload and concurrency (closed-loop AgentX) | analysis |
| [`workset-glm52-decode`](glm-5-2/workset-glm52-decode/README.md) | GLM-5.2 decode operator workset (phase 2): profile -> distribution-weighted operator workset | kernel-forge |

## muse-spark-open

17 recorded handoffs.

| Handoff ID | Evidence | Purpose |
| --- | --- | --- |
| [`case-muse-agentx-colocated`](muse-spark-open/case-muse-agentx-colocated/README.md) | Muse Spark AgentX, aggregated SGLang campaign on MI355X |  |
| [`muse-calibprof-tp4-c40-v180p1`](muse-spark-open/muse-calibprof-tp4-c40-v180p1/README.md) | Muse TP4 C40 calibrated live VERIFY profiling window | analysis |
| [`muse-ep4-expert-placement`](muse-spark-open/muse-ep4-expert-placement/README.md) | Static per-layer EP4 expert placement from expert-hit histograms (Muse Spark, TP4/EP4 C40): EP wait 1.39 -> 0.72 ms/step in-server, e2e 51,003.4 vs 50,485.2 (+1.0 %, one run) |  |
| [`muse-fooww-prefix-reuse`](muse-spark-open/muse-fooww-prefix-reuse/README.md) | FOOWW: free out-of-window SWA slots so hybrid-SWA prefix hits survive (+5.4 / +5.8 / +6.3 % same-node, Muse TP4 C40) |  |
| [`muse-tp4-decode-step-anatomy`](muse-spark-open/muse-tp4-decode-step-anatomy/README.md) | Muse Spark TP4/EP4 C40 verify-step anatomy (1106 image): VERIFY 42.6 ms at bs 26, MoE at the HBM ceiling | analysis |
| [`muse-tp4-scratch-crash`](muse-spark-open/muse-tp4-scratch-crash/README.md) | Muse TP4 mid-run abort `HSA_STATUS_ERROR_OUT_OF_RESOURCES` (4/6 runs on one node): scratch allocation at ~0.2 GB free; `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` runs clean |  |
| [`muse-web-report`](muse-spark-open/muse-web-report/README.md) | Muse Spark AgentX Web report | auxiliary |
| [`pdx-case-muse-agentx-vllm`](muse-spark-open/pdx-case-muse-agentx-vllm/README.md) | Muse vLLM transfer and phase milestones |  |
| [`pdx-muse-tp4-c58-operating-point`](muse-spark-open/pdx-muse-tp4-c58-operating-point/README.md) | Muse SGLang cache recovery moves the concurrency knee |  |
| [`pdx-muse-tp4-c58-public-sweep`](muse-spark-open/pdx-muse-tp4-c58-public-sweep/README.md) | Muse public C40 and C58 sweep evidence |  |
| [`pdx-muse-tp4-prefill-pipeline`](muse-spark-open/pdx-muse-tp4-prefill-pipeline/README.md) | Muse SGLang prefill pipeline stalls and separate collapse | analysis |
| [`pdx-muse-tp8-kernel-composition`](muse-spark-open/pdx-muse-tp8-kernel-composition/README.md) | Muse TP8 VERIFY and EXTEND kernel composition across baselines | analysis |
| [`pdx-muse-tp8-kv-topology`](muse-spark-open/pdx-muse-tp8-kv-topology/README.md) | Muse TP8 capacity knee and parallel layout alternatives | analysis |
| [`pdx-muse-tp8-sdma-baseline`](muse-spark-open/pdx-muse-tp8-sdma-baseline/README.md) | Muse TP8 runtime baseline recovery with SDMA | analysis |
| [`pdx-muse-vllm-exact-prefill`](muse-spark-open/pdx-muse-vllm-exact-prefill/README.md) | Muse vLLM prefill batch cap and host metadata |  |
| [`pdx-muse-vllm-host-tier-stalls`](muse-spark-open/pdx-muse-vllm-host-tier-stalls/README.md) | Muse vLLM host-tier stalls, LRU and recompute |  |
| [`pdx-muse-vllm-swa-replay`](muse-spark-open/pdx-muse-vllm-swa-replay/README.md) | Muse vLLM SWA replay and exactness boundary |  |
