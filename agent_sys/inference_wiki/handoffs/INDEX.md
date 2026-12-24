# Canonical handoffs by model

Generated from the canonical Handoff pages by `utils/route.py build-index`.

## deepseek-v3-2

1 recorded handoffs.

| Handoff ID | Evidence | Purpose |
| --- | --- | --- |
| [`dsa-padded-row-mtp-gate`](deepseek-v3-2/dsa-padded-row-mtp-gate/README.md) | DSA padded-row correction under DP MTP | inprocess |

## deepseek-v4-1-flash

28 recorded handoffs.

| Handoff ID | Evidence | Purpose |
| --- | --- | --- |
| [`dsv41-c320-aklr-integration`](deepseek-v4-1-flash/dsv41-c320-aklr-integration/README.md) | DeepSeek-V4.1 Flash C320 AKLR qualified operator workloads | kernel-forge |
| [`dsv41-c320-baseline`](deepseek-v4-1-flash/dsv41-c320-baseline/README.md) | DeepSeek-V4.1-Flash SGLang PD AgentX C320 baseline | e2e |
| [`dsv41-c320-load-shapes`](deepseek-v4-1-flash/dsv41-c320-load-shapes/README.md) | DeepSeek-V4.1-Flash C320 load and workset shapes | analysis |
| [`dsv41-c320-workset-parity`](deepseek-v4-1-flash/dsv41-c320-workset-parity/README.md) | DeepSeek-V4.1 Flash C320 qualified workset parity | kernel-forge |
| [`dsv41-calibprof-c320-decode`](deepseek-v4-1-flash/dsv41-calibprof-c320-decode/README.md) | DeepSeek-V4.1 Flash C320 calibrated served GPU profile | analysis |
| [`dsv41-decode-bench-tool-nightly`](deepseek-v4-1-flash/dsv41-decode-bench-tool-nightly/README.md) | DeepSeek-V4.1 Flash full speculative decode benchmark tools | inprocess |
| [`dsv41-decode-kf-campaign`](deepseek-v4-1-flash/dsv41-decode-kf-campaign/README.md) | DeepSeek-V4.1 decode validated KernelForge operator improvements | kernel-forge |
| [`dsv41-decode-worksets-kfcap`](deepseek-v4-1-flash/dsv41-decode-worksets-kfcap/README.md) | DeepSeek-V4.1 actual decode workset input capture | kernel-forge |
| [`dsv41-fake-input-decode`](deepseek-v4-1-flash/dsv41-fake-input-decode/README.md) | DeepSeek-V4.1 Flash fake-input native decode | inprocess |
| [`dsv41-infera-router-session-affinity-bringup`](deepseek-v4-1-flash/dsv41-infera-router-session-affinity-bringup/README.md) | DeepSeek-V4.1 Infera router session-affinity bring-up | e2e |
| [`dsv41-inproc-tools-vllm`](deepseek-v4-1-flash/dsv41-inproc-tools-vllm/README.md) | DeepSeek-V4.1 Flash vLLM speculative in-process benchmark | inprocess |
| [`dsv41-sglang-early-allocation-queue-residence`](deepseek-v4-1-flash/dsv41-sglang-early-allocation-queue-residence/README.md) | DeepSeek-V4.1 early-allocation DI queue residence measurements | analysis |
| [`dsv41-sglang-p16d8-official-deployment`](deepseek-v4-1-flash/dsv41-sglang-p16d8-official-deployment/README.md) | DeepSeek-V4.1 SGLang P16D8 measured deployment point | e2e |
| [`dsv41-sglang-p3-fp8-sparse-prefill`](deepseek-v4-1-flash/dsv41-sglang-p3-fp8-sparse-prefill/README.md) | DeepSeek-V4.1 SGLang P3 FP8 sparse prefill | kernel-forge |
| [`dsv41-sglang-p4-vllm-sparse-prefill`](deepseek-v4-1-flash/dsv41-sglang-p4-vllm-sparse-prefill/README.md) | DeepSeek-V4.1 SGLang P4 sparse-MLA port from vLLM | kernel-forge |
| [`dsv41-sglang-scratch-and-host-eviction-diagnosis`](deepseek-v4-1-flash/dsv41-sglang-scratch-and-host-eviction-diagnosis/README.md) | DeepSeek-V4.1 SGLang scratch and host-memory eviction diagnosis | analysis |
| [`dsv41-sglang-uniform-e4m3-kv`](deepseek-v4-1-flash/dsv41-sglang-uniform-e4m3-kv/README.md) | DeepSeek-V4.1 SGLang in-place uniform E4M3 decode KV | inprocess |
| [`dsv41-sglang-vllm-aligned-moe-engagement`](deepseek-v4-1-flash/dsv41-sglang-vllm-aligned-moe-engagement/README.md) | DeepSeek-V4.1 SGLang vLLM-aligned MoE engagement check | analysis |
| [`dsv41-sparse-mla-exact64-reintegration`](deepseek-v4-1-flash/dsv41-sparse-mla-exact64-reintegration/README.md) | DeepSeek-V4.1 corrected sparse MLA MX_QK production-pool integration | kernel-forge |
| [`dsv41-vllm-decode-combine-overlap`](deepseek-v4-1-flash/dsv41-vllm-decode-combine-overlap/README.md) | DeepSeek-V4.1 vLLM decode GEMM2 and FP8 combine overlap | e2e |
| [`dsv41-vllm-fp8-combine-collective`](deepseek-v4-1-flash/dsv41-vllm-fp8-combine-collective/README.md) | DeepSeek-V4.1 vLLM native FP8 combine collective qualification | inprocess |
| [`dsv41-vllm-host-vmm-functional-check`](deepseek-v4-1-flash/dsv41-vllm-host-vmm-functional-check/README.md) | DeepSeek-V4.1 vLLM HIP VMM host memory functional regression | auxiliary |
| [`dsv41-vllm-indexer-sparse-mla-ab3`](deepseek-v4-1-flash/dsv41-vllm-indexer-sparse-mla-ab3/README.md) | DeepSeek-V4.1 vLLM indexer and sparse MLA overlay A/B3 | kernel-forge |
| [`dsv41-vllm-mxfp4-target-dispatch`](deepseek-v4-1-flash/dsv41-vllm-mxfp4-target-dispatch/README.md) | DeepSeek-V4.1 vLLM MXFP4 dispatch: #72388 on #71277, a4w4 on target and DSpark draft MoE, #72389 not applied | e2e |
| [`dsv41-vllm-prefill-split-moe-overlap`](deepseek-v4-1-flash/dsv41-vllm-prefill-split-moe-overlap/README.md) | DeepSeek-V4.1 vLLM prefill split AG/RS expert overlap | inprocess |
| [`dsv41-vllm-spf-ordering-connector-lookahead`](deepseek-v4-1-flash/dsv41-vllm-spf-ordering-connector-lookahead/README.md) | DeepSeek-V4.1 vLLM shortest-prefill Ordering and connector lookahead | e2e |
| [`dsv41-vllm-u16-recipe`](deepseek-v4-1-flash/dsv41-vllm-u16-recipe/README.md) | DeepSeek-V4.1 vLLM 1P1D u16 repeated deployment recipe | e2e |
| [`pdx-router-prefill-affinity`](deepseek-v4-1-flash/pdx-router-prefill-affinity/README.md) | DeepSeek-V4.1 prefill affinity with conversation-local routing | e2e |

## deepseek-v4-pro

1 recorded handoffs.

| Handoff ID | Evidence | Purpose |
| --- | --- | --- |
| [`unified-mooncake-runtime-modes`](deepseek-v4-pro/unified-mooncake-runtime-modes/README.md) | Unified Mooncake runtime registration modes stress test | auxiliary |

## glm-5-2

85 recorded handoffs.

| Handoff ID | Evidence | Purpose |
| --- | --- | --- |
| [`acceptance-measurement`](glm-5-2/acceptance-measurement/README.md) | Real vs simulated acceptance; measuring acceptance | e2e, analysis |
| [`allocator-empty-cache`](glm-5-2/allocator-empty-cache/README.md) | Caching-allocator reserve growth and the all-rank empty_cache patch | e2e |
| [`analysis-toolkit`](glm-5-2/analysis-toolkit/README.md) | Per-run analysis toolkit (llsum, bneck, qseries, isl_series, jsonl_score, argdiff, extract_pd_stats) | analysis |
| [`bottleneck-history`](glm-5-2/bottleneck-history/README.md) | How the binding stage moved during the campaign | e2e |
| [`bottleneck-localization`](glm-5-2/bottleneck-localization/README.md) | Locate the binding PD stage (queue states, Little's law) | analysis |
| [`campaign-process`](glm-5-2/campaign-process/README.md) | Campaign process: idea ranking ledger, adversarial research, debug loop, agent teams, pack-up and upstream | e2e, analysis |
| [`capacity-probe-truncation`](glm-5-2/capacity-probe-truncation/README.md) | Causal capacity probe: synthetic expert truncation on one leg + capped control | e2e |
| [`cluster-preemption`](glm-5-2/cluster-preemption/README.md) | Cluster allocation and preemption | e2e, auxiliary |
| [`correctness`](glm-5-2/correctness/README.md) | Correctness under performance tuning | e2e, analysis |
| [`correctness-gates`](glm-5-2/correctness-gates/README.md) | Correctness gates with real acceptance | auxiliary |
| [`cross-rank-fix`](glm-5-2/cross-rank-fix/README.md) | Validated receiver and rail mapping for cross-rank RDMA | e2e, analysis |
| [`custom-ar-garble`](glm-5-2/custom-ar-garble/README.md) | Correct capture-copy-in path for custom all-reduce | e2e |
| [`dcp-on-pd-enablement`](glm-5-2/dcp-on-pd-enablement/README.md) | Porting DCP to a new DSA/MLA model under PD (checklist) | e2e |
| [`dcp-pack-fix`](glm-5-2/dcp-pack-fix/README.md) | DCP pack timing with cached metadata and a no-wait gather stream | e2e |
| [`dcp-step-levers`](glm-5-2/dcp-step-levers/README.md) | DCP decode step levers (custom AR, kv_b BF16 q-rep, split indexer, a2a) | e2e |
| [`decode-bench-tools-overview`](glm-5-2/decode-bench-tools-overview/README.md) | Decode bench / profiling tools: which of the three tool families answers which question (overview) | inprocess |
| [`decode-hicache-mtp-restore`](glm-5-2/decode-hicache-mtp-restore/README.md) | Decode host-tier restoration with native MTP and DSA | e2e |
| [`decode-radix-mtp-gate`](glm-5-2/decode-radix-mtp-gate/README.md) | Decode radix reuse with EAGLE and native accuracy checks | e2e |
| [`decode-step-anatomy`](glm-5-2/decode-step-anatomy/README.md) | Decode step anatomy and operator cost model | e2e |
| [`fake-decode-long-c16-reproduction`](glm-5-2/fake-decode-long-c16-reproduction/README.md) | GLM-5.2 long-context standalone fake decode benchmark | inprocess |
| [`fixlen-cache-workload-control`](glm-5-2/fixlen-cache-workload-control/README.md) | Verified fixed-length workload with controlled actual cache hits | auxiliary |
| [`gap-analysis-vs-reference`](glm-5-2/gap-analysis-vs-reference/README.md) | Reproduce the stronger reference, then gap-analyze stage by stage | analysis |
| [`gemm-retune-decode`](glm-5-2/gemm-retune-decode/README.md) | Historical decode GEMM configuration harvesting and merge procedure | analysis |
| [`glm52-p8d8-gem-kv`](glm-5-2/glm52-p8d8-gem-kv/README.md) | GLM-5.2 P8D8 GEM-backed KV and RDMA accounting | e2e |
| [`hicache`](glm-5-2/hicache/README.md) | Prefill HiCache (host KV tier) | e2e |
| [`hicache-backup-quota-c104`](glm-5-2/hicache-backup-quota-c104/README.md) | Qualified write-back copy quota in the historical PP4/DPA4 C104 stack | e2e |
| [`image-provenance`](glm-5-2/image-provenance/README.md) | Image provenance: in-image commits, not tags | e2e, auxiliary |
| [`index-share-maf`](glm-5-2/index-share-maf/README.md) | Verified idle-rank index-share metadata repair | e2e |
| [`jit-cache-warmup`](glm-5-2/jit-cache-warmup/README.md) | JIT caches, graph capture time and warm-up hangs | e2e |
| [`kernel-profiling-overview`](glm-5-2/kernel-profiling-overview/README.md) | Kernel profiling overview: where to profile (bench vs live), graph-mode attribution via an eager twin, per-phase split, communication share, and what each ROCm profiler can see — decision guide and index | analysis |
| [`kernels`](glm-5-2/kernels/README.md) | Kernels and kernel configs | e2e |
| [`kf-campaign-dcp-sparse`](glm-5-2/kf-campaign-dcp-sparse/README.md) | GLM-5.2 DCP sparse MLA validated synthetic operator benchmark | kernel-forge |
| [`kf-campaign-fused-indexer`](glm-5-2/kf-campaign-fused-indexer/README.md) | GLM-5.2 fused indexer validated operator benchmark | kernel-forge |
| [`kf-campaign-indexer`](glm-5-2/kf-campaign-indexer/README.md) | KF campaign: DSA indexer logits + top-2048 (gluon paged-MQA logits + sgl-kernel top-k, MTP verify rows) | kernel-forge |
| [`kf-campaign-moe-mxfp4`](glm-5-2/kf-campaign-moe-mxfp4/README.md) | KernelForge campaign: GLM-5.2 MXFP4 routed MoE (a4w4, EP1 decode), with the roofline directive | kernel-forge |
| [`kf-campaign-sparse-mla`](glm-5-2/kf-campaign-sparse-mla/README.md) | KF campaign: decode sparse MLA (Triton `triton_sparse_mla_fwd`, 64-head fp8, MTP verify rows) | kernel-forge |
| [`kf-decode-overlay`](glm-5-2/kf-decode-overlay/README.md) | GLM-5.2 decode kernel overlay installation and engagement checks | analysis |
| [`kf-overlay-integration`](glm-5-2/kf-overlay-integration/README.md) | GLM-5.2 KernelForge integration overview | analysis |
| [`kv-transfer`](glm-5-2/kv-transfer/README.md) | KV transfer (Mooncake over RDMA / HIP IPC) | e2e |
| [`measurement-discipline`](glm-5-2/measurement-discipline/README.md) | Measurement discipline: is a delta real? | e2e |
| [`methodology`](glm-5-2/methodology/README.md) | Methodology: tuning flow, measurement discipline, bottleneck localization | e2e, analysis |
| [`misc`](glm-5-2/misc/README.md) | Miscellaneous diagnostics and instrumentation | auxiliary |
| [`model-intake`](glm-5-2/model-intake/README.md) | Model intake: characterize a new model before tuning (dtype inventory, KV cell, compute budget, feature switches, silent defaults) | auxiliary |
| [`mooncake-qp-timeout-validation`](glm-5-2/mooncake-qp-timeout-validation/README.md) | Mooncake #4541 QP timeout readback and #4540 destination-local rail validation | auxiliary |
| [`node-preflight`](glm-5-2/node-preflight/README.md) | Node preflight and health | auxiliary |
| [`offloaderv2-capacity-gates`](glm-5-2/offloaderv2-capacity-gates/README.md) | OffloaderV2 measured prefill capacity with native output gates | e2e |
| [`offloaderv2-shuffled-onload`](glm-5-2/offloaderv2-shuffled-onload/README.md) | OffloaderV2 shuffled-weight metadata correctness regression | inprocess |
| [`ops`](glm-5-2/ops/README.md) | Operations: bring-up, images, nodes, hygiene | e2e, auxiliary |
| [`pp-chunk-wait-native-gate`](glm-5-2/pp-chunk-wait-native-gate/README.md) | PP producer-event repair and corrected GLM serving stack | e2e |
| [`prefill-evict-headroom-c104`](glm-5-2/prefill-evict-headroom-c104/README.md) | Historical PP host-eviction headroom comparison | e2e |
| [`prefill-mtp-seed`](glm-5-2/prefill-mtp-seed/README.md) | PD + MTP: the prefill must carry the decode's EAGLE flags (draft KV seed) | e2e |
| [`prefill-pp4-tp1`](glm-5-2/prefill-pp4-tp1/README.md) | PP4 x TP1 prefill instead of TP4/DP4-attention prefill | e2e |
| [`profile-decode-side-prefill-shapes`](glm-5-2/profile-decode-side-prefill-shapes/README.md) | Decode-side "prefill" shapes: operator shapes and hot-op ranking of TARGET_VERIFY / DRAFT_EXTEND_V2 on the PD decode leg (GLM-5.2) | analysis |
| [`profile-e2e-live-server`](glm-5-2/profile-e2e-live-server/README.md) | E2E profiling on the live PD server: torch/kineto windows, stack sampling, node probes, boundary shims, fault tools, and the verify-graph visibility problem | analysis |
| [`profile-ep8-c256-decode`](glm-5-2/profile-ep8-c256-decode/README.md) | Kernel profile: GLM-5.2 decode, TP8 / EP8 / DP-attention, C=256, ISL 70k / OSL 10k (in-process bench) | analysis |
| [`profile-pr51-50-54-c256`](glm-5-2/profile-pr51-50-54-c256/README.md) | Kernel profile: TP8 / EP1 / DP-attention / C=256 decode with three candidate kernel PRs (#51, #50, #54) — backend gate, ceiling, deltas | analysis |
| [`rail-pinning`](glm-5-2/rail-pinning/README.md) | Same-rail NIC pinning on rail-isolated fabrics | e2e, analysis |
| [`root`](glm-5-2/root/README.md) | PD-disaggregated serving diagnosis and workflow reference | e2e, analysis |
| [`router`](glm-5-2/router/README.md) | Router and request placement | e2e |
| [`runtime-patch-delivery`](glm-5-2/runtime-patch-delivery/README.md) | Delivering engine patches: runtime mounts, overlays, kit hooks | e2e, auxiliary |
| [`same-node-colocation`](glm-5-2/same-node-colocation/README.md) | Same-node P and D containers: PID, port and IPC collisions | e2e, auxiliary |
| [`same-node-hip-ipc`](glm-5-2/same-node-hip-ipc/README.md) | Same-node KV over HIP IPC/XGMI and its unexplained slowness | e2e, analysis |
| [`samenode-pid-collision`](glm-5-2/samenode-pid-collision/README.md) | Verified independent process namespace for co-located workers | e2e, auxiliary |
| [`sglang-dense-fp8-capacity`](glm-5-2/sglang-dense-fp8-capacity/README.md) | SGLang target-layer online FP8 capacity comparison | e2e |
| [`sglang-sparse-mla-rebase`](glm-5-2/sglang-sparse-mla-rebase/README.md) | Sparse MLA upstream rebase operator validation | kernel-forge |
| [`shell-harness-traps`](glm-5-2/shell-harness-traps/README.md) | Shell and harness traps | e2e |
| [`sim-acceptance-waiver`](glm-5-2/sim-acceptance-waiver/README.md) | Simulated acceptance waives correctness | e2e |
| [`sparse-mla-large-pool-split`](glm-5-2/sparse-mla-large-pool-split/README.md) | Exact split-buffer sparse MLA operator measurement | inprocess |
| [`storage-host-limits`](glm-5-2/storage-host-limits/README.md) | Disks, quotas and login-host limits | e2e, auxiliary |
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
| [`tuning-flow`](glm-5-2/tuning-flow/README.md) | PD-AgentX tuning flow for a new model | e2e, analysis |
| [`version-migration`](glm-5-2/version-migration/README.md) | Engine version migration: relax, then step back | e2e |
| [`vllm-p4d4-c152-reproduction`](glm-5-2/vllm-p4d4-c152-reproduction/README.md) | vLLM P4D4 C152 repeated deployment reproduction | e2e |
| [`warm-stack-protocol`](glm-5-2/warm-stack-protocol/README.md) | Fresh vs warm stack protocol (A1 fresh, flush, A2 scored) | e2e |
| [`workload-concurrency`](glm-5-2/workload-concurrency/README.md) | Workload and concurrency (closed-loop AgentX) | e2e, analysis |
| [`workset-glm52-decode`](glm-5-2/workset-glm52-decode/README.md) | GLM-5.2 decode operator workset (phase 2): profile -> distribution-weighted operator workset | kernel-forge |

## kimi-k3

5 recorded handoffs.

| Handoff ID | Evidence | Purpose |
| --- | --- | --- |
| [`kimi-k3-cache-metric-accounting`](kimi-k3/kimi-k3-cache-metric-accounting/README.md) | Worker-only cache hit metric discrepancy | analysis |
| [`kimi-k3-hicache-kernel-restore`](kimi-k3/kimi-k3-hicache-kernel-restore/README.md) | Kimi-K3 kernel/page-first host-cache restore measurement | inprocess |
| [`kimi-k3-replayssm-capacity`](kimi-k3/kimi-k3-replayssm-capacity/README.md) | Kimi-K3 ReplaySSM and state-pool capacity bundle | e2e |
| [`kimi-k3-scratch-reclaim`](kimi-k3/kimi-k3-scratch-reclaim/README.md) | Kimi-K3 scratch policy completed constrained load window | auxiliary |
| [`kimi-k3-tp8-dcp8-bringup`](kimi-k3/kimi-k3-tp8-dcp8-bringup/README.md) | Kimi-K3 native TP8/DCP8/DSpark deployment | e2e |

## kimi-k3-1-pro

1 recorded handoffs.

| Handoff ID | Evidence | Purpose |
| --- | --- | --- |
| [`kimi-k3-1-pro-hicache-host-budget`](kimi-k3-1-pro/kimi-k3-1-pro-hicache-host-budget/README.md) | Kimi-K3.1 host-state allocation bring-up | auxiliary |

## muse-spark-open

21 recorded handoffs.

| Handoff ID | Evidence | Purpose |
| --- | --- | --- |
| [`muse-calibprof-tp4-c40-v180p1`](muse-spark-open/muse-calibprof-tp4-c40-v180p1/README.md) | Muse TP4 C40 calibrated live VERIFY profiling window | analysis |
| [`muse-calibprof-tp4-c40-v180p3-capture`](muse-spark-open/muse-calibprof-tp4-c40-v180p3-capture/README.md) | Muse TP4 C40 calibrated capture-to-replay attribution | analysis |
| [`muse-compact-a4-weight-sweep`](muse-spark-open/muse-compact-a4-weight-sweep/README.md) | Muse compact-A4 MoE grouped expert weight sweep | kernel-forge |
| [`muse-dflash-draft-split-kv`](muse-spark-open/muse-dflash-draft-split-kv/README.md) | Muse DFlash draft attention split-KV kernel at larger batch sizes | kernel-forge |
| [`muse-ep4-expert-placement`](muse-spark-open/muse-ep4-expert-placement/README.md) | Muse static EP4 expert permutation reduces measured peer wait | inprocess |
| [`muse-gemm-verify-shape-table`](muse-spark-open/muse-gemm-verify-shape-table/README.md) | Muse BF16 VERIFY GEMM live-shape tuned table | kernel-forge |
| [`muse-hicache-contiguous-transfer`](muse-spark-open/muse-hicache-contiguous-transfer/README.md) | Muse contiguous HiCache host/device transfers | inprocess |
| [`muse-length-aware-verify-worklist`](muse-spark-open/muse-length-aware-verify-worklist/README.md) | Muse VERIFY full attention device-planned equal-split worklist | kernel-forge |
| [`muse-radix-offset-insert`](muse-spark-open/muse-radix-offset-insert/README.md) | Muse host radix cache insert walk with key offsets | inprocess |
| [`muse-speculative-fused-topk`](muse-spark-open/muse-speculative-fused-topk/README.md) | Muse exact sparse fused top-k for speculative VERIFY | kernel-forge |
| [`muse-swa-verify-equal-split`](muse-spark-open/muse-swa-verify-equal-split/README.md) | Muse SWA VERIFY persistent equal-split kernel | kernel-forge |
| [`muse-tp4-decode-step-anatomy`](muse-spark-open/muse-tp4-decode-step-anatomy/README.md) | Muse TP4/EP4 C40 decode step diagnostic | analysis |
| [`muse-tp4-scratch-crash`](muse-spark-open/muse-tp4-scratch-crash/README.md) | Muse TP4 scratch allocation runtime stability fix | auxiliary |
| [`muse-vllm-exthost-part2-prval`](muse-spark-open/muse-vllm-exthost-part2-prval/README.md) | Muse vLLM skip unused all-SWA chunked-context metadata | e2e |
| [`muse-web-report`](muse-spark-open/muse-web-report/README.md) | Muse Spark AgentX Web report | auxiliary |
| [`pdx-case-muse-agentx-vllm`](muse-spark-open/pdx-case-muse-agentx-vllm/README.md) | Muse vLLM CPU host tier at C58 | e2e |
| [`pdx-muse-tp4-c58-operating-point`](muse-spark-open/pdx-muse-tp4-c58-operating-point/README.md) | Muse TP4 C56 static EP4 matched comparison | e2e |
| [`pdx-muse-tp4-c58-public-sweep`](muse-spark-open/pdx-muse-tp4-c58-public-sweep/README.md) | Muse accepted public C58 recipe bundle | e2e |
| [`pdx-muse-tp8-sdma-baseline`](muse-spark-open/pdx-muse-tp8-sdma-baseline/README.md) | Muse TP8 SDMA setting removes observed VERIFY slow mode | analysis |
| [`pdx-muse-vllm-exact-prefill`](muse-spark-open/pdx-muse-vllm-exact-prefill/README.md) | Muse vLLM exact host metadata optimizations | e2e |
| [`pdx-muse-vllm-host-tier-stalls`](muse-spark-open/pdx-muse-vllm-host-tier-stalls/README.md) | Muse exact host cache LRU index removes compaction cost | inprocess |
