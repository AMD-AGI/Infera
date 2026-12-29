# Canonical handoffs by model

Generated from the canonical Handoff pages by `utils/route.py build-index`.

## deepseek-v3-2

1 recorded handoffs.

| Handoff ID | Evidence | Purpose |
| --- | --- | --- |
| [`dsa-padded-row-mtp-gate`](deepseek-v3-2/dsa-padded-row-mtp-gate/README.md) | DSA padded-row correction under DP MTP | inprocess |

## deepseek-v4-1-flash

50 recorded handoffs.

| Handoff ID | Evidence | Purpose |
| --- | --- | --- |
| [`dsv41-c30-frontier-controls`](deepseek-v4-1-flash/dsv41-c30-frontier-controls/README.md) | DeepSeek-V4.1 Flash vLLM c30 control rounds at C896 and C928: serving scores and decode FULL-graph coverage | e2e |
| [`dsv41-c320-aklr-integration`](deepseek-v4-1-flash/dsv41-c320-aklr-integration/README.md) | DeepSeek-V4.1 Flash C320 AKLR qualified operator workloads | kernel-forge |
| [`dsv41-c320-baseline`](deepseek-v4-1-flash/dsv41-c320-baseline/README.md) | DeepSeek-V4.1-Flash SGLang PD AgentX C320 baseline | e2e |
| [`dsv41-c320-load-shapes`](deepseek-v4-1-flash/dsv41-c320-load-shapes/README.md) | DeepSeek-V4.1-Flash C320 load and workset shapes | analysis |
| [`dsv41-c320-workset-parity`](deepseek-v4-1-flash/dsv41-c320-workset-parity/README.md) | DeepSeek-V4.1 Flash C320 qualified workset parity | kernel-forge |
| [`dsv41-calibprof-c320-decode`](deepseek-v4-1-flash/dsv41-calibprof-c320-decode/README.md) | DeepSeek-V4.1 Flash C320 calibrated served GPU profile | analysis |
| [`dsv41-decode-bench-tool-nightly`](deepseek-v4-1-flash/dsv41-decode-bench-tool-nightly/README.md) | DeepSeek-V4.1 Flash full speculative decode benchmark tools | inprocess |
| [`dsv41-decode-kf-campaign`](deepseek-v4-1-flash/dsv41-decode-kf-campaign/README.md) | DeepSeek-V4.1 decode validated KernelForge operator improvements | kernel-forge |
| [`dsv41-decode-worksets-kfcap`](deepseek-v4-1-flash/dsv41-decode-worksets-kfcap/README.md) | DeepSeek-V4.1 actual decode workset input capture | kernel-forge |
| [`dsv41-decode-workspace-e06b`](deepseek-v4-1-flash/dsv41-decode-workspace-e06b/README.md) | DeepSeek-V4.1 Flash vLLM decode workspace cap and usable KV capacity | e2e |
| [`dsv41-engram-cross-leg-capacity`](deepseek-v4-1-flash/dsv41-engram-cross-leg-capacity/README.md) | DeepSeek-V4.1 Flash vLLM Engram tables shared across prefill and decode | e2e |
| [`dsv41-engram-vmm-stall-repro`](deepseek-v4-1-flash/dsv41-engram-vmm-stall-repro/README.md) | DeepSeek-V4.1 Flash vLLM Engram HIP VMM placement and worker stalls | e2e |
| [`dsv41-fake-input-decode`](deepseek-v4-1-flash/dsv41-fake-input-decode/README.md) | DeepSeek-V4.1 Flash fake-input native decode | inprocess |
| [`dsv41-hip-hardware-queue-probe`](deepseek-v4-1-flash/dsv41-hip-hardware-queue-probe/README.md) | DeepSeek-V4.1 Flash HIP stream-to-hardware-queue mapping probe | analysis |
| [`dsv41-host-kv-pool-expansion`](deepseek-v4-1-flash/dsv41-host-kv-pool-expansion/README.md) | DeepSeek-V4.1 Flash vLLM prefill host KV pool size, evictions and recompute | e2e |
| [`dsv41-host-process-thp-suppression`](deepseek-v4-1-flash/dsv41-host-process-thp-suppression/README.md) | DeepSeek-V4.1 Flash vLLM process-local THP suppression with the VMM pool | e2e |
| [`dsv41-infera-router-session-affinity-bringup`](deepseek-v4-1-flash/dsv41-infera-router-session-affinity-bringup/README.md) | DeepSeek-V4.1 Infera router session-affinity bring-up | e2e |
| [`dsv41-inproc-tools-vllm`](deepseek-v4-1-flash/dsv41-inproc-tools-vllm/README.md) | DeepSeek-V4.1 Flash vLLM speculative in-process benchmark | inprocess |
| [`dsv41-k39-f05-serving`](deepseek-v4-1-flash/dsv41-k39-f05-serving/README.md) | DeepSeek-V4.1 Flash vLLM K39 C1152 serving score and native output checks | e2e |
| [`dsv41-k39-trace-step-replay`](deepseek-v4-1-flash/dsv41-k39-trace-step-replay/README.md) | DeepSeek-V4.1 Flash vLLM K39 score, queue and step replay | analysis |
| [`dsv41-moe-aba-comparison-replay`](deepseek-v4-1-flash/dsv41-moe-aba-comparison-replay/README.md) | DeepSeek-V4.1 Flash warmed MoE A/B/A comparison replay | analysis |
| [`dsv41-mtp-k4-k5-controlled`](deepseek-v4-1-flash/dsv41-mtp-k4-k5-controlled/README.md) | DeepSeek-V4.1 Flash vLLM same-node MTP draft length 4 versus 5 | e2e |
| [`dsv41-original-pd-queue-sweep`](deepseek-v4-1-flash/dsv41-original-pd-queue-sweep/README.md) | DeepSeek-V4.1 Flash vLLM PD concurrency sweep with queue and cache accounting | analysis |
| [`dsv41-prefill-a4w4-r1-r4`](deepseek-v4-1-flash/dsv41-prefill-a4w4-r1-r4/README.md) | DeepSeek-V4.1 Flash vLLM prefill A4W4 step time at a matched 128k needle load | e2e |
| [`dsv41-prefill-critical-path-k92`](deepseek-v4-1-flash/dsv41-prefill-critical-path-k92/README.md) | DeepSeek-V4.1 Flash vLLM prefill critical path and exposed communication | analysis |
| [`dsv41-prefill-graph-kv-headroom`](deepseek-v4-1-flash/dsv41-prefill-graph-kv-headroom/README.md) | DeepSeek-V4.1 Flash vLLM prefill KV headroom with graph capture disabled | e2e |
| [`dsv41-prefill-shared-expert-aux`](deepseek-v4-1-flash/dsv41-prefill-shared-expert-aux/README.md) | DeepSeek-V4.1 Flash vLLM prefill shared-expert overlap on an auxiliary stream | e2e |
| [`dsv41-profiling-intercept-disabled-e01`](deepseek-v4-1-flash/dsv41-profiling-intercept-disabled-e01/README.md) | DeepSeek-V4.1 Flash vLLM decode stability with profiler registration disabled | e2e |
| [`dsv41-rccl-message-shape-microbench`](deepseek-v4-1-flash/dsv41-rccl-message-shape-microbench/README.md) | DeepSeek-V4.1 Flash RCCL pair bandwidth at the prefill message shape | analysis |
| [`dsv41-router-backlog-r9b`](deepseek-v4-1-flash/dsv41-router-backlog-r9b/README.md) | DeepSeek-V4.1 Flash vLLM listener backlog and warmup connection resets | e2e |
| [`dsv41-same-config-aa-control`](deepseek-v4-1-flash/dsv41-same-config-aa-control/README.md) | DeepSeek-V4.1 Flash vLLM side-by-side same-config A/A spread | analysis |
| [`dsv41-sglang-early-allocation-queue-residence`](deepseek-v4-1-flash/dsv41-sglang-early-allocation-queue-residence/README.md) | DeepSeek-V4.1 early-allocation DI queue residence measurements | analysis |
| [`dsv41-sglang-p16d8-official-deployment`](deepseek-v4-1-flash/dsv41-sglang-p16d8-official-deployment/README.md) | DeepSeek-V4.1 SGLang P16D8 measured deployment point | e2e |
| [`dsv41-sglang-p3-fp8-sparse-prefill`](deepseek-v4-1-flash/dsv41-sglang-p3-fp8-sparse-prefill/README.md) | DeepSeek-V4.1 SGLang P3 FP8 sparse prefill | kernel-forge |
| [`dsv41-sglang-p4-vllm-sparse-prefill`](deepseek-v4-1-flash/dsv41-sglang-p4-vllm-sparse-prefill/README.md) | DeepSeek-V4.1 SGLang P4 sparse-MLA port from vLLM | kernel-forge |
| [`dsv41-sglang-scratch-and-host-eviction-diagnosis`](deepseek-v4-1-flash/dsv41-sglang-scratch-and-host-eviction-diagnosis/README.md) | DeepSeek-V4.1 SGLang scratch and host-memory eviction diagnosis | analysis |
| [`dsv41-sglang-uniform-e4m3-kv`](deepseek-v4-1-flash/dsv41-sglang-uniform-e4m3-kv/README.md) | DeepSeek-V4.1 SGLang in-place uniform E4M3 decode KV | inprocess |
| [`dsv41-sglang-vllm-aligned-moe-engagement`](deepseek-v4-1-flash/dsv41-sglang-vllm-aligned-moe-engagement/README.md) | DeepSeek-V4.1 SGLang vLLM-aligned MoE engagement check | analysis |
| [`dsv41-sparse-mla-exact64-reintegration`](deepseek-v4-1-flash/dsv41-sparse-mla-exact64-reintegration/README.md) | DeepSeek-V4.1 corrected sparse MLA MX_QK production-pool integration | kernel-forge |
| [`dsv41-spf-lookahead-b020`](deepseek-v4-1-flash/dsv41-spf-lookahead-b020/README.md) | DeepSeek-V4.1 Flash vLLM shortest-prefill-first and connector lookahead at C896 | e2e |
| [`dsv41-uva-vmm-r14`](deepseek-v4-1-flash/dsv41-uva-vmm-r14/README.md) | DeepSeek-V4.1 Flash vLLM worker UVA buffer in HIP VMM and userptr registration | e2e |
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

153 recorded handoffs.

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
| [`glm-sglmain-actual-gpu-span-analysis`](glm-5-2/glm-sglmain-actual-gpu-span-analysis/README.md) | GLM-5.2 SGLang-main GPU active spans and exclusive communication from traces | analysis |
| [`glm-sglmain-compact-kv-c136`](glm-5-2/glm-sglmain-compact-kv-c136/README.md) | GLM-5.2 SGLang-main compact KV gather for prefill sparse MLA at C136 | e2e |
| [`glm-sglmain-fp4-prefill-row-stride`](glm-5-2/glm-sglmain-fp4-prefill-row-stride/README.md) | GLM-5.2 SGLang-main FP4 indexer prefill logits row-stride alignment | e2e |
| [`glm-sglmain-host-pool-cgroup-correctness`](glm-5-2/glm-sglmain-host-pool-cgroup-correctness/README.md) | GLM-5.2 SGLang-main HiCache host pool size under a per-role container memory cap | e2e |
| [`glm-sglmain-target-dense-online-fp8`](glm-5-2/glm-sglmain-target-dense-online-fp8/README.md) | GLM-5.2 SGLang-main target dense-layer online FP8 kernel cost and KV capacity | e2e |
| [`glm-vllm-activation-cap-2048`](glm-5-2/glm-vllm-activation-cap-2048/README.md) | GLM-5.2 vLLM decode batched-token cap 2048 and KV headroom | e2e |
| [`glm-vllm-agrs-full-capture`](glm-5-2/glm-vllm-agrs-full-capture/README.md) | GLM-5.2 vLLM AITER custom all-gather and reduce-scatter in aggregate decode | e2e |
| [`glm-vllm-composed-threshold-topk-deployment`](glm-5-2/glm-vllm-composed-threshold-topk-deployment/README.md) | GLM-5.2 vLLM combined prefill scheduling and sorted top-k deployment | e2e |
| [`glm-vllm-concurrency-sweep-a49`](glm-5-2/glm-vllm-concurrency-sweep-a49/README.md) | GLM-5.2 vLLM concurrency sweep bracketing the C152 operating point | e2e |
| [`glm-vllm-cpu-cache-lru-coalesce`](glm-5-2/glm-vllm-cpu-cache-lru-coalesce/README.md) | GLM-5.2 vLLM CPU KV tier LRU heap and hit-range coalescing | e2e |
| [`glm-vllm-decode-kv-budget-097`](glm-5-2/glm-vllm-decode-kv-budget-097/README.md) | GLM-5.2 vLLM decode GPU memory utilization 0.97 and KV budget | e2e |
| [`glm-vllm-decode-kv-weighted-engine-lb`](glm-5-2/glm-vllm-decode-kv-weighted-engine-lb/README.md) | GLM-5.2 vLLM KV-weighted decode engine rank selection | e2e |
| [`glm-vllm-decode-prefix-cache-preemption`](glm-5-2/glm-vllm-decode-prefix-cache-preemption/README.md) | GLM-5.2 vLLM decode prefix cache reuse after preemption | e2e |
| [`glm-vllm-driver619-gem-registration`](glm-5-2/glm-vllm-driver619-gem-registration/README.md) | GLM-5.2 vLLM GEM versus ordinary GPU memory registration on amdgpu 6.19 | analysis |
| [`glm-vllm-engine-dp-rank-selection`](glm-5-2/glm-vllm-engine-dp-rank-selection/README.md) | GLM-5.2 vLLM engine-side decode DP rank selection versus router selection | e2e |
| [`glm-vllm-ep-shared-expert-row-localization`](glm-5-2/glm-vllm-ep-shared-expert-row-localization/README.md) | GLM-5.2 vLLM EP fused shared-expert row localization | e2e |
| [`glm-vllm-exact-size-host-pinning`](glm-5-2/glm-vllm-exact-size-host-pinning/README.md) | GLM-5.2 vLLM exact-size host pinning for the CPU KV tier | e2e |
| [`glm-vllm-fused-shared-expert-non-ep`](glm-5-2/glm-vllm-fused-shared-expert-non-ep/README.md) | GLM-5.2 vLLM non-EP shared-expert fusion and decode step cost | e2e |
| [`glm-vllm-gate-acceptance-outlier-analysis`](glm-5-2/glm-vllm-gate-acceptance-outlier-analysis/README.md) | GLM-5.2 vLLM acceptance variation across identical quality gates | analysis |
| [`glm-vllm-gem-vmm-device-copy`](glm-5-2/glm-vllm-gem-vmm-device-copy/README.md) | GLM-5.2 vLLM GEM VMM import device identity and copy correctness | analysis |
| [`glm-vllm-gluon-indexer-flattened-rows`](glm-5-2/glm-vllm-gluon-indexer-flattened-rows/README.md) | GLM-5.2 vLLM Gluon flattened-row FP8 indexer in aggregate decode | analysis |
| [`glm-vllm-kfd-eviction-event-diagnosis`](glm-5-2/glm-vllm-kfd-eviction-event-diagnosis/README.md) | GLM-5.2 vLLM prefill stall diagnosis from KFD queue eviction events | analysis |
| [`glm-vllm-mooncake-notify-qp-workaround`](glm-5-2/glm-vllm-mooncake-notify-qp-workaround/README.md) | GLM-5.2 vLLM Mooncake RDMA notifications disabled for P8D8 cross-node startup | analysis |
| [`glm-vllm-mxfp4-dispatch-historical-a7`](glm-5-2/glm-vllm-mxfp4-dispatch-historical-a7/README.md) | GLM-5.2 vLLM MXFP4 quantization before expert dispatch | e2e |
| [`glm-vllm-nonexpert-dense-fp8`](glm-5-2/glm-vllm-nonexpert-dense-fp8/README.md) | GLM-5.2 vLLM target non-expert dense online FP8 with a BF16 draft | e2e |
| [`glm-vllm-prefill-host-tier-capacity`](glm-5-2/glm-vllm-prefill-host-tier-capacity/README.md) | GLM-5.2 vLLM prefill CPU KV tier expansion and recomputation | e2e |
| [`glm-vllm-prefill-long-token-threshold`](glm-5-2/glm-vllm-prefill-long-token-threshold/README.md) | GLM-5.2 vLLM prefill long-request token threshold and queue latency | e2e |
| [`glm-vllm-prefill-smaller-microbatch`](glm-5-2/glm-vllm-prefill-smaller-microbatch/README.md) | GLM-5.2 vLLM smaller prefill batch and PP pipeline residence | e2e |
| [`glm-vllm-rank-queue-little-law`](glm-5-2/glm-vllm-rank-queue-little-law/README.md) | GLM-5.2 vLLM per-role queue and residence closure with Little's law | analysis |
| [`glm-vllm-router-nofile-limit`](glm-5-2/glm-vllm-router-nofile-limit/README.md) | GLM-5.2 vLLM router file-descriptor limit through warmup | e2e |
| [`glm-vllm-router-tokenization-rca`](glm-5-2/glm-vllm-router-tokenization-rca/README.md) | GLM-5.2 vLLM Python router tokenization CPU root-cause analysis | analysis |
| [`glm-vllm-serial-mooncake-admission`](glm-5-2/glm-vllm-serial-mooncake-admission/README.md) | GLM-5.2 vLLM ordered PD dispatch under cache-aware prefill admission | e2e |
| [`glm-vllm-shared-offload-pp-slot-width`](glm-5-2/glm-vllm-shared-offload-pp-slot-width/README.md) | GLM-5.2 vLLM shared offload region slot width across uneven PP stages | e2e |
| [`glm-vllm-sorted-exact-decode-topk`](glm-5-2/glm-vllm-sorted-exact-decode-topk/README.md) | GLM-5.2 vLLM sorted exact Triton decode top-k | analysis |
| [`glm-vllm-sparse-metadata-syncskip`](glm-5-2/glm-vllm-sparse-metadata-syncskip/README.md) | GLM-5.2 vLLM sparse metadata sync skip and decode idle gaps | e2e |
| [`glm-vllm-step-fit-and-rank-balance`](glm-5-2/glm-vllm-step-fit-and-rank-balance/README.md) | GLM-5.2 vLLM decode step-cost fit for request and context rank skew | analysis |
| [`glm-vllm-target-indexer-mxfp4`](glm-5-2/glm-vllm-target-indexer-mxfp4/README.md) | GLM-5.2 vLLM target-only MXFP4 indexer K-cache capacity | e2e |
| [`glm52-aiter-moe-tuning-bucket`](glm-5-2/glm52-aiter-moe-tuning-bucket/README.md) | GLM-5.2 SGLang AITER fused MoE tuning rows for TP8 decode token buckets | inprocess |
| [`glm52-dcp4-runtime-stability-bundle`](glm-5-2/glm52-dcp4-runtime-stability-bundle/README.md) | GLM-5.2 SGLang DCP4 decode runtime stability bundle at C80 | e2e |
| [`glm52-decode-rank-step-fit`](glm-5-2/glm52-decode-rank-step-fit/README.md) | GLM-5.2 SGLang decode step-cost fit to rank request and context load | analysis |
| [`glm52-destination-hca-pinned-matrix`](glm-5-2/glm52-destination-hca-pinned-matrix/README.md) | GLM-5.2 SGLang destination-pinned HCA transport matrix across fan-in patterns | analysis |
| [`glm52-dp-graph-bound-consistency`](glm-5-2/glm52-dp-graph-bound-consistency/README.md) | GLM-5.2 SGLang DP graph-bound synchronization and output correctness | e2e |
| [`glm52-dsa-backend-triton-pd`](glm-5-2/glm52-dsa-backend-triton-pd/README.md) | GLM-5.2 SGLang Triton versus TileLang DSA backend in PD serving | e2e |
| [`glm52-effective-concurrency-alignment`](glm-5-2/glm52-effective-concurrency-alignment/README.md) | GLM-5.2 SGLang effective concurrency audit of nominal C80 runs | analysis |
| [`glm52-gem-pointer-rail-identity`](glm-5-2/glm52-gem-pointer-rail-identity/README.md) | GLM-5.2 SGLang GEM pointer device identity and RDMA rail selection | analysis |
| [`glm52-gem-registration-budget`](glm-5-2/glm52-gem-registration-budget/README.md) | GLM-5.2 SGLang GPU memory charging across GEM, KFD and DMA-BUF registration | analysis |
| [`glm52-hca-rail-conservation-rca`](glm-5-2/glm52-hca-rail-conservation-rca/README.md) | GLM-5.2 SGLang HCA rail conservation root-cause analysis of KV transfer loss | analysis |
| [`glm52-hicache-writeback-quota`](glm-5-2/glm52-hicache-writeback-quota/README.md) | GLM-5.2 SGLang HiCache write-back quota and backup copy cost | analysis |
| [`glm52-indexer-k3-dispatch-grouping`](glm-5-2/glm52-indexer-k3-dispatch-grouping/README.md) | GLM-5.2 SGLang fused indexer row grouping for K3 verify shapes | analysis |
| [`glm52-kernel-cost-roofline-review`](glm-5-2/glm52-kernel-cost-roofline-review/README.md) | GLM-5.2 SGLang decode kernel visibility and roofline cost review | analysis |
| [`glm52-megamoetp-qualified-interactivity`](glm-5-2/glm52-megamoetp-qualified-interactivity/README.md) | GLM-5.2 SGLang MegaMoE TP decode interactivity at C208 | e2e |
| [`glm52-mla-absorb-shape-retune`](glm-5-2/glm52-mla-absorb-shape-retune/README.md) | GLM-5.2 SGLang absorbed MLA BMM retune for small verify shapes | analysis |
| [`glm52-mooncake-libionic-abi`](glm-5-2/glm52-mooncake-libionic-abi/README.md) | GLM-5.2 SGLang Mooncake ionic verbs provider ABI and RDMA activation | analysis |
| [`glm52-mooncake-same-node-rdma-loopback`](glm-5-2/glm52-mooncake-same-node-rdma-loopback/README.md) | GLM-5.2 SGLang same-node KV transfer over RDMA loopback versus HIP | e2e |
| [`glm52-native-quality-error-attribution`](glm-5-2/glm52-native-quality-error-attribution/README.md) | GLM-5.2 SGLang native GSM8K error attribution against stock controls | analysis |
| [`glm52-notification-qp-resource-gate`](glm-5-2/glm52-notification-qp-resource-gate/README.md) | GLM-5.2 SGLang Mooncake notification QP resources at PD startup | analysis |
| [`glm52-p8d4-headroom-and-unpin`](glm-5-2/glm52-p8d4-headroom-and-unpin/README.md) | GLM-5.2 SGLang P8D4 decode KV headroom and prefill-only session pinning | e2e |
| [`glm52-p8d8-gem-kv`](glm-5-2/glm52-p8d8-gem-kv/README.md) | GLM-5.2 P8D8 GEM-backed KV and RDMA accounting | e2e |
| [`glm52-pd-residence-c80-c112-closure`](glm-5-2/glm52-pd-residence-c80-c112-closure/README.md) | GLM-5.2 SGLang PD stage residence closure at C80 and C112 | analysis |
| [`glm52-pp8-c208-reference`](glm-5-2/glm52-pp8-c208-reference/README.md) | GLM-5.2 SGLang PP8 prefill and TP8 decode C208 serving reference | e2e |
| [`glm52-prefill-router-guard-release`](glm-5-2/glm52-prefill-router-guard-release/README.md) | GLM-5.2 SGLang prefill router guard release timing | analysis |
| [`glm52-prefill-session-cache-affinity`](glm-5-2/glm52-prefill-session-cache-affinity/README.md) | GLM-5.2 SGLang prefill session affinity and cache locality | analysis |
| [`glm52-prefill-writeback-fence-diagnosis`](glm-5-2/glm52-prefill-writeback-fence-diagnosis/README.md) | GLM-5.2 SGLang prefill PP idle time and write-back synchronization | analysis |
| [`glm52-ptpc-draft-moe-backport`](glm-5-2/glm52-ptpc-draft-moe-backport/README.md) | GLM-5.2 SGLang PTPC FP8 draft MoE backport and native acceptance | e2e |
| [`glm52-router-decode-token-demand`](glm-5-2/glm52-router-decode-token-demand/README.md) | GLM-5.2 SGLang router decode token-demand balancing | analysis |
| [`glm52-runtime-scratch-reclaim-recovery`](glm-5-2/glm52-runtime-scratch-reclaim-recovery/README.md) | GLM-5.2 SGLang scratch reclaim after warmup out-of-resources aborts | e2e |
| [`glm52-tokenizer-process-saturation-diagnosis`](glm-5-2/glm52-tokenizer-process-saturation-diagnosis/README.md) | GLM-5.2 SGLang tokenizer process CPU saturation diagnosis | analysis |
| [`glm52-topk-v2-stock-path`](glm-5-2/glm52-topk-v2-stock-path/README.md) | GLM-5.2 SGLang native top-k V2 on the corrected aggregated stack | e2e |
| [`glm52-tp8-decode-kv-headroom`](glm-5-2/glm52-tp8-decode-kv-headroom/README.md) | GLM-5.2 SGLang TP8 versus TP4 decode KV capacity per rank | e2e |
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

## qwen-3-8-flash-next

14 recorded handoffs.

| Handoff ID | Evidence | Purpose |
| --- | --- | --- |
| [`pdx-qwen38-ab-readout-protocol`](qwen-3-8-flash-next/pdx-qwen38-ab-readout-protocol/README.md) | Qwen3.8-Flash-Next AgentX FAST A/B readout protocol with noise, two-signal and KFD-eviction controls | analysis |
| [`pdx-qwen38-baseline-sweep`](qwen-3-8-flash-next/pdx-qwen38-baseline-sweep/README.md) | Qwen3.8-Flash-Next admission-cap binding diagnosis at c192 (FAST, admission 128) | analysis |
| [`pdx-qwen38-checkpoint-level3`](qwen-3-8-flash-next/pdx-qwen38-checkpoint-level3/README.md) | Qwen3.8-Flash-Next SGLang hybrid cache checkpoint level 3 against stranded prefix KV on MI455X | e2e |
| [`pdx-qwen38-concurrency-c384`](qwen-3-8-flash-next/pdx-qwen38-concurrency-c384/README.md) | Qwen3.8-Flash-Next on MI455X: SGLang serving binding stage per client-concurrency regime | analysis |
| [`pdx-qwen38-forge-kernels`](qwen-3-8-flash-next/pdx-qwen38-forge-kernels/README.md) | Qwen3.8-Flash-Next KernelForge decode kernels on the SGLang fork head (one MI455X, AgentX FAST) | e2e |
| [`pdx-qwen38-fork-stack-adoption`](qwen-3-8-flash-next/pdx-qwen38-fork-stack-adoption/README.md) | Qwen3.8-Flash-Next SGLang and aiter fork round-3 kernels adopted on one MI455X (AgentX FAST) | e2e |
| [`pdx-qwen38-fp8-qsa-indexer`](qwen-3-8-flash-next/pdx-qwen38-fp8-qsa-indexer/README.md) | Qwen3.8-Flash-Next SGLang FP8 QSA indexer cache on MI455X adds 3.0 % device KV | e2e |
| [`pdx-qwen38-hc-mix-threshold`](qwen-3-8-flash-next/pdx-qwen38-hc-mix-threshold/README.md) | Qwen3.8-Flash-Next SGLang hyper-connection mix threshold 256 for decode rows on MI455X | e2e |
| [`pdx-qwen38-hicache-host-register-chunk`](qwen-3-8-flash-next/pdx-qwen38-hicache-host-register-chunk/README.md) | Qwen3.8-Flash-Next HiCache 450 GB crash at a host-registration chunk boundary and the single-registration setting | e2e |
| [`pdx-qwen38-host-only-mamba-ckpt`](qwen-3-8-flash-next/pdx-qwen38-host-only-mamba-ckpt/README.md) | Qwen3.8-Flash-Next SGLang host-only Mamba radix checkpoints with a ROCm producer fence on MI455X | e2e |
| [`pdx-qwen38-host-pool-split-dram-cap`](qwen-3-8-flash-next/pdx-qwen38-host-pool-split-dram-cap/README.md) | Qwen3.8-Flash-Next on MI455X: per-GPU host-memory budget and the host pool that binds | analysis |
| [`pdx-qwen38-qsa-cut-alignment-fix`](qwen-3-8-flash-next/pdx-qwen38-qsa-cut-alignment-fix/README.md) | Qwen3.8-Flash-Next admission-192 GPU fault and the QSA continuation-cut alignment fix | e2e |
| [`pdx-qwen38-spf-pdi-scheduling`](qwen-3-8-flash-next/pdx-qwen38-spf-pdi-scheduling/README.md) | Qwen3.8-Flash-Next on MI455X: prefill-decode interval 8 against 6 under shortest-prefill-first | e2e |
| [`pdx-qwen38-spf-rank-reuse`](qwen-3-8-flash-next/pdx-qwen38-spf-rank-reuse/README.md) | Qwen3.8-Flash-Next on MI455X: shortest-prefill-first ranking with an in-place prompt match and ranking-match reuse | e2e |
