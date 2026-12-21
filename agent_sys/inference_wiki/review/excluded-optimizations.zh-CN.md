# 未收录优化与实验审阅清单

公开 Wiki 收录经过实际实验验证、具备有效收益并满足相应正确性要求的优化，及其必要对照与已验证的诊断、工具范例。以下清单列出本轮未纳入公开知识的条目和理由。完整原始试验记录保留在原知识库或授权的原实验工作区。

不同审查范围可能引用同一原始试验，编号按审查范围独立编排。清单仅用于 PR 审阅和来源追溯，保留有效条目的适用条件及简要坑点。每次实验的完整运行结果不在此表转载。

部分来源行同时关联已经收录的诊断样例或其他有效测量范围。下表保留该来源行的独立优化主张、未资格化范围或重复点评的排除理由，具体交叉引用见[来源覆盖闭合](llying-source-review.zh-CN.md#草稿来源覆盖闭合)。

| 审查范围 | 条目数 |
| --- | ---: |
| Graph 解法、实战点评与来源条目 | 1646 |
| Handoff 及其原始实验 | 1048 |
| Muse 原始运行补充审查 | 285 |
| llying 后续实验补充审查 | 14 |


## Muse 原始运行核算

| 处置 | 运行次数 |
| --- | ---: |
| 合格正向实验 | 7 |
| 必要对照 | 7 |
| 成功的诊断或辅助运行 | 5 |
| 有效的复现实证 | 2 |
| 不收录的原始运行 | 285 |
| 合计 | 306 |

保留的原始运行身份及公开证据可查阅 [Muse 已采纳运行账本](../graph/source-coverage/muse-accepted-runs.json)。两个通过公开 CI 验收的 sweep 运行及四个额外的 exact vLLM PR 验证运行，来自本次原始 306 条运行清单之外。新增算子、CPU 微基准和成功 profiling 证据按各自实际验证范围整理。

## Graph 解法、实战点评与来源条目

| 编号 | 什么 | 为啥不收录 |
| --- | --- | --- |
| G0001 | experience:aggregated-cache-and-memory-deployment-08 / Compare aggregated write-back and memory bundle | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0002 | experience:aggregated-prefill-coordination-deployment-10 / Compare DP speculative-prefill coordination | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0003 | experience:aggregated-prefill-delayer-deployment-09-cap120 / Tune aggregated prefill delay passes | 增益落入已知波动范围或效果尚未复验，无法认定为有效优化。 |
| G0004 | experience:aggregated-prefill-delayer-deployment-09-cap20 / Tune aggregated prefill delay passes | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0005 | experience:aggregated-prefill-delayer-deployment-11 / Tune aggregated prefill delay passes | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0006 | experience:allocator-configuration-memory-budget-05 / Compare allocator segment and garbage-collection controls | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0007 | experience:compare-pd-and-aggregated-deployment-07 / Compare PD with colocated TP4/DPA4 | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0008 | experience:dcp-custom-allreduce-decode-layout-03 / Evaluate DCP custom all-reduce | 存在已知 custom all-reduce 输出损坏，当前目标路径的适用正确性证据不足。 |
| G0009 | experience:dcp-expert-parallel-width-decode-layout-09 / Compare expert-parallel width under DCP | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0010 | experience:dcp-other-engine-patches-decode-layout-10 / Evaluate transferable DCP improvements from the ATOM recipe | 仅有其他引擎的二手结果，源资料未复现所述可迁移方法。 |
| G0011 | experience:dcp-sparse-mla-kernels-03 / Evaluate DCP split-K sparse MLA overlay | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0012 | experience:dcp-split-indexer-merge-decode-layout-05 / Compare split DCP indexer merge implementations | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0013 | experience:dcp-split-indexer-merge-decode-layout-06 / Compare split DCP indexer merge implementations | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0014 | experience:dcp-split-indexer-merge-kernels-02 / Compare split DCP indexer merge implementations | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0015 | experience:decode-blocking-poll-decode-frontend-04 / Evaluate blocking rather than busy polling in the DP controller | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0016 | experience:decode-custom-allreduce-decode-collectives-01 / Qualify custom all-reduce on the speculative graph path | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0017 | experience:decode-dcp-layout-decode-layout-01 / Compare DCP with DPA decoder layout | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0018 | experience:decode-dcp-layout-decode-layout-11 / Compare DCP with DPA decoder layout | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0019 | experience:decode-detokenizer-workers-decode-frontend-02 / Tune detokenizer worker count | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0020 | experience:decode-device-memory-fraction-memory-budget-01-c104 / Adjust decoder device KV budget within measured safe headroom | 增益落入已知波动范围或效果尚未复验，无法认定为有效优化。 |
| G0021 | experience:decode-device-memory-fraction-memory-budget-01-c96 / Adjust decoder device KV budget within measured safe headroom | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0022 | experience:decode-device-memory-fraction-memory-budget-01-k3 / Adjust decoder device KV budget within measured safe headroom | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0023 | experience:decode-device-memory-fraction-memory-budget-01-kit / Adjust decoder device KV budget within measured safe headroom | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0024 | experience:decode-device-memory-fraction-memory-budget-01-llr17 / Adjust decoder device KV budget within measured safe headroom | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0025 | experience:decode-device-memory-fraction-memory-budget-02-c176 / Adjust decoder device KV budget within measured safe headroom | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0026 | experience:decode-device-memory-fraction-memory-budget-02-c192 / Adjust decoder device KV budget within measured safe headroom | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 |
| G0027 | experience:decode-device-memory-fraction-memory-budget-03 / Adjust decoder device KV budget within measured safe headroom | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0028 | experience:decode-dp-lm-head-decode-collectives-06 / Evaluate data-parallel LM head | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0029 | experience:decode-graph-capture-buckets-decode-graphs-04 / Tune decode capture bucket granularity | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0030 | experience:decode-graph-capture-buckets-decode-graphs-07 / Tune decode capture bucket granularity | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0031 | experience:decode-kv-compression-controls-memory-budget-08 / Evaluate decoder cache tier, precision and allocation controls | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0032 | experience:decode-local-control-broadcast-decode-collectives-07 / Evaluate local DPA control broadcast | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0033 | experience:decode-output-token-reserve-decode-admission-04 / Clip estimated output token reservation | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0034 | experience:decode-prefill-complete-allocation-decode-admission-01 / Evaluate late decode allocation on prefill completion | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0035 | experience:decode-prefill-complete-validation-context-enablers-06 / Validate late-allocation against effective attention DP size | 只有启动记录，缺少所述调度方法的正确有效验证。 |
| G0036 | experience:decode-quickreduce-int4-decode-collectives-04 / Compare QuickReduce INT4 decode backend | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0037 | experience:decode-radix-prefix-reuse-kv-transfer-18 / Evaluate decode radix cache and speculative suffix reuse | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0038 | experience:decode-radix-prefix-reuse-kv-transfer-19 / Evaluate decode radix cache and speculative suffix reuse | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0039 | experience:decode-radix-prefix-reuse-kv-transfer-21 / Compare decode HiCache write-through against the decode radix control, retaining MTP compatibility. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0040 | experience:decode-running-graph-cap-decode-graphs-01 / Adjust decode running cap and compatible graph maximum | 只测到组合结果或捕获覆盖变化，缺少适用正确性门槛和可归因的优化效果。 |
| G0041 | experience:decode-running-graph-cap-decode-graphs-02 / Adjust decode running cap and compatible graph maximum | 只测到组合结果或捕获覆盖变化，缺少适用正确性门槛和可归因的优化效果。 |
| G0042 | experience:decode-running-graph-cap-decode-graphs-03 / Adjust decode running cap and compatible graph maximum | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 |
| G0043 | experience:decode-running-graph-cap-decode-graphs-05 / Adjust decode running cap and compatible graph maximum | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0044 | experience:decode-running-graph-cap-decode-graphs-06-k3 / Adjust decode running cap and compatible graph maximum | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0045 | experience:decode-runshare-inflight-cap-decode-admission-02 / Cap or skip non-running decode KV reservations | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0046 | experience:decode-runshare-inflight-cap-decode-admission-03 / Cap or skip non-running decode KV reservations | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0047 | experience:decode-stream-interval-decode-frontend-03 / Adjust stream response interval | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0048 | experience:decode-stream-interval-t4-10 / Adjust stream response interval | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0049 | experience:decode-tokenizer-workers-decode-frontend-01-teammate / Tune tokenizer worker count | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0050 | experience:decode-tokenizer-workers-decode-frontend-01-tw90 / Tune tokenizer worker count | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0051 | experience:dsa-backend-choice-kernels-10 / Compare Triton, TileLang and aiter DSA backends | 旧引擎或组合比较未提供该有效候选的适用正确性门槛记录。 |
| G0052 | experience:dsa-backend-choice-kernels-11 / Compare Triton, TileLang and aiter DSA backends | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0053 | experience:dsa-fused-indexer-kernels-07 / Compare native or shape-gated fused DSA indexer | 旧引擎或组合比较未提供该有效候选的适用正确性门槛记录。 |
| G0054 | experience:dsa-fused-indexer-kernels-08 / Compare native or shape-gated fused DSA indexer | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0055 | experience:dsa-fused-indexer-kernels-09 / Compare native or shape-gated fused DSA indexer | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0056 | experience:dsa-topk-v2-gate-kernels-04 / Select a qualified TopK V2 path | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0057 | experience:dsv41-aklr-kernel-bundle-dec10-corrected / Qualify AKLR kernel registration bundle on serving image | 对照为已修正的不同内核组合，无法证明该独立方案有效。 |
| G0058 | experience:dsv41-aklr-kernel-bundle-f-30 / Qualify AKLR kernel registration bundle on serving image | 模拟接受长度下的 serving 对照缺少对应独立输出门槛；已验证的算子与 in-process 证据另行保留。 |
| G0059 | experience:dsv41-aklr-kernel-bundle-f-32 / Qualify AKLR kernel registration bundle on serving image | 模拟接受长度下的 serving 对照缺少对应独立输出门槛；已验证的算子与 in-process 证据另行保留。 |
| G0060 | experience:dsv41-aklr-kernel-bundle-f-33 / Qualify AKLR kernel registration bundle on serving image | 模拟接受长度下的 serving 对照缺少对应独立输出门槛；已验证的算子与 in-process 证据另行保留。 |
| G0061 | experience:dsv41-dense-mxfp8-kernel-f-10 / Optimize DeepSeek dense MXFP8 GEMM in the qualified operator workset | 该轮独立算子速度比未达到来源定义的噪声阈值，或缺少明确超出噪声波动的证据；不作为有效独立算子优化收录。 |
| G0062 | experience:dsv41-dense-mxfp8-kernel-f-11 / Optimize DeepSeek dense MXFP8 GEMM in the qualified operator workset | 该轮独立算子速度比未达到来源定义的噪声阈值，或缺少明确超出噪声波动的证据；不作为有效独立算子优化收录。 |
| G0063 | experience:dsv41-dense-mxfp8-kernel-f-12 / Optimize DeepSeek dense MXFP8 GEMM in the qualified operator workset | 该轮独立算子速度比未达到来源定义的噪声阈值，或缺少明确超出噪声波动的证据；不作为有效独立算子优化收录。 |
| G0064 | experience:dsv41-five-op-port-f-35 / Qualify the five-operator Forge port in serving | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0065 | experience:dsv41-routed-moe-kernel-f-13 / Optimize DeepSeek routed A8W4 MoE in the qualified operator workset | 该轮独立算子速度比未达到来源定义的噪声阈值，或缺少明确超出噪声波动的证据；不作为有效独立算子优化收录。 |
| G0066 | experience:dsv41-routed-moe-kernel-f-14 / Optimize DeepSeek routed A8W4 MoE in the qualified operator workset | 该轮独立算子速度比未达到来源定义的噪声阈值，或缺少明确超出噪声波动的证据；不作为有效独立算子优化收录。 |
| G0067 | experience:dsv41-routed-moe-kernel-f-15 / Optimize DeepSeek routed A8W4 MoE in the qualified operator workset | 该轮独立算子速度比未达到来源定义的噪声阈值，或缺少明确超出噪声波动的证据；不作为有效独立算子优化收录。 |
| G0068 | experience:dsv41-router-consistent-hashing-r-01 / Use conversation-consistent routing on the old gateway | 旧版路由性能对照未见相同部署适用的独立正确性检查；不作为公开优化结论。 |
| G0069 | experience:dsv41-router-metadata-tree-r-02 / Enlarge the cache-aware gateway's prefix metadata tree | 旧版路由性能对照未见相同部署适用的独立正确性检查；不作为公开优化结论。 |
| G0070 | experience:dsv41-router-min-match-ratio-r-05 / Evaluate minimum prefix-match ratio | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0071 | experience:dsv41-router-pending-prefix-followers-r-06 / Evaluate pending-prefix follower reservation | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0072 | experience:dsv41-router-sticky-fallback-r-07 / Compare sticky-binding fallback choices | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0073 | experience:dsv41-router-sticky-fallback-r-08 / Compare sticky-binding fallback choices | 只有早期队列观测和单次运行，尚未形成适用条件下有效且正确的成对结果。 |
| G0074 | experience:dsv41-router-worker-queue-limit-r-04 / Evaluate routing worker queue limit | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0075 | experience:dsv41-rust-router-kv-event-r-03 / Evaluate Rust router with engine KV-event cache awareness | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0076 | experience:dsv41-six-op-overlay-f-29 / Qualify DeepSeek six-operator decode overlays | 模拟接受长度下的 serving 对照缺少对应独立输出门槛；已验证的算子与 in-process 证据另行保留。 |
| G0077 | experience:dsv41-sparse-mla-exact64-guard-dsv41-mxqk-exact64-guard / Qualify the exact64 sparse MLA MX_QK path | 存在已知数值、输出或实际质量门槛问题，当前记录不足以证明正确有效。 |
| G0078 | experience:dsv41-three-op-overlay-f-34 / Qualify DeepSeek three-operator decode overlays | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0079 | experience:gemm-live-shape-retune-g-01 / Retune GEMM configurations for live sites | 操作归属存在争议，独立参考正确性及实际用途未确认。 |
| G0080 | experience:gemm-live-shape-retune-g-02 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0081 | experience:gemm-live-shape-retune-g-03 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0082 | experience:gemm-live-shape-retune-g-04 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0083 | experience:gemm-live-shape-retune-g-05 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0084 | experience:gemm-live-shape-retune-g-06 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0085 | experience:gemm-live-shape-retune-g-07 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0086 | experience:gemm-live-shape-retune-kernels-12-decode-bf16 / Retune GEMM configurations for live sites | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0087 | experience:gemm-live-shape-retune-kernels-12-draft-fp8 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0088 | experience:gemm-live-shape-retune-t4-07 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0089 | experience:gemm-prefill-exact-retune-kernels-13-exact / Evaluate exact prefill GEMM table tuning | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0090 | experience:glm-decode-kernel-overlay-kernels-01 / Integrate a shape-gated GLM decode kernel overlay | 存在已知数值、输出或实际质量门槛问题，当前记录不足以证明正确有效。 |
| G0091 | experience:glm-decode-kernel-overlay-release-a1 / Integrate a shape-gated GLM decode kernel overlay | 该独立模拟 serving 记录未验证真实输出，且同组存在未解释的请求错误；仅另行保留通过参考检查的算子证据。 |
| G0092 | experience:glm-decode-kernel-overlay-release-a2 / Integrate a shape-gated GLM decode kernel overlay | 存在已知数值、输出或实际质量门槛问题，当前记录不足以证明正确有效。 |
| G0093 | experience:hicache-direct-io-hierarchical-cache-09 / Evaluate HiCache direct I/O and memory layout | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0094 | experience:hicache-enable-host-tier-hierarchical-cache-01 / Enable a usable host KV tier | 来源未确立可采用的成功优化方案或适用正确性验证；已记录的观察不足以证明实际效果。 |
| G0095 | experience:hicache-evict-headroom-hierarchical-cache-10 / Evict KV with explicit headroom | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0096 | experience:hicache-gtt-host-pool-hierarchical-cache-13 / Evaluate GTT host cache allocation | 来源未确立可采用的成功优化方案或适用正确性验证；已记录的观察不足以证明实际效果。 |
| G0097 | experience:hicache-host-capacity-hierarchical-cache-02 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0098 | experience:hicache-host-capacity-hierarchical-cache-03 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0099 | experience:hicache-host-capacity-hierarchical-cache-04 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0100 | experience:hicache-host-capacity-hierarchical-cache-05 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0101 | experience:hicache-host-capacity-hierarchical-cache-06 / Tune HiCache host capacity by rank and tier | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0102 | experience:hicache-host-capacity-t8-03 / Tune HiCache host capacity by rank and tier | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0103 | experience:hicache-host-capacity-t8-04 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0104 | experience:hicache-write-back-hierarchical-cache-07 / Compare HiCache write policies | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0105 | experience:hicache-write-back-hierarchical-cache-08 / Compare HiCache write policies | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0106 | experience:hip-copy-stream-priority-kv-transfer-09 / Test high-priority or extra-queue HIP copy streams | 来源未确立可采用的成功优化方案或适用正确性验证；已记录的观察不足以证明实际效果。 |
| G0107 | experience:jit-grouped-topk-flag-kernels-16 / Qualify grouped top-k JIT and graph behavior | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0108 | experience:kv-layer-parallel-send-kv-transfer-14 / Evaluate parallel transfer by layer groups | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0109 | experience:kv-nonfinal-event-placement-kv-transfer-13 / Re-evaluate non-final chunk transfer event placement | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0110 | experience:mla-absorbed-bmm-table-kernels-14 / Evaluate absorbed BMM Triton configs | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0111 | experience:mooncake-sender-queue-shard-kv-transfer-12-dcp / Hash room IDs into sender transfer queue shards | 旧模拟验收阶段的组合改动，未建立该独立发送队列干预的适用正确性验证。 |
| G0112 | experience:mooncake-sender-queue-shard-kv-transfer-12-dpa / Hash room IDs into sender transfer queue shards | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0113 | experience:mooncake-timeout-kv-transfer-03 / Evaluate Mooncake transport timeout tuning | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0114 | experience:mtp-bf16-draft-gemm-mtp-04 / Evaluate BF16 draft GEMM retuning | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0115 | experience:mtp-depth-tuning-mtp-01 / Tune speculative draft depth | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0116 | experience:mtp-draft-online-precision-mtp-02 / Evaluate FP8 and MXFP4 draft MoE precision | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0117 | experience:mtp-draft-online-precision-mtp-03 / Evaluate FP8 and MXFP4 draft MoE precision | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0118 | experience:mtp-index-share-mtp-06 / Reuse DSA indexer selections across MTP draft iterations | 不同配置中效果不稳定，且存在已知故障路径；缺少成功候选的适用门槛证据。 |
| G0119 | experience:mtp-memory-disable-memory-budget-06 / Evaluate disabling MTP as a decode capacity trade-off | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0120 | experience:mtp-shared-experts-fusion-fix-mtp-05 / Evaluate repaired draft shared-expert fusion | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0121 | experience:muse-fooww-prefix-reuse-t4-02 / Enable the documented FOOWW reuse path | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0122 | experience:muse-fooww-prefix-reuse-t4-14 / Enable the documented FOOWW reuse path | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0123 | experience:muse-fooww-prefix-reuse-t8-02 / Enable the documented FOOWW reuse path | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0124 | experience:muse-online-expert-placement-t4-06 / Evaluate online expert placement | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0125 | experience:muse-prefill-decode-interval-t4-11 / Tune prefill/decode scheduling interval | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0126 | experience:muse-reduce-scatter-t4-13 / Compare aiter reduce-scatter on the live-size message | 仅有被搁置的微基准结果，未提供该算子的适用数值正确性验证。 |
| G0127 | experience:muse-static-expert-placement-t4-03 / Evaluate a static expert placement permutation | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0128 | experience:muse-static-expert-placement-t4-05 / Evaluate a static expert placement permutation | 单次小增益或与其他内核变更混杂，未证明该优化有效。 |
| G0129 | experience:muse-static-expert-placement-t8-08 / Evaluate a static expert placement permutation | 单次小增益或与其他内核变更混杂，未证明该优化有效。 |
| G0130 | experience:muse-tp8-a21-bundle-t8-01 / Evaluate TP8 A21 operating-point bundle | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0131 | experience:muse-tp8-extattn-jrp-bundle-t8-06 / Evaluate the documented TP8 EXTATTN and JRP bundle | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0132 | experience:muse-tp8-sdma-t8-05 / Restore the effective TP8 SDMA transfer setting | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0133 | experience:muse-ulysses-prefill-pipeline-t4-16 / Enable Ulysses prefill pipeline overlap | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0134 | experience:muse-ulysses-prefill-t4-12 / Compare Ulysses prefill with the incumbent | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0135 | experience:muse-ulysses-prefill-t8-07 / Compare Ulysses prefill with the incumbent | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0136 | experience:muse-vllm-cpu-kv-tier-v-01 / Add an appropriately sized vLLM CPU KV tier | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0137 | experience:muse-vllm-exact-metadata-v-04 / Optimize exact vLLM exthost metadata construction | 跨不同 GPU 半机的短测，未形成可靠同配置成对结果。 |
| G0138 | experience:muse-vllm-gc-untracking-v-08 / Evaluate bundled vLLM GC and chunk-untracking changes | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0139 | experience:muse-vllm-hostonly-exact-v-06 / Evaluate exact host-only metadata | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0140 | experience:muse-vllm-split-lru-v-07 / Muse vLLM split LRU historical serving comparison | 该历史整机对照没有独立隔离验证的服务收益；独立通过差分正确性检查的 CPU 工作流结果另以新实战 ID 收录。 |
| G0141 | experience:muse-vllm-swa-replay-v-05 / Evaluate approximate SWA-cut replay | 存在已知数值、输出或实际质量门槛问题，当前记录不足以证明正确有效。 |
| G0142 | experience:muse-vllm-token-cap-v-02 / Adjust vLLM batched-token cap | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0143 | experience:offloaderv2-expert-groups-expert-offload-01 / Tune CPU expert-group residency and onload | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0144 | experience:offloaderv2-expert-groups-expert-offload-02 / Tune CPU expert-group residency and onload | 旧阶段组数调整仅有模拟时序及单次部署结果，未证明对应候选正确。 |
| G0145 | experience:offloaderv2-expert-groups-expert-offload-03 / Tune CPU expert-group residency and onload | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0146 | experience:offloaderv2-expert-groups-expert-offload-05 / Tune CPU expert-group residency and onload | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0147 | experience:offloaderv2-preshuffle-metadata-expert-offload-06 / Preserve offloaded expert preshuffle metadata | 存在已知数值、输出或实际质量门槛问题，当前记录不足以证明正确有效。 |
| G0148 | experience:pd-adjust-pool-ratio-deployment-04-c64 / Rebalance prefill and decode allocation | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0149 | experience:pd-adjust-pool-ratio-deployment-04-different-knees / Rebalance prefill and decode allocation | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0150 | experience:pd-adjust-pool-ratio-deployment-04-pp4 / Rebalance prefill and decode allocation | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0151 | experience:pd-adjust-pool-ratio-deployment-04-v0521 / Rebalance prefill and decode allocation | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0152 | experience:pd-cross-node-placement-deployment-01 / Compare cross-node RDMA with same-node placement | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 |
| G0153 | experience:pd-pp4-dpa4-recipe-deployment-06 / Compare a PP4 prefill and TP4/DPA4 decode recipe | 旧版模拟验收性能链包含已知真实输出错误，或对应配置从未进行适用独立正确性验证。 |
| G0154 | experience:pd-tensor-width-deployment-02 / Adjust tensor width and decode allocation | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0155 | experience:pd-tensor-width-deployment-03 / Adjust tensor width and decode allocation | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 |
| G0156 | experience:pp-communication-overlap-prefill-parallelism-06 / Overlap prefill pipeline tensor communication | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0157 | experience:pp-skip-pure-chunk-comm-prefill-parallelism-07 / Evaluate skipped pure-chunk output communication | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0158 | experience:pr21-D12 / Reserve a tested contiguous runtime allocation cushion before scoring; investigate correct sampler warm-up sizing separately. | 已经有适用的规范解法或成功实测范围，避免重复计分。Additional KV/GMU headroom around k23 not independently positive; existing successful reserve action already handles allocator pressure. 对应范围：`decode-prewarm-allocator-reserve`。 |
| G0159 | experience:pr21-D13 / Adjust decoder device KV budget within measured safe headroom | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0160 | experience:pr21-D15 / Sweep the supported decode prefill-schedule-interval at a fixed live load. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0161 | experience:pr21-D18 / Evaluate the compatible FlyDSL/split mHC implementations on actual graph-on mHC shapes and incumbent timing region. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0162 | experience:pr21-D19 / Evaluate the compatible FlyDSL/split mHC implementations on actual graph-on mHC shapes and incumbent timing region. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0163 | experience:pr21-D20 / Evaluate the compatible Gluon paged-MQA logits implementation on actual sparse-indexer decode shapes. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0164 | experience:pr21-D3 / Increase or adapt decode graph capture coverage to include measured production verify shapes. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0165 | experience:pr21-D5 / Adjust decoder device KV budget within measured safe headroom | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0166 | experience:pr21-D9 / Tune decode max-num-batched-tokens and max-num-seqs with explicit post-graph workspace accounting. | 已经有适用的规范解法或成功实测范围，避免重复计分。Reducing max-num-seqs512 increases capacity but original isolated k18 OOM; qualified k23 adds reserve and correct gate. Retain successful coupled solution. 对应范围：`decode-prewarm-allocator-reserve`。 |
| G0167 | unadmitted-scope:pr21-G11 / NUMA interleave 的独立效果及全部 KFD eviction 改善归因 | 后续核实该运行环境的 VMM interleave 没有实际控制物理页放置。已收录本进程 THP fault/compaction 的实测改善及有效服务运行。 |
| G0168 | experience:pr21-G16 / For the affected runtime, test disabling the profiler registration/interception path and separately confirm classic versus segmented graph behavior. | 已经有适用的规范解法或成功实测范围，避免重复计分。Classic executor masks segmented-graph failure but has cost and heap crash; validated G17 profiler-registration/intercept fix retains segmented path. No separate classic optimization. 对应范围：`hip-graph-intercept-queue`。 |
| G0169 | experience:pr21-G23 / Evaluate a supported allocation-placement or pool-sizing adjustment under authorized exclusive deployment conditions. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Correlate initial host order-10 free blocks with long-running step slowdown; O/010 vs Q/010 and subsequent O/050 show node-selection/measurement validity. Mechanism inferred, not evidence to run memory priming on production peers; latest first-round policy supersedes stale comparison practice. 对应范围：`agentx_experiment_review; tooling-preflight`。 |
| G0170 | experience:pr21-G9 / Replace the appropriate registered host pools or immutable table allocation with a validated HIP VMM host allocation. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0171 | experience:pr21-H10 / Test earlier host KV loading only at bounded admission and cache budgets. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0172 | experience:pr21-H12 / Compare the CPU-tier offload connector with the UMBP implementation at matched capacity. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0173 | experience:pr21-H13 / Pin prefill sessions while leaving decode free | 原实测不满足该优化主张的发布边界。Old affinity-off R31 +1.3% belongs to invalid P-FP4 epoch. Correct f02/f03 same hit and D/P behavior, score difference−0.14% and p50/p90 TTFT tradeoff. Existing positive affinity route remains conditional by workload. 对应范围：`router-prefill-session-affinity`。 |
| G0174 | experience:pr21-H14 / Compare the CPU-tier offload connector with the UMBP implementation at matched capacity. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0175 | experience:pr21-H18 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0176 | experience:pr21-H20 / Consider storing the last SWA window with the host cache entry under the same admission and eviction policy. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0177 | experience:pr21-H23 / Share the immutable Engram host table between the prefill and decode legs using a verified common allocation. | 来源未确立可采用的成功优化方案或适用正确性验证；已记录的观察不足以证明实际效果。 |
| G0178 | experience:pr21-H24 / Share the immutable Engram host table between the prefill and decode legs using a verified common allocation. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0179 | experience:pr21-H29 / Test a supported registered host-memory allocation route with explicit TTM/GTT accounting. | 保留该方向待适用实验证据补全。Huge-page proposal was not run to qualified serving result; partial hugetlb exploration lacks measured accepted advantage. |
| G0180 | experience:pr21-H4 / Compare HiCache write policies | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0181 | experience:pr21-H6 / Compare HiCache write policies | 保留该方向待适用实验证据补全。u02 skips93.6–93.7% repeated put calls but adds batch_exists, no observed net CPU/lock/traffic saving, earlier +0.8% lost in later bracket (815,670 vs mean815,680). Store service p50 improves while load service increases. Need independently measured net resource/time benefit under validated cache behavior. 对应范围：`queue-residence`。 |
| G0182 | experience:pr21-H8 / Separate host-tier load and store work queues and defer store submission until inputs are ready. | 原实测不满足该优化主张的发布边界。Split load pool/defer reduced observed client queue196-&gt;3ms and estimated load total254-&gt;89ms; transport contention moved server-side, actual new MORI refusals10/9, worse TTFT and −0.8% at C1280. This exact implementation failed safe adoption. Need a corrected bounded-concurrency variant before admitting a new remedy. 对应范围：`queue-residence`。 |
| G0183 | experience:pr21-M10 / Compare shared-expert overlap at the actual larger prefill step instead of assuming the smaller-shape result transfers. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0184 | experience:pr21-M13 / Use a profiler-off control and validate priorities before interpreting a captured overlap timeline. | 属于测量干扰排查流程，未证明普通生产服务中的有效优化。 |
| G0185 | experience:pr21-M15 / Quantize supported routed FP4 activations before the prefill all-gather. | 该历史 DSv4.1 服务阶段存在已知 P 端 FP4 反量化数值错误，不能将其计时结果认定为正确优化。 |
| G0186 | experience:pr21-M16 / Test an FP8 combine/reduce-scatter implementation on supported MoE paths. | 该历史 DSv4.1 服务阶段存在已知 P 端 FP4 反量化数值错误，不能将其计时结果认定为正确优化。 |
| G0187 | experience:pr21-M17 / Test an FP8 combine/reduce-scatter implementation on supported MoE paths. | 该历史 DSv4.1 服务阶段存在已知 P 端 FP4 反量化数值错误，不能将其计时结果认定为正确优化。 |
| G0188 | unadmitted-scope:pr21-M18 / 旧 P 端反量化错误阶段的整体吞吐收益及单独 priority 收益 | 旧端到端结果不合格，后来单独改变 priority 的收益不明确。已收录校正后 aux 与 forced-main 的等负载 D step 比较。 |
| G0189 | experience:pr21-M2 / Compare an appropriate prefill expert/tensor placement with validated per-stage and memory feasibility. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0190 | experience:pr21-M20 / Compare shared-expert work on an auxiliary stream, with actual router and collective ordering. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0191 | experience:pr21-M22 / Evaluate smaller or more efficient expert layout only where actual MoE bandwidth and live batch shape support it. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0192 | experience:pr21-M23-expert-halves / Compare expert-half overlap | 保留该方向待适用实验证据补全。Existing k43 and later #74895 cover verified column overlap in execution. Separate SDMA prototype simulated2–4ms net savings and bitwise transfer but no deployed retried graph/production validation and failed source timing target across range. Do not promote imagined deployment. 对应范围：`decode-moe-gemm2-column-overlap`。 |
| G0193 | experience:pr21-M23-sdma / Compare SDMA overlap for decode MoE | 保留该方向待适用实验证据补全。Existing k43 and later #74895 cover verified column overlap in execution. Separate SDMA prototype simulated2–4ms net savings and bitwise transfer but no deployed retried graph/production validation and failed source timing target across range. Do not promote imagined deployment. 对应范围：`decode-moe-gemm2-column-overlap`。 |
| G0194 | experience:pr21-M23-token-chunk / Compare token-chunked MoE overlap | 保留该方向待适用实验证据补全。Existing k43 and later #74895 cover verified column overlap in execution. Separate SDMA prototype simulated2–4ms net savings and bitwise transfer but no deployed retried graph/production validation and failed source timing target across range. Do not promote imagined deployment. 对应范围：`decode-moe-gemm2-column-overlap`。 |
| G0195 | experience:pr21-M24 / Test a supported GEMM2 column split with early combine launch and verified stream ordering. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0197 | experience:pr21-M3 / Sweep collective channels/protocol or queue budget only at the measured transfer size and concurrent workload. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0198 | experience:pr21-M5 / Test intra-layer chunked MoE communication/computation overlap with controlled chunk sizing. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0199 | experience:pr21-M6 / Sweep collective channels/protocol or queue budget only at the measured transfer size and concurrent workload. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0200 | unadmitted-scope:pr21-M7 / R19 的独立端到端吞吐收益 | 旧端到端实验缺独立完整 gate，且首轮对照存在偏差。已收录真实形状 aux queue overlap 实测和后续正确性验证。 |
| G0201 | experience:pr21-M8 / Compare two compute streams | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0202 | experience:pr21-O15 / Compare a supported expert-parallel placement against the currently validated tensor/data-parallel layout. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0203 | unadmitted-scope:pr21-O16 / MoRI P2P bounded-copy 的独立端到端收益 | 已收录独立完整层对照和实际 copy 路径，端到端增益来自 FP4 dispatch + P2P 的组合。 |
| G0204 | experience:pr21-O4 / Compare PD with colocated TP4/DPA4 | 保留该方向待适用实验证据补全。Source 1P1D4 GPU C768 vs agg2 GPU C384 equal C/GPU:459,183 vs418,000 local replica,32.8 vs19.6 user decode, TTFT16.96/31.75 vs1.64/3.84s. Composition, footprint and SLO tradeoff differ; agg reference only metric exports. Potential deployment-choice example if same user constraints and correctness are established, no general DI gain or route claim. 对应范围：`serving-experiment`。 |
| G0205 | experience:pr21-P10 / Sweep a larger prefill token budget or chunk size while keeping the other scheduler and memory settings fixed. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0207 | experience:pr21-P13 / Sweep a larger prefill token budget or chunk size while keeping the other scheduler and memory settings fixed. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0209 | experience:pr21-P20 / Prefer the compatible native FP8 query path when accurate conversion and routing are available; compare fused epilogues separately. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0210 | experience:pr21-P26 / Evaluate gemm2 tile or write-back alternatives using the exact active activation/weight formats and token bucket. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0211 | experience:pr21-P34 / Test a supported Engram host-row prefetch schedule only after measuring its exposure. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0212 | experience:pr21-P35 / Evaluate the compatible FlyDSL/split mHC implementations on actual graph-on mHC shapes and incumbent timing region. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0213 | experience:pr21-P4 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0214 | unadmitted-scope:pr21-P8 / 早期 graph-off + UMBP bundle 的端到端收益 | 该阶段 P 端 FP4 反量化数值错误。已收录独立启动显存容量实测、校正后的 graph NONE 配置及正确性 gate，并补录后来有效的 host pool 容量实战。 |
| G0215 | experience:pr21-P9 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0217 | experience:pr21-S5 / Tune speculative draft depth | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0218 | experience:pr21-U13 / Evaluate the supported fused query-RoPE sparse MLA kernel or upstream equivalent. | 已经有适用的规范解法或成功实测范围，避免重复计分。Corrected fused-Q RoPE operator and qualified quiet-node component already in P17. New near-neutral comparison does not justify duplicate solution. 对应范围：`prefill-fused-q-rope`。 |
| G0219 | experience:pr21-U15 / Test a supported GEMM2 column split with early combine launch and verified stream ordering. | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 |
| G0220 | experience:pr21-U5 / Isolate upstream patch necessities and actual dispatch on the pinned target revision before composing the optimized stack. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Order/time and allocator effects change eviction pattern; not positive intervention. 对应范围：`agentx_experiment_review`。 |
| G0221 | experience:pr23-CA11 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0222 | experience:pr23-CA21 / Adjust decoder device KV budget within measured safe headroom | 仅启动时测到容量变化，运行被停止，原始来源未验证实际服务。 |
| G0223 | experience:pr23-CA33 / Evaluate late decode allocation on prefill completion | 保留该方向待适用实验证据补全。Exact action B0pc C104/C120 rc0 and later pggdf gate-ref confirms both role flags and 6/6 smoke, GSM8K97.1%, real AL3.65; cold48/48. Original B0 shared capped HiCache defect and lack of isolated action-specific gate merit conservative hold in this review. Earlier E9 incomplete/cold-decode confound. Inspect RUNLOG.zh-CN.md:202,233,252,264,288-302,394-431 and D41–D42 lines57–58; B0pc-c104/c120 score-row.md and engine-config.env, B0bestixpggdf-gate-ref/summary.txt and engine-config.env, B0bestixpggdf-cold/summary.txt. |
| G0224 | experience:pr23-CA34 / Compare DCP with DPA decoder layout | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0225 | experience:pr23-CA41 / Consider a batched write-back eviction walk only after preserving the exact traversal and numerical behavior. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0226 | experience:pr23-CA44 / Test background pre-write-back of evictable candidates without changing unique capacity or correctness. | 本轮专项复核。E9 v5 background pre-write-back shortened eviction time ~80%, TTFT by14%, E2E +0.7% within noise. Original author explicitly paused without correctness gate, `prefill-opt-20261027/README.zh-CN.md:186-199`; native cache/eviction correctness cannot be inferred merely from assertions, keep private until an actual qualifying gate. |
| G0227 | unadmitted-scope:pr23-CA48 / 历史 dense FP8 的额外端到端收益 | 同节点正确配置吞吐持平，早期较大收益受 HIP transfer 限制影响。已收录权重显存、KV 容量和 TTFT 的实测范围。 |
| G0228 | experience:pr23-CA49 / Evict KV with explicit headroom | 已经有适用的规范解法或成功实测范围，避免重复计分。Same evict-headroom solution as CA39, main measured evictions1288→582 and eviction time−40..65% but e2e flat; old +16% confounded TCP fallback. Main-specific exact gate unavailable from current-source reviewed records. Existing historical effective solution/pitfalls sufficient; consider source component supplement with qualifying evidence from historical peer. |
| G0229 | experience:pr23-CA50 / Evict KV with explicit headroom | 本轮专项复核。Current SGLang-main-era source, current-era agent reviews direct evidence. Existing dense-FP8 main route and historical eviction scope should not duplicate those current experiments. |
| G0230 | experience:pr23-CA51 / Test supported compact or split KV views that avoid the measured large-pool sparse MLA slow path without reducing usable capacity unnecessarily. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0231 | experience:pr23-CA52 / Adjust decoder device KV budget within measured safe headroom | 保留该方向待适用实验证据补全。SGLang K5/K3 higher memory-fraction results depend on graph residency and lazy allocation. The source deliberately retained lower memory fractions for the production gate because the higher values left insufficient slack or crashed. The valid vLLM capacity/residence experience is separate. Consult the historical source crusoe-ab-20261121.zh-CN.md:140–154 and the current RUNLOG:490. 对应范围：`decode-raise-gpu-kv-budget-with-headroom`。 |
| G0232 | experience:pr23-CA54 / Enable a usable host KV tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0233 | unadmitted-scope:pr23-CA55 / host tier 单独吞吐收益及超出原预算的 1.9 TB 配置 | s7b 同时改变 nofile，后期 m10 超原内存约束。采纳原预算内真实 1.25 TB 配置的容量/重算观测。 |
| G0234 | experience:pr23-CA60 / Evaluate secondary filesystem KV tier | 保留该方向待适用实验证据补全。NVMe/FS second tier not eligible under source rules; no transferable qualified public optimization in campaign. |
| G0235 | unadmitted-scope:pr23-CA64 / P GEM/VMM 高内存目标的独立端到端收益 | 原 s7b/b1 对照跨节点，cache hit 来源改变。已收录实际 GPU KV 容量和通过 native gate 的组合配置。 |
| G0236 | experience:pr23-CA66 / Compare HiCache write policies | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0237 | unadmitted-scope:pr23-CA68 / 历史 GLM SGLang 2048 token 容量候选 | 该 SGLang 候选缺少适用的独立正确性门槛。已采纳的是 vLLM a5/a6 的 2048 cap 容量收益及其后续正确性验证。 |
| G0238 | unadmitted-scope:pr23-CA69 / 提高 D memory-utilization 的独立最大吞吐收益 | 重复 score 在波动范围。已收录实际 KV 容量和高负载下 D allocation wait 改善，保留安全余量条件。 |
| G0239 | experience:pr23-CA71 / Evaluate a supported target-layer MXFP4 indexer K-cache while retaining the required draft-layer format and acceptance. | 存在已知数值、输出或实际质量门槛问题，当前记录不足以证明正确有效。 |
| G0240 | experience:pr23-CA75 / Tune decode max-num-batched-tokens and max-num-seqs with explicit post-graph workspace accounting. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0241 | experience:pr23-CA76 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0242 | experience:pr23-DC100 / Compare native Gluon MXFP4 MoE and existing Forge kernels on the actual target token-bucket range. | 保留该方向待适用实验证据补全。Gluon replacement activated but no measurable gain; source SGLang RUNLOG:432-434. |
| G0243 | experience:pr23-DC21 / Qualify custom all-reduce on the speculative graph path | 本轮专项复核。CAR-on comparison near noise/timing insufficient beside corrected native compatibility; KV cap reduces capacity and score, later cross-node comparisons corrected. Explicit bounds attached to existing qualified alternatives, not a separate positive path. |
| G0244 | experience:pr23-DC30 / Reduce repeated host-bound graph selection when the supported target variants are genuinely equivalent. | 本轮专项复核。Related already-qualified radix, destination rail, P8D4 headroom/unpin, P MTP seed, DP graph consistency, DMA-BUF, MegaMoeTP or global-bound variant code paths. Preserve stronger existing evidence, not duplicated tentative aliases. |
| G0245 | experience:pr23-DC33 / Tune speculative draft depth | 本轮专项复核。Fit a crossover from measured busy-rank step curves and golden AL, not concurrency alone; source v0.5.22 C64 pair K5+1.9% compared different machines and stock d4 did not reproduce the claimed K3 crossover. Later #235 uses K5 low/K3 high, but no exact native-gated matched K3/K5 comparison retained. Preserve diagnostic method/conditional tuning instructions in the existing MTP-depth route, no direct positive historical E2E score. `QA-20261105.zh-CN.md:225-236,331-345`. |
| G0246 | unadmitted-scope:pr23-DC46 / Sparse MLA split-pool 的完整服务泛化及其他实现 | 独立 bit-exact 两段式 operator 的有效范围已收录。其他不精确或较慢的实现及完整 E2E 加速主张缺少适用验证。 |
| G0247 | experience:pr23-DC48 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0248 | experience:pr23-DC5 / Compare Triton, TileLang and aiter DSA backends | 旧引擎或组合比较未提供该有效候选的适用正确性门槛记录。 |
| G0249 | experience:pr23-DC51 / Evaluate smaller or more efficient expert layout only where actual MoE bandwidth and live batch shape support it. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0250 | experience:pr23-DC63 / Compare native or shape-gated fused DSA indexer | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0251 | experience:pr23-DC71 / Evaluate the supported exact single-pass or Triton top-k selection path on the production row distribution. | 本轮专项复核。Long-context partial exact top-k path covered, fused alternative refuted; no duplicate route. |
| G0252 | experience:pr23-DC74 / Pack compatible gathered expert inputs into one communication call after measuring the actual gather implementation. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0253 | experience:pr23-DC75 / Compare a supported expert-parallel placement against the currently validated tensor/data-parallel layout. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0254 | experience:pr23-DC81 / Retune GEMM configurations for live sites | 保留该方向待适用实验证据补全。v0.34 a4 clean gate and FlyDSL chosen table rows exist. Isolation source reports 4–5us/call improvement vs neighboring M torch default and typical trace ~45us; exact same-M original baseline absent. Full score invalid due prefill fault; no evidence of E2E gain, source retained table. Candidate existing gemm-live-shape-retune experience only if scoped as reported operator selection, without fabricated matched timing. README:847–859,893–910; results/a4/gate.txt, gemm-tune/glm52_decode_bf16_tuned_gemm.csv:64–69. Different nightly result unfavorable. |
| G0255 | experience:pr23-DC83 / Pack compatible gathered expert inputs into one communication call after measuring the actual gather implementation. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0256 | experience:pr23-DC85 / Evaluate the supported exact single-pass or Triton top-k selection path on the production row distribution. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0257 | experience:pr23-DC89 / Tune speculative draft depth | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0258 | experience:pr23-DC92 / Evaluate the compatible Gluon paged-MQA logits implementation on actual sparse-indexer decode shapes. | 保留该方向待适用实验证据补全。Original B0ix combined smokes 2/3 pass, separate kernels6/6 each and normal GSM8K; B0bestix valid +7.1% score, later clean pggdf broad stack includes ix patches and prefill_complete, but original paired clean gate missing. B0 baseline defect tied to capped 250GB HiCache + KV events, not isolated to ix. RUNLOG:277–284,304–326,394–431,57–58; config/B0bestix.env, results/B0bestix-c104/summary.txt, B0bestixpggdf-gate-ref/summary.txt, B0bestixpggdf-cold/summary.txt. Hold for explicit inherited-gate decision. |
| G0259 | experience:pr23-DC93 / Verify and activate the supported AITER custom AG/RS path for the actual decode graph descriptors. | 同节点控制被作废，部分开关实际未生效；组合效果无法可靠归因。 |
| G0260 | experience:pr23-DC96 / Dispatch packed FP4 activations directly into the supported decode A4W4 expert path. | 保留该方向待适用实验证据补全。SGLang routed FP4 gather operator check failed after hook fix, including top-k flips; vLLM exact qualified component retained separately. |
| G0261 | experience:pr23-DC98 / Compare Triton, TileLang and aiter DSA backends | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0262 | experience:pr23-DC99 / Tune speculative draft depth | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0263 | unadmitted-scope:pr23-KV33 / 同节点 RDMA loopback 的跨拓扑收益归因 | 原比较包含不同节点及配置，空载带宽也无法支持完整服务收益的泛化。已收录实际生效的 MC_DISABLE_HIP=1 及同节点负载的成功部署和 gate。 |
| G0264 | experience:pr23-KV39 / Evaluate the supported DMA-BUF versus peer-memory registration options for the actual image and driver. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0265 | experience:pr23-KV62 / Pin Mooncake rails by actual GPU/NIC identity | 保留该方向待适用实验证据补全。Topology naming bug confirmed, proposed hip:&lt;i&gt; fix refuted. Effective true device identity/rail routes already covered. |
| G0266 | experience:pr23-KV63 / Use a supported HIP VMM import/map path for GEM KV buffers where external-memory handles break copy grouping. | 已经有适用的规范解法或成功实测范围，避免重复计分。GEM/VMM prerequisite, no distinct independent result beyond device-copy and registration scope. |
| G0267 | experience:pr23-KV8 / Tune RDMA work-request queue depth | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0268 | experience:pr23-KV9 / Use destination-local and pinned HCA routing | 本轮专项复核。Related already-qualified radix, destination rail, P8D4 headroom/unpin, P MTP seed, DP graph consistency, DMA-BUF, MegaMoeTP or global-bound variant code paths. Preserve stronger existing evidence, not duplicated tentative aliases. |
| G0269 | experience:pr23-PF11 / Compare native or shape-gated fused DSA indexer | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0270 | experience:pr23-PF19 / Compare shortest-prefill-first scheduling | 本轮专项复核。HRRN aging fixed much of SPF long-tail starvation (&gt;128k p99 1017→302s) in different-node PP4/TP8 comparison; score −4.2%, short TTFT doubled, no independent HRRN native gate located. SPF tail caveat and diagnostic candidate; retain mechanism for future verification without claiming universally effective HRRN optimization. |
| G0271 | unadmitted-scope:pr23-PF22 / 旧 SGLang PP cap 的独立端到端吞吐收益 | 早期同样存在 P draft KV 问题。已收录实测 pipeline cadence/短请求收益和后续通过 gate 的 8k 配置，保留长尾权衡。 |
| G0272 | experience:pr23-PF28 / Evaluate an alternative model-appropriate PP layer split while retaining the same role and pipeline buffers. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0273 | experience:pr23-PF29 / Tune pipeline async batch depth | 本轮专项复核。Async PP depth/overlap trials occasionally increased throughput but had short and long native output corruption. Removing both broken knobs restored output; source later qualified specific event-order repair ST32 is already in prefill-PP-nonfinal-KV-event route. Do not publish invalid async score as optimization. ST30 serves as applicability/quality fallback caveat. |
| G0274 | experience:pr23-PF30 / Re-evaluate non-final chunk transfer event placement | 源对照没有测得显著效果，无法支持独立传输优化。 |
| G0275 | experience:pr23-PF32 / Compare Triton, TileLang and aiter DSA backends | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0276 | experience:pr23-PF34 / Evaluate compact or ragged KV views for prefill sparse MLA. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0277 | experience:pr23-PF36 / Evaluate compact or ragged KV views for prefill sparse MLA. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0278 | experience:pr23-PF41 / Evaluate FP8 for non-expert weights | 本轮专项复核。P-only dense FP8 improves measured chunk time, isolated FP8 per-token setting may reduce draft work; source P-only E2E flat and isolated per-token FP8 score flat, no complete gate-specific operator comparison. Both-side native-gated capacity in CA48 is sufficient for scoped admission; P-only and per-token settings need separate evidence. `dp-graph-variant-fix-aus-20261103/QA-20261105.zh-CN.md:319-329`. |
| G0279 | experience:pr23-PF42 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0280 | experience:pr23-PF47 / Measure and reduce serialized chat-template render cost with a supported frontend execution path. | 只有离线渲染成本观察，实际有效的服务端干预尚未验证。 |
| G0281 | experience:pr23-PF5 / Sweep a larger prefill token budget or chunk size while keeping the other scheduler and memory settings fixed. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0282 | unadmitted-scope:pr23-PF54 / P4096 的独立端到端吞吐收益 | 单次 score 差值处于波动范围，独立 a20 质量 gate 未完整保存。已收录有实测支持的 prefill pipeline 时间收益和保留该参数的合格组合。 |
| G0283 | experience:pr23-PF56 / Sweep the engine's long-prefill-token-threshold parameter. | 增益落入已知波动范围或效果尚未复验，无法认定为有效优化。 |
| G0284 | experience:pr23-PF59 / Compare upstream PP admission/backlog changes | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0285 | experience:pr23-PF60 / Sweep a larger prefill token budget or chunk size while keeping the other scheduler and memory settings fixed. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0286 | experience:pr23-PF63 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0287 | experience:pr23-PF66 / Reduce the prefill chunk or maximum batched-token budget at the measured request mix. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0288 | unadmitted-scope:pr23-PF69 / FP4 indexer 对 FP8 的完整精度和场景泛化 | 整体 FP4 与 FP8 召回的所有场景兼容性仍欠验证。已收录逻辑 FP4 logits 一致的 stride 对齐优化及通过相应验证的同节点运行。 |
| G0289 | unadmitted-scope:pr23-PF71 / 较大 CTA budget 的普遍收益及 tkb 独立端到端收益 | 原始实际单 GPU shape 的 8192 CTA budget 通过逐位一致校验，真实 1/4 请求批次也有收益。已收录该算子范围。默认 16384 在单个真实长前缀测试更慢，tkb 整体 score 落在波动范围。 |
| G0290 | experience:pr23-RT19 / Test host-aware prefill rank selection weighted by recoverable work and active demand. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0291 | experience:pr23-RT25 / Evaluate decode radix cache and speculative suffix reuse | 本轮专项复核。Working rank-prefix-hit credit mechanism, 40/64 repeat turns return vs0, D reuse9.2→11.5%, source 7.4% routing picks attributable, score−0.5%. No separate full native quality and incomplete benefit to workload; current strong D-affinity RT20/KV19 retains direct cache/traffic effect. |
| G0292 | experience:pr23-RT27 / Pin prefill sessions while leaving decode free | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0293 | experience:pr23-RT29 / Bracket the warm closed-loop concurrency knee | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0294 | experience:pr23-RT34 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0295 | unadmitted-scope:pr23-RT35 / 请求权重的普遍吞吐收益和跨布局固定权重 | 同节点实测交互性改善伴随 TTFT 权衡，缺原逐权重 native gate。已收录实测目标范围及后续验证边界。 |
| G0296 | unadmitted-scope:pr23-RT38 / cache-aware admission 和串行下发的独立因果归因 | 成功部署同时采用多个 descriptor/API 设置。已收录经过验证的串行 Mooncake admission bundle 及实际功能测试。 |
| G0297 | experience:pr23-RT39 / Compare scaling the API frontend independently from router fixes. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0298 | unadmitted-scope:pr23-RT40 / U15 线程池修复的独立服务收益 | 单独线程池实现只完成单元测试。已收录 s7b/s9 实际 round-robin 绕过同步分词的有效实战及测量边界。 |
| G0299 | unadmitted-scope:pr23-RT42 / U14 router 源码修复的独立部署验证 | 原 U14 代码路径没有独立完成 E2E 验证。已收录实际提高容器 nofile 上限后的成功服务运行与 Errno24 消除证据。 |
| G0300 | unadmitted-scope:pr23-RT44 / engine DP LB 的独立最大吞吐收益 | 实际请求数均衡改善，但 score 无稳定增长且存在 context/KV 与 TTFT 权衡。已收录实际均衡/ITL 范围，按病因选择。 |
| G0301 | experience:pr23-RT47 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0302 | experience:pr23-RT51 / Weight decode rank selection by input/KV demand | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0303 | experience:pr23-RT52 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 已经有适用的规范解法或成功实测范围，避免重复计分。Router request-weight parity to engine selection is useful deployment/analysis reference, not measured incremental benefit. Existing RT12 router token-demand route covers independent historical positive results. |
| G0304 | experience:pr23-RT53 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0305 | experience:pr23-RT55 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0306 | experience:pr23-RT56 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0307 | unadmitted-scope:pr23-RT9 / R1 的跨布局 SLO 及吞吐增益归因 | 跨布局和单次 score 归因仍受并发、节点和 D 端饱和影响。已收录实际 R1 guard 生命周期、匹配 P queue 与 TTFT 测量。 |
| G0308 | experience:pr23-SH16 / Use pipeline parallel prefill with a measured stage split | 本轮专项复核。Early layout scores cannot be carried forward after absent P draft KV correction. Legacy PP4 embedding/MTP enablement already covered; later valid shape reference points and actual native gates exist in `aus-stock-kit/README.kit-210.md:71-136` and `inferencex-aus-e2e-20261029/README.zh-CN.md:11-26`. 4+4 C80 37,346 with TTFT p90 9.7s and 4+8 C64 28,925 with TTFT p90 5.65s are valid different Pareto points; do not claim causal improvement by changing only layout. The measured CA47 TP8 capacity/queue comparison is separately qualified. Retain operating-point information in a serving workflow/example. |
| G0309 | experience:pr23-SH17 / Rebalance prefill and decode allocation | 本轮专项复核。Early layout scores cannot be carried forward after absent P draft KV correction. Legacy PP4 embedding/MTP enablement already covered; later valid shape reference points and actual native gates exist in `aus-stock-kit/README.kit-210.md:71-136` and `inferencex-aus-e2e-20261029/README.zh-CN.md:11-26`. 4+4 C80 37,346 with TTFT p90 9.7s and 4+8 C64 28,925 with TTFT p90 5.65s are valid different Pareto points; do not claim causal improvement by changing only layout. The measured CA47 TP8 capacity/queue comparison is separately qualified. Retain operating-point information in a serving workflow/example. |
| G0310 | experience:pr23-SH22 / Rebalance prefill and decode allocation | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0311 | experience:pr23-SH24 / Tune pipeline async batch depth | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0312 | experience:pr23-SH27 / Rebalance prefill and decode allocation | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0313 | experience:pr23-SH28 / Use pipeline parallel prefill with a measured stage split | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 |
| G0314 | experience:pr23-SH29 / Bracket the warm closed-loop concurrency knee | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0315 | experience:pr23-SH31 / Compare a supported expert-parallel placement against the currently validated tensor/data-parallel layout. | 本轮专项复核。EP8 operator marginally faster (~3 µs/layer) than TP8 in isolated test but layout not adopted; full deployment quality/performance not established. |
| G0316 | experience:pr23-SH35 / Compare a supported expert-parallel placement against the currently validated tensor/data-parallel layout. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0317 | experience:pr23-SH48 / Bracket the warm closed-loop concurrency knee | 已经有适用的规范解法或成功实测范围，避免重复计分。Same concurrency operating-point evidence as RT57. |
| G0318 | experience:pr23-ST11 / Disable the specific incompatible grouped top-k setting after validating the actual affected path on the target image. | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G0319 | unadmitted-scope:pr23-ST24 / 仅 copy-in、仅 RS/AG 或 QuickReduce 开关的旧正确性主张 | 这些较窄开关未恢复原问题场景的 native 输出。已收录完整 CAR-disable fallback，适用于受影响版本。 |
| G0320 | experience:pr23-ST26 / Adjust decoder device KV budget within measured safe headroom | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0321 | experience:pr23-ST31 / Compare PP proxy-tensor stream lifetime fix | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0322 | experience:pr23-ST36 / Qualify custom all-reduce capture copy-in | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0323 | experience:pr23-ST61 / Synchronize the graph-variant bound across participating DP ranks before capture/replay selection. | 本轮专项复核。Related already-qualified radix, destination rail, P8D4 headroom/unpin, P MTP seed, DP graph consistency, DMA-BUF, MegaMoeTP or global-bound variant code paths. Preserve stronger existing evidence, not duplicated tentative aliases. |
| G0324 | experience:pr23-ST63 / Assign role/rank-specific readiness and event ports with verified ownership. | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G0325 | experience:pr23-UP21 / Qualify pinned runtime and required patch set | 本轮专项复核。Early layout scores cannot be carried forward after absent P draft KV correction. Legacy PP4 embedding/MTP enablement already covered; later valid shape reference points and actual native gates exist in `aus-stock-kit/README.kit-210.md:71-136` and `inferencex-aus-e2e-20261029/README.zh-CN.md:11-26`. 4+4 C80 37,346 with TTFT p90 9.7s and 4+8 C64 28,925 with TTFT p90 5.65s are valid different Pareto points; do not claim causal improvement by changing only layout. The measured CA47 TP8 capacity/queue comparison is separately qualified. Retain operating-point information in a serving workflow/example. |
| G0326 | experience:pr23-UP39 / Qualify pinned runtime and required patch set | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0327 | experience:pr23-UP40 / Qualify pinned runtime and required patch set | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G0328 | experience:pr23-UP62 / Pack compatible gathered expert inputs into one communication call after measuring the actual gather implementation. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0329 | experience:pr23-UP67 / Evaluate FP8 for non-expert weights | 本轮专项复核。Current SGLang-main-era source, current-era agent reviews direct evidence. Existing dense-FP8 main route and historical eviction scope should not duplicate those current experiments. |
| G0330 | experience:prefill-chunk-size-prefill-scheduling-02 / Tune actual per-rank prefill chunk size | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0331 | experience:prefill-chunk-size-prefill-scheduling-03 / Tune actual per-rank prefill chunk size | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0332 | experience:prefill-chunk-size-prefill-scheduling-04 / Tune actual per-rank prefill chunk size | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0333 | experience:prefill-chunk-size-prefill-scheduling-05 / Tune actual per-rank prefill chunk size | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0334 | experience:prefill-device-memory-fraction-prefill-device-kv-02 / Adjust prefill device KV memory budget | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0335 | experience:prefill-device-memory-fraction-prefill-device-kv-03 / Adjust prefill device KV memory budget | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0336 | experience:prefill-device-memory-fraction-prefill-device-kv-04 / Adjust prefill device KV memory budget | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 |
| G0337 | experience:prefill-device-memory-fraction-prefill-device-kv-05 / Adjust prefill device KV memory budget | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0338 | experience:prefill-memory-and-hicache-bundle-prefill-device-kv-07 / Evaluate prefill memory fraction and HiCache bundle | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0339 | experience:prefill-mtp-kv-seed-mtp-07-dcp / Seed the required draft KV using compatible prefill MTP settings | 该次配置被保留为正确性依赖，但没有独立正向性能结果；有效候选另有证据。 |
| G0340 | experience:prefill-pipeline-parallelism-prefill-parallelism-01 / Use pipeline parallel prefill with a measured stage split | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0341 | experience:prefill-pipeline-parallelism-prefill-parallelism-03 / Use pipeline parallel prefill with a measured stage split | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0342 | experience:prefill-pp-async-depth-prefill-parallelism-04 / Tune pipeline async batch depth | 该旧版 PP async 配置已知会破坏长上下文输出，不能以模拟吞吐作为成功依据。 |
| G0343 | experience:prefill-pp-async-depth-prefill-parallelism-05 / Tune pipeline async batch depth | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0344 | experience:prefill-shortest-first-prefill-scheduling-01 / Compare shortest-prefill-first scheduling | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0345 | experience:prefill-shortest-first-t4-17 / Compare shortest-prefill-first scheduling | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0346 | experience:router-decode-input-demand-router-06 / Weight decode rank selection by input/KV demand | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0347 | experience:router-decode-input-demand-router-07 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 不同栈的二手运行，缺少当前干预路径的适用质量门槛证据。 |
| G0348 | experience:router-decode-input-demand-router-08 / Weight decode rank selection by input/KV demand | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0349 | experience:router-decode-unpin-kv-transfer-20 / Leave decode session assignment flexible while retaining prefill affinity | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0350 | experience:router-kv-aware-overlap-weights-router-01 / Tune KV-aware router overlap weights | 配置仅出现在方案中，原始来源没有对该项进行实验。 |
| G0351 | experience:router-prefill-guard-release-router-05 / Release prefill routing accounting at completion | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0352 | experience:router-prefill-score-alternatives-router-09 / Compare measured prefill work-scoring policies | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0353 | experience:router-prefill-score-alternatives-router-10 / Compare measured prefill work-scoring policies | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0354 | experience:router-prefill-session-affinity-router-03 / Pin prefill sessions while leaving decode free | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0355 | experience:router-prefill-session-affinity-router-04 / Pin prefill sessions while leaving decode free | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0356 | experience:serving-concurrency-bracket-concurrency-01-g3x1 / Bracket the warm closed-loop concurrency knee | 旧版模拟验收性能链包含已知真实输出错误，或对应配置从未进行适用独立正确性验证。 |
| G0357 | experience:serving-concurrency-bracket-concurrency-01-garble-free / Bracket the warm closed-loop concurrency knee | 旧版模拟验收性能链包含已知真实输出错误，或对应配置从未进行适用独立正确性验证。 |
| G0358 | experience:serving-concurrency-bracket-concurrency-01-k3 / Bracket the warm closed-loop concurrency knee | 旧版模拟验收性能链包含已知真实输出错误，或对应配置从未进行适用独立正确性验证。 |
| G0359 | experience:serving-concurrency-bracket-concurrency-01-llr21 / Bracket the warm closed-loop concurrency knee | 旧版模拟验收性能链包含已知真实输出错误，或对应配置从未进行适用独立正确性验证。 |
| G0360 | experience:serving-concurrency-bracket-concurrency-01-p4d4-v0519 / Bracket the warm closed-loop concurrency knee | 旧版模拟验收性能链包含已知真实输出错误，或对应配置从未进行适用独立正确性验证。 |
| G0361 | experience:serving-concurrency-bracket-concurrency-01-pp4-dcp4 / Bracket the warm closed-loop concurrency knee | 旧版模拟验收性能链包含已知真实输出错误，或对应配置从未进行适用独立正确性验证。 |
| G0362 | experience:serving-concurrency-bracket-concurrency-01-q1 / Bracket the warm closed-loop concurrency knee | 旧版模拟验收性能链包含已知真实输出错误，或对应配置从未进行适用独立正确性验证。 |
| G0363 | experience:serving-concurrency-bracket-concurrency-01-same-node / Bracket the warm closed-loop concurrency knee | 旧版模拟验收性能链包含已知真实输出错误，或对应配置从未进行适用独立正确性验证。 |
| G0364 | experience:serving-concurrency-bracket-concurrency-02 / Bracket the warm closed-loop concurrency knee | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0365 | experience:serving-concurrency-bracket-t4-08 / Bracket the warm closed-loop concurrency knee | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0366 | experience:serving-concurrency-bracket-t4-09 / Bracket the warm closed-loop concurrency knee | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0367 | experience:serving-concurrency-bracket-t4-15 / Bracket the warm closed-loop concurrency knee | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0368 | experience:serving-concurrency-bracket-t8-09 / Bracket the warm closed-loop concurrency knee | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0369 | experience:serving-concurrency-bracket-t8-10 / Bracket the warm closed-loop concurrency knee | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0370 | route:aggregated-cache-and-memory / Compare aggregated write-back and memory bundle | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0371 | route:aggregated-prefill-coordination / Compare DP speculative-prefill coordination | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0372 | route:aggregated-prefill-delayer / Tune aggregated prefill delay passes | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0373 | route:aggregated-prefill-max-running / Test an aggregated prefill running cap | 没有符合公开收录标准的独立实验证据。 |
| G0374 | route:allocator-configuration / Compare allocator segment and garbage-collection controls | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0375 | route:compare-pd-and-aggregated / Compare PD with colocated TP4/DPA4 | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0376 | route:dcp-collective-backend / Compare all-to-all and gather/reduce-scatter DCP backend | 没有符合公开收录标准的独立实验证据。 |
| G0377 | route:dcp-custom-allreduce / Evaluate DCP custom all-reduce | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0378 | route:dcp-expert-parallel-width / Compare expert-parallel width under DCP | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0379 | route:dcp-index-k-sharding / Evaluate index-K residency sharding under DCP | 没有符合公开收录标准的独立实验证据。 |
| G0380 | route:dcp-other-engine-patches / Evaluate transferable DCP improvements from the ATOM recipe | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0381 | route:dcp-sparse-mla / Evaluate DCP split-K sparse MLA overlay（原组合 serving 或未经验证的实验结论） | 移除旧 serving 结论；同一 ID 已重编为独立通过参考检查的算子工作集优化。 |
| G0382 | route:decode-blocking-poll / Evaluate blocking rather than busy polling in the DP controller | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0383 | route:decode-chunked-prefill / Evaluate decode chunked-prefill scheduling | 没有符合公开收录标准的独立实验证据。 |
| G0384 | route:decode-custom-allreduce / Qualify custom all-reduce on the speculative graph path | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0385 | route:decode-dcp-layout / Compare DCP with DPA decoder layout | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0386 | route:decode-detokenizer-workers / Tune detokenizer worker count | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0387 | route:decode-device-memory-fraction / Adjust decoder device KV budget within measured safe headroom | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0388 | route:decode-dp-lm-head / Evaluate data-parallel LM head | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0389 | route:decode-dp-moe-weight-read / Evaluate smaller or more efficient expert layout only where actual MoE bandwidth and live batch shape support it. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0390 | route:decode-dsa-candidate-capacity-overflow / Validate and provide an exact overflow fallback for large-context workloads before activating constrained top-k paths. | 没有符合公开收录标准的独立实验证据。 |
| G0391 | route:decode-eagle-host-sync / Remove unnecessary per-step host scalar reads in EAGLE verify | 没有符合公开收录标准的独立实验证据。 |
| G0392 | route:decode-ep-mori-p2p-combine / Evaluate a supported MoRI pull-based P2P combine against the active push combine. | 没有符合公开收录标准的独立实验证据。 |
| G0393 | route:decode-fused-collective-qknorm / Qualify fused collective and QK normalization paths | 没有符合公开收录标准的独立实验证据。 |
| G0394 | route:decode-graph-allocator-dynamic-buffer / Constrain the ephemeral decode workspace to the actual page and context shape. | 没有符合公开收录标准的独立实验证据。 |
| G0395 | route:decode-graph-capture-buckets / Tune decode capture bucket granularity | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0396 | route:decode-hicache / Compare decode HiCache write-through against the decode radix control, retaining MTP compatibility. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0397 | route:decode-kv-compression-controls / Evaluate decoder cache tier, precision and allocation controls | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0398 | route:decode-local-control-broadcast / Evaluate local DPA control broadcast | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0399 | route:decode-megamoetp-fused-tail / Compare fused residual/RMSNorm tail | 没有符合公开收录标准的独立实验证据。 |
| G0400 | route:decode-moe-expert-halves-overlap / Compare expert-half overlap | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0401 | route:decode-moe-rank-count-balance / Evaluate demand-aware context balance once per-rank step and indexer traffic have been measured. | 没有符合公开收录标准的独立实验证据。 |
| G0402 | route:decode-moe-sdma-overlap / Compare SDMA overlap for decode MoE | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0403 | route:decode-moe-token-chunk-overlap / Compare token-chunked MoE overlap | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0404 | route:decode-mtp-graph-variant-selection / Reduce repeated host-bound graph selection when the supported target variants are genuinely equivalent. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0405 | route:decode-mxfp4-indexer-k-cache / Evaluate a supported target-layer MXFP4 indexer K-cache while retaining the required draft-layer format and acceptance. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0406 | route:decode-native-tuned-moe-implementation / Compare native Gluon MXFP4 MoE and existing Forge kernels on the actual target token-bucket range. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0407 | route:decode-other-engine-memory-recipe / Evaluate comparable ATOM memory layout and budget choices | 没有符合公开收录标准的独立实验证据。 |
| G0408 | route:decode-output-token-reserve / Clip estimated output token reservation | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0409 | route:decode-pd-prefill-interval / Sweep the supported decode prefill-schedule-interval at a fixed live load. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0410 | route:decode-prefill-complete-allocation / Evaluate late decode allocation on prefill completion | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0411 | route:decode-prefill-complete-validation / Validate late-allocation against effective attention DP size | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0412 | route:decode-quickreduce-int4 / Compare QuickReduce INT4 decode backend | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0413 | route:decode-radix-prefix-reuse / Evaluate decode radix cache and speculative suffix reuse | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0414 | route:decode-re-tokenization-gc / Evaluate decode retokenization and API GC changes | 没有符合公开收录标准的独立实验证据。 |
| G0415 | route:decode-request-count-weight / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0416 | route:decode-router-tokenizer-fd-balance / Compare scaling the API frontend independently from router fixes. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0417 | route:decode-running-graph-cap / Adjust decode running cap and compatible graph maximum | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0418 | route:decode-runshare-inflight-cap / Cap or skip non-running decode KV reservations | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0419 | route:decode-sparse-mla-compact-pool / Test supported compact or split KV views that avoid the measured large-pool sparse MLA slow path without reducing usable capacity unnecessarily. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0420 | route:decode-stream-interval / Adjust stream response interval | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0421 | route:decode-tokenizer-workers / Tune tokenizer worker count | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0422 | route:deferred-kv-release-unison / Synchronize deferred KV release across attention TP ranks | 没有符合公开收录标准的独立实验证据。 |
| G0423 | route:disable-profiler-on-prefill-overlap / Use a profiler-off control and validate priorities before interpreting a captured overlap timeline. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0424 | route:dpa-gather-ipc-kernel / Evaluate IPC gather/reduce against RCCL | 没有符合公开收录标准的独立实验证据。 |
| G0425 | route:dsa-backend-choice / Compare Triton, TileLang and aiter DSA backends | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0426 | route:dsa-fused-indexer / Compare native or shape-gated fused DSA indexer（原组合 serving 或未经验证的实验结论） | 移除旧 serving 结论；同一 ID 已重编为独立通过参考检查的算子工作集优化。 |
| G0427 | route:dsa-single-block-topk / Evaluate a single-block top-k backend | 没有符合公开收录标准的独立实验证据。 |
| G0428 | route:dsv41-aklr-kernel-bundle / Qualify AKLR kernel registration bundle on serving image | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0429 | route:dsv41-five-op-port / Qualify the five-operator Forge port in serving | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0430 | route:dsv41-router-consistent-hashing / Use conversation-consistent routing on the old gateway | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0431 | route:dsv41-router-metadata-tree / Enlarge the cache-aware gateway's prefix metadata tree | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0432 | route:dsv41-router-min-match-ratio / Evaluate minimum prefix-match ratio | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0433 | route:dsv41-router-pending-prefix-followers / Evaluate pending-prefix follower reservation | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0434 | route:dsv41-router-sticky-fallback / Compare sticky-binding fallback choices | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0435 | route:dsv41-router-worker-queue-limit / Evaluate routing worker queue limit | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0436 | route:dsv41-rust-router-kv-event / Evaluate Rust router with engine KV-event cache awareness | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0437 | route:dsv41-sparse-mla-exact64-guard / Qualify the exact64 sparse MLA MX_QK path | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0438 | route:failed-session-probe / Probe failed disaggregation sessions | 没有符合公开收录标准的独立实验证据。 |
| G0439 | route:gemm-prefill-bucket-retune / Evaluate bucketed prefill GEMM tuning | 没有符合公开收录标准的独立实验证据。 |
| G0440 | route:gemm-prefill-exact-retune / Evaluate exact prefill GEMM table tuning | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0441 | route:glm-decode-kernel-overlay / Integrate a shape-gated GLM decode kernel overlay | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0442 | route:hicache-async-store / Evaluate an asynchronous CPU KV tier | 没有符合公开收录标准的独立实验证据。 |
| G0443 | route:hicache-background-prewrite / Test background pre-write-back of evictable candidates without changing unique capacity or correctness. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0444 | route:hicache-batched-eviction-rewalk / Consider a batched write-back eviction walk only after preserving the exact traversal and numerical behavior. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0445 | route:hicache-copy-widening / Evaluate ROCm HiCache copy widening and K-only host pool | 没有符合公开收录标准的独立实验证据。 |
| G0446 | route:hicache-direct-io / Evaluate HiCache direct I/O and memory layout | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0447 | route:hicache-enable-host-tier / Enable a usable host KV tier | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0448 | route:hicache-evict-headroom / Evict KV with explicit headroom | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0449 | route:hicache-gtt-host-pool / Evaluate GTT host cache allocation | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0450 | route:hicache-host-capacity / Tune HiCache host capacity by rank and tier | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0451 | route:hicache-write-back / Compare HiCache write policies | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0452 | route:hicache-write-fence / Evaluate HiCache backup fence dependencies | 没有符合公开收录标准的独立实验证据。 |
| G0453 | route:hip-copy-stream-priority / Test high-priority or extra-queue HIP copy streams | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0454 | route:host-cache-share-engram-table / Share the immutable Engram host table between the prefill and decode legs using a verified common allocation. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0455 | route:host-kfd-memory-placement-and-thp / Evaluate the recorded allocation-placement and transparent-hugepage disable configuration on an authorized dedicated environment as a controlled combined arm. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0456 | route:host-kv-connector-selection / Compare the CPU-tier offload connector with the UMBP implementation at matched capacity. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0457 | route:host-kv-early-load / Test earlier host KV loading only at bounded admission and cache budgets. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0458 | route:host-kv-load-queue-isolation / Separate host-tier load and store work queues and defer store submission until inputs are ready. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0459 | route:host-kv-secondary-filesystem-tier / Evaluate secondary filesystem KV tier | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0460 | route:host-memory-numa-fragmentation-diagnosis / Evaluate a supported allocation-placement or pool-sizing adjustment under authorized exclusive deployment conditions. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0461 | route:host-registration-allocator-selection / Test a supported registered host-memory allocation route with explicit TTM/GTT accounting. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0462 | route:jit-grouped-topk-flag / Qualify grouped top-k JIT and graph behavior | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0463 | route:kv-layer-parallel-send / Evaluate parallel transfer by layer groups | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0464 | route:kv-nonfinal-event-placement / Re-evaluate non-final chunk transfer event placement | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0465 | route:mfma-layout-flydsl-mhc / Evaluate the compatible FlyDSL/split mHC implementations on actual graph-on mHC shapes and incumbent timing region. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0466 | route:mla-absorbed-bmm-batch-key / Include batch/head dimension in absorbed-BMM config lookup | 没有符合公开收录标准的独立实验证据。 |
| G0467 | route:moe-collective-channel-tuning / Sweep collective channels/protocol or queue budget only at the measured transfer size and concurrent workload. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0468 | route:moe-decode-column-split / Test a supported GEMM2 column split with early combine launch and verified stream ordering. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0469 | route:moe-ep-topology / Compare a supported expert-parallel placement against the currently validated tensor/data-parallel layout. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0470 | route:moe-fp8-combine / Test an FP8 combine/reduce-scatter implementation on supported MoE paths. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0471 | route:moe-mori-fp4-dispatch / Test FP4 dispatch on the actual MoRI decoding path while confirming the selected expert GEMM. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0472 | route:moe-pack-gather-tensors / Pack compatible gathered expert inputs into one communication call after measuring the actual gather implementation. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0473 | route:moe-prefill-chunk-overlap / Test intra-layer chunked MoE communication/computation overlap with controlled chunk sizing. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0474 | route:moe-prefill-fp4-dispatch / Quantize supported routed FP4 activations before the prefill all-gather. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0475 | route:moe-shared-expert-overlap / Compare shared-expert work on an auxiliary stream, with actual router and collective ordering. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0476 | route:mooncake-endpoint-qp-count / Evaluate supported queue-pair count per endpoint | 没有符合公开收录标准的独立实验证据。 |
| G0477 | route:mooncake-send-queue-depth / Tune RDMA work-request queue depth | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0478 | route:mooncake-sender-queue-shard / Hash room IDs into sender transfer queue shards | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0479 | route:mooncake-timeout / Evaluate Mooncake transport timeout tuning | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0480 | route:mtp-bf16-draft-gemm / Evaluate BF16 draft GEMM retuning | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0481 | route:mtp-index-share / Reuse DSA indexer selections across MTP draft iterations | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0482 | route:mtp-memory-disable / Evaluate disabling MTP as a decode capacity trade-off | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0483 | route:mtp-shared-experts-fusion-fix / Evaluate repaired draft shared-expert fusion | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0484 | route:muse-fooww-prefix-reuse / Enable the documented FOOWW reuse path | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0485 | route:muse-online-expert-placement / Evaluate online expert placement | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0486 | route:muse-prefill-decode-interval / Tune prefill/decode scheduling interval | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0487 | route:muse-reduce-scatter / Compare aiter reduce-scatter on the live-size message | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0488 | route:muse-tp8-a21-bundle / Evaluate TP8 A21 operating-point bundle | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0489 | route:muse-tp8-extattn-jrp-bundle / Evaluate the documented TP8 EXTATTN and JRP bundle | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0490 | route:muse-tp8-sdma / Restore the effective TP8 SDMA transfer setting（原草稿 serving 结论） | 历史草稿中的独立吞吐结论未满足公开门槛；本轮以新的有效运行时或有独立正确性验证的方向比较证据重编该解法。 |
| G0491 | route:muse-ulysses-prefill / Compare Ulysses prefill with the incumbent | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0492 | route:muse-ulysses-prefill-pipeline / Enable Ulysses prefill pipeline overlap | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0493 | route:muse-vllm-cpu-kv-tier / Add an appropriately sized vLLM CPU KV tier（原草稿 serving 结论） | 历史草稿中的独立吞吐结论未满足公开门槛；本轮以新的有效运行时或有独立正确性验证的方向比较证据重编该解法。 |
| G0494 | route:muse-vllm-gc-untracking / Evaluate bundled vLLM GC and chunk-untracking changes | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0495 | route:muse-vllm-hostonly-exact / Evaluate exact host-only metadata | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0496 | route:muse-vllm-swa-replay / Evaluate approximate SWA-cut replay | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0497 | route:muse-vllm-token-cap / Adjust vLLM batched-token cap | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0498 | route:offloaderv2-expert-groups / Tune CPU expert-group residency and onload | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0499 | route:offloaderv2-preshuffle-metadata / Preserve offloaded expert preshuffle metadata | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0500 | route:pd-adjust-pool-ratio / Rebalance prefill and decode allocation | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0501 | route:pd-cross-node-placement / Compare cross-node RDMA with same-node placement | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0502 | route:pd-cross-role-ready-port-configuration / Assign role/rank-specific readiness and event ports with verified ownership. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0503 | route:pd-pp4-dpa4-recipe / Compare a PP4 prefill and TP4/DPA4 decode recipe | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0504 | route:pd-tensor-width / Adjust tensor width and decode allocation | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0505 | route:pp-communication-overlap / Overlap prefill pipeline tensor communication | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0506 | route:pp-decouple-ring-send / Evaluate no-early-send PP ring scheduling | 没有符合公开收录标准的独立实验证据。 |
| G0507 | route:pp-skip-pure-chunk-comm / Evaluate skipped pure-chunk output communication | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0508 | route:prefill-api-template-render / Measure and reduce serialized chat-template render cost with a supported frontend execution path. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0509 | route:prefill-chunk-size / Tune actual per-rank prefill chunk size | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0510 | route:prefill-chunk-size-decrease / Reduce the prefill chunk or maximum batched-token budget at the measured request mix. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0511 | route:prefill-device-memory-fraction / Adjust prefill device KV memory budget | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0512 | route:prefill-dsa-topk-alignment / Align FP4 prefill indexer row stride to activate fast top-k | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0513 | route:prefill-dual-batch-overlap / Compare dual-batch overlap | 没有符合公开收录标准的独立实验证据。 |
| G0514 | route:prefill-engram-host-prefetch / Test a supported Engram host-row prefetch schedule only after measuring its exposure. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0515 | route:prefill-fused-query-projection-attention / Evaluate query-projection/attention fusion | 没有符合公开收录标准的独立实验证据。 |
| G0516 | route:prefill-grouped-topk-numerical-guard / Disable the specific incompatible grouped top-k setting after validating the actual affected path on the target image. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0517 | route:prefill-indexer-cta-budget / Sweep the indexer CTA resource budget on the real FP4 prefill workset. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0518 | route:prefill-memory-and-hicache-bundle / Evaluate prefill memory fraction and HiCache bundle | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0519 | route:prefill-moe-dp-pipeline-ep-shape / Compare an appropriate prefill expert/tensor placement with validated per-stage and memory feasibility. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0520 | route:prefill-native-fp8-q-attention / Prefer the compatible native FP8 query path when accurate conversion and routing are available; compare fused epilogues separately. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0521 | route:prefill-pipeline-layer-resplit / Evaluate an alternative model-appropriate PP layer split while retaining the same role and pipeline buffers. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0522 | route:prefill-pp-admission-backlog-backport / Compare upstream PP admission/backlog changes | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0523 | route:prefill-pp-async-depth / Tune pipeline async batch depth | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0524 | route:prefill-pp-proxy-tensor-stream-lifetime / Compare PP proxy-tensor stream lifetime fix | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0525 | route:prefill-query-projection-packed-epilogue / Pack query projection output stores | 没有符合公开收录标准的独立实验证据。 |
| G0526 | route:prefill-rmsnorm-mxfp8-quant-fusion / Evaluate a bit-equivalent fused query RMSNorm and MXFP8 quantization kernel for the actual scale rule. | 没有符合公开收录标准的独立实验证据。 |
| G0527 | route:prefill-router-cache-tiers / Expose usable host and device residency signals to a prefill-aware router and compare policy choices at the target workload. | 没有符合公开收录标准的独立实验证据。 |
| G0528 | route:prefill-runtime-dynamic-mxfp4-quant / Use a compatible dynamic-shape quantization kernel that avoids recompilation for every token count. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0529 | route:prefill-stage-workspace-backpressure / Investigate overlapping source-identified CPU preparation with pipeline forward execution under a measured prefill trace. | 没有符合公开收录标准的独立实验证据。 |
| G0530 | route:prefill-two-compute-stream-overlap / Compare two compute streams | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0531 | route:rdma-driver-backport-qualification / Qualify driver registration backport | 没有符合公开收录标准的独立实验证据。 |
| G0532 | route:router-breaker-threshold / Evaluate failure circuit-breaker threshold | 没有符合公开收录标准的独立实验证据。 |
| G0533 | route:router-decode-input-demand / Weight decode rank selection by input/KV demand | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0534 | route:router-decode-unpin / Leave decode session assignment flexible while retaining prefill affinity | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0535 | route:router-kv-aware-overlap-weights / Tune KV-aware router overlap weights | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0536 | route:router-nofile-limit / Raise the router container's authorized open-file limit to fit observed peak descriptor use. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0537 | route:router-prefill-guard-release / Release prefill routing accounting at completion | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0538 | route:router-prefill-score-alternatives / Compare measured prefill work-scoring policies | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0539 | route:router-prefill-session-affinity / Pin prefill sessions while leaving decode free | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0540 | route:router-prefill-tier-aware-score / Test host-aware prefill rank selection weighted by recoverable work and active demand. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0541 | route:router-tier-directory / Test separate GPU and host cache directory accounting | 没有符合公开收录标准的独立实验证据。 |
| G0542 | route:router-tokenization-off-event-loop / Move request tokenization from the router event loop to an appropriate worker pool. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0543 | route:runtime-pinned-revision-qualification / Qualify pinned runtime and required patch set | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0544 | route:runtime-trace-capture-memory-pressure / Compare profiling-off memory-pressure mitigation | 没有符合公开收录标准的独立实验证据。 |
| G0545 | route:same-node-rdma-loopback / Compare backend-verified RDMA loopback against same-node HIP transport. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0546 | route:sparse-mla-flydsl-ports / Evaluate scoped sparse MLA and DSA backend port candidates | 没有符合公开收录标准的独立实验证据。 |
| G0547 | route:sparse-mla-large-pool-path / Evaluate sparse MLA fallback with large KV pools | 没有符合公开收录标准的独立实验证据。 |
| G0548 | route:vllm-prefix-graph-cache-residency / Test disabling prefill graph capture together with the required UMBP tier size as an explicitly bundled arm. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0549 | route:vllm-swa-window-host-store / Consider storing the last SWA window with the host cache entry under the same admission and eviction policy. | 全部历史实战均未满足有效性、可比性或适用正确性要求。 |
| G0550 | source:F-10 / Optimize DeepSeek dense MXFP8 GEMM in the qualified operator workset | 该轮独立算子速度比未达到来源定义的噪声阈值，或缺少明确超出噪声波动的证据；不作为有效独立算子优化收录。 |
| G0551 | source:F-11 / Optimize DeepSeek dense MXFP8 GEMM in the qualified operator workset | 该轮独立算子速度比未达到来源定义的噪声阈值，或缺少明确超出噪声波动的证据；不作为有效独立算子优化收录。 |
| G0552 | source:F-12 / Optimize DeepSeek dense MXFP8 GEMM in the qualified operator workset | 该轮独立算子速度比未达到来源定义的噪声阈值，或缺少明确超出噪声波动的证据；不作为有效独立算子优化收录。 |
| G0553 | source:F-13 / Optimize DeepSeek routed A8W4 MoE in the qualified operator workset | 该轮独立算子速度比未达到来源定义的噪声阈值，或缺少明确超出噪声波动的证据；不作为有效独立算子优化收录。 |
| G0554 | source:F-14 / Optimize DeepSeek routed A8W4 MoE in the qualified operator workset | 该轮独立算子速度比未达到来源定义的噪声阈值，或缺少明确超出噪声波动的证据；不作为有效独立算子优化收录。 |
| G0555 | source:F-15 / Optimize DeepSeek routed A8W4 MoE in the qualified operator workset | 该轮独立算子速度比未达到来源定义的噪声阈值，或缺少明确超出噪声波动的证据；不作为有效独立算子优化收录。 |
| G0556 | source:F-29 / Qualify DeepSeek six-operator decode overlays | 模拟接受长度下的 serving 对照缺少对应独立输出门槛；已验证的算子与 in-process 证据另行保留。 |
| G0557 | source:F-30 / Qualify AKLR kernel registration bundle on serving image | 模拟接受长度下的 serving 对照缺少对应独立输出门槛；已验证的算子与 in-process 证据另行保留。 |
| G0558 | source:F-31 / Qualify AKLR kernel registration bundle on serving image | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0559 | source:F-32 / Qualify AKLR kernel registration bundle on serving image | 模拟接受长度下的 serving 对照缺少对应独立输出门槛；已验证的算子与 in-process 证据另行保留。 |
| G0560 | source:F-33 / Qualify AKLR kernel registration bundle on serving image | 模拟接受长度下的 serving 对照缺少对应独立输出门槛；已验证的算子与 in-process 证据另行保留。 |
| G0561 | source:F-34 / Qualify DeepSeek three-operator decode overlays | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0562 | source:F-35 / Qualify the five-operator Forge port in serving | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0563 | source:G-01 / Retune GEMM configurations for live sites | 操作归属存在争议，独立参考正确性及实际用途未确认。 |
| G0564 | source:G-02 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0565 | source:G-03 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0566 | source:G-04 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0567 | source:G-05 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0568 | source:G-06 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0569 | source:G-07 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0570 | source:R-01 / Use conversation-consistent routing on the old gateway | 旧版路由性能对照未见相同部署适用的独立正确性检查；不作为公开优化结论。 |
| G0571 | source:R-02 / Enlarge the cache-aware gateway's prefix metadata tree | 旧版路由性能对照未见相同部署适用的独立正确性检查；不作为公开优化结论。 |
| G0572 | source:R-03 / Evaluate Rust router with engine KV-event cache awareness | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0573 | source:R-04 / Evaluate routing worker queue limit | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0574 | source:R-05 / Evaluate minimum prefix-match ratio | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0575 | source:R-06 / Evaluate pending-prefix follower reservation | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0576 | source:R-07 / Compare sticky-binding fallback choices | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0577 | source:R-08 / Compare sticky-binding fallback choices | 只有早期队列观测和单次运行，尚未形成适用条件下有效且正确的成对结果。 |
| G0578 | source:T4-02 / Enable the documented FOOWW reuse path | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0579 | source:T4-03 / Evaluate a static expert placement permutation | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0580 | source:T4-05 / Evaluate a static expert placement permutation | 单次小增益或与其他内核变更混杂，未证明该优化有效。 |
| G0581 | source:T4-06 / Evaluate online expert placement | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0582 | source:T4-07 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0583 | source:T4-08 / Bracket the warm closed-loop concurrency knee | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0584 | source:T4-09 / Bracket the warm closed-loop concurrency knee | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0585 | source:T4-10 / Adjust stream response interval | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0586 | source:T4-11 / Tune prefill/decode scheduling interval | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0587 | source:T4-12 / Compare Ulysses prefill with the incumbent | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0588 | source:T4-13 / Compare aiter reduce-scatter on the live-size message | 仅有被搁置的微基准结果，未提供该算子的适用数值正确性验证。 |
| G0589 | source:T4-14 / Enable the documented FOOWW reuse path | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0590 | source:T4-15 / Bracket the warm closed-loop concurrency knee | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0591 | source:T4-16 / Enable Ulysses prefill pipeline overlap | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0592 | source:T4-17 / Compare shortest-prefill-first scheduling | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0593 | source:T8-01 / Evaluate TP8 A21 operating-point bundle | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0594 | source:T8-02 / Enable the documented FOOWW reuse path | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0595 | source:T8-03 / Tune HiCache host capacity by rank and tier | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0596 | source:T8-04 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0597 | source:T8-05 / Restore the effective TP8 SDMA transfer setting | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0598 | source:T8-06 / Evaluate the documented TP8 EXTATTN and JRP bundle | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0599 | source:T8-07 / Compare Ulysses prefill with the incumbent | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0600 | source:T8-08 / Evaluate a static expert placement permutation | 单次小增益或与其他内核变更混杂，未证明该优化有效。 |
| G0601 | source:T8-09 / Bracket the warm closed-loop concurrency knee | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0602 | source:T8-10 / Bracket the warm closed-loop concurrency knee | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0603 | source:V-01 / Add an appropriately sized vLLM CPU KV tier | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0604 | source:V-02 / Adjust vLLM batched-token cap | 原 Muse 旧摘要为模拟验收计时，暂未与适用正确性门槛和精确运行 ID 对账；需有原始可验证成功证据方可恢复。 |
| G0605 | source:V-04 / Optimize exact vLLM exthost metadata construction | 跨不同 GPU 半机的短测，未形成可靠同配置成对结果。 |
| G0606 | source:V-05 / Evaluate approximate SWA-cut replay | 存在已知数值、输出或实际质量门槛问题，当前记录不足以证明正确有效。 |
| G0607 | source:V-06 / Evaluate exact host-only metadata | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0608 | source:V-07 / Muse vLLM split LRU historical serving comparison | 该历史整机对照没有独立隔离验证的服务收益；独立通过差分正确性检查的 CPU 工作流结果另以新实战 ID 收录。 |
| G0609 | source:V-08 / Evaluate bundled vLLM GC and chunk-untracking changes | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0610 | source:case-ledger-01 / Compare native or shape-gated fused DSA indexer | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0611 | source:case-ledger-02 / Cap or skip non-running decode KV reservations | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0612 | source:case-ledger-03 / Cap or skip non-running decode KV reservations | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0613 | source:case-ledger-04 / Evaluate late decode allocation on prefill completion | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0614 | source:case-ledger-05 / Compare HiCache write policies | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0615 | source:case-ledger-06 / Tune HiCache host capacity by rank and tier | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0616 | source:case-ledger-07 / Tune tokenizer worker count | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0617 | source:case-ledger-08 / Hash room IDs into sender transfer queue shards | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0618 | source:case-ledger-09 / Tune CPU expert-group residency and onload | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0619 | source:case-ledger-10 / Tune actual per-rank prefill chunk size | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0620 | source:case-ledger-11 / Compare DCP with DPA decoder layout | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0621 | source:case-ledger-12 / Hash room IDs into sender transfer queue shards | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0622 | source:case-ledger-13 / Adjust decoder device KV budget within measured safe headroom | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0623 | source:case-ledger-14 / Tune CPU expert-group residency and onload | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0624 | source:case-ledger-15 / Adjust decoder device KV budget within measured safe headroom | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0625 | source:case-ledger-16 / Tune detokenizer worker count | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0626 | source:case-ledger-17 / Tune decode capture bucket granularity | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0627 | source:case-ledger-18 / Evaluate decode radix cache and speculative suffix reuse | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0628 | source:case-ledger-19 / Tune pipeline async batch depth | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0629 | source:case-ledger-20 / Evaluate HiCache direct I/O and memory layout | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0630 | source:case-ledger-21 / Tune actual per-rank prefill chunk size | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0631 | source:case-ledger-22 / Evaluate skipped pure-chunk output communication | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0632 | source:case-ledger-23 / Evaluate absorbed BMM Triton configs | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0633 | source:case-ledger-24 / Adjust decode running cap and compatible graph maximum | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0634 | source:case-ledger-25 / Evaluate FP8 and MXFP4 draft MoE precision | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0635 | source:case-ledger-26 / Adjust decoder device KV budget within measured safe headroom | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0636 | source:case-ledger-27 / Tune actual per-rank prefill chunk size | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0637 | source:case-ledger-28 / Bracket the warm closed-loop concurrency knee | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0638 | source:case-ledger-29 / Evaluate data-parallel LM head | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0639 | source:case-ledger-30 / Evaluate local DPA control broadcast | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0640 | source:case-ledger-31 / Compare native or shape-gated fused DSA indexer | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0641 | source:case-ledger-32 / Compare QuickReduce INT4 decode backend | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0642 | source:case-ledger-33 / Evaluate blocking rather than busy polling in the DP controller | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0643 | source:case-ledger-34 / Evaluate a single-block top-k backend / Evaluate supported queue-pair count per endpoint | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0644 | source:concurrency-01 / Bracket the warm closed-loop concurrency knee | 旧版模拟验收性能链包含已知真实输出错误，或对应配置从未进行适用独立正确性验证。 |
| G0645 | source:concurrency-02 / Bracket the warm closed-loop concurrency knee | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0646 | source:context-enablers-02 / Evaluate absorbed BMM Triton configs | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0647 | source:context-enablers-03 / Chunk large HiCache host registrations | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0648 | source:context-enablers-05 / Preserve offloaded expert preshuffle metadata | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0649 | source:context-enablers-06 / Validate late-allocation against effective attention DP size | 只有启动记录，缺少所述调度方法的正确有效验证。 |
| G0650 | source:context-enablers-07 / Use pipeline parallel prefill with a measured stage split | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0651 | source:context-enablers-10 / Select working same-node HIP IPC transport | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0652 | source:context-enablers-11 / Synchronize deferred KV release across attention TP ranks | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0653 | source:context-follow-up-01 / Adjust decoder device KV budget within measured safe headroom | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0654 | source:context-follow-up-02 / Adjust prefill device KV memory budget | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0655 | source:context-follow-up-03 / Evict KV with explicit headroom | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0656 | source:context-follow-up-04 / Evaluate bucketed prefill GEMM tuning | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0657 | source:context-follow-up-05 / Evaluate IPC gather/reduce against RCCL | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0658 | source:context-follow-up-06 / Evaluate an asynchronous CPU KV tier | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0659 | source:context-follow-up-07 / Compare native or shape-gated fused DSA indexer / Evaluate decode retokenization and API GC changes / Evaluate HiCache backup fence dependencies / Evaluate no-early-send PP ring scheduling | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0660 | source:context-follow-up-08 / Evaluate sparse MLA fallback with large KV pools | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0661 | source:context-follow-up-09 / Rebalance prefill and decode allocation / Compare expert-parallel width under DCP | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0662 | source:context-follow-up-10 / Evaluate index-K residency sharding under DCP / Seed the required draft KV using compatible prefill MTP settings | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0663 | source:context-follow-up-11 / Evaluate supported queue-pair count per endpoint / Evaluate a single-block top-k backend / Evaluate failure circuit-breaker threshold / Evaluate decode chunked-prefill scheduling | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0664 | source:context-follow-up-12 / Source follow-up proposal and rationale. Applicable route references are retained; a proposed or held direction supplies no measured outcome. | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0665 | source:context-follow-up-13 / Re-evaluate non-final chunk transfer event placement / Qualify custom all-reduce on the speculative graph path | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0666 | source:context-headlines-01 / Cache device metadata and schedule DCP KV gather | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0667 | source:context-headlines-02 / Compare HiCache write policies | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0668 | source:context-headlines-03 / Integrate a shape-gated GLM decode kernel overlay | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0669 | source:context-headlines-04 / Compare cross-node RDMA with same-node placement | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0670 | source:context-headlines-05 / Compare shortest-prefill-first scheduling | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0671 | source:context-headlines-06 / Tune tokenizer worker count | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0672 | source:context-headlines-07 / Pin prefill sessions while leaving decode free | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0673 | source:context-headlines-08 / Use pipeline parallel prefill with a measured stage split | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0674 | source:context-headlines-09 / Weight decode rank selection by input/KV demand | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0675 | source:context-headlines-10 / Hash room IDs into sender transfer queue shards | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0676 | source:context-headlines-11 / Tune speculative draft depth | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0677 | source:context-headlines-12 / Evict KV with explicit headroom | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0678 | source:context-headlines-13 / Tune pipeline async batch depth | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G0679 | source:context-measurement-confounds-01 / Bracket the warm closed-loop concurrency knee | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0680 | source:context-measurement-confounds-02 / Bracket the warm closed-loop concurrency knee | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0681 | source:context-measurement-confounds-03 / Bracket the warm closed-loop concurrency knee | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0682 | source:context-measurement-confounds-04 / Compare cross-node RDMA with same-node placement | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0683 | source:context-measurement-confounds-05 / Integrate a shape-gated GLM decode kernel overlay | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0684 | source:context-measurement-confounds-06 / Work around affected driver weight-load or debug-agent failure | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0685 | source:context-measurement-confounds-07 / Compare cross-node RDMA with same-node placement | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0686 | source:context-measurement-confounds-08 / Adjust decoder device KV budget within measured safe headroom | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0687 | source:context-quality-hazards-01 / Overlap prefill pipeline tensor communication | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0688 | source:context-quality-hazards-02 / Tune pipeline async batch depth | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0689 | source:context-quality-hazards-03 / Qualify custom all-reduce on the speculative graph path / Evaluate DCP custom all-reduce | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0690 | source:context-quality-hazards-04 / Qualify fused collective and QK normalization paths | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0691 | source:context-quality-hazards-05 / Integrate a shape-gated GLM decode kernel overlay | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0692 | source:context-quality-hazards-06 / Cache device metadata and schedule DCP KV gather | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0693 | source:context-quality-hazards-07 / Reuse DSA indexer selections across MTP draft iterations | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0694 | source:context-quality-hazards-08 / Seed the required draft KV using compatible prefill MTP settings | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0695 | source:context-quality-hazards-09 / Tune speculative draft depth / Evaluate FP8 and MXFP4 draft MoE precision | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0696 | source:decision-busy-host-or-blocked-device / Tune tokenizer worker count / Remove unnecessary per-step host scalar reads in EAGLE verify / Evict KV with explicit headroom | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0697 | source:decision-cache-affinity-or-load-distribution / Pin prefill sessions while leaving decode free / Weight decode rank selection by input/KV demand / Enlarge the cache-aware gateway's prefix metadata tree | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0698 | source:decision-choose-the-cheapest-profile / Integrate a shape-gated GLM decode kernel overlay / Optimize the served DeepSeek mHC boundary / Optimize DeepSeek DSA indexer | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0699 | source:decision-cliff-and-score-collapse / Bracket the warm closed-loop concurrency knee | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0700 | source:decision-collective-or-compute / Evaluate DCP custom all-reduce / Compare all-to-all and gather/reduce-scatter DCP backend / Evaluate a static expert placement permutation | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0701 | source:decision-decode-kv-or-step-rate / Adjust decoder device KV budget within measured safe headroom / Weight decode rank selection by input/KV demand / Compare DCP with DPA decoder layout / Adjust decode running cap and compatible graph maximum | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0702 | source:decision-deployment-topology-or-version / Compare cross-node RDMA with same-node placement / Isolate same-node P/D ROCr/CLR process identities / Align same-node IPC and port allocation | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0703 | source:decision-dsv41-capture-window-coverage / Qualify DeepSeek three-operator decode overlays / Optimize the served DeepSeek mHC boundary | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0704 | source:decision-dsv41-gemm-dispatch-after-tuning / Retune GEMM configurations for live sites / Optimize DeepSeek dense MXFP8 GEMM | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0705 | source:decision-dsv41-preserve-real-routing-in-worksets / Optimize DeepSeek DSA indexer / Optimize DeepSeek routed A8W4 MoE | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0706 | source:decision-host-lru-compaction-vs-recompute-storm / Split vLLM host cache LRU compaction / Evaluate exact host-only metadata | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0707 | source:decision-host-tier-capacity-vs-prefill-batch-cap / Add an appropriately sized vLLM CPU KV tier / Adjust vLLM batched-token cap | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0708 | source:decision-kernel-score-or-real-step-win / Integrate a shape-gated GLM decode kernel overlay / Compare split DCP indexer merge implementations / Qualify DeepSeek six-operator decode overlays / Qualify AKLR kernel registration bundle on serving image | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0709 | source:decision-kv-wait-or-wire / Cache device metadata and schedule DCP KV gather / Hash room IDs into sender transfer queue shards / Pin Mooncake rails by actual GPU/NIC identity / Compare cross-node RDMA with same-node placement | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0710 | source:decision-prefill-capacity-or-prefill-compute / Adjust prefill device KV memory budget / Tune HiCache host capacity by rank and tier / Tune CPU expert-group residency and onload / Tune actual per-rank prefill chunk size | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0711 | source:decision-prefill-rank-skew-or-pool-balance / Use pipeline parallel prefill with a measured stage split / Compare shortest-prefill-first scheduling / Rebalance prefill and decode allocation | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0712 | source:decision-rdma-registration-double-charge / Use GEM-backed KV to avoid the affected KFD DMA-BUF double charge | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0713 | source:decision-retune-gemm-or-fix-selection / Retune GEMM configurations for live sites / Evaluate bucketed prefill GEMM tuning | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0714 | source:decision-speculation-gain-or-correctness / Tune speculative draft depth / Seed the required draft KV using compatible prefill MTP settings / Reuse DSA indexer selections across MTP draft iterations / Qualify custom all-reduce on the speculative graph path | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0715 | source:decision-swa-exact-metadata-vs-approximate-replay / Optimize exact vLLM exthost metadata construction / Evaluate approximate SWA-cut replay | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0716 | source:decision-swa-reuse-at-the-concurrency-knee / Enable the documented FOOWW reuse path / Evaluate the public Muse C58 recipe as a bundle | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0717 | source:decision-transfer-lessons-across-layouts / Compare PD with colocated TP4/DPA4 / Enable the documented FOOWW reuse path / Add an appropriately sized vLLM CPU KV tier | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0718 | source:decision-ulysses-pipeline-vs-remaining-prefill-stall / Enable Ulysses prefill pipeline overlap / Compare Ulysses prefill with the incumbent | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0719 | source:decode-admission-01 / Evaluate late decode allocation on prefill completion | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0720 | source:decode-admission-02 / Cap or skip non-running decode KV reservations | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0721 | source:decode-admission-03 / Cap or skip non-running decode KV reservations | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0722 | source:decode-admission-04 / Clip estimated output token reservation | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0723 | source:decode-admission-05 / Clip estimated output token reservation | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0724 | source:decode-admission-06 / Evaluate decode chunked-prefill scheduling | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0725 | source:decode-collectives-01 / Qualify custom all-reduce on the speculative graph path | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0726 | source:decode-collectives-03 / Qualify fused collective and QK normalization paths | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0727 | source:decode-collectives-04 / Compare QuickReduce INT4 decode backend | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0728 | source:decode-collectives-06 / Evaluate data-parallel LM head | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0729 | source:decode-collectives-07 / Evaluate local DPA control broadcast | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0730 | source:decode-collectives-08 / Evaluate IPC gather/reduce against RCCL | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0731 | source:decode-frontend-01 / Tune tokenizer worker count | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0732 | source:decode-frontend-02 / Tune detokenizer worker count | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0733 | source:decode-frontend-03 / Adjust stream response interval | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0734 | source:decode-frontend-04 / Evaluate blocking rather than busy polling in the DP controller | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0735 | source:decode-frontend-05 / Evaluate decode retokenization and API GC changes | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0736 | source:decode-frontend-06 / Remove unnecessary per-step host scalar reads in EAGLE verify | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0737 | source:decode-graphs-01 / Adjust decode running cap and compatible graph maximum | 只测到组合结果或捕获覆盖变化，缺少适用正确性门槛和可归因的优化效果。 |
| G0738 | source:decode-graphs-02 / Adjust decode running cap and compatible graph maximum | 只测到组合结果或捕获覆盖变化，缺少适用正确性门槛和可归因的优化效果。 |
| G0739 | source:decode-graphs-03 / Adjust decode running cap and compatible graph maximum | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 |
| G0740 | source:decode-graphs-04 / Tune decode capture bucket granularity | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0741 | source:decode-graphs-05 / Adjust decode running cap and compatible graph maximum | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0742 | source:decode-graphs-06 / Adjust decode running cap and compatible graph maximum | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0743 | source:decode-graphs-07 / Tune decode capture bucket granularity | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0744 | source:decode-layout-01 / Compare DCP with DPA decoder layout | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0745 | source:decode-layout-03 / Evaluate DCP custom all-reduce | 存在已知 custom all-reduce 输出损坏，当前目标路径的适用正确性证据不足。 |
| G0746 | source:decode-layout-05 / Compare split DCP indexer merge implementations | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0747 | source:decode-layout-06 / Compare split DCP indexer merge implementations | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0748 | source:decode-layout-08 / Compare all-to-all and gather/reduce-scatter DCP backend | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0749 | source:decode-layout-09 / Compare expert-parallel width under DCP | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0750 | source:decode-layout-10 / Evaluate transferable DCP improvements from the ATOM recipe | 仅有其他引擎的二手结果，源资料未复现所述可迁移方法。 |
| G0751 | source:decode-layout-11 / Compare DCP with DPA decoder layout | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0752 | source:decode-layout-12 / Evaluate index-K residency sharding under DCP | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0753 | source:deployment-01 / Compare cross-node RDMA with same-node placement | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 |
| G0754 | source:deployment-02 / Adjust tensor width and decode allocation | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0755 | source:deployment-03 / Adjust tensor width and decode allocation | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 |
| G0756 | source:deployment-04 / Rebalance prefill and decode allocation | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0757 | source:deployment-05 / Rebalance prefill and decode allocation | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0758 | source:deployment-06 / Compare a PP4 prefill and TP4/DPA4 decode recipe | 旧版模拟验收性能链包含已知真实输出错误，或对应配置从未进行适用独立正确性验证。 |
| G0759 | source:deployment-07 / Compare PD with colocated TP4/DPA4 | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0760 | source:deployment-08 / Compare aggregated write-back and memory bundle | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0761 | source:deployment-09 / Tune aggregated prefill delay passes | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0762 | source:deployment-10 / Compare DP speculative-prefill coordination | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0763 | source:deployment-11 / Tune aggregated prefill delay passes | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0764 | source:deployment-12 / Test an aggregated prefill running cap | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0765 | source:deployment-13 / Physical GPU/NIC locality is a reusable placement and diagnostic rule. Single-NUMA GPU quad + its NUMA-local NICs; route around node defects. Rule (GPU_n &lt;-&gt; NIC_n is NUMA-local); | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0766 | source:dsv41-c320-baseline / Qualify DeepSeek six-operator decode overlays / Qualify AKLR kernel registration bundle on serving image | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0767 | source:dsv41-c320-corrected-overlay-aklr / Qualify AKLR kernel registration bundle on serving image | 对照为已修正的不同内核组合，无法证明该独立方案有效。 |
| G0768 | source:dsv41-c320-load-shapes / Optimize the served DeepSeek mHC boundary / Optimize DeepSeek DSA indexer | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0769 | source:dsv41-c320-workset-parity / Optimize the served DeepSeek mHC boundary / Optimize production DeepSeek sparse MLA / Optimize DeepSeek DSA indexer / Optimize DeepSeek dense MXFP8 GEMM / Optimize DeepSeek routed A8W4 MoE | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0770 | source:dsv41-mxqk-exact64-guard / Qualify the exact64 sparse MLA MX_QK path | 存在已知数值、输出或实际质量门槛问题，当前记录不足以证明正确有效。 |
| G0771 | source:expert-offload-01 / Tune CPU expert-group residency and onload | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0772 | source:expert-offload-02 / Tune CPU expert-group residency and onload | 旧阶段组数调整仅有模拟时序及单次部署结果，未证明对应候选正确。 |
| G0773 | source:expert-offload-03 / Tune CPU expert-group residency and onload | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0774 | source:expert-offload-04 / Tune CPU expert-group residency and onload | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0775 | source:expert-offload-05 / Tune CPU expert-group residency and onload | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0776 | source:expert-offload-06 / Preserve offloaded expert preshuffle metadata | 存在已知数值、输出或实际质量门槛问题，当前记录不足以证明正确有效。 |
| G0777 | source:glm-dpa-three-kernel-a1 / Integrate a shape-gated GLM decode kernel overlay | 该独立模拟 serving 记录未验证真实输出，且同组存在未解释的请求错误；仅另行保留通过参考检查的算子证据。 |
| G0778 | source:glm-dpa-three-kernel-a2 / Integrate a shape-gated GLM decode kernel overlay | 存在已知数值、输出或实际质量门槛问题，当前记录不足以证明正确有效。 |
| G0779 | source:glm52-public-vllm-p4d4 / Rebalance prefill and decode allocation | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0780 | source:hello_env_facts / Environment smoke fixture; public hello-world and tooling-preflight cover the setup procedure. | 原来源存在待验证或发布边界问题。 |
| G0781 | source:hello_env_report_smc300x / Same environment report appears in staging and release; the public hello-world package and tooling-preflight cover its role. | 原来源存在待验证或发布边界问题。 |
| G0782 | source:hierarchical-cache-01 / Enable a usable host KV tier | 来源未确立可采用的成功优化方案或适用正确性验证；已记录的观察不足以证明实际效果。 |
| G0783 | source:hierarchical-cache-02 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0784 | source:hierarchical-cache-03 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0785 | source:hierarchical-cache-04 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0786 | source:hierarchical-cache-05 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0787 | source:hierarchical-cache-06 / Tune HiCache host capacity by rank and tier | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0788 | source:hierarchical-cache-07 / Compare HiCache write policies | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0789 | source:hierarchical-cache-08 / Compare HiCache write policies | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0790 | source:hierarchical-cache-09 / Evaluate HiCache direct I/O and memory layout | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0791 | source:hierarchical-cache-10 / Evict KV with explicit headroom | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0792 | source:hierarchical-cache-11 / Evaluate HiCache backup fence dependencies | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0793 | source:hierarchical-cache-13 / Evaluate GTT host cache allocation | 来源未确立可采用的成功优化方案或适用正确性验证；已记录的观察不足以证明实际效果。 |
| G0794 | source:hierarchical-cache-14 / Evaluate ROCm HiCache copy widening and K-only host pool | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0795 | source:hierarchical-cache-15 / Evaluate an asynchronous CPU KV tier | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0796 | source:kernels-01 / Integrate a shape-gated GLM decode kernel overlay | 存在已知数值、输出或实际质量门槛问题，当前记录不足以证明正确有效。 |
| G0797 | source:kernels-02 / Compare split DCP indexer merge implementations | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0798 | source:kernels-03 / Evaluate DCP split-K sparse MLA overlay | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0799 | source:kernels-04 / Select a qualified TopK V2 path | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0800 | source:kernels-06 / Evaluate a single-block top-k backend | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0801 | source:kernels-07 / Compare native or shape-gated fused DSA indexer | 旧引擎或组合比较未提供该有效候选的适用正确性门槛记录。 |
| G0802 | source:kernels-08 / Compare native or shape-gated fused DSA indexer | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0803 | source:kernels-09 / Compare native or shape-gated fused DSA indexer | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0804 | source:kernels-10 / Compare Triton, TileLang and aiter DSA backends | 旧引擎或组合比较未提供该有效候选的适用正确性门槛记录。 |
| G0805 | source:kernels-11 / Compare Triton, TileLang and aiter DSA backends | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0806 | source:kernels-12 / Retune GEMM configurations for live sites | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0807 | source:kernels-13 / Evaluate exact prefill GEMM table tuning / Evaluate bucketed prefill GEMM tuning | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0808 | source:kernels-14 / Evaluate absorbed BMM Triton configs | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0809 | source:kernels-16 / Qualify grouped top-k JIT and graph behavior | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0810 | source:kernels-17 / Evaluate sparse MLA fallback with large KV pools | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0811 | source:kernels-18 / Operator roofline accounts for observed bandwidth-bound MoE and estimated limited headroom; there is no recorded solution arm in this row. MoE kernel work. MXFP4 MoE is bytes-bound | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0812 | source:kernels-19 / Evaluate scoped sparse MLA and DSA backend port candidates | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0813 | source:kv-transfer-03 / Evaluate Mooncake transport timeout tuning | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0814 | source:kv-transfer-04 / Probe failed disaggregation sessions | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0815 | source:kv-transfer-06 / Evaluate supported queue-pair count per endpoint | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0816 | source:kv-transfer-07 / These flags were read nowhere in the built engine; the results were void. Verify runtime configuration and actual dispatch. `MC_DISABLE_HIP_TRANSPORT`, `MOONCAKE_DISABLE_HIP_DMABUF | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0817 | source:kv-transfer-09 / Test high-priority or extra-queue HIP copy streams | 来源未确立可采用的成功优化方案或适用正确性验证；已记录的观察不足以证明实际效果。 |
| G0818 | source:kv-transfer-11 / The shim was log-only. It captures transfer call evidence for the sender-timing diagnosis. hipMemcpyAsync shim (log-only). 21,280 vs 21,289 (neutral, as intended) (neutral · E). Re | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0819 | source:kv-transfer-12 / Hash room IDs into sender transfer queue shards | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0820 | source:kv-transfer-13 / Re-evaluate non-final chunk transfer event placement | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0821 | source:kv-transfer-14 / Evaluate parallel transfer by layer groups | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0822 | source:kv-transfer-15 / Re-evaluate non-final chunk transfer event placement | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0823 | source:kv-transfer-18 / Evaluate decode radix cache and speculative suffix reuse | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0824 | source:kv-transfer-19 / Evaluate decode radix cache and speculative suffix reuse | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0825 | source:kv-transfer-20 / Leave decode session assignment flexible while retaining prefill affinity | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0826 | source:kv-transfer-21 / Compare decode HiCache write-through against the decode radix control, retaining MTP compatibility. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0827 | source:kv-transfer-22 / KV checksum is a correctness gate and a potentially expensive instrumentation path. `--disaggregation-enable-kv-checksum`. 13.2 s JIT on first call; 2-5 ms/request idle, up to ~200 | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0828 | source:memory-budget-01 / Adjust decoder device KV budget within measured safe headroom | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0829 | source:memory-budget-02 / Adjust decoder device KV budget within measured safe headroom | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0830 | source:memory-budget-03 / Adjust decoder device KV budget within measured safe headroom | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0831 | source:memory-budget-05 / Compare allocator segment and garbage-collection controls | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0832 | source:memory-budget-06 / Evaluate disabling MTP as a decode capacity trade-off | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0833 | source:memory-budget-07 / Version-dependent DSA index-K elision is an actual configuration/compatibility observation, not an eligible PD optimization without support. DSA index-K elision under PD. Version-d | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0834 | source:memory-budget-08 / Evaluate decoder cache tier, precision and allocation controls | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0835 | source:memory-budget-09 / Evaluate comparable ATOM memory layout and budget choices | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0836 | source:memory-budget-10 / Evaluate FP8 for non-expert weights | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0837 | source:memory-budget-11 / Observed resource failures and free-memory envelopes form a diagnostic guard at the captured graph state. Guard metric: free memory after graph capture. Aborts (HSA out-of-resource | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0838 | source:memory-budget-12 / Evaluate role-specific scratch reclaim policy | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0839 | source:memory-budget-13 / Measured custom AR buffer charge is a memory-inventory fact relevant to decoder headroom. Custom AR buffers (DCP decode). 14.03 GiB/GPU charged before KV sizing (KV -8.9 %) (info · | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0840 | source:mtp-01 / Tune speculative draft depth | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0841 | source:mtp-02 / Evaluate FP8 and MXFP4 draft MoE precision | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G0842 | source:mtp-03 / Evaluate FP8 and MXFP4 draft MoE precision | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0843 | source:mtp-04 / Evaluate BF16 draft GEMM retuning | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0844 | source:mtp-05 / Evaluate repaired draft shared-expert fusion | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0845 | source:mtp-06 / Reuse DSA indexer selections across MTP draft iterations | 不同配置中效果不稳定，且存在已知故障路径；缺少成功候选的适用门槛证据。 |
| G0846 | source:mtp-08 / Forced acceptance is a timing harness with an echoed gauge, not a native model improvement. `SGLANG_SIMULATE_ACC_LEN` (3.61 K5 / 2.99 K3). Not a lever: forces the accept count. Rea | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0847 | source:pdx-muse-tp8-kernel-composition / Evaluate the documented TP8 EXTATTN and JRP bundle | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0848 | source:pdx-muse-tp8-kv-topology / Evaluate TP8 A21 operating-point bundle | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0849 | source:pdx-muse-tp8-sdma-baseline / Restore the effective TP8 SDMA transfer setting | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G0850 | source:pr21-D1 / At c768 D is at its KV limit but is not the main queue point. | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 保留待实证复核。 |
| G0851 | source:pr21-D10 / The k18 OOM is workspace growth from the recompute chunk (rows &lt; 4096), or comes from context-driven buffers, preemption, the graph pool or Mooncake. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0852 | source:pr21-D12 / Reserve a tested contiguous runtime allocation cushion before scoring; investigate correct sampler warm-up sizing separately. | 已经有适用的规范解法或成功实测范围，避免重复计分。Additional KV/GMU headroom around k23 not independently positive; existing successful reserve action already handles allocator pressure. 对应范围：`decode-prewarm-allocator-reserve`。 |
| G0853 | source:pr21-D13 / Adjust decoder device KV budget within measured safe headroom | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0854 | source:pr21-D14 / `PYTORCH_HIP_ALLOC_CONF=expandable_segments` on D keeps the full KV gain (+11%). | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0855 | source:pr21-D15 / Sweep the supported decode prefill-schedule-interval at a fixed live load. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0856 | source:pr21-D16 / CPU or async-scheduling overhead, or D DP imbalance, is a lever. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0857 | source:pr21-D17 / k07 decode kernels (c32 single-kernel top-k, vllm#65742; c33 FlyDSL fp8 sparse MLA, aiter#8366) save about 1 ms per step. | 原组合 E2E 测试仍不支持单项加速归因。本轮收录两个独立算子实测的有效范围，原部署记录缺失已登记。 |
| G0858 | source:pr21-D18 / Evaluate the compatible FlyDSL/split mHC implementations on actual graph-on mHC shapes and incumbent timing region. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0859 | source:pr21-D19 / Evaluate the compatible FlyDSL/split mHC implementations on actual graph-on mHC shapes and incumbent timing region. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0860 | source:pr21-D2 / D is near its ceiling (step ~23 ms + 0.37 ms/request), so fixing P alone gains at most +5-9%, and passing 500k requires changing D. | 源研究结论否定了原优化主张。 原研究结论：refuted (first half) / partial (second half)。 |
| G0861 | source:pr21-D20 / Evaluate the compatible Gluon paged-MQA logits implementation on actual sparse-indexer decode shapes. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0862 | source:pr21-D21 / Engram lookup exposes 3-4 ms per step in decode on slow nodes. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Engram slow-host exposure is a component diagnosis rather than successful intervention. Use host memory observations and qualified VMM/sharing solutions. 对应范围：`trace-analysis`。 |
| G0863 | source:pr21-D22 / D got faster after the Engram HIP VMM change because 2 MiB mapping lowers TLB cost. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0864 | source:pr21-D23 / Reuse of D-generated KV, D prefix cache, or skip-draft-instead-of-preempt helps. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0865 | source:pr21-D24 / Evaluate decoder cache tier, precision and allocation controls | 源研究结论否定了原优化主张。 原研究结论：refuted (NVFP4 untested)。 |
| G0866 | source:pr21-D25 / B300 settings (`VLLM_MAX_ASYNC_KV_ADMITS_PER_STEP`, V2 runner, retention-interval, P-side PSI/max-num-seqs, `disable_eagle_block_drop`, `VLLM_COMPILE`) matter for us. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0867 | source:pr21-D26 / Evaluate the recorded allocation-placement and transparent-hugepage disable configuration on an authorized dedicated environment as a controlled combined arm. / Adjust decode running cap and compatible graph maximum | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0868 | unadmitted-scope:pr21-D27 / MoRI FP4 对全部 EP 布局的独立吞吐收益 | 实际 full-layer 测试验证了指定 EP2 FP4 dispatch，端到端对照还包含 bounded-copy combine。已收录独立 operator 范围。 |
| G0869 | source:pr21-D28 / Evaluate a supported MoRI pull-based P2P combine against the active push combine. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0870 | source:pr21-D3 / Increase or adapt decode graph capture coverage to include measured production verify shapes. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0871 | source:pr21-D5 / Adjust decoder device KV budget within measured safe headroom | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0872 | source:pr21-D6 / At c928 D is limited by compute per step, not KV. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Correct k24 at C928/C960 D compute-bound rather than KV exhausted, a decision premise for kernel optimization. 对应范围：`queue-residence`。 |
| G0873 | source:pr21-D8 / D holds about 16 GiB of non-torch memory that could be reclaimed (RCCL/aiter/HIP buffers). | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0874 | source:pr21-D9 / Tune decode max-num-batched-tokens and max-num-seqs with explicit post-graph workspace accounting. | 已经有适用的规范解法或成功实测范围，避免重复计分。Reducing max-num-seqs512 increases capacity but original isolated k18 OOM; qualified k23 adds reserve and correct gate. Retain successful coupled solution. 对应范围：`decode-prewarm-allocator-reserve`。 |
| G0875 | source:pr21-G1 / Warmup aborts at the AgentX phase switch are caused by (a) the 1800 s grace period, (b) reuse of idle keep-alive connections, or (c) bursts of large concurrent requests. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0876 | unadmitted-scope:pr21-G11 / NUMA interleave 的独立效果及全部 KFD eviction 改善归因 | 后续核实该运行环境的 VMM interleave 没有实际控制物理页放置。已收录本进程 THP fault/compaction 的实测改善及有效服务运行。 |
| G0877 | source:pr21-G12 / An exclusive node plus THP_OFF is enough. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0878 | source:pr21-G14 / Startup engine evictions (80-88 s) with the VMM pool come from TTM swapping at ~800 GiB. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0879 | source:pr21-G15 / The GPU-spin decode deadlock (R5/R11/R18) is (a) KFD eviction, (b) a paused DP rank not woken (fixed by `dp_never_pause`), (c) collective-count drift between ranks, or (d) a queue/ | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0880 | source:pr21-G16 / For the affected runtime, test disabling the profiler registration/interception path and separately confirm classic versus segmented graph behavior. | 已经有适用的规范解法或成功实测范围，避免重复计分。Classic executor masks segmented-graph failure but has cost and heap crash; validated G17 profiler-registration/intercept fix retains segmented path. No separate classic optimization. 对应范围：`hip-graph-intercept-queue`。 |
| G0881 | source:pr21-G18 / Decode-hang suspects (padding/graph-size mismatch, `fp8_combine_g` send/recv, aux priority) or AgentX warmup dummy steps trigger G17. | 源研究结论否定了原优化主张。 原研究结论：refuted (trigger inconclusive)。 |
| G0882 | source:pr21-G19 / The InterceptQueue staging-buffer overflow (vLLM #56521) explains the classic-path heap crash; P also needs the env fix. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0883 | source:pr21-G20 / The 11-20 decode DP2 hang (1 of 4 runs) is a timing race or a GPU fault on one card. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0884 | source:pr21-G21 / The 11-18 GLM KFD evictions came from decode VRAM pressure rather than registered host memory. | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G0885 | source:pr21-G22 / First-round slowness on a new node: (a) a startup transient, (b) attention/CPU, (c) KFD evictions, (d) co-located load, (e) THP. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0886 | source:pr21-G23 / Evaluate a supported allocation-placement or pool-sizing adjustment under authorized exclusive deployment conditions. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Correlate initial host order-10 free blocks with long-running step slowdown; O/010 vs Q/010 and subsequent O/050 show node-selection/measurement validity. Mechanism inferred, not evidence to run memory priming on production peers; latest first-round policy supersedes stale comparison practice. 对应范围：`agentx_experiment_review; tooling-preflight`。 |
| G0887 | source:pr21-G24 / The historical-cluster-b deficit vs historical-cluster-a comes from co-tenant compaction evicting the remaining userptr. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Co-tenant compaction/migration aligns with stalls. VMM, UVA conversion and shared tables already corrective routes; no separate positive intervention here. 对应范围：`host-vmm-kfd-eviction; host-engram-cross-leg-shared-table`。 |
| G0888 | source:pr21-G25 / The FP4 dequant helper is correct (earlier validation passed). | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0889 | source:pr21-G26 / Two stacks can run in parallel on one node; historical-node-05 is a persistently slow-P node; starting directly at golden gives a different D KV size. | 源研究结论否定了原优化主张。 原研究结论：refuted (others inconclusive/untested)。 |
| G0890 | source:pr21-G3 / Ultra-long first-wave requests returning empty content co-occur with the resets. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0891 | source:pr21-G4 / The "DP2 deadlock" is (a) a profiler/steplog confound, (b) a vLLM cross-DP negotiation mismatch, or (c) login-node-style proactive compaction. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0892 | source:pr21-G5 / The GPU-idle "deadlock", whole-node stalls and per-cycle stalls are one phenomenon: KFD queue eviction triggered by page migration of userptr-registered host memory (Engram ~189 Gi | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 保留待实证复核。 |
| G0893 | source:pr21-G7 / The R1b weight-loading stall (&gt;10 min, NVMe idle) was the same KFD eviction. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0894 | source:pr21-G8 / The remaining stalls after HIP VMM come from the UMBP pool (418 GiB userptr). | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 保留待实证复核。 |
| G0895 | source:pr21-G9 / Replace the appropriate registered host pools or immutable table allocation with a validated HIP VMM host allocation. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0896 | source:pr21-H1 / The host KV data path is bandwidth-bound (a concern raised by leadership; HiCache comparison). | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0897 | source:pr21-H10 / Test earlier host KV loading only at bounded admission and cache budgets. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0898 | source:pr21-H11 / UMBP loads synchronously in the snapshot (survey #7); #70360 is needed; `touch_gpu_hits` (#70776) helps. | 源研究结论否定了原优化主张。 原研究结论：refuted (touch: inconclusive)。 |
| G0899 | source:pr21-H12 / Compare the CPU-tier offload connector with the UMBP implementation at matched capacity. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0900 | source:pr21-H13 / Pin prefill sessions while leaving decode free | 原实测不满足该优化主张的发布边界。Old affinity-off R31 +1.3% belongs to invalid P-FP4 epoch. Correct f02/f03 same hit and D/P behavior, score difference−0.14% and p50/p90 TTFT tradeoff. Existing positive affinity route remains conditional by workload. 对应范围：`router-prefill-session-affinity`。 |
| G0901 | source:pr21-H14 / Compare the CPU-tier offload connector with the UMBP implementation at matched capacity. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0902 | source:pr21-H15 / Test host-aware prefill rank selection weighted by recoverable work and active demand. | 源行尚未实际验证该优化主张。 原研究结论：untested (R40) / inconclusive (R38)。 |
| G0903 | source:pr21-H16 / UMBP availability (server KFD-eviction time) drives round-to-round variance. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。UMBP availability correlated with host eviction and throughput; known validated VMM route addresses it, correlation alone not remedy. 对应范围：`host-vmm-kfd-eviction`。 |
| G0904 | source:pr21-H17 / Tune HiCache host capacity by rank and tier | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0905 | source:pr21-H18 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0906 | source:pr21-H19 / SWA bounded replay: replay tokens cost half a normal token; `--swa-bounded-replay false` or `retention-interval` can recover it. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0907 | source:pr21-H2 / UMBP waits are a material share of P queueing. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。UMBP wait timed0.27s, source fraction of P queue. Diagnosis guides connector and host capacity decisions; no standalone improvement. 对应范围：`queue-residence`。 |
| G0908 | source:pr21-H20 / Consider storing the last SWA window with the host cache entry under the same admission and eviction policy. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0909 | source:pr21-H21 / Scheme B lost because window objects crowd the near-full pool, plus single-thread query congestion. | 原实测不满足该优化主张的发布边界。Alternative host-cache replay-window objects pressure increases store/load and hurts E2E. No separate safe positive deployment. |
| G0910 | source:pr21-H22 / Scheme C (keep the window on GPU) adds +1.2-2.0%. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0911 | source:pr21-H23 / Share the immutable Engram host table between the prefill and decode legs using a verified common allocation. | 原 throughput 提升仍无充分证据。本轮收录实际测得的 Engram 共享主机内存容量收益及正确性验证。 |
| G0912 | source:pr21-H24 / Share the immutable Engram host table between the prefill and decode legs using a verified common allocation. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0913 | source:pr21-H25 / Evaluate the recorded allocation-placement and transparent-hugepage disable configuration on an authorized dedicated environment as a controlled combined arm. / Test a supported registered host-memory allocation route with explicit TTM/GTT accounting. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Actual first-GPU GTT bookkeeping and NUMA allocation corrects prior assumption that VMM interleaving worked. Keep as capacity diagnostic and pitfall for host routes. 对应范围：`host-memory-pressure; host-engram-cross-leg-shared-table`。 |
| G0914 | source:pr21-H26 / Cross-socket Engram reads hurt D ITL. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0915 | source:pr21-H27 / The binding limit is global (KFD `max_ttm_mem_limit` ≈ MemTotal/2), not per card; g05 compaction comes from node 0 holding ~1,414 GiB of unmovable pages. | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G0916 | source:pr21-H28 / The cr-X-038 prefill startup stall is a GPU hang. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0917 | source:pr21-H29 / Test a supported registered host-memory allocation route with explicit TTM/GTT accounting. | 保留该方向待适用实验证据补全。Huge-page proposal was not run to qualified serving result; partial hugetlb exploration lacks measured accepted advantage. |
| G0918 | source:pr21-H3 / Most write-through puts are duplicates. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Duplicate put rate91–93.6% reveals work but actual net value needs measurement; H6 covers trial. 对应范围：`queue-residence`。 |
| G0919 | source:pr21-H30 / Periodic 1 s `batch_exists` no-reply stalls are watermark bulk eviction (0.9 to 0.7). | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Periodic pool watermark/bulk eviction inference from alert interval lacks direct validation/repair; diagnostic hypothesis only. 对应范围：`queue-residence`。 |
| G0920 | source:pr21-H31 / Separate host-tier load and store work queues and defer store submission until inputs are ready. / Test earlier host KV loading only at bounded admission and cache budgets. / Compare HiCache write policies | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0921 | source:pr21-H4 / Compare HiCache write policies | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0922 | source:pr21-H5 / Lazy loses hits because the scan window ignores blocks loaded for external hits and skips SWA groups (mechanism A); a delayed shared-pool entry hides blocks from the other DP rank | 原实测不满足该优化主张的发布边界。Lazy offload caused lower cache hit and eviction-window behavior, major verified regression. Keep a concise applicability pitfall on valid cache routes. |
| G0923 | source:pr21-H6 / Compare HiCache write policies | 保留该方向待适用实验证据补全。u02 skips93.6–93.7% repeated put calls but adds batch_exists, no observed net CPU/lock/traffic saving, earlier +0.8% lost in later bracket (815,670 vs mean815,680). Store service p50 improves while load service increases. Need independently measured net resource/time benefit under validated cache behavior. 对应范围：`queue-residence`。 |
| G0924 | source:pr21-H7 / Load latency is mostly queueing behind store jobs, and store queueing is due to the duplicate puts. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Measured GPU-event waiting inside shared worker pool and queue/service distinction is valuable reference. No qualifying remedy in this row. 对应范围：`queue-residence`。 |
| G0925 | source:pr21-H8 / Separate host-tier load and store work queues and defer store submission until inputs are ready. | 原实测不满足该优化主张的发布边界。Split load pool/defer reduced observed client queue196-&gt;3ms and estimated load total254-&gt;89ms; transport contention moved server-side, actual new MORI refusals10/9, worse TTFT and −0.8% at C1280. This exact implementation failed safe adoption. Need a corrected bounded-concurrency variant before admitting a new remedy. 对应范围：`queue-residence`。 |
| G0926 | source:pr21-H9 / The UMBP server copy costs ~1-1.5% of P GPU time; it does not appear in the P trace because it runs in the server process. | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G0927 | source:pr21-M1 / MoE AllGather+ReduceScatter over a single xGMI link (~76.8 GB/s) is 40-50% of P time per token. | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (magnitude ~35-45%)。 保留待实证复核。 |
| G0928 | source:pr21-M10 / Compare shared-expert overlap at the actual larger prefill step instead of assuming the smaller-shape result transfers. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0929 | source:pr21-M12 / A normal-priority comm stream works. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0930 | source:pr21-M13 / Use a profiler-off control and validate priorities before interpreting a captured overlap timeline. | 属于测量干扰排查流程，未证明普通生产服务中的有效优化。 |
| G0931 | source:pr21-M15 / Quantize supported routed FP4 activations before the prefill all-gather. | 该历史 DSv4.1 服务阶段存在已知 P 端 FP4 反量化数值错误，不能将其计时结果认定为正确优化。 |
| G0932 | source:pr21-M16 / Test an FP8 combine/reduce-scatter implementation on supported MoE paths. | 该历史 DSv4.1 服务阶段存在已知 P 端 FP4 反量化数值错误，不能将其计时结果认定为正确优化。 |
| G0933 | source:pr21-M17 / Test an FP8 combine/reduce-scatter implementation on supported MoE paths. | 该历史 DSv4.1 服务阶段存在已知 P 端 FP4 反量化数值错误，不能将其计时结果认定为正确优化。 |
| G0934 | unadmitted-scope:pr21-M18 / 旧 P 端反量化错误阶段的整体吞吐收益及单独 priority 收益 | 旧端到端结果不合格，后来单独改变 priority 的收益不明确。已收录校正后 aux 与 forced-main 的等负载 D step 比较。 |
| G0935 | source:pr21-M19 / Starting the D shared expert at the same time as the router gate GEMM steals CUs from the critical path. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Observed CU contention at router gate when shared expert launches, but neither priority-only nor forced-main intervention improved corrected full step; use as pitfall and measure exposed full step. 对应范围：`kernel_profiling; decode-shared-expert-aux-overlap`。 |
| G0936 | source:pr21-M2 / Compare an appropriate prefill expert/tensor placement with validated per-stage and memory feasibility. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0937 | source:pr21-M20 / Compare shared-expert work on an auxiliary stream, with actual router and collective ordering. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0938 | source:pr21-M21 / D MoE GEMM is weight-bandwidth bound and essentially fixed per step. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Actual expert weight-bandwidth roofline guides kernel attribution. No new remedy in the row itself. 对应范围：`kernel_profiling; moe-gemm2-tile-retune; moe-graph-bucket-remap`。 |
| G0939 | source:pr21-M22 / Evaluate smaller or more efficient expert layout only where actual MoE bandwidth and live batch shape support it. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0940 | source:pr21-M23 / Compare token-chunked MoE overlap / Compare expert-half overlap / Compare SDMA overlap for decode MoE / Test a supported GEMM2 column split with early combine launch and verified stream ordering. / Pack compatible gathered expert inputs into one communication call after measuring the actual gather implementation. | 保留该方向待适用实验证据补全。Existing k43 and later #74895 cover verified column overlap in execution. Separate SDMA prototype simulated2–4ms net savings and bitwise transfer but no deployed retried graph/production validation and failed source timing target across range. Do not promote imagined deployment. 对应范围：`decode-moe-gemm2-column-overlap`。 |
| G0941 | source:pr21-M24 / Test a supported GEMM2 column split with early combine launch and verified stream ordering. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0942 | source:pr21-M25 / D MoE AG via aiter IPC (initialized but unused) instead of RCCL saves 1.5-3 ms. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0943 | source:pr21-M26 / k30: decode MoE sort dispatch policy 1 saves time. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0945 | source:pr21-M3 / Sweep collective channels/protocol or queue budget only at the measured transfer size and concurrent workload. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0946 | source:pr21-M30 / Decode MXFP4 dispatch in graph halves AG bytes (~-2 ms). | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0947 | source:pr21-M31 / The D-pair (GPUs 4,5) RS bandwidth being ~6% lower is a single-node issue. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Topology RS bandwidth asymmetry6–7% observed, no tested remapping intervention. Avoid inferring general topology remedy. 对应范围：`tooling-preflight; trace-analysis`。 |
| G0948 | source:pr21-M32 / `AITER_FUSION_SHARED_EXPERTS`, the monokernel, and the D indexer top-k backend (B2) apply to us. | 源研究结论否定了原优化主张。 原研究结论：refuted (B2 untested)。 |
| G0949 | source:pr21-M33 / Test intra-layer chunked MoE communication/computation overlap with controlled chunk sizing. / Compare an appropriate prefill expert/tensor placement with validated per-stage and memory feasibility. / Evaluate and tune the compatible persistent MegaMoeTP configuration for actual graph-on token buckets. / Pack compatible gathered expert inputs into one communication call after measuring the actual gather implementation. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0950 | source:pr21-M4 / Compare dual-batch overlap | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0951 | source:pr21-M5 / Test intra-layer chunked MoE communication/computation overlap with controlled chunk sizing. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0952 | source:pr21-M6 / Sweep collective channels/protocol or queue budget only at the measured transfer size and concurrent workload. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0953 | unadmitted-scope:pr21-M7 / R19 的独立端到端吞吐收益 | 旧端到端实验缺独立完整 gate，且首轮对照存在偏差。已收录真实形状 aux queue overlap 实测和后续正确性验证。 |
| G0954 | source:pr21-M8 / Compare two compute streams | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0955 | source:pr21-M9 / The P shared expert and the `p_moe_chunk2` comm stream share HW queue 2, so AG1 waits about 0.44 ms per layer. | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：partial。 保留待实证复核。 |
| G0956 | source:pr21-O1 / A non-empty P queue means P is saturated. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0957 | source:pr21-O10 / At c1024 (k24) the extra P headroom (k27) can raise throughput. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0958 | source:pr21-O11 / At k39/c1152 both sides limit: a 1% D step gain is worth +0.35-0.45% and a 1% P step gain +0.13-0.26%; c1152 is D-KV bound. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Observed bottleneck movement is reasoning for new experiment choice, not a new deployed remedy. 对应范围：`queue-residence`。 |
| G0959 | source:pr21-O12 / Compare PD with colocated TP4/DPA4 / Compare measured prefill work-scoring policies | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0960 | source:pr21-O13 / P steps that are not full come from no work, or from requests blocked on KV loads. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0961 | source:pr21-O14 / Use pipeline parallel prefill with a measured stage split | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0962 | source:pr21-O15 / Compare a supported expert-parallel placement against the currently validated tensor/data-parallel layout. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0963 | unadmitted-scope:pr21-O16 / MoRI P2P bounded-copy 的独立端到端收益 | 已收录独立完整层对照和实际 copy 路径，端到端增益来自 FP4 dispatch + P2P 的组合。 |
| G0964 | source:pr21-O17 / Symmetric scale-out barely helps per-GPU throughput; gains need D EP plus P with more GPUs asymmetrically (f_P = x/(1+x), ~+20-40%). | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0966 | source:pr21-O2 / The D effective batch stops growing iff P saturates (Little's law). | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 保留待实证复核。 |
| G0968 | source:pr21-O22 / Planning-stage scale-out claims (all untested): P8D4 gives +33% per card; a 1xP8 DP8 prefill; P DP4 silent fallbacks; AMD kernel row gates being exceeded at full load; TP8-MoE deco | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0969 | source:pr21-O23 / The InferenceX 427k to 515.6k gain came from the new image. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0970 | source:pr21-O24 / Roofline headroom: P 1.27-1.5x, D 1.3-1.4x; system ~1.05-1.15M (~1.2-1.3M with PP2 + NVFP4). | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0971 | source:pr21-O3 / λ plateaus near c580 (extrapolated); the peak lies at c672-c704; c640 vs c768 (+2.7%) is noise. | 源研究结论否定了原优化主张。 原研究结论：refuted (peak untested; tie partial)。 |
| G0972 | source:pr21-O4 / Compare PD with colocated TP4/DPA4 | 保留该方向待适用实验证据补全。Source 1P1D4 GPU C768 vs agg2 GPU C384 equal C/GPU:459,183 vs418,000 local replica,32.8 vs19.6 user decode, TTFT16.96/31.75 vs1.64/3.84s. Composition, footprint and SLO tradeoff differ; agg reference only metric exports. Potential deployment-choice example if same user constraints and correctness are established, no general DI gain or route claim. 对应范围：`serving-experiment`。 |
| G0973 | source:pr21-O5 / Mooncake transfer and the router are not bottlenecks; the router is not a lever in 1P1D. | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：partial。 保留待实证复核。 |
| G0974 | source:pr21-O6 / The gap to B300 828k is not cache, transfer or router. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Cross-platform hardware comparison indicates bottleneck gap; no validated independent optimization. 对应范围：`kernel_profiling`。 |
| G0975 | source:pr21-O7 / Platform reproduction: historical-cluster-b reproduces historical-cluster-a; historical-cluster-a reproduces historical-cluster-b k24/k39. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Replication on another cluster establishes measurement credibility, not a new solution. 对应范围：`agentx_experiment_review`。 |
| G0976 | source:pr21-O8 / The closed loop (λ = c/(think+TTFT+decode)) makes D step time and mean TTFT throughput levers. This contradicts glm52-mining's "D irrelevant / P-bound" framing written the same day | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (P-bound-only framing refuted)。 保留待实证复核。 |
| G0977 | source:pr21-P1 / At c768, P queueing is the bottleneck. | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 保留待实证复核。 |
| G0978 | source:pr21-P10 / Sweep a larger prefill token budget or chunk size while keeping the other scheduler and memory settings fixed. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0980 | source:pr21-P13 / Sweep a larger prefill token budget or chunk size while keeping the other scheduler and memory settings fixed. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0982 | source:pr21-P15 / The remaining ~110 ms P holes are gloo CPU sync between the DP ranks; more generally, P has 6-15% idle from host-side gaps. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0983 | source:pr21-P16 / The 10-11 ms idle at step start is hidden by async scheduling in production. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0984 | source:pr21-P18 / Q_RAW (bf16 q into sparse MLA) is slower than native fp8-q attention. | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 保留待实证复核。 |
| G0985 | source:pr21-P19 / Evaluate a bit-equivalent fused query RMSNorm and MXFP8 quantization kernel for the actual scale rule. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0986 | source:pr21-P2 / The P working set outgrows the P GPU prefix cache, so more prefixes are reloaded from UMBP and P time per request rises. | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 保留待实证复核。 |
| G0987 | source:pr21-P20 / Prefer the compatible native FP8 query path when accurate conversion and routing are available; compare fused epilogues separately. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0988 | source:pr21-P21 / Evaluate a bit-equivalent fused query RMSNorm and MXFP8 quantization kernel for the actual scale rule. | 源行尚未实际验证该优化主张。 原研究结论：untested (aiter-reuse sub-claim refuted)。 |
| G0989 | source:pr21-P22 / Pack query projection output stores | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G0990 | source:pr21-P23 / Evaluate query-projection/attention fusion | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0991 | source:pr21-P24 / A wo_a epilogue that emits MXFP8 removes 165 us per layer of quant. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0992 | source:pr21-P25 / Retune GEMM configurations for live sites | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0993 | source:pr21-P26 / Evaluate gemm2 tile or write-back alternatives using the exact active activation/weight formats and token bucket. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G0994 | source:pr21-P28 / Evaluate gemm2 tile or write-back alternatives using the exact active activation/weight formats and token bucket. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0995 | source:pr21-P29 / k25: P routing top-k through Triton `dsv4_topk` saves 1-2 ms. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G0996 | source:pr21-P3 / P is limited by fixed overhead per request (long context and UMBP loads), not by the new tokens it computes. | 已经有适用的规范解法或成功实测范围，避免重复计分。Original per-request hypothesis was reframed to measured per-step compute/communication. Current cause captures the corrected mechanism. 对应范围：`prefill-chunk-size-increase`。 |
| G0997 | source:pr21-P30 / Changing P MoE `MOE_CHUNKS` from 3 to 4 (or to 2) helps by shortening the head/tail comm. | 源研究结论否定了原优化主张。 原研究结论：refuted (by estimate)。 |
| G0998 | source:pr21-P31 / Test intra-layer chunked MoE communication/computation overlap with controlled chunk sizing. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G0999 | source:pr21-P34 / Test a supported Engram host-row prefetch schedule only after measuring its exposure. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1000 | source:pr21-P35 / Evaluate the compatible FlyDSL/split mHC implementations on actual graph-on mHC shapes and incumbent timing region. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1001 | source:pr21-P36 / aiter#8694 (gfx950 packed-FP32 op_sel hazard under concurrent MFMA) silently corrupts our mHC. | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1002 | source:pr21-P38 / Triton `mxfp4_quant_rt` and HIP `per_1x32_mx_quant` are bit-identical. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1003 | source:pr21-P39 / DSpark draft prefill on P costs 5-7% of P compute. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1004 | source:pr21-P4 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1005 | source:pr21-P40 / The extra ~36 ms at 0.5 Mtok context comes from attention that grows with context (indexer + sparse MLA gather). | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：partial。 保留待实证复核。 |
| G1006 | source:pr21-P5 / The "hit already at ceiling" premise behind P4 holds. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1007 | source:pr21-P6 / From c832, P cache capacity becomes the constraint: the c832 drop comes from prefix-cache eviction, not from D. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Cache cliff diagnosis: GPU hits70.43-&gt;61.60%, computed tokens/request+13.7%, P queue40-&gt;110. Old a07/a08 P numeric epoch is invalid for E2E claims. Useful symptom chain, not independent remedy. Corrected capacity routes carry actual allocation/eviction evidence. 对应范围：`queue-residence; prefill-disable-unused-graphs; host-kv-expand-capacity-with-headroom`。 |
| G1008 | source:pr21-P7 / c892 falls off the plateau because the session working set far exceeds the P KV. | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 保留待实证复核。 |
| G1009 | unadmitted-scope:pr21-P8 / 早期 graph-off + UMBP bundle 的端到端收益 | 该阶段 P 端 FP4 反量化数值错误。已收录独立启动显存容量实测、校正后的 graph NONE 配置及正确性 gate，并补录后来有效的 host pool 容量实战。 |
| G1010 | source:pr21-P9 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1011 | source:pr21-S1 / D cost per request scales with (k+1), so a shorter draft raises D throughput (survey #1). | 已经有适用的规范解法或成功实测范围，避免重复计分。Actual shorter MTP alternatives k5-&gt;4-&gt;3 covered. S4 adds validated k3-&gt;2 scope. 对应范围：`mtp-depth-tuning`。 |
| G1013 | source:pr21-S5 / Tune speculative draft depth | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1014 | source:pr21-S6 / k=1 (AL 1.81) is slower. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1015 | source:pr21-S7 / Spec-decode padding or a draft-skip DP mismatch causes the 11-20 decode hang; the upstream lookahead hash changes prefix hits. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1016 | source:pr21-U1 / The new-stack regression (same-node -12.7%; 551k-716k) is environmental: a slow node or cluster that day, the GEM node, the first round on a node, or the steplog recorder. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1017 | source:pr21-U10 / The shared expert in the overlap window, a normal-priority comm stream, too few HW queues, the RCCL grid occupying all CUs, or the `DEBUG_CLR_DEVICE_ORDERING_EDGE` env. | 源研究结论否定了原优化主张。 原研究结论：refuted (RCCL/env untested)。 |
| G1018 | source:pr21-U12 / The slow config has more GPU idle / serial waiting inside each step. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1019 | source:pr21-U13 / Evaluate the supported fused query-RoPE sparse MLA kernel or upstream equivalent. | 已经有适用的规范解法或成功实测范围，避免重复计分。Corrected fused-Q RoPE operator and qualified quiet-node component already in P17. New near-neutral comparison does not justify duplicate solution. 对应范围：`prefill-fused-q-rope`。 |
| G1020 | source:pr21-U14 / Test an FP8 combine/reduce-scatter implementation on supported MoE paths. / Test a supported GEMM2 column split with early combine launch and verified stream ordering. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Later source distinguishes actual in-graph AITER dispatch/RS from expected path; retain active-runtime/path validation and exclude disproven attribution. 对应范围：`decode-moe-pack-aiter-collectives`。 |
| G1021 | source:pr21-U15 / Test a supported GEMM2 column split with early combine launch and verified stream ordering. | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 |
| G1022 | source:pr21-U17 / FP8 MoE combine is compliant under InferenceX rules for DSV4.1. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。First-round, shipped image and measurement policy rules set comparison validity; no new optimization mechanism. 对应范围：`agentx_experiment_review`。 |
| G1023 | source:pr21-U18 / Fused Q RoPE PR test failures: the vLLM test failure means a numerics bug; the failing aiter q-norm test affects vLLM. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1024 | source:pr21-U2 / The regression is in the prefix cache: hybrid/SWA retention, a KV capacity cliff (-4.7% P KV), the lookahead hash, or UMBP loads inside the P step. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1025 | source:pr21-U3 / The cause is a positive-feedback loop: low local hit → more UMBP loads → slower P → more eviction. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1026 | source:pr21-U4 / The cause is host memory pressure, or a D-side slowdown. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1027 | source:pr21-U5 / Isolate upstream patch necessities and actual dispatch on the pinned target revision before composing the optimized stack. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Order/time and allocator effects change eviction pattern; not positive intervention. 对应范围：`agentx_experiment_review`。 |
| G1028 | source:pr21-U6 / The base stack (aiter 0.1.30, torch 2.14, ROCm 10.1) is slower; amd_kernels default-on hurts. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1029 | source:pr21-U7 / Isolate upstream patch necessities and actual dispatch on the pinned target revision before composing the optimized stack. / Test an FP8 combine/reduce-scatter implementation on supported MoE paths. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1030 | source:pr21-U8 / The cause is external to the engine (UMBP, Mooncake, kit, router, AgentX dynamics). | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1031 | source:pr23-CA1 / Prefill HiCache raises historical-cluster-a 1P1D C80 throughput | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1032 | source:pr23-CA10 / Expose usable host and device residency signals to a prefill-aware router and compare policy choices at the target workload. | 源研究结论否定了原优化主张。 原研究结论：refuted (gap confirmed)。 |
| G1033 | source:pr23-CA11 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1034 | source:pr23-CA12 / P session-affinity gain comes from higher GPU hit rate | 源研究结论否定了原优化主张。 原研究结论：refuted (gain via host hits)。 |
| G1035 | source:pr23-CA13 / Worse D KV pressure caused the ITL rise under affinity | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1037 | source:pr23-CA15 / Decode radix raises throughput by cutting P-&gt;D transfer and prealloc wait | 本轮专项复核。Related already-qualified radix, destination rail, P8D4 headroom/unpin, P MTP seed, DP graph consistency, DMA-BUF, MegaMoeTP or global-bound variant code paths. Preserve stronger existing evidence, not duplicated tentative aliases. |
| G1039 | source:pr23-CA17 / Decode HiCache (write_through) on top of decode radix adds throughput | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1040 | source:pr23-CA18 / The decode-HiCache step overhead is CPU-side (per-step `check_hicache_events`, CPU all_reduce) | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1041 | source:pr23-CA19 / Compare decode HiCache write-through against the decode radix control, retaining MTP compatibility. / Compare HiCache write policies | 源行尚未实际验证该优化主张。 原研究结论：untested (predicted refuted)。 |
| G1042 | source:pr23-CA2 / Prefill `token_usage` ~5% at C144 means the GPU prefix cache is nearly empty | 源研究结论否定了原优化主张。 原研究结论：refuted (metric misread)。 |
| G1043 | source:pr23-CA20 / D radix fills D KV and should be turned off (resident &gt;95% = near full) | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1044 | source:pr23-CA21 / Adjust decoder device KV budget within measured safe headroom | 仅启动时测到容量变化，运行被停止，原始来源未验证实际服务。 |
| G1045 | source:pr23-CA22 / 3P1D r2 throughput falls with concurrency because prefix-cache capacity is exceeded | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1046 | source:pr23-CA23 / At C160 the limit is prefill GPU KV; 2a (prefill mem 0.88, HiCache 400/200 GB/rank) helps | 本轮专项复核。Early GPU memory-fraction experiments directly changed nominal capacity but pre-MTP-fix score and different physical GPU/load leave no exact quality-qualified paired deployment; actual capacity effects re-evaluate via admitted CA47, later capacity and runtime headroom routes. |
| G1047 | source:pr23-CA24 / Decode holds ~190 (~150 with imbalance) running requests at mem 0.85 | 源研究结论否定了原优化主张。 原研究结论：refuted (estimate ~2x high)。 |
| G1048 | source:pr23-CA25 / Compare decode HiCache write-through against the decode radix control, retaining MTP compatibility. / Evaluate decoder cache tier, precision and allocation controls | 源研究结论否定了原优化主张。 原研究结论：refuted (code read, no run)。 |
| G1049 | source:pr23-CA26 / Decode mem-fraction 0.92 raises 3P1D | 本轮专项复核。Early GPU memory-fraction experiments directly changed nominal capacity but pre-MTP-fix score and different physical GPU/load leave no exact quality-qualified paired deployment; actual capacity effects re-evaluate via admitted CA47, later capacity and runtime headroom routes. |
| G1050 | unadmitted-scope:pr23-CA27 / 旧 HiCache write-back 全服务收益及其他失败实现 | 旧 score 有预热及 P draft KV 缺失等混杂。已收录实际 native forced-eviction 恢复与有效缓存容量。 |
| G1051 | source:pr23-CA28 / Cache is the bottleneck of aggregated TP4+DPA on one node | 源研究结论否定了原优化主张。 原研究结论：refuted (capacity works, no gain)。 |
| G1052 | source:pr23-CA29 / Prefill mem 0.88 -&gt; 0.90 recovers the prefill-MTP KV loss | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1053 | source:pr23-CA3 / Enable a usable host KV tier | 源研究结论否定了原优化主张。 原研究结论：refuted (effective but capacity-bound)。 |
| G1054 | source:pr23-CA30 / Use pipeline parallel prefill with a measured stage split / Rebalance prefill and decode allocation | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1055 | source:pr23-CA31 / 4-GPU (DPA4) decode KV caps 4+4 at ~C80 | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1056 | source:pr23-CA32 / Decode pre-allocates whole-context KV at handshake, so prefill-queued requests hold decode KV | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：C192 -4.2%, transfer-wait 25.5 -&gt; 46.3, prefill queued 92%. PP8: 6.3 running / 11.2 transfer-wait per rank, KV + prealloc &gt;=0.95 90% of time (inflated by a KV cap); 11-06 uncapped ~10.6 waiting / 7.3 running. SGL v0.5.22 C104 (re-quoted in the 12-02 backport paper analysis): ~49 … 保留待实证复核。 |
| G1057 | source:pr23-CA33 / Evaluate late decode allocation on prefill completion | 保留该方向待适用实验证据补全。Exact action B0pc C104/C120 rc0 and later pggdf gate-ref confirms both role flags and 6/6 smoke, GSM8K97.1%, real AL3.65; cold48/48. Original B0 shared capped HiCache defect and lack of isolated action-specific gate merit conservative hold in this review. Earlier E9 incomplete/cold-decode confound. Inspect RUNLOG.zh-CN.md:202,233,252,264,288-302,394-431 and D41–D42 lines57–58; B0pc-c104/c120 score-row.md and engine-config.env, B0bestixpggdf-gate-ref/summary.txt and engine-config.env, B0bestixpggdf-cold/summary.txt. |
| G1058 | source:pr23-CA34 / Compare DCP with DPA decoder layout | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1059 | source:pr23-CA35 / A Mooncake Store shared pool (ATOM #209) would help us | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1060 | source:pr23-CA36 / Prefill GPU idles between steps because the scheduler blocks on the write_back eviction write fence | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (after overturn)。 原结果摘要：35% of scheduler time in `hipEventSynchronize`, 79% of it waiting for the running forward; beats overlapping an eviction carried 94% / 95% of PP0 excess vs 76% / 77% (sd 2%, max 80% / 83%) for 40 circular-shift controls; counterfactual attribution to evictions 83% / 87% (2 E1 run… 保留待实证复核。 |
| G1061 | source:pr23-CA37 / Other causes of long prefill beats: HiCache load-back stalls inside steps, prefill token usage, GIL from the KV transfer thread | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1062 | source:pr23-CA38 / Bigger host HiCache (250 -&gt; 500 GB/rank) recovers evicted-prefix misses (~6% of prefill new work) | 本轮专项复核。500 GB HiCache increased host hits520M→576M, decreased fresh compute/request5.5% and queue6.3→4.0, but actual2.46TB is1.64x the explicit1.499TB target DRAM cap. Source admits sizing mistake, says no HC-size arm gate; budget-legal HC300 did not improve score. `prefill-opt-20261027/README.zh-CN.md:801-804,824-831,865-870`. Preserve host-memory accounting and over-budget saturation facts for diagnostics, not an admitted target optimization. |
| G1064 | source:pr23-CA4 / Total D KV capacity is the historical-cluster-a P8D8 C80 main bottleneck | 源研究结论否定了原优化主张。 原研究结论：refuted as the C80 main bottleneck; D KV remains a candidate (unverified) for C80 tail latency and C112 amplification。 |
| G1065 | source:pr23-CA40 / Evaluate HiCache backup fence dependencies / Test background pre-write-back of evictable candidates without changing unique capacity or correctness. | 源行尚未实际验证该优化主张。 原研究结论：untested (dropped by analysis)。 |
| G1066 | source:pr23-CA41 / Consider a batched write-back eviction walk only after preserving the exact traversal and numerical behavior. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1067 | source:pr23-CA42 / `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1` avoids write-back cost | 源研究结论否定了原优化主张。 原研究结论：refuted (offline)。 |
| G1068 | source:pr23-CA44 / Test background pre-write-back of evictable candidates without changing unique capacity or correctness. | 本轮专项复核。E9 v5 background pre-write-back shortened eviction time ~80%, TTFT by14%, E2E +0.7% within noise. Original author explicitly paused without correctness gate, `prefill-opt-20261027/README.zh-CN.md:186-199`; native cache/eviction correctness cannot be inferred merely from assertions, keep private until an actual qualifying gate. |
| G1069 | source:pr23-CA45 / Compare HiCache write policies / Evaluate ROCm HiCache copy widening and K-only host pool | 源研究结论否定了原优化主张。 原研究结论：refuted (code read)。 |
| G1070 | source:pr23-CA46 / Total decode KV pool (not rank imbalance) limits 4+4 concurrency | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1072 | unadmitted-scope:pr23-CA48 / 历史 dense FP8 的额外端到端收益 | 同节点正确配置吞吐持平，早期较大收益受 HIP transfer 限制影响。已收录权重显存、KV 容量和 TTFT 的实测范围。 |
| G1073 | source:pr23-CA49 / Evict KV with explicit headroom | 已经有适用的规范解法或成功实测范围，避免重复计分。Same evict-headroom solution as CA39, main measured evictions1288→582 and eviction time−40..65% but e2e flat; old +16% confounded TCP fallback. Main-specific exact gate unavailable from current-source reviewed records. Existing historical effective solution/pitfalls sufficient; consider source component supplement with qualifying evidence from historical peer. |
| G1074 | source:pr23-CA5 / P active KV exhausts the physical pool and stalls prefill | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1075 | source:pr23-CA50 / Evict KV with explicit headroom | 本轮专项复核。Current SGLang-main-era source, current-era agent reviews direct evidence. Existing dense-FP8 main route and historical eviction scope should not duplicate those current experiments. |
| G1076 | source:pr23-CA51 / Test supported compact or split KV views that avoid the measured large-pool sparse MLA slow path without reducing usable capacity unnecessarily. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1077 | source:pr23-CA52 / Adjust decoder device KV budget within measured safe headroom | 保留该方向待适用实验证据补全。SGLang K5/K3 higher memory-fraction results depend on graph residency and lazy allocation. The source deliberately retained lower memory fractions for the production gate because the higher values left insufficient slack or crashed. The valid vLLM capacity/residence experience is separate. Consult the historical source crusoe-ab-20261121.zh-CN.md:140–154 and the current RUNLOG:490. 对应范围：`decode-raise-gpu-kv-budget-with-headroom`。 |
| G1078 | source:pr23-CA53 / K3 gives no gain on stock d4 because decode KV is 99-100% full from C64 | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1079 | source:pr23-CA54 / Enable a usable host KV tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1080 | unadmitted-scope:pr23-CA55 / host tier 单独吞吐收益及超出原预算的 1.9 TB 配置 | s7b 同时改变 nofile，后期 m10 超原内存约束。采纳原预算内真实 1.25 TB 配置的容量/重算观测。 |
| G1081 | source:pr23-CA56 / Excess prefill compute (40% over SGLang) is cross-conversation sharing of cold requests | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1082 | source:pr23-CA57 / ARC eviction beats LRU on the CPU tier | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1083 | source:pr23-CA58 / The 2 TB CPU-tier failure is /dev/shm-bound | 源研究结论否定了原优化主张。 原研究结论：refuted (root cause = rounding)。 |
| G1084 | source:pr23-CA6 / Host restore is the direct cause of slow requests | 源研究结论否定了原优化主张。 原研究结论：refuted (direct path); shared cost open。 |
| G1085 | source:pr23-CA60 / Evaluate secondary filesystem KV tier | 保留该方向待适用实验证据补全。NVMe/FS second tier not eligible under source rules; no transferable qualified public optimization in campaign. |
| G1086 | source:pr23-CA63 / Decode weights waste memory | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1087 | unadmitted-scope:pr23-CA64 / P GEM/VMM 高内存目标的独立端到端收益 | 原 s7b/b1 对照跨节点，cache hit 来源改变。已收录实际 GPU KV 容量和通过 native gate 的组合配置。 |
| G1088 | source:pr23-CA65 / vLLM write-through loses effective capacity vs SGLang write_back (~25M vs ~32M tok) and that limits hits | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Source vLLM write-through vs SGLang write-back effective capacity model; no controlled actual independent alternative here. |
| G1089 | source:pr23-CA66 / Compare HiCache write policies | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1091 | source:pr23-CA68 / Decode activation workspace cap | 原单次端到端吞吐差值仍有波动。本轮收录实际增加的 decode KV 容量及经后续 gate 验证的配置。 |
| G1092 | unadmitted-scope:pr23-CA69 / 提高 D memory-utilization 的独立最大吞吐收益 | 重复 score 在波动范围。已收录实际 KV 容量和高负载下 D allocation wait 改善，保留安全余量条件。 |
| G1093 | source:pr23-CA7 / Long-miss requests themselves hold most D KV while waiting for P | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1094 | source:pr23-CA71 / Evaluate a supported target-layer MXFP4 indexer K-cache while retaining the required draft-layer format and acceptance. | 原混合引擎/精度假设的 SGLang 未通过正确性部分继续排除。本轮仅收录 vLLM target-only indexer 的实际容量收益和已测试精度条件。 |
| G1095 | source:pr23-CA72 / Use an exact-size pinned-memory allocation policy for each CPU-tier buffer. / Test a supported registered host-memory allocation route with explicit TTM/GTT accounting. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Unsuitable shared/registered host region finding; existing exact pinning/accounting and registration route captures effective action; negative variant held. |
| G1096 | source:pr23-CA73 / HiSparse (port to ROCm) raises throughput by decoupling decode KV from context | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1097 | source:pr23-CA74 / Rust TreeCore (default since v0.5.22) helps prefix-heavy AgentX | 源研究结论否定了原优化主张。 原研究结论：refuted (bug)。 |
| G1098 | source:pr23-CA75 / Tune decode max-num-batched-tokens and max-num-seqs with explicit post-graph workspace accounting. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1099 | source:pr23-CA76 / Tune HiCache host capacity by rank and tier | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1100 | source:pr23-CA8 / Clip estimated output token reservation | 源研究结论否定了原优化主张。 原研究结论：refuted (not run)。 |
| G1101 | source:pr23-CA9 / Adjust prefill device KV memory budget / Tune HiCache host capacity by rank and tier / Evaluate HiCache direct I/O and memory layout / Adjust decoder device KV budget within measured safe headroom | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1102 | source:pr23-DC1 / Increase or adapt decode graph capture coverage to include measured production verify shapes. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1103 | source:pr23-DC10 / At C176 decode KV (mem 0.85) is the limit; mem 0.92 raises throughput | 源研究结论否定了原优化主张。 原研究结论：refuted at C176 (limit is per-step compute)。 |
| G1104 | source:pr23-DC100 / Compare native Gluon MXFP4 MoE and existing Forge kernels on the actual target token-bucket range. | 保留该方向待适用实验证据补全。Gluon replacement activated but no measurable gain; source SGLang RUNLOG:432-434. |
| G1105 | source:pr23-DC101 / Validate and provide an exact overflow fallback for large-context workloads before activating constrained top-k paths. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1106 | source:pr23-DC11 / Decode output/rank flattens at 650-720 tok/s once 8-14 running | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (measurement)。 原结果摘要：flat; average rank ~75% of busiest; "step ~ total context" is inferred 保留待实证复核。 |
| G1107 | source:pr23-DC12 / Evaluate data-parallel LM head / Evaluate local DPA control broadcast | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1108 | source:pr23-DC13 / `SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION` recovers idle decode time on aggregated TP4+DPA | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1109 | source:pr23-DC14 / JIT grouped top-k routing kernel matters | 源研究结论否定了原优化主张。 原研究结论：refuted (below noise)。 |
| G1111 | source:pr23-DC16 / historical-cluster-a decode is 14-20% slower per step than historical-cluster-b (node/driver) | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1113 | source:pr23-DC18 / Ceiling is decode KV, not decode compute (R 84 -&gt; 120 would give 36.7k -&gt; 43.8k) | 源结论未确认有效改善。 原研究结论：inconclusive (model projection)。 |
| G1114 | source:pr23-DC19 / TP4 decode per-step cost equals TP8 at the same per-rank load | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1115 | source:pr23-DC2 / Lower ITL under router R1+R4 means decode got faster | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1116 | source:pr23-DC20 / Disabling custom all-reduce (CAR) is the main per-step gap (to historical-cluster-a ITL +24%; to ATOM 25%) | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1117 | source:pr23-DC21 / Qualify custom all-reduce on the speculative graph path | 本轮专项复核。CAR-on comparison near noise/timing insufficient beside corrected native compatibility; KV cap reduces capacity and score, later cross-node comparisons corrected. Explicit bounds attached to existing qualified alternatives, not a separate positive path. |
| G1118 | source:pr23-DC22 / GB300 being ~2x faster per accepted token is HW (FP4, NVLink EP) + NVFP4 kernels | 源行尚未实际验证该优化主张。 原研究结论：untested (inferred)。 |
| G1119 | source:pr23-DC23 / Low-load step floor (30-34 ms vs 16-22 ms TP4) is partly MTP cold state, rest TP8+DPA sync / RCCL / draft forwards / Triton DSA | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1120 | source:pr23-DC24 / DCP4 decode makes 9-11% fewer tok/ms than DPA4 on the same 4 GPUs | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1121 | source:pr23-DC25 / ITL p50 x accept length estimates the decode step | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：73 ms estimated vs 71-78 ms logged 保留待实证复核。 |
| G1122 | source:pr23-DC26 / Decode step = 25.8 ms + 1.09 ms x busiest-rank requests; DP imbalance (1.31x) costs up to -10% step | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1123 | source:pr23-DC27 / Verify-graph kernels are invisible to kineto; turning off CLR packet capture changes output | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (visibility) / refuted (output change)。 原结果摘要：with flag 1,937 kernels/step visible, 40/40 steps; garbled 6 vs 6 control 保留待实证复核。 |
| G1124 | source:pr23-DC29 / At E10 C104 the bottleneck moved from prefill to decode | 该行是诊断观测、定位或对照证据，独立优化主张未建立。E10 C104 reports P queue nonempty 59%, P GPU busy about 50%, D KV usage mean0.82 and high in 25% of samples, with 4.2 allocation wait and 15.9 transfer wait. This observation helps distinguish capacity and feedback; the report explicitly lacks an E10 matched elasticity sweep. See the new diagnostic source record. 对应范围：`decode-tp-degree-kv-headroom`。 |
| G1125 | source:pr23-DC3 / Decode radix under MTP is slower only through occasional long blocks | 源研究结论否定了原优化主张。 原研究结论：refuted (cost is every step)。 |
| G1126 | source:pr23-DC30 / Reduce repeated host-bound graph selection when the supported target variants are genuinely equivalent. | 本轮专项复核。Related already-qualified radix, destination rail, P8D4 headroom/unpin, P MTP seed, DP graph consistency, DMA-BUF, MegaMoeTP or global-bound variant code paths. Preserve stronger existing evidence, not duplicated tentative aliases. |
| G1127 | source:pr23-DC31 / After the fix, remaining per-step GPU idle (2.8-3.0 ms) is DP-attention CPU sync | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed; direction dropped (&lt;=0.4% e2e left)。 原结果摘要：max idle 1.9 ms/step; corrected: 34-47 ms gap was profiler start; true idle 0.52-0.83 ms/step (1.3-2%); gloo `exchange_sync_rows` 0.25-0.4 ms/step 保留待实证复核。 |
| G1128 | source:pr23-DC32 / Real MTP acceptance ~1.2 on every arm is caused by CAR, index_share or the KF overlay | 源研究结论否定了原优化主张。 原研究结论：refuted (CAR/index_share/KF); PTPC draft-MoE bug confirmed。 |
| G1129 | source:pr23-DC33 / Tune speculative draft depth | 本轮专项复核。Fit a crossover from measured busy-rank step curves and golden AL, not concurrency alone; source v0.5.22 C64 pair K5+1.9% compared different machines and stock d4 did not reproduce the claimed K3 crossover. Later #235 uses K5 low/K3 high, but no exact native-gated matched K3/K5 comparison retained. Preserve diagnostic method/conditional tuning instructions in the existing MTP-depth route, no direct positive historical E2E score. `QA-20261105.zh-CN.md:225-236,331-345`. |
| G1130 | source:pr23-DC34 / Dense-layer online FP8 (ATOM ptpc_fp8 precedent) halves dense GEMM bytes and adds +7.7% KV -&gt; +2-4% | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1131 | source:pr23-DC35 / aiter per-token FP8 draft MoE saves 0.8 ms/step -&gt; +1-2% | 本轮专项复核。P-only dense FP8 improves measured chunk time, isolated FP8 per-token setting may reduce draft work; source P-only E2E flat and isolated per-token FP8 score flat, no complete gate-specific operator comparison. Both-side native-gated capacity in CA48 is sufficient for scoped admission; P-only and per-token settings need separate evidence. `dp-graph-variant-fix-aus-20261103/QA-20261105.zh-CN.md:319-329`. |
| G1132 | source:pr23-DC36 / Adjust fused-indexer dispatch grouping to the real configured verify rows per request. / Compare native or shape-gated fused DSA indexer | 源研究结论否定了原优化主张。 原研究结论：refuted (narrow coverage)。 |
| G1133 | source:pr23-DC38 / Integrate a shape-gated GLM decode kernel overlay / Compare native or shape-gated fused DSA indexer | 源结论未确认有效改善。 原研究结论：inconclusive (synthetic); no cost on AgentX。 |
| G1134 | source:pr23-DC4 / ITL rose under session affinity because the D running batch grew | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (observational)。 原结果摘要：D running 36.62 -&gt; 39.27; at load diff &lt;=2 ITL 12.88 vs 12.82 ms; ITL 8.32 ms at &lt;=16 running to 18.44 ms at &gt;64 保留待实证复核。 |
| G1136 | source:pr23-DC41 / TP8 decode sits ~4 ms above the bandwidth floor because of 8-rank comms | 源研究结论否定了原优化主张。 原研究结论：refuted (comms)。 |
| G1137 | source:pr23-DC42 / Compare native Gluon MXFP4 MoE and existing Forge kernels on the actual target token-bucket range. | 源研究结论否定了原优化主张。 原研究结论：refuted (as framed; residual headroom untested)。 |
| G1138 | source:pr23-DC43 / TP8 gemm2 is bound by bf16 atomic write-back | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1139 | source:pr23-DC44 / TP8 sparse MLA/indexer +1.7 ms comes from graph padding to max batch | 源研究结论否定了原优化主张。 原研究结论：refuted (cause = &gt;2 GiB pool, DC45)。 |
| G1140 | source:pr23-DC45 / Sparse MLA slows above a 2^31 B KV pool because of 64-bit page offsets | 源研究结论否定了原优化主张。 原研究结论：refuted (64-bit math); asm shows the &gt;2 GiB pool loses buffer loads (masked global loads, 36 exec-mask branches), but removing the branches recovered only ~1/4 of the gap, so most of the slowdown remains unexplained。 |
| G1142 | source:pr23-DC47 / Draft-graph sparse kernels share the 2 GiB step and are worth fixing | 源研究结论否定了原优化主张。 原研究结论：refuted (low value)。 |
| G1143 | source:pr23-DC48 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1145 | source:pr23-DC50 / Adjust fused-indexer dispatch grouping to the real configured verify rows per request. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1146 | source:pr23-DC51 / Evaluate smaller or more efficient expert layout only where actual MoE bandwidth and live batch shape support it. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1147 | source:pr23-DC53 / MegaMoeTP's small gain is from serialized/un-overlapped comm, or from an internal GEMM slower than production | 源研究结论否定了原优化主张。 原研究结论：refuted (both; cause = GEMM2 column-group tail, self-corrected 11-11)。 |
| G1148 | source:pr23-DC55 / Faster decode kernels (kopt, tuned MegaMoeTP) raise PP8 1P1D throughput | 本轮专项复核。CAR-on comparison near noise/timing insufficient beside corrected native compatibility; KV cap reduces capacity and score, later cross-node comparisons corrected. Explicit bounds attached to existing qualified alternatives, not a separate positive path. |
| G1149 | source:pr23-DC56 / Compare fused residual/RMSNorm tail | 源研究结论否定了原优化主张。 原研究结论：refuted (not a fit)。 |
| G1150 | source:pr23-DC57 / Dispatch packed FP4 activations directly into the supported decode A4W4 expert path. | 源行尚未实际验证该优化主张。 原研究结论：untested (in SGL era)。 |
| G1151 | source:pr23-DC58 / Evaluate demand-aware context balance once per-rank step and indexer traffic have been measured. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1152 | source:pr23-DC59 / Priors re-checked on real traces: graph batch ~20-24, indexer ~5% of step, MoE ~half, indexer kernel has headroom | 源研究结论否定了原优化主张。 原研究结论：refuted (batch, indexer share, indexer headroom) / confirmed (MoE share)。 |
| G1153 | source:pr23-DC6 / Fresh-stack v0.5.21 decode is 7-12% slower than a warm stack ("gap A"); restart resets it, /flush_cache does not | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1154 | source:pr23-DC60 / Step time grows smoothly with graph batch; MoE pad rows are masked under DP attention | 源研究结论否定了原优化主张。 原研究结论：refuted (cause of the 8-&gt;10 step open)。 |
| G1155 | source:pr23-DC61 / Per-kernel launch overhead is a top-ranked verify cost | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (measurement)。 原结果摘要：1,191-2,082 kernels/verify, 711-925 under 6 us = 3.2-4.3 ms/step (10-17% of verify); write-through stores fix untested 保留待实证复核。 |
| G1156 | source:pr23-DC62 / Low-batch decode end is memory-bandwidth bound | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (low batch); full-load floor model inconclusive。 原结果摘要：graph batch 1 verify 15.8 ms ~ 11 ms weights + 4.8 ms launch; TP4 fit intercept 21.3 ms vs 140 GB / 6.5 TB/s = 21.6 ms; TP8 bytes model 74.0 GB/step -&gt; 12.33 ms floor at 6 TB/s (model only) 保留待实证复核。 |
| G1157 | source:pr23-DC63 / Compare native or shape-gated fused DSA indexer | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1158 | source:pr23-DC64 / rocm10 image -10% decode comes from KV length / indexer / SGLang source changes (#47960 top-k) / MoE | 源研究结论否定了原优化主张。 原研究结论：refuted (listed causes); Triton 3.8 spill confirmed。 |
| G1159 | source:pr23-DC65 / Stock Triton DSA decode switches to a slower split-dim kernel above 64 verify rows/rank, explaining K3 +1.2% at C64 only | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1160 | source:pr23-DC66 / Decode stream-interval 30 + CLIP_MAX_NEW_TOKENS_ESTIMATION=8 helps without TTFT cost | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1161 | source:pr23-DC67 / sglang #47278 / KF sparse MLA speed vLLM decode | 源研究结论否定了原优化主张。 原研究结论：refuted (not ported)。 |
| G1162 | source:pr23-DC69 / The first two #47897 A/Bs measured the kernel | 源研究结论否定了原优化主张。 原研究结论：refuted (both silent dead paths)。 |
| G1163 | source:pr23-DC7 / `index_share_for_mtp_iteration=true` gives throughput | 源结论未确认有效改善。 原研究结论：inconclusive (opposite signs, within noise; not recommended)。 |
| G1164 | source:pr23-DC70 / #47897 gain is larger in PD / AgentX where DP ranks have unequal contexts | 源结论未确认有效改善。 原研究结论：inconclusive (inferred)。 |
| G1165 | source:pr23-DC71 / Evaluate the supported exact single-pass or Triton top-k selection path on the production row distribution. | 本轮专项复核。Long-context partial exact top-k path covered, fused alternative refuted; no duplicate route. |
| G1166 | source:pr23-DC74 / Pack compatible gathered expert inputs into one communication call after measuring the actual gather implementation. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1167 | source:pr23-DC75 / Compare a supported expert-parallel placement against the currently validated tensor/data-parallel layout. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1168 | source:pr23-DC78 / vLLM decode kernels are only 1-2 ms/step behind sglang; ~6 ms of the PD effective step is PD-specific | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：partial。 原结果摘要：context correction (~43-44 ms) inferred 保留待实证复核。 |
| G1169 | source:pr23-DC79 / H1: a new request's 1-token first step makes the batch uneven and drops ranks out of FULL graphs | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1170 | source:pr23-DC8 / 3P1D plateau (~22.3k) after affinity is set by decode GPU step time | 源研究结论否定了原优化主张。 原研究结论：refuted (overturned: cause is the single decode TokenizerManager)。 |
| G1171 | source:pr23-DC81 / Retune GEMM configurations for live sites | 保留该方向待适用实验证据补全。v0.34 a4 clean gate and FlyDSL chosen table rows exist. Isolation source reports 4–5us/call improvement vs neighboring M torch default and typical trace ~45us; exact same-M original baseline absent. Full score invalid due prefill fault; no evidence of E2E gain, source retained table. Candidate existing gemm-live-shape-retune experience only if scoped as reported operator selection, without fabricated matched timing. README:847–859,893–910; results/a4/gate.txt, gemm-tune/glm52_decode_bf16_tuned_gemm.csv:64–69. Different nightly result unfavorable. |
| G1172 | source:pr23-DC83 / Pack compatible gathered expert inputs into one communication call after measuring the actual gather implementation. | 历史完整 E2E 增益不成立。本轮另收录 12-11 独立打包 AG 微基准的有效算子范围，原微基准 Handoff 缺失已登记。 |
| G1173 | source:pr23-DC85 / Evaluate the supported exact single-pass or Triton top-k selection path on the production row distribution. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1174 | source:pr23-DC86 / Target dense layers online FP8 (#51392 targets/ignore; plan claimed it needed an overlay) | 已经有适用的规范解法或成功实测范围，避免重复计分。Dense FP8 same clean a34 gate and pair as UP52. |
| G1175 | source:pr23-DC87 / MXFP4 indexer K cache (#61985, target layers; draft kept FP8 via fork#12/#72480) | 原极长上下文泛化及独立吞吐增益仍未证实。本轮收录实际 capacity 提升和独立正确性证据覆盖的精度范围。 |
| G1176 | source:pr23-DC88 / Skip MoE padding rows (#66799), sampling kernel, MTP BF16 MoE / lm_head, KF MoE gemm1 are worth doing | 源研究结论否定了原优化主张。 原研究结论：refuted (judged, no run)。 |
| G1177 | source:pr23-DC89 / Tune speculative draft depth | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1178 | unadmitted-scope:pr23-DC9 / 早期 tokenizer workers 的独立端到端收益 | 单核 CPU 饱和及多进程分担实测成立。旧整体吞吐/TTFT 有并发、重启和 P MTP 缺失的影响，原 CPU sampler 流也缺失。 |
| G1179 | source:pr23-DC91 / B0 (upstream SGLang 1.0) to R gap is almost all decode per-step | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (location; "outside-loop bookkeeping +1.4 ms/step" later retracted, see DC97)。 原结果摘要：B0 +9.1 ms/step in elementwise, other and RCCL gather; MoE gather ran on RCCL 保留待实证复核。 |
| G1180 | source:pr23-DC92 / Evaluate the compatible Gluon paged-MQA logits implementation on actual sparse-indexer decode shapes. | 保留该方向待适用实验证据补全。Original B0ix combined smokes 2/3 pass, separate kernels6/6 each and normal GSM8K; B0bestix valid +7.1% score, later clean pggdf broad stack includes ix patches and prefill_complete, but original paired clean gate missing. B0 baseline defect tied to capped 250GB HiCache + KV events, not isolated to ix. RUNLOG:277–284,304–326,394–431,57–58; config/B0bestix.env, results/B0bestix-c104/summary.txt, B0bestixpggdf-gate-ref/summary.txt, B0bestixpggdf-cold/summary.txt. Hold for explicit inherited-gate decision. |
| G1181 | source:pr23-DC93 / Verify and activate the supported AITER custom AG/RS path for the actual decode graph descriptors. | 原 +g 比较同时改变两个变量，不能单独归因给 #48302。本轮另收录 12-17 三臂实验中生效的 ROCM700A 开关，#48302 的独立吞吐收益未验证通过。 |
| G1182 | source:pr23-DC94 / Dense online FP8 via torch._scaled_mm/hipBLASLt, vLLM-like layer set without indexer wq_b (overturns DC34) | 跨节点整机收益归因仍不足。本轮收录独立 dense FP8 operator / capacity 实测范围及相应验证。 |
| G1183 | source:pr23-DC95 / MXFP4 indexer K cache (target layers, draft FP8) | 保留该方向待适用实验证据补全。Operator recall gate failed for FP4 indexer long contexts despite limited real gate pass and +7.7% score. Source D41/D42. |
| G1184 | source:pr23-DC96 / Dispatch packed FP4 activations directly into the supported decode A4W4 expert path. | 保留该方向待适用实验证据补全。SGLang routed FP4 gather operator check failed after hook fix, including top-k flips; vLLM exact qualified component retained separately. |
| G1185 | source:pr23-DC97 / Outside-layer speculative bookkeeping (26 alloc_extend, 43 DtoH) costs 1.4 ms/step -&gt; +4-5% | 源研究结论否定了原优化主张。 原研究结论：refuted (retracted D36)。 |
| G1186 | source:pr23-DC98 / Compare Triton, TileLang and aiter DSA backends | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1187 | source:pr23-DC99 / Tune speculative draft depth | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1188 | source:pr23-KV1 / Cross-rank P i -&gt; D j is infeasible on historical-cluster-a (by analogy with old historical-cluster-b failures) | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1189 | source:pr23-KV10 / Cond. B: several NICs fanning into one decode GPU exceed its PCIe link and drop even same-socket | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：v2 auto offset 0: 280.4M drops, 34,509 ACK timeouts at 51 GB/s per D GPU; `ionic_j` only: 0 保留待实证复核。 |
| G1190 | source:pr23-KV11 / v3 dest-pinned HCA (GPU j &lt;-&gt; `ionic_j` on both ends) eliminates A and B | 完整服务认证仍有未解决 ACK timeout。本轮收录实际 transport matrix 与成功数据校验的范围。 |
| G1191 | source:pr23-KV12 / Residual v3 ACK timeouts are stalls slightly over 1.07 s (`MC_IB_TIMEOUT=20`, 4.3 s, removes them) | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1192 | source:pr23-KV13 / Residual ACK timeouts are a timer misfire, or specific to node 136's NIC | 源研究结论否定了原优化主张。 原研究结论：refuted (cause inconclusive)。 |
| G1193 | source:pr23-KV14 / NIC bandwidth / rail hotspot limits P8D8 C144 | 源研究结论否定了原优化主张。 原研究结论：refuted (micro-bursts not excluded)。 |
| G1194 | source:pr23-KV15 / C112 drop is a feedback loop: slower P -&gt; D holds pre-allocated full-input KV while waiting -&gt; D admission blocks -&gt; P bootstrap waits | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：supported by proxy (residency growth is mostly in transfer-wait; feedback loop inferred; not page-exact; first sub-stage to degrade undetermined)。 原结果摘要：Transfer-wait proxy 3.101M -&gt; 8.634M tok, generation 5.405M -&gt; 4.654M; proxy sum +4.782M vs gauge +4.837M 保留待实证复核。 |
| G1195 | source:pr23-KV16 / RDMA transfer is the C80/C112 bottleneck | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1196 | source:pr23-KV17 / Decode HiCache kernel-io copy kernels contend with decode for CU/HBM, and one slow rank stalls all (DPA/MoE sync) | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1197 | source:pr23-KV18 / With D radix, all P-&gt;D transfer shrinks to input minus D prefix | 源研究结论否定了原优化主张。 原研究结论：refuted (partial trimming only)。 |
| G1198 | unadmitted-scope:pr23-KV19 / D session affinity 的原独立端到端吞吐收益 | 原请求窗口与 NIC 采样支持局部复用和传输收益。独立真实输出质量/总体吞吐效应未完整获得。 |
| G1199 | source:pr23-KV2 / `MC_ENABLE_DEST_DEVICE_AFFINITY=0` disables dest affinity | 源研究结论否定了原优化主张。 原研究结论：refuted (config trap)。 |
| G1200 | source:pr23-KV20 / B4's per-rank single-HCA config works on historical-cluster-b | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1201 | source:pr23-KV21 / 3P1D t4-tok4 failure (DP4 receives no KV) is caused by decode tokenizer workers | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1202 | source:pr23-KV22 / Late allocation (`prefill_complete`) frees decode KV held by transfer-waiting requests and raises throughput | 本轮专项复核。Same late allocation action and run group as CA33. No separate rating. |
| G1204 | source:pr23-KV25 / (colleague) cross-node DCP transfer is slow because of prefill-side GPU pack queuing plus Mooncake queue sharding by sum of dst ports | 本轮专项复核。Colleague's DCP packing/queue fix has positive direct component evidence, already covered by the original DCP pack-fix route. The four-part DCP runtime stability bundle ST27 adds separate outcome. |
| G1205 | source:pr23-KV26 / Stock image needs a Mooncake rebuild | 源研究结论否定了原优化主张。 原研究结论：refuted (for nightly)。 |
| G1206 | source:pr23-KV27 / The two Mooncake RDMA diffs (dest-local rail, ACK timeout) are needed on the CI cluster / historical-cluster-a | 源研究结论否定了原优化主张。 原研究结论：refuted (outside crsuse2)。 |
| G1207 | source:pr23-KV28 / Decode RDMA registration ENOMEM is MR-count exhaustion | 源研究结论否定了原优化主张。 原研究结论：refuted (MR count); memlock cause confirmed。 |
| G1209 | source:pr23-KV3 / historical-cluster-b cross-rank failures come from a bad GPU/HCA/rank or a deterministic bad pair/rail | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1210 | source:pr23-KV30 / GIL contention from the KV transfer thread slows prefill | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1211 | source:pr23-KV31 / One-node 4+4 (40,807 tok/s/GPU) is slow from shared resources (clock/power, CPU, NUMA, v2 image/kit) | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1212 | source:pr23-KV32 / One-node: same-node KV transfer is slow and occupies decode KV; `DEST_LOCAL_RAIL` routes it via a cross-socket NIC | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1214 | source:pr23-KV34 / HIP transport is slow under load because copy engines/CUs are taken by prefill GEMM, HiCache copies, RCCL; same-node HIP IPC could still beat RDMA loopback in vLLM (TTFT -0.3 s, ~+ | 源行尚未实际验证该优化主张。 原研究结论：untested (mechanism inferred; option dropped on prior data)。 |
| G1215 | source:pr23-KV35 / A "slow" prefill/decode node pair (or node historical-node-05) is slow because of network bandwidth | 源研究结论否定了原优化主张。 原研究结论：refuted for the node-001 vs node-002 asymmetry; the node-001&lt;-&gt;node-002 link measured ~18% below the 392 Gb/s of node-002&lt;-&gt;node-003, effect on score untested。 |
| G1216 | source:pr23-KV36 / Prefill page fragmentation slows transfer; Mooncake threads sharded by port mod 4 collide | 源研究结论否定了原优化主张。 原研究结论：refuted (fragmentation); inconclusive (sharding)。 |
| G1217 | source:pr23-KV37 / Mooncake #4541 `MC_IB_TIMEOUT=18` applies to both data and notification QPs; #4540 review issues (HIP tests, Copilot hints) are real | 本轮专项复核。Both RDMA QP classes read back timeout18 (default14), bandwidth36.73/37.24GB/s only confirms active knob; no measured ACK/error reduction from timeout alone. HIP unit tests concern the separate #4540 code fix. `mooncake-4540-4541-review-20261111/PROGRESS-20261111.zh-CN.md:52,64-69,121-128`. Tool/support/config validation. |
| G1218 | source:pr23-KV38 / Sporadic stuck KV transfer explains the 1P2D C128 warm-up hang (1 of 1,420) and llr44-48 1800 s timeouts | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1219 | source:pr23-KV39 / Evaluate the supported DMA-BUF versus peer-memory registration options for the actual image and driver. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1220 | source:pr23-KV4 / Failures correlate with cross-NUMA P/D pairs | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (correlation)。 原结果摘要：cross-NUMA 56/1350 (4.148%) fail, same-NUMA 0/1438 保留待实证复核。 |
| G1221 | source:pr23-KV40 / RDMA-registered VRAM is double-counted by the KFD limit check (6.19-specific) | 本轮专项复核。Reanalyzed driver/RDMA double-counting and GEM registration proof; existing GEM MR budget, buffer identity and driver routes/Handoffs, avoid earlier retracted driver-specific attribution. |
| G1222 | source:pr23-KV41 / Others' RDMA works on 6.19 because they register far less VRAM (RCCL hundreds of MB vs 110-190 GB KV per GPU) | 本轮专项复核。Reanalyzed driver/RDMA double-counting and GEM registration proof; existing GEM MR budget, buffer identity and driver routes/Handoffs, avoid earlier retracted driver-specific attribution. |
| G1223 | source:pr23-KV43 / PP8+GEM TTFT p50 12.01 s (vs 7.50 s ref, at 56,298 vs 56,593 tok/s/GPU) is caused by GEM RDMA slowness | 源研究结论否定了原优化主张。 原研究结论：refuted (GEM BW); device-0 cause untested。 |
| G1225 | source:pr23-KV45 / Use GEM-backed KV to avoid the affected KFD DMA-BUF double charge | 本轮专项复核。Reanalyzed driver/RDMA double-counting and GEM registration proof; existing GEM MR budget, buffer identity and driver routes/Handoffs, avoid earlier retracted driver-specific attribution. |
| G1226 | source:pr23-KV47 / Longer `MC_TRANSFER_TIMEOUT`, Mooncake #5005 stream priority, or the HIP transport are needed on historical-cluster-b | 源研究结论否定了原优化主张。 原研究结论：refuted (not needed)。 |
| G1227 | source:pr23-KV48 / historical-cluster-b P8D8 transfer-wait ~10% above historical-cluster-a comes from receive-side backpressure drops | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1228 | source:pr23-KV5 / Cond. A: receiver NIC DMA-writing into the other socket's memory drops frames under multi-rail concurrency | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：b1 (8 rails, cross-NUMA recv): 197-221 Gb/s/rail, 13.2M-22.7M nic_rx_loss/rail, 6.60M PFC pause, 21,063 ACK timeouts; c1 single rail cross-NUMA 389.7 Gb/s clean 保留待实证复核。 |
| G1229 | source:pr23-KV50 / 2P1D on historical-cluster-b needs Mooncake #4540/#4541 | 本轮专项复核。Combined #4540/#4541 result had lower errors but cross-node differences, remaining errors and high retransmissions; no full native gate. Existing destination-rail and driver diagnosis captures qualified pieces; avoid attributing improvement to QP timeout alone. |
| G1230 | unadmitted-scope:pr23-KV51 / 循环等待机制已被独立实验证实的主张 | 原 D metrics 不可靠，循环等待机制仍属推断。已收录实际顺序约束测试、成功部署及持续进展实测。 |
| G1231 | source:pr23-KV52 / GEM KV + OffloadingConnector fault comes from hipMemcpyBatchAsync descriptors, a large BO, or the /dev/shm region | 源研究结论否定了原优化主张。 原研究结论：refuted (suspects); clr cause confirmed。 |
| G1232 | unadmitted-scope:pr23-KV54 / P GEM/VMM 高内存目标的独立端到端收益 | 源资料支持实际 GPU KV 扩容和正确的 VMM 路径，不能独立归因跨节点 score。 |
| G1233 | source:pr23-KV55 / KV transfer is a P4D4 bottleneck (s-series and a-series), e.g. one NIC saturated | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1234 | source:pr23-KV56 / `MC_RDMA_SIGNAL_INTERVAL=32 MC_MAX_WR=4096` (and `MC_WORKERS_PER_CTX=4`) speed transfers | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1235 | source:pr23-KV57 / Evaluate parallel transfer by layer groups / Hash room IDs into sender transfer queue shards / Evaluate Mooncake transport timeout tuning | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1236 | source:pr23-KV58 / Shared-region `pin_mmap_region` 3 MiB rule makes each PP4 worker register the whole CPU region, exceeding the amdkfd limit (U19) | 已经有适用的规范解法或成功实测范围，避免重复计分。Same own-slot registration microtest CA62; mechanism source only. |
| G1237 | source:pr23-KV59 / Prefill 30-190 s stalls are KFD queue evictions of the 1.9 TB `hipHostAlloc` CPU tier (khugepaged/compaction) | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (trigger partly inferred)。 原结果摘要：a38: 190 s stall with 196.8/196.2/88.8/81.0 s evictions on the 4 PP workers, 141 evictions 2,644 s; a36: 0 migrations, 0 evictions, 0 stalls; fix open 保留待实证复核。 |
| G1238 | source:pr23-KV6 / Loss caused by RoCE TC/DSCP/ECN, PCIe relaxed ordering, sender-side cross-NUMA reads, or total ingress bandwidth | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1239 | source:pr23-KV60 / Coalescing CPU-tier KV copy descriptors recovers 4-6% prefill GPU idle | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1240 | source:pr23-KV62 / Pin Mooncake rails by actual GPU/NIC identity | 保留该方向待适用实验证据补全。Topology naming bug confirmed, proposed hip:&lt;i&gt; fix refuted. Effective true device identity/rail routes already covered. |
| G1241 | source:pr23-KV63 / Use a supported HIP VMM import/map path for GEM KV buffers where external-memory handles break copy grouping. | 已经有适用的规范解法或成功实测范围，避免重复计分。GEM/VMM prerequisite, no distinct independent result beyond device-copy and registration scope. |
| G1242 | source:pr23-KV64 / The KV-transfer/GEM path is not B0's problem (nogem / tcp control arms) | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1243 | source:pr23-KV65 / KV transfer is not a bottleneck (few requests waiting), as judged during the B0bestix C104 period; re-examined by D67 on the 60,475 combined stack (base2, historical-node) | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：partial (overturned "not a bottleneck")。 原结果摘要：`prefill_transfer_kv_cache` p50 1.65 s on the TTFT critical path; ~1.4 GB per PP rank per request, ~5.7 GB/s per prefill NIC; D68: the 1.65 s includes control plane (allocation, polling), so per-request efficiency, not bandwidth 保留待实证复核。 |
| G1244 | source:pr23-KV7 / Use destination-local and pinned HCA routing / Pin Mooncake rails by actual GPU/NIC identity | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1245 | source:pr23-KV8 / Tune RDMA work-request queue depth | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1246 | source:pr23-KV9 / Use destination-local and pinned HCA routing | 本轮专项复核。Related already-qualified radix, destination rail, P8D4 headroom/unpin, P MTP seed, DP graph consistency, DMA-BUF, MegaMoeTP or global-bound variant code paths. Preserve stronger existing evidence, not duplicated tentative aliases. |
| G1247 | source:pr23-ME1 / 1 s HCA counter polling itself induces Mooncake ACK timeouts | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1248 | source:pr23-ME10 / in-process ABA rollback is cheaper than full-restart AB | 源研究结论否定了原优化主张。 原研究结论：refuted (as ABA vs AB); reuse cheaper for equal round count。 |
| G1249 | source:pr23-ME11 / R1+R4 regression partly from a node change altering MoE kernel choices | 源研究结论否定了原优化主张。 原研究结论：refuted (partial key coverage)。 |
| G1250 | source:pr23-ME12 / token-by-token greedy parity (decode radix on/off) is a usable correctness oracle | 源研究结论否定了原优化主张。 原研究结论：refuted (rank-numeric cause inferred, untested)。 |
| G1251 | source:pr23-ME13 / "B +8.1% over review author's t2f" measures decode radix | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1252 | source:pr23-ME14 / B's 2-7 ms/step slowdown at running 1-2 is run-to-run variance | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1253 | source:pr23-ME15 / tilelang JIT compile stalls (~11 s) bias the A/B/C comparison | 源研究结论否定了原优化主张。 原研究结论：refuted (&lt;1%)。 |
| G1254 | source:pr23-ME16 / historical-cluster-b reproduces historical-cluster-a B4 | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (throughput); tail cause inconclusive。 原结果摘要：Output 171.43 vs 171.95 tok/s/GPU (-0.30%), Total -1.03%; TTFT p90 +8.2%, ITL p90 +6.4%; D alloc wait 1.8 -&gt; 41.7 ms (KV-blocked reqs 3 -&gt; 40) 保留待实证复核。 |
| G1255 | source:pr23-ME17 / review author's 22,114 tok/s/chip (v0.5.21 P4D4 C40) is a config/image gain | 源结论未确认有效改善。 原研究结论：inconclusive (protocol and config not separated)。 |
| G1256 | source:pr23-ME18 / r2 C144 (18,001 tok/s/GPU) is low because it was the first run after decode restart | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1257 | source:pr23-ME19 / the official per-CONC redeploy protocol would score C176 below 30,562 (3rd round on a reused stack) | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1258 | source:pr23-ME2 / historical-cluster-a 1P1D C80 is slower than review author's historical-cluster-b point because of the cluster (16,891.12 vs 19,513.23 tok/s/GPU input+output) | 源研究结论否定了原优化主张。 原研究结论：not supported (the unaligned run cannot show a cluster gap; one aligned run is +5.14%; still not an equal-environment comparison)。 |
| G1259 | source:pr23-ME20 / Adjust stream response interval | 源行尚未实际验证该优化主张。 原研究结论：untested (e2e)。 |
| G1260 | source:pr23-ME21 / decode MoE dominates the a6b decode step (35-36%) | 源研究结论否定了原优化主张。 原研究结论：refuted (author correction 10-19)。 |
| G1261 | source:pr23-ME22 / gap to B300 is mostly prefill interruption; pure decode is already near B300 | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1262 | source:pr23-ME23 / the 1.33x gap to B300 is cache/token mix | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1263 | source:pr23-ME24 / node 140 is ~3.7% faster than 138 (so b1's +6.6% = 3.7% node + 2.7% patch) | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1264 | source:pr23-ME25 / warm-b1 13.6% below t5b is shorter inputs, not the engine | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：mean input 105.1k vs 122.6k (-14.3%); req/s 3.77 vs 3.74 保留待实证复核。 |
| G1265 | source:pr23-ME26 / 1800 s windows understate 3600 s tok/s/GPU | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：SGL a5-pmtp 32,485 vs 34,635 (-6.2%), a4-spf2 -6.5%, p90 unchanged; vLLM m10 first 1800 s 46,083 vs 3600 s 48,572 保留待实证复核。 |
| G1266 | source:pr23-ME27 / historical-cluster-b 2P1D TTFT at half of historical-cluster-a is real, not a measurement artifact | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1267 | source:pr23-ME28 / attaching the ROCm debug agent ("lean mode ~1.00x") changes perf | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1268 | source:pr23-ME29 / per-GPU throughput ~= prefill-GPU share x req/s per prefill GPU x tokens/request | 源研究结论否定了原优化主张。 原研究结论：identity (not a test); ceiling claim refuted。 |
| G1269 | source:pr23-ME3 / C144 queue build-up explains the C80 bottleneck; historical-cluster-a throughput peaks at C80 | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1270 | source:pr23-ME30 / step-time model predicts Pareto points | 源研究结论否定了原优化主张。 原研究结论：refuted (model biased low)。 |
| G1271 | source:pr23-ME31 / E9 gives no throughput because TTFT is a small share of lane time | 本轮专项复核。E9 v5 background pre-write-back shortened eviction time ~80%, TTFT by14%, E2E +0.7% within noise. Original author explicitly paused without correctness gate, `prefill-opt-20261027/README.zh-CN.md:186-199`; native cache/eviction correctness cannot be inferred merely from assertions, keep private until an actual qualifying gate. |
| G1272 | source:pr23-ME32 / our points sit on the InferenceX e2e-norm frontier | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1273 | source:pr23-ME33 / on the SemiAnalysis cluster our numbers will be lower (#4045 reports ~15% cluster gap) | 源行尚未实际验证该优化主张。 原研究结论：untested (inferred)。 |
| G1274 | source:pr23-ME34 / residual GSM8K misses in the fix arms are the model's, not the stack's | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：27 wrong in all 4 refs; ours 0.966 vs stock FP8 0.967, 12/12 symmetric flips; stock rerun 0.973 -&gt; 0.966 保留待实证复核。 |
| G1275 | source:pr23-ME35 / same-node deployment can stand in for 2-node when reproducing the E10 bad-start | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1276 | source:pr23-ME36 / one-node 4+4 (40,807 tok/s/GPU) represents the deployment; one-node dense FP8 +5.3% is real | 源研究结论否定了原优化主张。 原研究结论：refuted (kit env inert on SGLang image)。 |
| G1277 | source:pr23-ME37 / v2 kit -1.2% vs pkg kit (52,409 vs 53,057, same node) is a kit regression | 源研究结论否定了原优化主张。 原研究结论：refuted (single-run noise ~+-1%)。 |
| G1278 | source:pr23-ME38 / PTPC +1.4% (review author 10-26) and PTPC-broken 53,609 vs off 52,830 are real gains | 源研究结论否定了原优化主张。 原研究结论：refuted (noise, inferred)。 |
| G1279 | source:pr23-ME39 / scores from different historical-cluster-a node pairs can be attributed to config (KV cap -5.7%; kopt-nocap 56,595 = production 56,593) | 源研究结论否定了原优化主张。 原研究结论：refuted (both attributions withdrawn; pair effect real, cause unknown)。 |
| G1280 | source:pr23-ME4 / D transfer-queue time and P waiting time can be summed as separate stages | 源研究结论否定了原优化主张。 原研究结论：refuted (semantics; overlap likely, not measured)。 |
| G1281 | source:pr23-ME40 / 16k long-prefix runaway (2/32 per kopt arm vs 0/128 base, Fisher p ~0.01) is caused by kopt | 源研究结论否定了原优化主张。 原研究结论：refuted (small-sample artifact)。 |
| G1282 | source:pr23-ME41 / MegaMoeTP 1500 s score 64,944 tok/s/GPU at C208 shows a gain | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1283 | source:pr23-ME42 / HiCache min-evict "+16%" at 16384 (upstream #48047 A/B) is real | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1284 | source:pr23-ME43 / TP8 busy decode = graph batch 20-24, step 37-43 ms, M 384-1024 | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1285 | source:pr23-ME44 / the profiler (`DEBUG_CLR_GRAPH_PACKET_CAPTURE=0`) perturbs step time | 源研究结论否定了原优化主张。 原研究结论：refuted (small)。 |
| G1286 | source:pr23-ME45 / indexer cost measured early in a run represents the scoring window | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1287 | source:pr23-ME46 / synthetic-trace decode captures are representative of real AgentX indexer cost | 源研究结论否定了原优化主张。 原研究结论：refuted (mechanism not stated)。 |
| G1288 | source:pr23-ME47 / all DP ranks pad to the busiest rank's graph bucket | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1289 | source:pr23-ME48 / decode-log step times explain client interactivity | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：reproduces intvty p50/p90 within 3.1 tok/s (ratio 0.99-1.03); score-file medians 1-2 higher from wall-time weighting 保留待实证复核。 |
| G1290 | source:pr23-ME49 / microbench kernel gains add up end to end | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1291 | source:pr23-ME5 / G0 (P-guard early release) gain comes from shorter actual outputs | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1292 | source:pr23-ME50 / historical-node-05 is a slow RDMA node | 源研究结论否定了原优化主张。 原研究结论：refuted (for the node)。 |
| G1293 | source:pr23-ME51 / rocm10 sparse-MLA slowdown is cache/TLB (index locality) | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1294 | source:pr23-ME52 / the SGLang headline (53,460) is an InferenceX-compliant comparison point | 源研究结论否定了原优化主张。 原研究结论：refuted (rule-based)。 |
| G1295 | source:pr23-ME53 / historical-cluster-b P8D8 C208 -3.75% (54,468 vs 56,593) is node prefill variance, not a historical-cluster-b slowdown | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：supported (inferred by matching a slow AUS pair; no fast-pair crusoe run)。 原结果摘要：crusoe prefill stages match the slow AUS pair node-001-&gt;node-002 (new tok/batch 7,752 vs 7,749; PP0 interval 332 vs 326 ms; uncached 19,196 vs 19,276 tok/s), not the 56,593 pair (324 ms chunk); transfer wait ~10% longer than AUS (retransmits/ECN) 保留待实证复核。 |
| G1296 | source:pr23-ME54 / single-run deltas below ~10% are signal | 源研究结论否定了原优化主张。 原研究结论：refuted (noise ~10%)。 |
| G1297 | source:pr23-ME55 / first #47897 overlay A/Bs measured the kernel | 源研究结论否定了原优化主张。 原研究结论：refuted (invalid A/Bs)。 |
| G1298 | source:pr23-ME56 / sglang#48302 gives the same-direction gain on stock main single-node | 本轮专项复核。Related already-qualified radix, destination rail, P8D4 headroom/unpin, P MTP seed, DP graph consistency, DMA-BUF, MegaMoeTP or global-bound variant code paths. Preserve stronger existing evidence, not duplicated tentative aliases. |
| G1299 | source:pr23-ME57 / E11's +4.1% reproduces single-node | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1300 | source:pr23-ME58 / J3 11% below m10 (43,269 vs 48,572) is caused by the PR code | 源研究结论否定了原优化主张。 原研究结论：refuted (as attribution; single runs)。 |
| G1301 | source:pr23-ME59 / `/metrics` with multiple API servers is process-local (U5) | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1302 | source:pr23-ME6 / outputs shorter than the trace budget are a client token miscount | 源研究结论否定了原优化主张。 原研究结论：refuted (cause of short outputs untested)。 |
| G1303 | source:pr23-ME60 / nightly offload-test teardown abort is a new bug | 源研究结论否定了原优化主张。 原研究结论：refuted (not new)。 |
| G1304 | source:pr23-ME61 / the decode harness shows the sync-skip gain | 源研究结论否定了原优化主张。 原研究结论：refuted (harness blind); size of the e2e gain uncertain; hipGraphLaunch guess untested。 |
| G1305 | source:pr23-ME62 / Triton top-k lowers real MTP acceptance ~1.2% | 源研究结论否定了原优化主张。 原研究结论：refuted (gate artifact; overturns "not recommended")。 |
| G1306 | source:pr23-ME63 / historical-node slow decode is configuration-related | 源结论未确认有效改善。 原研究结论：inconclusive (cause unknown; node excluded)。 |
| G1307 | source:pr23-ME64 / PP prefill-scheduling overlay regresses -2.8% (a32 56,321 vs 54,747) | 源研究结论否定了原优化主张。 原研究结论：refuted (no gain, not a regression)。 |
| G1308 | source:pr23-ME65 / small-gate acceptance drops (-0.5% dense FP8, -0.9% MXFP4) are real | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1309 | source:pr23-ME66 / C120 evictions come from our own decode trace capture at minute 25 | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：supported (timing), mechanism inferred。 原结果摘要：evictions began 23-37 s after the trace capture in both C120 runs (a45, a46); the same capture at C104 (a42, a44) did not trigger them; mechanism (compaction, +7 GB anon) and C120-only trigger unproven; S_TRACE=0 runs after that (a48 C136) had 0 evictions 保留待实证复核。 |
| G1310 | source:pr23-ME67 / synthetic AL 2.99 (MTP3) matches the InferenceX golden AL | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1311 | source:pr23-ME68 / a49 reproduces on historical-cluster-a within 3% | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：69,682 vs 71,061 tok/s/GPU (-1.9%); ITL p90 +0.6 ms, TTFT mean +0.2 s; full GSM8K 0.9689 at C152 保留待实证复核。 |
| G1312 | source:pr23-ME69 / node and GEM vs non-GEM change vLLM throughput | 源研究结论否定了原优化主张。 原研究结论：refuted (within 1%)。 |
| G1313 | source:pr23-ME7 / -4..+5 token input differences on 9,574 common turns are random drift | 源研究结论否定了原优化主张。 原研究结论：refuted (deterministic marker)。 |
| G1314 | source:pr23-ME70 / fast mode (1200 s) is enough to compare KV/LB parameters | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1315 | source:pr23-ME71 / the earlier gate (GSM8K 200, conc 64, needle 64x16k) is InferenceX-equivalent | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1316 | source:pr23-ME72 / under e2e-normalized interactivity the high-concurrency end is set by the TTFT tail | 该行是诊断观测、定位或对照证据，独立优化主张未建立。TTFT tail and interactivity relationship observed; proposed optimization not independently tested. |
| G1317 | source:pr23-ME73 / #71278 packing pays off only when the gather itself is cheap (AITER custom AG) | 历史 packing 端到端收益没有通过 gate。本轮保留后续已实测有效的算子范围，不重复计数。 |
| G1318 | source:pr23-ME74 / the memory-cap cold-prefix garbling is an InferenceX evaluation constraint | 源研究结论否定了原优化主张。 原研究结论：refuted; line stopped (D28)。 |
| G1319 | source:pr23-ME75 / DP gather switches (FUSED_PAD_GATHER, MASK_PAD_TOPK) are active for GLM-5.2 | 源研究结论否定了原优化主张。 原研究结论：refuted (no-op)。 |
| G1320 | source:pr23-ME76 / SGLang profiler stalls the PD decode scheduler; early profiles show steady state | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1321 | source:pr23-ME77 / throughput is nearly insensitive to prefill speed (D57) | 源研究结论否定了原优化主张。 原研究结论：refuted (author correction)。 |
| G1322 | source:pr23-ME8 / /flush_cache does not reset the host cache (host-used gauge still 4,416/43,968 tokens) | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1323 | source:pr23-ME9 / part of G0's gain is run order / warm-up, not the switch | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1324 | source:pr23-PF1 / historical-cluster-a P8D8 C80 is limited by the prefill service/scheduling path (heavy-tail misses under 4K/rank continue-first chunks), not by D KV | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：partial (location confirmed, mechanism inferred)。 原结果摘要：Queue location measured (P waiting 14.97 reqs / 5.576 s vs D alloc 0.034 s; ledger check P waiting cohort demand 14.948 vs gauge 14.966, D alloc 0.091 vs 0.089); D transfer wait 25.255 reqs is also large; heavy-tail/continue-first is the author's preferred explanation and the chu… 保留待实证复核。 |
| G1326 | source:pr23-PF11 / Compare native or shape-gated fused DSA indexer | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1327 | source:pr23-PF12 / 3P1D prefill arrival-&gt;done growth 3.11 -&gt; 5.60 s (C144 -&gt; C176) means prefill compute saturation | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1328 | source:pr23-PF13 / Lowering the agg prefill delayer cap 60 -&gt; 20 steps improves TTFT without hurting decode | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1329 | source:pr23-PF14 / Tune aggregated prefill delay passes | 源结论未确认有效改善。 原研究结论：no gain / inconclusive (confounded)。 |
| G1330 | source:pr23-PF15 / DP spec/prefill coordination with smaller or larger chunks cuts single-rank prefill idle in agg TP4+DPA | 两个 C64 DP speculative/prefill 协同 chunk 方案均低于已验收对照（约 −14% 与 −9%）。源实验结束了该优化方向。 |
| G1331 | source:pr23-PF16 / Delayer "piggyback" (release other ranks while one continues a chunk) cuts eager steps, est. +5-12% | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1332 | source:pr23-PF17 / DSA prefill context parallelism can split long prompts | 源研究结论否定了原优化主张。 原研究结论：refuted (not feasible)。 |
| G1333 | unadmitted-scope:pr23-PF18 / 早期 SPF 独立端到端吞吐主张 | 旧 serving 的 P draft KV 缺失。已收录直接观察到的 P 调度/队列改善与后来正确的 native SPF 配置。 |
| G1334 | source:pr23-PF19 / Compare shortest-prefill-first scheduling | 本轮专项复核。HRRN aging fixed much of SPF long-tail starvation (&gt;128k p99 1017→302s) in different-node PP4/TP8 comparison; score −4.2%, short TTFT doubled, no independent HRRN native gate located. SPF tail caveat and diagnostic candidate; retain mechanism for future verification without claiming universally effective HRRN optimization. |
| G1335 | source:pr23-PF2 / Heavy-tail miss requests carry a disproportionate share of P miss tokens (41.58% at C80, 57.03% at C112); miss tokens are not P time (miss&lt;1K requests still take ~1.85 s forward) | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：C80: miss&gt;=32K = 332 reqs (3.44%) carry 41.58% of miss tokens, 18.80 chunks, forward 19.13 s; C112: 4.83% / 57.03%, 24.57 chunks, 30.94 s 保留待实证复核。 |
| G1336 | source:pr23-PF20 / Prefill is mostly idle at C128 and below, so 1P1D gives +33% per GPU | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1337 | source:pr23-PF21 / PP4 16k C88 bottleneck is "prefill done -&gt; decode gets KV" (4-stage batch latency + two-pass PP release consensus) | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1338 | unadmitted-scope:pr23-PF22 / 旧 SGLang PP cap 的独立端到端吞吐收益 | 早期同样存在 P draft KV 问题。已收录实测 pipeline cadence/短请求收益和后续通过 gate 的 8k 配置，保留长尾权衡。 |
| G1339 | source:pr23-PF23 / A single PP4 prefill caps at ~3.0 req/s | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1341 | source:pr23-PF25 / A colleague's DCP PD numbers are depressed by prefill running without MTP | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1342 | source:pr23-PF26 / PP4 prefill under load is slow in DSA long-context attention/indexer, not MoE | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：Triton sparse MLA ~100 ms/stage/step (18-25% of kernel time), DSA total ~30-40%, MoE 4-8% 保留待实证复核。 |
| G1343 | source:pr23-PF27 / PP0 is the bottleneck because of input-prep copies (HtoD 1.94 s per 30 steps) with no overlap | 源研究结论否定了原优化主张。 原研究结论：refuted (self-corrected)。 |
| G1344 | source:pr23-PF28 / Evaluate an alternative model-appropriate PP layer split while retaining the same role and pipeline buffers. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1345 | source:pr23-PF29 / Tune pipeline async batch depth | 本轮专项复核。Async PP depth/overlap trials occasionally increased throughput but had short and long native output corruption. Removing both broken knobs restored output; source later qualified specific event-order repair ST32 is already in prefill-PP-nonfinal-KV-event route. Do not publish invalid async score as optimization. ST30 serves as applicability/quality fallback caveat. |
| G1346 | source:pr23-PF3 / P "stops producing" at C112 | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1348 | source:pr23-PF31 / PP comm/scheduling variants help: E4 no early-send, E6 async depth 2, E7 own recv stream | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1349 | source:pr23-PF32 / Compare Triton, TileLang and aiter DSA backends | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1350 | source:pr23-PF33 / Tuning untuned prefill BF16 GEMMs gains 1-3% | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1351 | source:pr23-PF34 / Evaluate compact or ragged KV views for prefill sparse MLA. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1352 | source:pr23-PF35 / The 5.2 ms sparse-MLA slow path comes from the &gt;2 GB KV tensor (64-bit global loads, no buffer load), not locality | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (size dependence)。 原结果摘要：1.9 GB 3.71 ms vs 2.3 GB 5.12 ms; fully scattered 5.20 ms; production is 6.2 GB/layer; size dependence confirmed (layout-independent); 64-bit global-load mechanism per author's reading of the Triton AMD backend, no ISA dump cited (inferred) 保留待实证复核。 |
| G1353 | source:pr23-PF36 / Evaluate compact or ragged KV views for prefill sparse MLA. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1354 | source:pr23-PF37 / Indexer top-k is 6x slower on PP1, PP0 small kernels 6-8x slower, o_proj at 0.86 PFLOPS | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1356 | source:pr23-PF39 / E9 background pre-write-back removes the remaining fence cost | 本轮专项复核。E9 v5 background pre-write-back shortened eviction time ~80%, TTFT by14%, E2E +0.7% within noise. Original author explicitly paused without correctness gate, `prefill-opt-20261027/README.zh-CN.md:186-199`; native cache/eviction correctness cannot be inferred merely from assertions, keep private until an actual qualifying gate. |
| G1357 | source:pr23-PF4 / A per-round fixed overhead/sync is a large part of P service | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1358 | source:pr23-PF40 / Compare native or shape-gated fused DSA indexer / Evaluate absorbed BMM Triton configs / Evaluate gemm2 tile or write-back alternatives using the exact active activation/weight formats and token bucket. / Evaluate FP8 for non-expert weights | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1359 | source:pr23-PF41 / Evaluate FP8 for non-expert weights | 本轮专项复核。P-only dense FP8 improves measured chunk time, isolated FP8 per-token setting may reduce draft work; source P-only E2E flat and isolated per-token FP8 score flat, no complete gate-specific operator comparison. Both-side native-gated capacity in CA48 is sufficient for scoped admission; P-only and per-token settings need separate evidence. `dp-graph-variant-fix-aus-20261103/QA-20261105.zh-CN.md:319-329`. |
| G1360 | source:pr23-PF42 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1361 | source:pr23-PF43 / The top shapes are prefill-bound, so faster decode kernels raise interactivity, not throughput | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：TP4: step -1..-2 ms, interactivity +6%, throughput flat; prefill wait 3.17 -&gt; 4.73, queued slices 70% -&gt; 77%. PP8: 56,595 vs 56,593, interactivity +6.5%/+10% 保留待实证复核。 |
| G1362 | source:pr23-PF44 / PP8 prefill pipeline is not filled (bubble from async depth 1) or has per-stage fixed overhead | 源研究结论否定了原优化主张。 原研究结论：refuted (self-corrected 13:40)。 |
| G1363 | source:pr23-PF45 / PP8 root bottleneck is prefill compute on long cached context; the extra time comes from indexer scoring, top-k over ~250k scores, or HiCache load-back | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1364 | source:pr23-PF46 / If PP8 TTFT mean drops to ~5 s, C208 throughput rises ~16% (~65K) via lane cycle 41.3 -&gt; 35.5 s (REVIEW-20261112 restates it as ~+15%) | 源行尚未实际验证该优化主张。 原研究结论：untested (inferred)。 |
| G1365 | source:pr23-PF47 / Measure and reduce serialized chat-template render cost with a supported frontend execution path. | 只有离线渲染成本观察，实际有效的服务端干预尚未验证。 |
| G1366 | source:pr23-PF48 / vLLM's ~40% extra prefill compute comes from cold requests' cross-conversation sharing | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1367 | source:pr23-PF49 / Mooncake sending KV per chunk (not after the whole prefill) would shorten TTFT for long PP prefills | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1368 | source:pr23-PF5 / Sweep a larger prefill token budget or chunk size while keeping the other scheduler and memory settings fixed. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1369 | source:pr23-PF50 / Short incremental requests could be prefilled on D | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1370 | source:pr23-PF51 / (Plan premise) P4D4 prefill is not a bottleneck | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1371 | source:pr23-PF52 / The prefill TTFT queue is dominated by CPU-tier read-back wait | 源研究结论否定了原优化主张。 原研究结论：refuted (self-corrected)。 |
| G1372 | source:pr23-PF54 / Reduce the prefill chunk or maximum batched-token budget at the measured request mix. | 原单次 +0.79% E2E 差值不足以认定优化。本轮收录 P4096 的实测 pipeline/service-time 组件收益和后续合格组合。 |
| G1373 | source:pr23-PF55 / Threshold + Triton top-k compound super-additively | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：+4.5% (a22, single) vs +1.6% / +1.4% singles (single-run noise ~0.5%); KV-full samples 30% -&gt; 24%; mechanism per author (inferred). Separately, the a29 pair (+4.9%) is a25 config vs a8 config on node-001, not a replicate of a22 保留待实证复核。 |
| G1374 | source:pr23-PF56 / Sweep the engine's long-prefill-token-threshold parameter. | 增益落入已知波动范围或效果尚未复验，无法认定为有效优化。 |
| G1375 | source:pr23-PF57 / Sweep the engine's long-prefill-token-threshold parameter. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1376 | source:pr23-PF58 / Small requests in their own microbatch cut PP4 latency | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1377 | source:pr23-PF59 / Compare upstream PP admission/backlog changes | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1378 | source:pr23-PF6 / The P-queue long tail is caused by the waiting requests' own large misses / host reads | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1379 | source:pr23-PF60 / Sweep a larger prefill token budget or chunk size while keeping the other scheduler and memory settings fixed. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1380 | source:pr23-PF61 / At C152 the prefill stages are only 78-81% busy, and the idle 20% has a fixable cause | 源研究结论否定了原优化主张。 原研究结论：refuted (self-corrected)。 |
| G1381 | source:pr23-PF62 / Triton top-k on the prefill indexer path replaces the slow aiter one-block kernel | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1382 | source:pr23-PF63 / Retune GEMM configurations for live sites | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1383 | source:pr23-PF64 / Retune GEMM configurations for live sites | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1384 | source:pr23-PF65 / Prefill FP4 MoE is ~2.2x above its weight-read floor; a larger batch lowers per-token cost (aiter table -17-24% at 8192) | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1385 | source:pr23-PF66 / Reduce the prefill chunk or maximum batched-token budget at the measured request mix. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1386 | source:pr23-PF67 / #52629 Gluon prefill indexer logits gives prefill +4-6% | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1387 | source:pr23-PF68 / SGLang prefill queueing (66% of time) at ~62% stage utilization is decode-prealloc back-pressure or a long-context fixed cost | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：partial。 原结果摘要：Profile "indexer + sparse MLA bound"; D38: prefill is the C136 bottleneck; D57/D59: throughput elasticity to prefill speed ~0.35-0.6 保留待实证复核。 |
| G1388 | source:pr23-PF69 / Align FP4 prefill indexer row stride to activate fast top-k | 原 FP4 对 FP8 的完整召回率保证仍未建立。本轮收录对相同 FP4 逻辑 logits 的 stride 对齐优化及适用验证。 |
| G1389 | source:pr23-PF7 / The tail is head-of-line blocking by one 500K-700K-token request on the same P rank (continue-first chunk budget) | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1390 | source:pr23-PF70 / FP4 prefill scoring is slow because of multi-launch overhead | 源研究结论否定了原优化主张。 原研究结论：refuted (self-corrected)。 |
| G1391 | unadmitted-scope:pr23-PF71 / 较大 CTA budget 的普遍收益及 tkb 独立端到端收益 | 原始实际单 GPU shape 的 8192 CTA budget 通过逐位一致校验，真实 1/4 请求批次也有收益。已收录该算子范围。默认 16384 在单个真实长前缀测试更慢，tkb 整体 score 落在波动范围。 |
| G1392 | source:pr23-PF73 / Investigate overlapping source-identified CPU preparation with pipeline forward execution under a measured prefill trace. | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1393 | source:pr23-PF8 / The ~11-12 s outlier requests come from decode HiCache / decode radix | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1394 | source:pr23-PF9 / Seed compatible per-role JIT caches | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1395 | source:pr23-RT1 / P queue comes from P-rank load imbalance ("one rank busy, seven idle" / one hot prefill rank) | 源研究结论否定了原优化主张。 原研究结论：refuted (second-scale hot spots not excluded)。 |
| G1396 | source:pr23-RT10 / R1 gain comes from more GPU cache hits or a much larger D batch | 源研究结论否定了原优化主张。 原研究结论：refuted (gain is via P queue/miss)。 |
| G1397 | source:pr23-RT11 / R1-R4 router code is correct because 310 local tests pass | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1398 | source:pr23-RT12 / R2: choosing D rank by in-flight input-token demand removes D KV hotspots and raises throughput | 原跨节点 E2E 优化归因继续排除。本轮收录真实 rank-demand 决策/ledger 验证和实测负载均衡组件结果。 |
| G1399 | source:pr23-RT13 / Equal per-rank request counts mean D is balanced | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1400 | source:pr23-RT14 / R3: crediting host-tier hits separately (host weight 0.5) improves P selection | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1401 | source:pr23-RT15 / R4: pick P by in-flight effective input work + this request's effective input (Dynamo-inspired) to cut P queueing | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1402 | source:pr23-RT16 / Tune KV-aware router overlap weights | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1403 | source:pr23-RT17 / Conversation turns switching P rank indicate routing loss | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1404 | source:pr23-RT18 / P session affinity (pin a conversation to one P rank) beats per-request rescoring | 原整体 score 差异无独立归因。本轮收录已经验证的 P session affinity 功能与匹配 cache/TTFT 观察。 |
| G1405 | source:pr23-RT19 / Test host-aware prefill rank selection weighted by recoverable work and active demand. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1406 | source:pr23-RT2 / Adjust decode running cap and compatible graph maximum | 源研究结论否定了原优化主张。 原研究结论：refuted (C144); C80 raise left untested。 |
| G1407 | unadmitted-scope:pr23-RT20 / D session affinity 的原独立端到端吞吐收益 | 原运行标准导出中断，输出长度解释大部分 score 变化。已收录观察到的 D cache reuse 和实际传输减少。 |
| G1408 | source:pr23-RT21 / Better first P placement for new long sessions would cut the P queue tail | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1409 | source:pr23-RT22 / Decode KV events would change routing decisions (1P1D DP8 with PD_DP_RANK_AFFINITY=1) | 源研究结论否定了原优化主张。 原研究结论：refuted (code read)。 |
| G1410 | source:pr23-RT23 / Cross-rank routing beats same-rank | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1411 | source:pr23-RT24 / P8D4 (12 GPUs) is limited by total D capacity | 既有对布局容量的简单归因不成立。本轮收录在相同节点对实际验证的 A+C 联合配置。 |
| G1412 | source:pr23-RT25 / Evaluate decode radix cache and speculative suffix reuse | 本轮专项复核。Working rank-prefix-hit credit mechanism, 40/64 repeat turns return vs0, D reuse9.2→11.5%, source 7.4% routing picks attributable, score−0.5%. No separate full native quality and incomplete benefit to workload; current strong D-affinity RT20/KV19 retains direct cache/traffic effect. |
| G1413 | source:pr23-RT26 / B300 InferenceX "router-mode kv" routes by cache overlap | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1414 | source:pr23-RT27 / Pin prefill sessions while leaving decode free | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1415 | source:pr23-RT28 / Compare measured prefill work-scoring policies | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1416 | source:pr23-RT29 / Bracket the warm closed-loop concurrency knee | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1417 | source:pr23-RT3 / Tokenization or the client HTTP pool limits TTFT | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1418 | source:pr23-RT30 / Interactivity p90 is set by the busiest decode DP rank; R2 balances tokens not requests; add `token + W x active_requests` (Dynamo/GB300 form) | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1419 | source:pr23-RT31 / W = 180,000 (1 request ~ 170-192k tokens from the v0.5.21 C176 step fit) is the right weight | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1420 | source:pr23-RT32 / Decode per-step efficiency matches ATOM; the ~2x gap is DP-rank imbalance | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1421 | source:pr23-RT33 / On 4+4 C104 the prefill queue is caused by decode prealloc / decode DP-rank imbalance | 源研究结论否定了原优化主张。 原研究结论：refuted (root cause = prefill throughput)。 |
| G1422 | source:pr23-RT34 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1423 | unadmitted-scope:pr23-RT35 / 请求权重的普遍吞吐收益和跨布局固定权重 | 同节点实测交互性改善伴随 TTFT 权衡，缺原逐权重 native gate。已收录实测目标范围及后续验证边界。 |
| G1424 | source:pr23-RT36 / Request-count balance on PP8 TP8 decode | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1425 | source:pr23-RT37 / srt-slurm Infera frontend: kv-aware with no KV-events publisher degrades silently to load-only; her validate() rule "kv-aware requires a kv_events role" is correct | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1426 | unadmitted-scope:pr23-RT38 / cache-aware admission 和串行下发的独立因果归因 | 成功部署同时采用多个 descriptor/API 设置。已收录经过验证的串行 Mooncake admission bundle 及实际功能测试。 |
| G1427 | source:pr23-RT39 / Compare scaling the API frontend independently from router fixes. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1428 | source:pr23-RT4 / kv-aware routing sees D KV/cache state (distinct-block dedup under-counts D KV; D overlap weight matters) | 源研究结论否定了原优化主张。 原研究结论：refuted (real issue: D reports no block info)。 |
| G1429 | unadmitted-scope:pr23-RT40 / U15 线程池修复的独立服务收益 | 单独线程池实现只完成单元测试。已收录 s7b/s9 实际 round-robin 绕过同步分词的有效实战及测量边界。 |
| G1430 | source:pr23-RT41 / s9 decode queueing (6.3 s) comes from round-robin ignoring load | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1432 | source:pr23-RT43 / Decode-leg 502s are a keep-alive race: reqwest pool idle 90 s vs uvicorn keep-alive 5 s (U24) | 保留该方向待适用实验证据补全。U24 local test keepalive1s errors2/7545→0/7548, at actual default5s both zero; J3 full zero errors but uncontrolled. Source grades weak C; actual production mechanism inference. `REPORT-upstream.zh-CN.md:195`. |
| G1433 | unadmitted-scope:pr23-RT44 / engine DP LB 的独立最大吞吐收益 | 实际请求数均衡改善，但 score 无稳定增长且存在 context/KV 与 TTFT 权衡。已收录实际均衡/ITL 范围，按病因选择。 |
| G1434 | source:pr23-RT45 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 源行尚未实际验证该优化主张。 原研究结论：untested (here; see RT52)。 |
| G1435 | unadmitted-scope:pr23-RT46 / 单独 W14 对 decode FULL step 或吞吐的收益 | 原 a5 同时有已 gate 的 BF16 GEMM table，FULL step 未下降。已收录实际组合配置的 KV occupancy、preemption 和延迟改善。 |
| G1436 | source:pr23-RT47 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1437 | source:pr23-RT49 / SPF / cache-aware admission (U3; #66558/#66705/#65339) needed against FCFS low-hit spiral | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1438 | source:pr23-RT5 / Per-pick 0.97 recency decay (not wall-clock) shifts the load memory with arrival rate | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1439 | source:pr23-RT50 / Session-affine decode routing (rank holding last turn's KV) | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1440 | source:pr23-RT51 / Weight decode rank selection by input/KV demand | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1441 | source:pr23-RT52 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 已经有适用的规范解法或成功实测范围，避免重复计分。Router request-weight parity to engine selection is useful deployment/analysis reference, not measured incremental benefit. Existing RT12 router token-demand route covers independent historical positive results. |
| G1442 | source:pr23-RT53 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1443 | source:pr23-RT54 / Dynamo accounts output-block growth in decode selection | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1444 | source:pr23-RT55 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1445 | source:pr23-RT56 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1446 | source:pr23-RT57 / After pggdf both sides leave saturation, so higher concurrency gives a vLLM-like gain (vLLM +18% C104 -&gt; C152) | 已经有适用的规范解法或成功实测范围，避免重复计分。C136 operating-point sweep already retained; no separate large gain or new causal route. |
| G1447 | source:pr23-RT6 / D prealloc head-of-line blocking (break on first unfit request) starves smaller requests | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1448 | source:pr23-RT7 / C112 miss rise is caused by routing turns to different P ranks | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1449 | source:pr23-RT8 / Raising concurrency C80 -&gt; C112 raises throughput (historical-cluster-a P8D8) | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1450 | source:pr23-RT9 / Release prefill routing accounting at completion | 原 SLO/score 归因仍受相关变量约束。本轮仅收录实际 R1 生命周期和 P queue 测量的有效范围。 |
| G1451 | source:pr23-SH1 / Rebalance prefill and decode allocation | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Historical 1P1D/2P1D points report shorter P queues and recovered actual prefix hits when P capacity increased. GPU count changes and the original matched deployment/gate are absent. The source relationship is a feedback observation and the procedure already uses queue/reuse distance/cache-hit/compute feedback to guide further diagnosis. 对应范围：`serving-optimization`。 |
| G1452 | source:pr23-SH10 / B300's 42k comes from DPA (~4x cacheable sessions vs TP), DP-rank session affinity, large host HiCache, high-concurrency scheduler params. | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1453 | source:pr23-SH11 / Agg TP8/DP8 halves weight read per GPU (121 -&gt; ~61 GB) and speeds decode steps. | 源研究结论否定了原优化主张。 原研究结论：refuted for agg throughput in the tested config (t8c, delayer 60, max-prefill-tokens 4096)。 |
| G1454 | source:pr23-SH12 / Plain TP4 (no DPA) as the correct-under-concurrency agg fallback. | 源行尚未实际验证该优化主张。 原研究结论：untested (abandoned)。 |
| G1455 | source:pr23-SH13 / Compare an appropriate prefill expert/tensor placement with validated per-stage and memory feasibility. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1456 | source:pr23-SH14 / 1P(TP4)+1D(TP8) (12 GPUs) beats 2P1D per GPU at low/mid concurrency; below ~C88 one prefill suffices. | 本轮专项复核。Early layout scores cannot be carried forward after absent P draft KV correction. Legacy PP4 embedding/MTP enablement already covered; later valid shape reference points and actual native gates exist in `aus-stock-kit/README.kit-210.md:71-136` and `inferencex-aus-e2e-20261029/README.zh-CN.md:11-26`. 4+4 C80 37,346 with TTFT p90 9.7s and 4+8 C64 28,925 with TTFT p90 5.65s are valid different Pareto points; do not claim causal improvement by changing only layout. The measured CA47 TP8 capacity/queue comparison is separately qualified. Retain operating-point information in a serving workflow/example. |
| G1457 | source:pr23-SH15 / Prefill per-GPU capability is equal across GB300 / ATOM / ours; the gap is all decode. | 本轮专项复核。Observations, decomposition, capacity/episode localization, warm-up/confound rules, or theoretical estimates. Support diagnostics and recorded limits, rather than add another solution by treating an observation as a deployment method. |
| G1458 | source:pr23-SH16 / Use pipeline parallel prefill with a measured stage split | 本轮专项复核。Early layout scores cannot be carried forward after absent P draft KV correction. Legacy PP4 embedding/MTP enablement already covered; later valid shape reference points and actual native gates exist in `aus-stock-kit/README.kit-210.md:71-136` and `inferencex-aus-e2e-20261029/README.zh-CN.md:11-26`. 4+4 C80 37,346 with TTFT p90 9.7s and 4+8 C64 28,925 with TTFT p90 5.65s are valid different Pareto points; do not claim causal improvement by changing only layout. The measured CA47 TP8 capacity/queue comparison is separately qualified. Retain operating-point information in a serving workflow/example. |
| G1459 | source:pr23-SH17 / Rebalance prefill and decode allocation | 本轮专项复核。Early layout scores cannot be carried forward after absent P draft KV correction. Legacy PP4 embedding/MTP enablement already covered; later valid shape reference points and actual native gates exist in `aus-stock-kit/README.kit-210.md:71-136` and `inferencex-aus-e2e-20261029/README.zh-CN.md:11-26`. 4+4 C80 37,346 with TTFT p90 9.7s and 4+8 C64 28,925 with TTFT p90 5.65s are valid different Pareto points; do not claim causal improvement by changing only layout. The measured CA47 TP8 capacity/queue comparison is separately qualified. Retain operating-point information in a serving workflow/example. |
| G1460 | source:pr23-SH18 / DCP4 decode yields +15-30% effective KV (weights saved). | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1461 | source:pr23-SH19 / DCP4 decode beats DPA4 at 4+4. | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1462 | source:pr23-SH2 / Rebalance prefill and decode allocation | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1463 | source:pr23-SH20 / Compare DCP with DPA decoder layout | 源行尚未实际验证该优化主张。 原研究结论：untested (inferred)。 |
| G1464 | source:pr23-SH21 / `--pp-async-batch-depth 1` helps the 1:1 high-throughput points too. | 本轮专项复核。Async PP depth/overlap trials occasionally increased throughput but had short and long native output corruption. Removing both broken knobs restored output; source later qualified specific event-order repair ST32 is already in prefill-PP-nonfinal-KV-event route. Do not publish invalid async score as optimization. ST30 serves as applicability/quality fallback caveat. |
| G1465 | source:pr23-SH22 / Rebalance prefill and decode allocation | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1466 | source:pr23-SH23 / Rebalance prefill and decode allocation | 源研究结论否定了原优化主张。 原研究结论：refuted (desk)。 |
| G1467 | source:pr23-SH24 / Tune pipeline async batch depth | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1468 | source:pr23-SH25 / TP2xPP2 prefill beats TP1xPP4. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1469 | source:pr23-SH26 / `prefill_complete` decode allocation cannot run with PP prefill. | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1470 | source:pr23-SH27 / Rebalance prefill and decode allocation | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1471 | source:pr23-SH28 / Use pipeline parallel prefill with a measured stage split | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 |
| G1472 | source:pr23-SH29 / Bracket the warm closed-loop concurrency knee | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1473 | source:pr23-SH3 / D KV capacity expansion is a priority at 4K C80. | 源研究结论否定了原优化主张。 原研究结论：refuted (as priority)。 |
| G1474 | source:pr23-SH30 / One-node PD (P and D on the same node) costs throughput vs two nodes. | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1475 | source:pr23-SH31 / Compare a supported expert-parallel placement against the currently validated tensor/data-parallel layout. | 本轮专项复核。EP8 operator marginally faster (~3 µs/layer) than TP8 in isolated test but layout not adopted; full deployment quality/performance not established. |
| G1477 | source:pr23-SH33 / GB300 Pareto points are reachable with PP8 1P1D + decode kernels. | 源行尚未实际验证该优化主张。 原研究结论：untested (projection)。 |
| G1478 | source:pr23-SH34 / Two prefills on one node under enroot will not collide on ROCr `@hsa&lt;pid&gt;` (no PID namespace). | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1479 | source:pr23-SH35 / Compare a supported expert-parallel placement against the currently validated tensor/data-parallel layout. | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1480 | source:pr23-SH36 / DP decode start-up (~11 min) is slow because every DP rank reads all 282 shards. | 保留该方向待适用实验证据补全。EP vs non-EP startup observed faster; proposed per-rank shard slicing not isolated, EP runtime support depends on independent gate. Do not promote untested startup patch. |
| G1481 | source:pr23-SH37 / P8D8 cross-node Mooncake PD works on vLLM. | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1482 | source:pr23-SH38 / Prefill, router and KV transfer are not the bottleneck in vLLM P4D4 (11-23). | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Bottleneck assignment at 11-23 operating point with C152 measured reversal, useful existing queue/trace diagnostic. |
| G1483 | source:pr23-SH39 / Compare DCP with DPA decoder layout | 源行尚未实际验证该优化主张。 原研究结论：untested (rejected by reasoning)。 |
| G1484 | source:pr23-SH4 / P8D4 (D TP4/DP4, 12 GPUs) is viable because D KV is ~34% used; tuned P8D4 reaches ~27k tok/s/GPU. | 本轮专项复核。Related already-qualified radix, destination rail, P8D4 headroom/unpin, P MTP seed, DP graph consistency, DMA-BUF, MegaMoeTP or global-bound variant code paths. Preserve stronger existing evidence, not duplicated tentative aliases. |
| G1485 | source:pr23-SH40 / Cross-node P4D4 beats single-node P4D4. | 源行尚未实际验证该优化主张。 原研究结论：untested (not done)。 |
| G1486 | source:pr23-SH41 / Another single-node shape (P6D2, P2D6, P5D3/P3D5/P7D1, prefill TP4, prefill DP4+EP4) beats P4D4 + PP4. | 源行尚未实际验证该优化主张。 原研究结论：untested (paper rejects)。 |
| G1487 | source:pr23-SH42 / C152 is the P4D4 throughput peak (decode KV and prefill both saturated). | 已经有适用的规范解法或成功实测范围，避免重复计分。Concurrency frontier high-side C168 negative; retain applicable operating point and pitfall, no duplicate solution. |
| G1488 | source:pr23-SH43 / P8D4 / P4D8 would not improve throughput per GPU. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1489 | source:pr23-SH44 / At low concurrency TP decode beats DP4 on interactivity (DP4 reads all MoE weights per step regardless). | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1490 | source:pr23-SH45 / P4D4 dominates InferenceX sglang mix at interactivity p90 &lt;= ~100; mix wins above. | 该行是诊断观测、定位或对照证据，独立优化主张未建立。Cross-date mix vs DI interactivity Pareto comparison, not controlled distinct optimization. |
| G1491 | source:pr23-SH46 / vLLM's 70k comes from pushing concurrency higher (C152), not from faster per-step decode. | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (fit-based)。 原结果摘要：Equal at p90 &gt;= ~82; vLLM +17-19% at p90 65-75; at busiest 17 req / 2M ctx sglang ~36.5 ms vs vLLM ~39.3 ms; difference is in the slopes. 保留待实证复核。 |
| G1492 | source:pr23-SH47 / Compare DCP with DPA decoder layout / Adjust tensor width and decode allocation | 源行尚未实际验证该优化主张。 原研究结论：untested (judged no)。 |
| G1493 | source:pr23-SH48 / Bracket the warm closed-loop concurrency knee | 已经有适用的规范解法或成功实测范围，避免重复计分。Same concurrency operating-point evidence as RT57. |
| G1494 | source:pr23-SH5 / B6 2P8+1D8 and B7 4P4+1D8 improve the P tail / throughput. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1495 | source:pr23-SH6 / 2P(TP4)1D beats 3P(TP4)1D(TP8) per GPU since prefill is only 35-45% busy. | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1496 | source:pr23-SH7 / On 3P1D, C192 will not beat C176 (decode compute/KV bound). | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1497 | source:pr23-SH8 / 1P(TP8)1D gives ~3.1M GPU KV per rank (~29% more total prefill GPU KV than 2P(TP4)) and no inter-instance imbalance. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1498 | source:pr23-SH9 / Aggregated TP4+DPA4 on one MI355X node beats PD / approaches B300 agg 42,047 (one KV copy, no per-turn 6.4-6.8 GB re-transfer). | 源研究结论否定了原优化主张。 原研究结论：refuted for 'approaches B300'; no per-GPU difference vs PD。 |
| G1499 | source:pr23-ST1 / The Mooncake session blacklist (`failed_sessions`) is a root cause of cross-rank transfer failures | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1500 | source:pr23-ST10 / 3P1D r1 gate 0/48 comes from the cross-rank Mooncake path or multi-chunk prefill | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1501 | source:pr23-ST11 / Disable the specific incompatible grouped top-k setting after validating the actual affected path on the target image. | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1502 | source:pr23-ST12 / Remaining r2 long-doc errors (41k 65/80, 123k 7/16) are a model/DSA top-2048 limit, not a v0.5.21 bug | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1503 | source:pr23-ST13 / t8 `hicache_check` failure (5/16 first-token flips, max logprob delta 3.28) means write_back/prefill_complete corrupts KV | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1504 | source:pr23-ST14 / 3P1D prefill-2 hangs are hardware on 137 card4-7, a ROCr IPC socket collision, a full KV pool, or first-time aiter GEMM compile | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1505 | source:pr23-ST15 / Prefill hangs are a ROCr scratch-reclaim retry (`HSA_NO_SCRATCH_RECLAIM=0`) deadlocking with collectives under tight HBM | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1506 | source:pr23-ST17 / historical-cluster-a bring-up segfault (`HIPStream::stream()`) comes from `MOONCAKE_DISABLE_HIP_DMABUF=0` inherited from historical-cluster-b | 本轮专项复核。Related already-qualified radix, destination rail, P8D4 headroom/unpin, P MTP seed, DP graph consistency, DMA-BUF, MegaMoeTP or global-bound variant code paths. Preserve stronger existing evidence, not duplicated tentative aliases. |
| G1507 | source:pr23-ST18 / Prefill hangs come from DP ranks choosing different all-reduce backends by local tensor size (QuickReduce vs RCCL); this also explains the 3P1D hangs | 本轮专项复核。Disabling lossy QuickReduce P path coincided with4.5h no hang versus two earlier hangs; source acknowledges unsupported cause inference (other collective choices may still diverge). Later full CAR-disable fallback is admitted ST24, and exact DP graph consistency repair already included. |
| G1508 | source:pr23-ST19 / Prefill memory fault at `0xfffffffff000` comes from custom AR/QuickReduce or top-k v2 | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1509 | source:pr23-ST2 / The 1800 s `KVPoll.WaitingForInput` timeouts at C144 are a single-rank or single-rail fault | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1510 | source:pr23-ST20 / Aggregated TP4+DPA garbling under concurrency is a v0.5.22 regression | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1511 | source:pr23-ST21 / Garbling needs HiCache plus DP attention, and comes from Infera patches | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1512 | source:pr23-ST22 / Garbling comes from one feature: MTP, fused qk-norm-rope/aiter AR fusion, dp-lm-head, tilelang decode, torch top-k, mixed EXTEND/graph steps, flydsl MoE sorting, overlap schedule, | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1513 | source:pr23-ST23 / The defect is in the DP-attention decode CUDA-graph path | 本轮专项复核。Broader/less useful CAR fallbacks or partial wrong root-cause hypotheses; ST24 measured effective disable option, existing repaired collective/graph routes, and native error attribution preserve verified core. |
| G1514 | unadmitted-scope:pr23-ST24 / 仅 copy-in、仅 RS/AG 或 QuickReduce 开关的旧正确性主张 | 这些较窄开关未恢复原问题场景的 native 输出。已收录完整 CAR-disable fallback，适用于受影响版本。 |
| G1515 | source:pr23-ST25 / top-k v2 and the `index_share` default break DSA sparse selection | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1516 | source:pr23-ST26 / Adjust decoder device KV budget within measured safe headroom | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1518 | source:pr23-ST28 / Qualify custom all-reduce capture copy-in | 本轮专项复核。Broader/less useful CAR fallbacks or partial wrong root-cause hypotheses; ST24 measured effective disable option, existing repaired collective/graph routes, and native error attribution preserve verified core. |
| G1519 | source:pr23-ST29 / PD decode with CAR is correct, because decode has no EXTEND/graph alternation | 源研究结论否定了原优化主张。 原研究结论：refuted (overturned twice)。 |
| G1520 | source:pr23-ST3 / Slow GPU memory release after stop is the drm_buddy free path in the driver | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1521 | source:pr23-ST30 / llr35 long-context garbling comes from one of review author's added knobs | 本轮专项复核。Async PP depth/overlap trials occasionally increased throughput but had short and long native output corruption. Removing both broken knobs restored output; source later qualified specific event-order repair ST32 is already in prefill-PP-nonfinal-KV-event route. Do not publish invalid async score as optimization. ST30 serves as applicability/quality fallback caveat. |
| G1522 | source:pr23-ST31 / Compare PP proxy-tensor stream lifetime fix | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1524 | source:pr23-ST33 / HiCache teardown (10-65 min VRAM release with 1 TB host pool per prefill) is due to unlocking the pinned host pool | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1525 | source:pr23-ST34 / Bad start is caused by an E-series change or the PP receive path (tensor lifetime, receive ordering, E1, early send, HW queue aliasing) | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1526 | source:pr23-ST35 / Bad start needs prefill HiCache AND decode CAR, and probably cross-node RDMA timing | 本轮专项复核。Broader/less useful CAR fallbacks or partial wrong root-cause hypotheses; ST24 measured effective disable option, existing repaired collective/graph routes, and native error attribution preserve verified core. |
| G1527 | source:pr23-ST36 / Qualify custom all-reduce capture copy-in | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1528 | source:pr23-ST39 / AgentX scoring was never affected, because contexts &gt; 2048 keep all ranks sparse; short GSM8K triggers it | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1529 | source:pr23-ST4 / historical-node-05 prefill segfault comes from corrupt AITER JIT libraries | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1530 | source:pr23-ST40 / Long-prefix GSM8K misses (lemon tree, Meredith) come from MXFP4 weights, not the stack | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：Stock MXFP4 62/64, stock + FP8 64/64 保留待实证复核。 |
| G1531 | source:pr23-ST41 / K5 C88 decode crash (`OUT_OF_RESOURCES` at 26-29 min, 3/3) is a kernel or graph past ~128 rows, or node-specific | 源研究结论否定了原优化主张。 原研究结论：refuted (rows, node); confirmed (VRAM headroom)。 |
| G1532 | source:pr23-ST42 / K3 C104/C112 at mem 0.95 also has only 1-2 GB effective headroom | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1533 | source:pr23-ST43 / Root cancellations of historical-cluster-a jobs are caused by stopping other users' containers | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1534 | source:pr23-ST44 / 16k long-prefix runaway in kopt arms (4/64 vs 0/128, Fisher p ~0.01) is caused by the kernel changes | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1535 | source:pr23-ST45 / MegaMoeTP weight layout/precision is equivalent to production | 本轮专项复核。Related already-qualified radix, destination rail, P8D4 headroom/unpin, P MTP seed, DP graph consistency, DMA-BUF, MegaMoeTP or global-bound variant code paths. Preserve stronger existing evidence, not duplicated tentative aliases. |
| G1536 | source:pr23-ST46 / The mt4q2 3600 s score stall in the warm-up tail comes from tuned MegaMoeTP params hanging at tiny batch | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1537 | source:pr23-ST47 / Start-up segfaults come from VRAM not yet freed after stopping foreign containers | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1538 | source:pr23-ST48 / The `c10::hip::HIPStream::stream()` start-up segfault is tied to amdgpu 6.19 nodes and triggered by the PD/Mooncake layer, not our scripts | 本轮专项复核。Reanalyzed driver/RDMA double-counting and GEM registration proof; existing GEM MR budget, buffer identity and driver routes/Handoffs, avoid earlier retracted driver-specific attribution. |
| G1539 | source:pr23-ST49 / Evaluate the supported DMA-BUF versus peer-memory registration options for the actual image and driver. / Use GEM-backed KV to avoid the affected KFD DMA-BUF double charge | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1540 | source:pr23-ST5 / Infera's decode-radix model-compat guard works on SGLang 0.5.19 | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1541 | source:pr23-ST50 / amdgpu 6.19 double-counts VRAM registered to the RDMA NIC | 本轮专项复核。Reanalyzed driver/RDMA double-counting and GEM registration proof; existing GEM MR budget, buffer identity and driver routes/Handoffs, avoid earlier retracted driver-specific attribution. |
| G1542 | source:pr23-ST51 / Other users' RDMA works on 6.19 because they register far less VRAM (RCCL: hundreds of MB vs our 110-190 GB of KV per GPU) | 本轮专项复核。Reanalyzed driver/RDMA double-counting and GEM registration proof; existing GEM MR budget, buffer identity and driver routes/Handoffs, avoid earlier retracted driver-specific attribution. |
| G1543 | source:pr23-ST52 / The peer-memory over-offset predicts the absurd `hipMemGetInfo` readings (NICs x chunks x buffer) | 本轮专项复核。Reanalyzed driver/RDMA double-counting and GEM registration proof; existing GEM MR budget, buffer identity and driver routes/Handoffs, avoid earlier retracted driver-specific attribution. |
| G1544 | source:pr23-ST53 / Allocating KV as GEM BOs is charged once and lets PD run on 6.19 at production throughput | 本轮专项复核。Reanalyzed driver/RDMA double-counting and GEM registration proof; existing GEM MR budget, buffer identity and driver routes/Handoffs, avoid earlier retracted driver-specific attribution. |
| G1545 | source:pr23-ST54 / Qualify driver registration backport | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1546 | source:pr23-ST55 / Lower long-context gate after the GEM device-id fix (needle 31/32, gsm8k 30/32) is run-to-run noise | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1547 | source:pr23-ST56 / Validate and provide an exact overflow fallback for large-context workloads before activating constrained top-k paths. | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1548 | source:pr23-ST57 / Reuse DSA indexer selections across MTP draft iterations | 源研究结论否定了原优化主张。 原研究结论：refuted (not needed)。 |
| G1549 | source:pr23-ST58 / Synchronize the graph-variant bound across participating DP ranks before capture/replay selection. | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1550 | source:pr23-ST6 / 3 warmup empty-content errors (R2) are an engine correctness bug | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1551 | source:pr23-ST60 / With only RCCL-style collectives (CAR off, no E11), mismatched variants would not corrupt output | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1552 | source:pr23-ST61 / Synchronize the graph-variant bound across participating DP ranks before capture/replay selection. | 本轮专项复核。Related already-qualified radix, destination rail, P8D4 headroom/unpin, P MTP seed, DP graph consistency, DMA-BUF, MegaMoeTP or global-bound variant code paths. Preserve stronger existing evidence, not duplicated tentative aliases. |
| G1553 | source:pr23-ST62 / AMD CI failures on sglang#48302 are unrelated to the PR | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1554 | source:pr23-ST63 / Assign role/rank-specific readiness and event ports with verified ownership. | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1555 | source:pr23-ST64 / `HSA_ENABLE_SDMA=0` is needed on historical-cluster-b v3 nodes (review author saw weight load stuck in SDMA) | 源研究结论否定了原优化主张。 原研究结论：refuted (this run)。 |
| G1556 | source:pr23-ST65 / The 2P1D K3 warm-up hang is KV transfer stuck in retransmits plus `WAITING_TIMEOUT=1800` | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1557 | source:pr23-ST66 / The s2c silent prefill hang is `hipMemcpyBatchAsync` with too many descriptors | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1558 | source:pr23-ST67 / Recurring non-fatal empty-content failures (3-4 per warm-up, fixed sessions, input 77k-680k) come from the reasoning parser stripping output | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1559 | source:pr23-ST69 / DP + EP + AITER fused shared experts + AG/RS dispatch garbles: gathered shared-expert marks carry the source rank's local row parity, so a token's shared experts run on all `ep_siz | 已经有适用的规范解法或成功实测范围，避免重复计分。Same DC77/UP48 shared-expert correctness and r9 actual experiment. |
| G1560 | source:pr23-ST7 / Turning DSA top-k fusion off causes garbling (early review author note) | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1561 | source:pr23-ST70 / Host-side crashes are HF tokenizers 0.23.3 heap corruption under concurrent tokenization | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1562 | source:pr23-ST71 / ~1.27 TB of pinned Shmem left after a crashed run is a leak | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1563 | source:pr23-ST72 / Adjust decoder device KV budget within measured safe headroom / Use an exact-size pinned-memory allocation policy for each CPU-tier buffer. | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1564 | source:pr23-ST73 / a32 B prefill stalls come from the overlay's `_wait_for_output` change | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1565 | source:pr23-ST74 / 30-70 s prefill stalls are CPU-tier `hipMemcpyBatchAsync`; replaced by: KFD queue evictions of the 1.9 TB `hipHostAlloc` tier, triggered by khugepaged/compaction | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：supported by timing correlation (KFD evictions align with the stalls on a38 D; 0 evictions/0 stalls on a36 A); batch copy superseded, not directly tested; khugepaged trigger inferred。 原结果摘要：a38 D: 190 s stall matching 196.8/196.2/88.8/81.0 s evictions on the 4 PP workers; 141 evictions, 2,644 s; `thp_collapse_alloc` 24/47/4. a36 A: 0 migrations, 0 evictions, 0 stalls. Trigger partly inferred 保留待实证复核。 |
| G1566 | source:pr23-ST75 / Compare profiling-off memory-pressure mitigation | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：partial。 原结果摘要：Trace 13:07:51-13:08:08 -&gt; prefill evicted from 13:08:31 for 41-45 s; anon memory +7 GB, `compact_stall` 38; the C104 runs a42/a44 captured the same trace with no evictions, so the trigger is a timing correlation on two C120 runs (inferred causation); why only at high concurrency… 保留待实证复核。 |
| G1567 | source:pr23-ST76 / Engine THP off (`PR_SET_THP_DISABLE`) prevents evictions / helps | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1568 | source:pr23-ST77 / a33 B's stopped long session (500-660k-token context) is an MXFP4-path failure | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1569 | source:pr23-ST78 / Triton top-k needs a runtime fallback to aiter on abnormal nodes | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1570 | source:pr23-ST79 / Decode TP4 C32 GPU Hang (~30 min) is the TP all-reduce path (AITER CAR + FULL graph), or a sporadic hardware hang | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1571 | source:pr23-ST8 / Residual ACK timeouts after the dest-pinned-rail fix are specific to node 136's NIC | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1572 | source:pr23-ST80 / Pack compatible gathered expert inputs into one communication call after measuring the actual gather implementation. / Translate gathered shared-expert row marks to local ownership before fused expert dispatch. | 已经有适用的规范解法或成功实测范围，避免重复计分。Packed-gather early return constraint for correct shared-expert implementation; existing route pitfall/source code, no new measured optimization. |
| G1573 | source:pr23-ST81 / fork#17's Triton top-k guard is rank-consistent under ShardQ decode-row sharding | 源研究结论否定了原优化主张。 原研究结论：refuted (bug found, fixed)。 |
| G1574 | source:pr23-ST82 / Rust TreeCore garbles prefix-cache hits in our PD config | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1575 | source:pr23-ST83 / B0ix cold-prefix garbling comes from #47897/#47872 | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1576 | source:pr23-ST84 / B0 (SGLang 1.0 main + Mooncake #5584 + sglang #50938, GEM pool, Infera wrapper, docker memory cap) garbles cold long-prefix requests; the draft reading untransferred NextN KV is th | 已经有适用的规范解法或成功实测范围，避免重复计分。Shared capped B0 defect and empirical pool-size action captured under ST86; original causal hypothesis retracted. |
| G1577 | source:pr23-ST85 / HiCache write policy, IO backend or memory layout causes it | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1578 | source:pr23-ST87 / KFD evictions / page migration under the cap corrupt KV | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1579 | source:pr23-ST88 / Decode GPU hardware exceptions (gather kernels) happen only on configs without dense FP8 | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1580 | source:pr23-ST89 / B0's decode CAR is safe because #36088 (copy-in, merged 11-19) fixed the garbling; the v1 note "must disable" was wrong | 保留该方向待适用实验证据补全。The later B0 model gate reports GSM8K .972 with CAR enabled. The attribution to upstream #36088 is inferred and the gate misses rare bad starts. A verified older V1 copy-in result is already retained, with the exact copy-in gate now corrected; the new CAR-disable fallback is a separate measured action. 对应范围：`decode-allreduce-capture-copy-in`。 |
| G1581 | source:pr23-ST9 / A gate wrong answer means transfer or D-radix KV corruption | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1582 | source:pr23-UP1 / `INFERA_PD_DP_RANK_AFFINITY=true` in the copied config enforces same-rank P-&gt;D on the historical-cluster-a build | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1583 | source:pr23-UP10 / v0.5.21 `prefill_complete` requires prefill HiCache L2 write_back ("does not yet support", not a design conflict) | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1584 | source:pr23-UP11 / The decode `--tokenizer-worker-num` gain transfers to InferenceX | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed (code/recipe read)。 原结果摘要：client equivalent; gain applies only when sglang HTTP streams output (e.g. the AMD MI355X DSv4 sglang-router recipe `disagg-umbp-dspark.yaml` already sets `tokenizer-worker-num: 8`); Dynamo recipes use `skip-tokenizer-init`, no gain there 保留待实证复核。 |
| G1585 | source:pr23-UP12 / PR #210 kit runs unchanged on historical-cluster-a with `PREFILL_WORKERS=1` | 本轮专项复核。Related already-qualified radix, destination rail, P8D4 headroom/unpin, P MTP seed, DP graph consistency, DMA-BUF, MegaMoeTP or global-bound variant code paths. Preserve stronger existing evidence, not duplicated tentative aliases. |
| G1586 | source:pr23-UP13 / The new image with 17 sglang-main commits regresses decode | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1587 | source:pr23-UP14 / PR #210 historical-cluster-b numbers can be published on InferenceX directly | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1588 | source:pr23-UP15 / infera-sglang may ship its own image/overlay like ATOM, or patches + waiver | 原来源存在待验证或发布边界问题。 |
| G1589 | source:pr23-UP16 / Reuse DSA indexer selections across MTP draft iterations | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1590 | source:pr23-UP17 / Re-evaluate non-final chunk transfer event placement | 源研究结论否定了原优化主张。 原研究结论：refuted (code read)。 |
| G1591 | source:pr23-UP18 / Qualify pinned runtime and required patch set | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1592 | source:pr23-UP19 / Make KV metrics ZMQ PUSH nonblocking | 源结论未确认有效改善。 原研究结论：inconclusive。 |
| G1593 | source:pr23-UP2 / Migrating to Dynamo removes "D holds input KV while waiting for P" | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1594 | source:pr23-UP20 / srt-slurm #630 must merge before InferenceX CI can run | 源研究结论否定了原优化主张。 原研究结论：refuted (self-correction)。 |
| G1595 | source:pr23-UP21 / Qualify pinned runtime and required patch set | 本轮专项复核。Early layout scores cannot be carried forward after absent P draft KV correction. Legacy PP4 embedding/MTP enablement already covered; later valid shape reference points and actual native gates exist in `aus-stock-kit/README.kit-210.md:71-136` and `inferencex-aus-e2e-20261029/README.zh-CN.md:11-26`. 4+4 C80 37,346 with TTFT p90 9.7s and 4+8 C64 28,925 with TTFT p90 5.65s are valid different Pareto points; do not claim causal improvement by changing only layout. The measured CA47 TP8 capacity/queue comparison is separately qualified. Retain operating-point information in a serving workflow/example. |
| G1596 | source:pr23-UP22 / llr37 stack components are usable on InferenceX | 源研究结论否定了原优化主张。 原研究结论：refuted (most items)。 |
| G1597 | source:pr23-UP23 / Re-evaluate non-final chunk transfer event placement | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1598 | source:pr23-UP24 / Synchronize the graph-variant bound across participating DP ranks before capture/replay selection. | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1599 | source:pr23-UP25 / "Always sparse under DP attention" would be as good as syncing a bound (sglang#48302 R6) | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1600 | source:pr23-UP26 / Select working same-node HIP IPC transport | 源研究结论否定了原优化主张。 原研究结论：refuted (per-image Infera patch difference)。 |
| G1601 | source:pr23-UP28 / Draft-side precision changes (PTPC FP8 draft MoE; in vLLM also #67897 draft sparse LM head, MXFP4 draft KV) are allowed on InferenceX if eval passes | 源研究结论否定了原优化主张。 原研究结论：refuted (overturned her earlier 4.3 reading)。 |
| G1602 | source:pr23-UP29 / The ATOM InferenceX recipe excludes `model.layers.78.*` from online FP8 | 源研究结论否定了原优化主张。 原研究结论：refuted (05:40 correction)。 |
| G1603 | source:pr23-UP3 / Infera PR #173 ("prefill wait for decode") changes per-request D-before-P admission | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1604 | source:pr23-UP30 / AKLR kernels/forge are directly usable for GLM-5.2 decode | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1605 | source:pr23-UP31 / Include batch/head dimension in absorbed-BMM config lookup | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1606 | source:pr23-UP32 / Assign role/rank-specific readiness and event ports with verified ownership. | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1607 | source:pr23-UP33 / The #630 historical-cluster-a smoke ran Mooncake over the ionic rails | 源研究结论否定了原优化主张。 原研究结论：refuted (overturned)。 |
| G1608 | source:pr23-UP34 / Assign role/rank-specific readiness and event ports with verified ownership. | 源研究结论否定了原优化主张。 原研究结论：refuted (statement corrected)。 |
| G1609 | source:pr23-UP35 / sglang#48047 MIN_EVICT=16384 gives an e2e gain on main like E1 (+2.8%) on v0.5.22 | 源结论未确认有效改善。 原研究结论：no gain under the synthetic load (AgentX untested)。 |
| G1610 | source:pr23-UP36 / Overlay / runtime-replacement gains (incl. production KF) count on the InferenceX curve | 源研究结论否定了原优化主张。 原研究结论：refuted (delivery gap)。 |
| G1611 | source:pr23-UP37 / Infera PR #237 Forge entry is usable now | 源研究结论否定了原优化主张。 原研究结论：refuted (for now)。 |
| G1612 | source:pr23-UP38 / Mooncake #5584 (GEM KV) does not regress existing functions; its Store-RS CI failure is upstream breakage | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1613 | source:pr23-UP39 / Qualify pinned runtime and required patch set | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1614 | source:pr23-UP4 / Evaluate decode radix cache and speculative suffix reuse | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1615 | source:pr23-UP40 / Qualify pinned runtime and required patch set | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1616 | source:pr23-UP41 / InferenceX #5138 recipe equals Infera's earliest #210 kit, so only #235 deltas matter | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1617 | source:pr23-UP42 / #235 patch-only features (CAR+ROCM700A=0, pp-async depth 1 +2.5%, PP_COMM_OVERLAP, evict headroom, KF +8.0%, tuned GEMM +0.9%, FP8 draft MoE +1.0%, dest-local-rail +5.6% second-han | 原来源存在待验证或发布边界问题。 |
| G1618 | source:pr23-UP43 / Stock Mooncake `748af1a5` runs 2P1D/1P1D on historical-cluster-b as-is | 源研究结论否定了原优化主张。 原研究结论：refuted (needs notify off)。 |
| G1619 | source:pr23-UP44 / vLLM v0.34.0 does not garble GLM-5.2 (the Infera Aug garbling record dates from v0.25; the ROCm DSA path was rewritten since, but which change fixed it was not isolated (inferred l | 已经有适用的规范解法或成功实测范围，避免重复计分。v0.34 deployability current real gate, no isolated old/new version A/B, original exact causes unknown. |
| G1620 | source:pr23-UP45 / PTPC draft MoE is a vLLM built-in | 源研究结论否定了原优化主张。 原研究结论：refuted (deferred)。 |
| G1621 | source:pr23-UP47 / U11/U12/U18/U20/U26 are novel upstream contributions | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1622 | source:pr23-UP49 / The P4D4 recipe runs on vLLM main without regression | 已经有适用的规范解法或成功实测范围，避免重复计分。Nightly deployment parity and compatibility; existing qualified neighboring Handoff. |
| G1623 | source:pr23-UP5 / Existing upstream PRs already cover decode radix + MTP for this case | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1624 | source:pr23-UP50 / After #68006, half of U13 is still needed because `uniform` is never True on main | 已经有适用的规范解法或成功实测范围，避免重复计分。Same clean-nightly #71125 evidence as DC90. |
| G1625 | source:pr23-UP51 / If #69254 (amdkfd limit check) and U19 both merge, #69254 would reject GLM-5.2 PP4 1.25 TB | 源行尚未实际验证该优化主张。 原研究结论：untested (estimate only)。 |
| G1626 | source:pr23-UP53 / Upstream #61985 (MXFP4 indexer K cache) can be used verbatim with the MTP draft kept FP8 | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1627 | source:pr23-UP54 / Evaluate the compatible Gluon paged-MQA logits implementation on actual sparse-indexer decode shapes. | 源研究结论否定了原优化主张。 原研究结论：refuted (moot)。 |
| G1628 | source:pr23-UP55 / Merged #66799 / #68614 may cost throughput and need nightly A/B | 保留该方向待适用实验证据补全。Possible throughput effects of merged #66799/#68614 not experimentally isolated. |
| G1629 | source:pr23-UP56 / Nightly + only verbatim upstream/fork PR diffs (C1) matches the overlay-based best | 原研究行已记录观察或局部结论，当前仍缺可独立确认的新增有效解法范围。原结论：confirmed。 原结果摘要：mean 70,412 (70,122-70,672) vs a49 replay 69,682 / crusoe a49 71,061; GSM8K 0.9682/0.9719, AL 3.254 保留待实证复核。 |
| G1630 | source:pr23-UP57 / Validate and provide an exact overflow fallback for large-context workloads before activating constrained top-k paths. | 源研究结论否定了原优化主张。 原研究结论：refuted (own retraction, untested)。 |
| G1631 | source:pr23-UP58 / `LD_PRELOAD` GEM allocator may count as an engine patch under InferenceX | 原来源存在待验证或发布边界问题。 |
| G1632 | source:pr23-UP59 / #71277 pre-quantized dispatch is bit-equal to AITER's internal quant | 已经有适用的规范解法或成功实测范围，避免重复计分。Prequantized dispatch mathematical equivalence constraints; AITER repeated output may vary; existing scoped evidence and pitfalls. |
| G1633 | source:pr23-UP6 / InferenceX NVIDIA GLM-5.2 disagg results use a generic KV-score router only | 源研究结论否定了原优化主张。 原研究结论：refuted (affinity layer had been missed)。 |
| G1634 | source:pr23-UP60 / DeepSeek-V4.1 is a suitable cross-model check for #71125/#69616 | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1635 | source:pr23-UP62 / Pack compatible gathered expert inputs into one communication call after measuring the actual gather implementation. | 历史完整 E2E 增益在波动内或为负。本轮新发现独立打包 AG 微基准的有效范围，保留单次点评。 |
| G1636 | source:pr23-UP63 / PR #235 kit on historical-cluster-b reproduces historical R | 已经有适用的规范解法或成功实测范围，避免重复计分。Kit reproduces baseline R; compatibility/geography comparison and existing Handoff rather than independent optimization gain. |
| G1637 | source:pr23-UP64 / Upstream-only SGLang 1.0 main (B0) reaches 90-97% of R | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1638 | source:pr23-UP65 / The B0-R gap equals the missing KF decode kernels (+8.0%), KF top-k (+1.8%), FP8 draft (+1.6%) and GEMM tables | 源结论未确认有效改善。 原研究结论：inconclusive (arithmetic not supported by trace split)。 |
| G1639 | source:pr23-UP66 / rocm10 nightly is the right base image (rocm724 as control) | 源行尚未实际验证该优化主张。 原研究结论：untested。 |
| G1640 | source:pr23-UP67 / Evaluate FP8 for non-expert weights | 本轮专项复核。Current SGLang-main-era source, current-era agent reviews direct evidence. Existing dense-FP8 main route and historical eviction scope should not duplicate those current experiments. |
| G1641 | source:pr23-UP68 / vLLM-&gt;SGLang backport lands at 63-70k (estimate from vLLM gains x SGLang elasticity) | 保留该方向待适用实验证据补全。Projected vLLM-to-SGLang aggregate range not actual qualified gain; subsequent individual corrected effects covered. |
| G1642 | source:pr23-UP7 / Infera PR #184 (wrapper-only) enables MTP + D radix on unpatched SGLang | 源研究结论否定了原优化主张。 原研究结论：refuted (original PR incomplete)。 |
| G1643 | source:pr23-UP8 / The v0.5.21 image alone is faster than v0.5.19 (P4D4 C40) | 源研究结论否定了原优化主张。 原研究结论：refuted。 |
| G1644 | source:pr23-UP9 / v0.5.21 `_validate_prefill_complete` wrongly rejects full DP attention (uses `dp_size`=1, not `attn_dp_size`=8) | 本轮专项复核。Source/API/CI checks, operational compatibility observation, partial output fix, or matched baseline deployment; tool/task notes where relevant, no independent positive optimization route. |
| G1645 | source:prefill-device-kv-01 / Measured KV capacity, cache-hit and score relationship supplies a diagnostic precedent for prefill residency. | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G1646 | source:prefill-device-kv-02 / Adjust prefill device KV memory budget | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1647 | source:prefill-device-kv-03 / Adjust prefill device KV memory budget | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G1648 | source:prefill-device-kv-04 / Adjust prefill device KV memory budget | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 |
| G1649 | source:prefill-device-kv-05 / Adjust prefill device KV memory budget | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1650 | source:prefill-device-kv-06 / Adjust prefill device KV memory budget | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G1651 | source:prefill-device-kv-07 / Evaluate prefill memory fraction and HiCache bundle | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G1652 | source:prefill-device-kv-08 / Synthetic expert truncation with KV-capped control tests residency constraints, not a deployable model optimization. (probe) Free weight HBM on one leg with synthetic expert trunca | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G1653 | source:prefill-parallelism-01 / Use pipeline parallel prefill with a measured stage split | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G1654 | source:prefill-parallelism-03 / Use pipeline parallel prefill with a measured stage split | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1655 | source:prefill-parallelism-04 / Tune pipeline async batch depth | 该旧版 PP async 配置已知会破坏长上下文输出，不能以模拟吞吐作为成功依据。 |
| G1656 | source:prefill-parallelism-05 / Tune pipeline async batch depth | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1657 | source:prefill-parallelism-06 / Overlap prefill pipeline tensor communication | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1658 | source:prefill-parallelism-07 / Evaluate skipped pure-chunk output communication | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1659 | source:prefill-parallelism-08 / Evaluate no-early-send PP ring scheduling | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G1660 | source:prefill-scheduling-01 / Compare shortest-prefill-first scheduling | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G1661 | source:prefill-scheduling-02 / Tune actual per-rank prefill chunk size | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G1662 | source:prefill-scheduling-03 / Tune actual per-rank prefill chunk size | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1663 | source:prefill-scheduling-04 / Tune actual per-rank prefill chunk size | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1664 | source:prefill-scheduling-05 / Tune actual per-rank prefill chunk size | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1665 | source:prefill-scheduling-06 / Tune actual per-rank prefill chunk size | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G1666 | source:prefill-scheduling-07 / A global-to-per-rank chunk budget interpretation supports the prefill sizing procedure. | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G1667 | source:qwen36_sampler_workset / The existing public one-kernel example already represents this sampler workset. | 与已有资料重复，未形成独立已验收的新增优化证据。 |
| G1668 | source:router-01 / Tune KV-aware router overlap weights | 配置仅出现在方案中，原始来源没有对该项进行实验。 |
| G1669 | source:router-03 / Pin prefill sessions while leaving decode free | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G1670 | source:router-04 / Pin prefill sessions while leaving decode free | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1671 | source:router-05 / Release prefill routing accounting at completion | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G1672 | source:router-06 / Weight decode rank selection by input/KV demand | 原 GLM 编纂表的吞吐记录使用模拟接受长度，当前候选缺少适用的独立正确性验证。 |
| G1673 | source:router-07 / Add a request-count weight to decode rank scoring and sweep the weight at the current concurrency. | 不同栈的二手运行，缺少当前干预路径的适用质量门槛证据。 |
| G1674 | source:router-08 / Weight decode rank selection by input/KV demand | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1675 | source:router-09 / Compare measured prefill work-scoring policies | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1676 | source:router-10 / Compare measured prefill work-scoring policies | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 |
| G1677 | source:router-11 / Test separate GPU and host cache directory accounting | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |
| G1678 | source:router-12 / Evaluate failure circuit-breaker threshold | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 |

## Handoff 及其原始实验

| 编号 | 什么 | 为啥不收录 |
| --- | --- | --- |
| H0001 | acceptance-measurement / R06 (custom AR off, NextN fusion fix out) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0002 | aiter-gemm-retune | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0003 | aiter-gemm-retune / aiter fused-MoE tuner on BF16 draft MoE E=257 | 源实验判定该优化无效或产生负收益。 |
| H0004 | aiter-gemm-retune / llr32 = llr29 + decode BF16 GEMM csv #1 (75 shapes) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0005 | aiter-gemm-retune / llr35 = llr33 + decode BF16 GEMM csv #2 (49 FP8-draft shapes) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0006 | aiter-gemm-retune / llr35r = replicate of llr35 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0007 | aiter-gemm-retune / llr45 prefill harvest (PP4 x TP1, C104) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0008 | aiter-gemm-retune / teammate: agg TP4/DPA4 prefill harvest a6b | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0009 | aiter-gemm-retune / teammate: exact tuning of 5 prefill shapes x M 8192/4096 | 源实验判定该优化无效或产生负收益。 |
| H0010 | allocator-empty-cache / DPA4 port (P25) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0011 | allocator-empty-cache / S2d | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0012 | allocator-empty-cache / S2e | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0013 | allocator-empty-cache / S2g092/S2a/S2b | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0014 | allocator-empty-cache / S2h | 源实验判定该优化无效或产生负收益。 |
| H0015 | allocator-empty-cache / S2i | 源实验判定该优化无效或产生负收益。 |
| H0016 | allocator-empty-cache / S2j | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0017 | allocator-empty-cache / S2k | 源实验判定该优化无效或产生负收益。 |
| H0018 | allocator-empty-cache / S2m | 改动尚未完成实际有效性与适用正确性验证。 |
| H0019 | allocator-empty-cache / S2o | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0020 | allocator-empty-cache / ppdc1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0021 | analysis-toolkit / llsum rows C104 llr37r2/llr50/llr51/llr52 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0022 | best-stack-garble | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0023 | best-stack-garble / llr37 + v3 (teammate) | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0024 | best-stack-garble / llr37 / llr37r / llr37r2 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0025 | best-stack-garble / llr44 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0026 | best-stack-garble / llr45 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0027 | best-stack-garble / llr45r | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0028 | best-stack-garble / llr46 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0029 | best-stack-garble / llr47 | 源实验判定该优化无效或产生负收益。 |
| H0030 | best-stack-garble / llr48 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0031 | best-stack-garble / llr49 / llr48r | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0032 | bottleneck-localization / prealloc-wait gauge, garble-free settings | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0033 | campaign-process / llr10 decode mem 0.93 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0034 | campaign-process / llr11 C prefill --pp-async-batch-depth 1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0035 | campaign-process / llr12 B decode radix + session-affinity both (external P1) | 源实验判定该优化无效或产生负收益。 |
| H0036 | campaign-process / llr13 D decode --stream-interval 30 (external P3) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0037 | campaign-process / llr14 E SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8 (external P2) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0038 | campaign-process / llr16 prefill HiCache io direct (external P7) | 源实验判定该优化无效或产生负收益。 |
| H0039 | campaign-process / llr18/llr19 F verify-graph kernel breakdown | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0040 | campaign-process / llr21/21r/22 prefill SGLANG_PP_COMM_OVERLAP=1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0041 | campaign-process / llr26 MTP draft experts online FP8 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0042 | campaign-process / llr27 MTP K3 EAGLE 3/1/4, sim 2.99 (external P10) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0043 | campaign-process / llr28 MLA bmm per-M configs (external P15) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0044 | campaign-process / llr40 decode --enable-dp-lm-head (external P8) | 源实验判定该优化无效或产生负收益。 |
| H0045 | campaign-process / llr50 ROCM_QUICK_REDUCE_QUANTIZATION=INT4 (external P9) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0046 | campaign-process / llr8 A2 decode mem 0.95 (external P12) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0047 | campaign-process / llr9c A1 decode graph capture set (external P4) | 源实验判定该优化无效或产生负收益。 |
| H0048 | capacity-probe-truncation / x8d | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0049 | capacity-probe-truncation / x8pc | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0050 | case-best-stack-llr37 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0051 | case-best-stack-llr37 / llr1 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0052 | case-best-stack-llr37 / llr11 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0053 | case-best-stack-llr37 / llr21 (mean of 3) | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0054 | case-best-stack-llr37 / llr24 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0055 | case-best-stack-llr37 / llr27 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0056 | case-best-stack-llr37 / llr29 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0057 | case-best-stack-llr37 / llr3 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0058 | case-best-stack-llr37 / llr32 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0059 | case-best-stack-llr37 / llr33 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0060 | case-best-stack-llr37 / llr35 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0061 | case-best-stack-llr37 / llr37 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0062 | case-best-stack-llr37 / llr37-v3 + hicache 500 + E1 (teammate) | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0063 | case-best-stack-llr37 / llr37r | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0064 | case-best-stack-llr37 / llr37r2 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0065 | case-best-stack-llr37 / llr38 | 源实验判定该优化无效或产生负收益。 |
| H0066 | case-best-stack-llr37 / llr39 | 源实验判定该优化无效或产生负收益。 |
| H0067 | case-best-stack-llr37 / llr40 | 源实验判定该优化无效或产生负收益。 |
| H0068 | case-best-stack-llr37 / llr41 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0069 | case-best-stack-llr37 / llr42 | 源实验判定该优化无效或产生负收益。 |
| H0070 | case-best-stack-llr37 / llr43 | 源实验判定该优化无效或产生负收益。 |
| H0071 | case-best-stack-llr37 / llr44 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0072 | case-best-stack-llr37 / llr48 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0073 | case-best-stack-llr37 / llr5 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0074 | case-best-stack-llr37 / llr50 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0075 | case-best-stack-llr37 / llr51 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0076 | case-best-stack-llr37 / llr52 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0077 | case-best-stack-llr37 / llr6 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0078 | case-best-stack-llr37 / llr7 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0079 | case-crossnode-g3x1 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0080 | case-crossnode-g3x1 / g3x1 A1/A2 cross-node G3 C56 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0081 | case-crossnode-g3x1 / g4c1 A2 CONC 52 same-node | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0082 | case-crossnode-g3x1 / g4h1 A2 hipxfer shim | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0083 | case-crossnode-g3x1 / g4k1 chunk 65536 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0084 | case-crossnode-g3x1 / g4n1 A1 (new rule, index_share true, no fix) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0085 | case-crossnode-g3x1 / g4n3 A2 (new rule, index_share false) | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0086 | case-crossnode-g3x1 / g4p1 A2 offload prefetch step 2 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0087 | case-crossnode-g3x1 / g4x1 A1/A2 cross-node G4 C56 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0088 | case-crossnode-g3x1 / g4x2 A1/A2 cross-node G4 C56 replicate | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0089 | case-crossnode-g3x1 / g4xb5 A2 (same-node, sender shard dest) | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0090 | case-crossnode-g3x1 / g4xm4 A2 (same-node, sender shard mix) | 源实验判定该优化无效或产生负收益。 |
| H0091 | case-crossnode-g3x1 / idxf1a A2 (new rule + idlefix) | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0092 | case-crossnode-g3x1 / idxf1b A2 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0093 | case-crossnode-g3x1 / idxf1c A2 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0094 | case-crossnode-g3x1 / same-node band mean (idxf1a/b/c A2) | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0095 | case-dcp-decode-leg | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0096 | case-dcp-decode-leg / dcpx10 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0097 | case-dcp-decode-leg / dcpx11 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0098 | case-dcp-decode-leg / dcpx12 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0099 | case-dcp-decode-leg / dcpx2 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0100 | case-dcp-decode-leg / dcpx3/dcpx4 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0101 | case-dcp-decode-leg / dcpx6 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0102 | case-dcp-decode-leg / dcpx7b | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0103 | case-dcp-decode-leg / dcpx8c | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0104 | case-dcp-decode-leg / dpax1 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0105 | case-dcp-decode-leg / g3x1 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0106 | case-dcp-decode-leg / ppda1 C80 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0107 | case-dcp-decode-leg / ppdc1 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0108 | case-dcp-decode-leg / ppdc2 C64 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0109 | case-dcp-decode-leg / ppdc2 C72 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0110 | case-dcp-decode-leg / ppdc3 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0111 | case-dcp-decode-leg / ppdc4 C80 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0112 | case-dcp-decode-leg / same-node S2 (teammate config) | 源实验判定该优化无效或产生负收益。 |
| H0113 | case-dcp-decode-leg / same-node S2n | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0114 | case-dcp-decode-leg / same-node r4 A2 | 源实验判定该优化无效或产生负收益。 |
| H0115 | case-llrepro-48k | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0116 | case-llrepro-48k / llr1 kit reproduced | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0117 | case-llrepro-48k / llr10 decode mem 0.93 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0118 | case-llrepro-48k / llr11 pp-async-batch-depth 1 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0119 | case-llrepro-48k / llr12 decode radix + session affinity both | 源实验判定该优化无效或产生负收益。 |
| H0120 | case-llrepro-48k / llr13 stream-interval 30 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0121 | case-llrepro-48k / llr14 CLIP_MAX_NEW_TOKENS_ESTIMATION=8 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0122 | case-llrepro-48k / llr15 pp-async-batch-depth 2 | 源实验判定该优化无效或产生负收益。 |
| H0123 | case-llrepro-48k / llr17b prefill chunk 4096 (mem 0.92) | 源实验判定该优化无效或产生负收益。 |
| H0124 | case-llrepro-48k / llr2 decode mem 0.95 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0125 | case-llrepro-48k / llr21 PP comm overlap (mean of 3) | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0126 | case-llrepro-48k / llr23 C88 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0127 | case-llrepro-48k / llr24 C96 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0128 | case-llrepro-48k / llr25 graph cap 80 (K5) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0129 | case-llrepro-48k / llr26 draft MoE online FP8 (K5) | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0130 | case-llrepro-48k / llr27 MTP K3 (EAGLE 3/1/4, sim 2.99) | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0131 | case-llrepro-48k / llr28 MLA bmm per-M configs | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0132 | case-llrepro-48k / llr29 K3 + draft FP8 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0133 | case-llrepro-48k / llr3 index_share both legs | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0134 | case-llrepro-48k / llr31 K3 + graph cap 80 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0135 | case-llrepro-48k / llr32 aiter GEMM csv #1 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0136 | case-llrepro-48k / llr33 decode mem 0.95 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0137 | case-llrepro-48k / llr34 draft MXFP4 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0138 | case-llrepro-48k / llr35/llr35r aiter GEMM csv #2 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0139 | case-llrepro-48k / llr36 decode mem 0.96 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0140 | case-llrepro-48k / llr37/r/r2 C104 (mean of 3) | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0141 | case-llrepro-48k / llr38 prefill chunk 16384 | 源实验判定该优化无效或产生负收益。 |
| H0142 | case-llrepro-48k / llr39 C112 | 源实验判定该优化无效或产生负收益。 |
| H0143 | case-llrepro-48k / llr4 decode detokenizer 4 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0144 | case-llrepro-48k / llr40 dp-lm-head | 源实验判定该优化无效或产生负收益。 |
| H0145 | case-llrepro-48k / llr41 local control broadcast | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0146 | case-llrepro-48k / llr42 overlay fused indexer | 源实验判定该优化无效或产生负收益。 |
| H0147 | case-llrepro-48k / llr43 C108 | 源实验判定该优化无效或产生负收益。 |
| H0148 | case-llrepro-48k / llr44 PP comm overlap off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0149 | case-llrepro-48k / llr45 overlap off + custom AR off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0150 | case-llrepro-48k / llr46 garble-free settings C96 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0151 | case-llrepro-48k / llr47 garble-free settings C112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0152 | case-llrepro-48k / llr48 garble-free settings C88 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0153 | case-llrepro-48k / llr5 decode kernel overlay | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0154 | case-llrepro-48k / llr50 INT4 quick reduce | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0155 | case-llrepro-48k / llr51 decode mem 0.96 at C104 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0156 | case-llrepro-48k / llr52 DP controller blocking poll | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0157 | case-llrepro-48k / llr6 decode custom AR | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0158 | case-llrepro-48k / llr7 TOPK_V2=false | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0159 | case-llrepro-48k / llr8 decode mem 0.95 (K5, overlay, AR) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0160 | case-llrepro-48k / llr9c graph capture 11 sizes | 源实验判定该优化无效或产生负收益。 |
| H0161 | case-llrepro-48k / teammate 4+4 kit (second-hand) | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0162 | case-llrepro-48k / teammate llr37 + chunk-wait patch v3 (second-hand) | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0163 | case-teammate-campaigns | 源实验判定该优化无效或产生负收益。 |
| H0164 | case-teammate-campaigns / T1 cross-rank Mooncake fix v3 vs base (P8D8 C80 1200 s, node tok/s) | 源实验判定该优化无效或产生负收益。 |
| H0165 | case-teammate-campaigns / T1 v4 MC_IB_TIMEOUT=20 (node tok/s) | 源实验判定该优化无效或产生负收益。 |
| H0166 | case-teammate-campaigns / T2 B4 rebuilt on our cluster (out tok/s/GPU) | 源实验判定该优化无效或产生负收益。 |
| H0167 | case-teammate-campaigns / T2 teammate P8D8 C80 aligned vs ours | 源实验判定该优化无效或产生负收益。 |
| H0168 | case-teammate-campaigns / T2 unaligned 1200 s vs aligned 3600 s | 源实验判定该优化无效或产生负收益。 |
| H0169 | case-teammate-campaigns / T3 C80 -&gt; C112 | 源实验判定该优化无效或产生负收益。 |
| H0170 | case-teammate-campaigns / T3 Dynamo-style P score B1 (out) | 源实验判定该优化无效或产生负收益。 |
| H0171 | case-teammate-campaigns / T3 P KV 3.14M -&gt; 3.40M/rank (out) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0172 | case-teammate-campaigns / T3 R1 guard release A0 -&gt; G0 | 源实验判定该优化无效或产生负收益。 |
| H0173 | case-teammate-campaigns / T3 R4 effective-work score (out) | 源实验判定该优化无效或产生负收益。 |
| H0174 | case-teammate-campaigns / T3 Triton DSA RB -&gt; B4 | 源实验判定该优化无效或产生负收益。 |
| H0175 | case-teammate-campaigns / T3 chunk 4096 -&gt; 8192 per rank | 源实验判定该优化无效或产生负收益。 |
| H0176 | case-teammate-campaigns / T3 decode HiCache, P4D4 C40 (node tok/s) | 源实验判定该优化无效或产生负收益。 |
| H0177 | case-teammate-campaigns / T3 decode radix + D affinity B3 (out) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0178 | case-teammate-campaigns / T3 decode radix B2 (out) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0179 | case-teammate-campaigns / T3 decode radix under MTP, P4D4 C40 (node tok/s) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0180 | case-teammate-campaigns / T3 prefill session affinity (out) | 源实验判定该优化无效或产生负收益。 |
| H0181 | case-teammate-campaigns / T4 P8D4 + R2 | 源实验判定该优化无效或产生负收益。 |
| H0182 | case-teammate-campaigns / T4 P8D4 tuning (P-only affinity, graph 64, decode mem 0.90) | 源实验判定该优化无效或产生负收益。 |
| H0183 | case-teammate-campaigns / T4 P8D8 -&gt; P8D4 untuned | 源实验判定该优化无效或产生负收益。 |
| H0184 | case-teammate-campaigns / T4 R2 at P8D8 C80 (out) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0185 | case-teammate-campaigns / T4 R2 decode hit credit 0.5 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0186 | case-teammate-campaigns / T5 2P1D t5b C176 vs 3P1D | 源实验判定该优化无效或产生负收益。 |
| H0187 | case-teammate-campaigns / T5 3P1D R1 C144 | 源实验判定该优化无效或产生负收益。 |
| H0188 | case-teammate-campaigns / T5 3P1D R2 C144 | 源实验判定该优化无效或产生负收益。 |
| H0189 | case-teammate-campaigns / T5 3P1D prefill session affinity C144 | 源实验判定该优化无效或产生负收益。 |
| H0190 | case-teammate-campaigns / T5 decode mem 0.92 C176 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0191 | case-teammate-campaigns / T5 decode mem 0.92 C192 vs C176 | 源实验判定该优化无效或产生负收益。 |
| H0192 | case-teammate-campaigns / T5 decode tokenizer workers 4 C144 | 源实验判定该优化无效或产生负收益。 |
| H0193 | case-teammate-campaigns / T5 prefill mem 0.88 + HiCache 400/200 GB C160 | 源实验判定该优化无效或产生负收益。 |
| H0194 | case-teammate-campaigns / T6 2P1D write_back a1-wt2 -&gt; a1-wb C176 | 源实验判定该优化无效或产生负收益。 |
| H0195 | case-teammate-campaigns / T6 SPF C192 vs C176 | 源实验判定该优化无效或产生负收益。 |
| H0196 | case-teammate-campaigns / T6 prefill MTP a4 cold -&gt; a5-pmtp C176 | 源实验判定该优化无效或产生负收益。 |
| H0197 | case-teammate-campaigns / T6 prefill_complete C192 | 源实验判定该优化无效或产生负收益。 |
| H0198 | case-teammate-campaigns / T6 shortest-prefill-first a1-spf C176 | 源实验判定该优化无效或产生负收益。 |
| H0199 | case-teammate-campaigns / T7 DP spec prefill coordination a7d | 源实验判定该优化无效或产生负收益。 |
| H0200 | case-teammate-campaigns / T7 TOPK_V2 true C48 | 源实验判定该优化无效或产生负收益。 |
| H0201 | case-teammate-campaigns / T7 agg TP8/DP8 C128 | 源实验判定该优化无效或产生负收益。 |
| H0202 | case-teammate-campaigns / T7 agg a3 C48 vs external B300 | 源实验判定该优化无效或产生负收益。 |
| H0203 | case-teammate-campaigns / T7 agg delayer 120 + mem 0.90 | 源实验判定该优化无效或产生负收益。 |
| H0204 | case-teammate-campaigns / T7 agg delayer 20 | 源实验判定该优化无效或产生负收益。 |
| H0205 | case-teammate-campaigns / T7 agg write_back + mem 0.92 C64 | 源实验判定该优化无效或产生负收益。 |
| H0206 | case-teammate-campaigns / T7 custom AR garble fix (GSM8K 200q correct) | 源实验判定该优化无效或产生负收益。 |
| H0207 | case-teammate-campaigns / T7 delayer piggyback same node | 源实验判定该优化无效或产生负收益。 |
| H0208 | case-teammate-campaigns / T7 index_share true vs false C48 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0209 | case-teammate-campaigns / T8 1P(TP4)+1D(TP8) C64 vs 2P1D C64 | 源实验判定该优化无效或产生负收益。 |
| H0210 | case-teammate-campaigns / T8 2P(PP4)+1D C176 | 源实验判定该优化无效或产生负收益。 |
| H0211 | case-teammate-campaigns / T8 2P1D fused v0.5.22 C176 | 源实验判定该优化无效或产生负收益。 |
| H0212 | case-teammate-campaigns / T8 4+4 C80 (8 GPUs) vs 2P1D C176 (16 GPUs) | 源实验判定该优化无效或产生负收益。 |
| H0213 | case-teammate-campaigns / T8 DCP4 plan A 4+4 C80 | 源实验判定该优化无效或产生负收益。 |
| H0214 | case-teammate-campaigns / T8 PD decode custom AR 4+4 C80 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0215 | case-teammate-campaigns / T8 PP layer split 19/19/20/20 | 源实验判定该优化无效或产生负收益。 |
| H0216 | case-teammate-campaigns / T8 PP4 + prefill MTP C64 vs TP4/DPA cold | 源实验判定该优化无效或产生负收益。 |
| H0217 | case-teammate-campaigns / T8 PP4 chunk 16384 -&gt; 8192 C88 | 源实验判定该优化无效或产生负收益。 |
| H0218 | case-teammate-campaigns / T8 decode request weight 1P1D C88 | 源实验判定该优化无效或产生负收益。 |
| H0219 | case-teammate-campaigns / T8 decode request weight 4+8 C88 | 源实验判定该优化无效或产生负收益。 |
| H0220 | case-teammate-campaigns / T8 pp-async-batch-depth 1 4+8 C112 | 源实验判定该优化无效或产生负收益。 |
| H0221 | case-teammate-campaigns / T9 E1 eviction headroom 512K | 源实验判定该优化无效或产生负收益。 |
| H0222 | case-teammate-campaigns / T9 E1 replicate | 源实验判定该优化无效或产生负收益。 |
| H0223 | case-teammate-campaigns / T9 HC300 + E1 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0224 | case-teammate-campaigns / T9 HC500 + E1 | 源实验判定该优化无效或产生负收益。 |
| H0225 | case-teammate-campaigns / T9 Triton sparse MLA &gt; 2 GiB (ms per layer) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0226 | case-teammate-campaigns / T9 llr37 + v3 patch vs our llr37 mean | 源实验判定该优化无效或产生负收益。 |
| H0227 | case-teammate-campaigns / ours llr1 reproduction of 4+4 C80 | 源实验判定该优化无效或产生负收益。 |
| H0228 | case-v0519-start | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0229 | case-v0519-start / C32 (validated config.sh, cross-node P4D4) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0230 | case-v0519-start / C40 starting point (config.full minus 2) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0231 | case-v0519-start / P8D8 C112 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0232 | case-v0519-start / P8D8 C144 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0233 | case-v0519-start / P8D8 C192 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0234 | case-v0519-start / P8D8 C256 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0235 | case-v0519-start / P8D8 C80 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0236 | case-v0519-start / R03-R07 garble bisect | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0237 | case-v0519-start / SGLANG_DSA_FUSE_TOPK=0 (upstream PR #36714 table) | 源实验判定该优化无效或产生负收益。 |
| H0238 | case-v0519-start / T1 real-acceptance C40 fast | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0239 | case-v0519-start / same-node P4D4 C40 fast, HiCache off | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0240 | case-v0519-start / same-node P4D4 C40 full, triton DSA + IndexShare ON + HiCache | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0241 | case-v0519-start / synthetic 8-expert KV capacity | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0242 | case-v0519-start / t2f P4D4 C40 (custom AR off) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0243 | case-v0519-start / t2f P4D4 C56 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0244 | case-v0519-start / t2f sweep C72 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0245 | case-v0519-start / t2f sweep C96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0246 | case-v0521-samenode | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0247 | case-v0521-samenode / e1c (v0.5.21 relaxed: HiCache ratio 1.5, decode mem 0.85, fused indexer off) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0248 | case-v0521-samenode / e2c (v0.5.21 target config pass) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0249 | case-v0521-samenode / e2g A1 (fresh) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0250 | case-v0521-samenode / e2g A2 (warm-stack protocol) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0251 | case-v0521-samenode / hc50 A2 (HiCache 50 GB/rank, C40) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0252 | case-v0521-samenode / k1 A2 (HiCache 360) | 源实验判定该优化无效或产生负收益。 |
| H0253 | case-v0521-samenode / ofg2h21 A2 (G2K1, C56, decode tok/detok 4/4) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0254 | case-v0521-samenode / ofg3b A2 (OffloaderV2 G3K1) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0255 | case-v0521-samenode / ofg4b A2 (OffloaderV2 G4K1) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0256 | case-v0521-samenode / ofg4b A3 (G4K1, C56) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0257 | case-v0521-samenode / ofg4h5 / ofg3h14 / ofg2h22 A2 (C64, same node) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0258 | case-v0521-samenode / ofs0 A2 (OffloaderV2 G8K1) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0259 | case-v0521-samenode / pc40c A2 (runshare v1 decode in-flight KV cap 0.5) | 源实验判定该优化无效或产生负收益。 |
| H0260 | case-v0521-samenode / pc48b A2 (prefill_complete) vs pc48e A2 (early) | 源实验判定该优化无效或产生负收益。 |
| H0261 | case-v0521-samenode / pc64 A1 (prefill_complete, C64) | 源实验判定该优化无效或产生负收益。 |
| H0262 | case-v0521-samenode / pf90 A2 (prefill mem 0.90) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0263 | case-v0521-samenode / pf92 A1 (prefill mem 0.92, fresh) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0264 | case-v0521-samenode / q1 A2 (decode max_running 96 + prefill mem 0.88) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0265 | case-v0521-samenode / q1 A3 (C48) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0266 | case-v0521-samenode / q1 A4 (C52) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0267 | case-v0521-samenode / tb56 A2 (runshare v2) vs tb56n A2 (no patch) | 源实验判定该优化无效或产生负收益。 |
| H0268 | case-v0521-samenode / tw90 A2 (decode --tokenizer-worker-num 4) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0269 | case-v0521-samenode / v0.5.19 same-node triton + index_share (Phase 1) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0270 | case-v0521-samenode / wts48 A2 (HiCache write_through_selective) | 源实验判定该优化无效或产生负收益。 |
| H0271 | case-v0521-samenode / wts64 (write_through_selective, C64) | 源实验判定该优化无效或产生负收益。 |
| H0272 | case-v0521-samenode / x128p A2 (prefill 128 experts, prefill KV +36.4 %) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0273 | case-v0521-samenode / x8d2 A2 (decode 8 experts, decode KV +32.9 %) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0274 | case-v0521-samenode / x8p A2 (prefill 8 experts, prefill KV +50.8 %) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0275 | case-v0521-samenode / x8pc A2 (prefill 8 experts, KV capped to 2,433,088) | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| H0276 | cluster-preemption / cluster-wide-end | 改动尚未完成实际有效性与适用正确性验证。 |
| H0277 | cluster-preemption / g4tune | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0278 | cluster-preemption / ofg2h9-reuse | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0279 | cluster-preemption / orphan-containers-node | 改动尚未完成实际有效性与适用正确性验证。 |
| H0280 | concurrency-sweep | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0281 | concurrency-sweep / G3 cross-node C56/C60/C64 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0282 | concurrency-sweep / G4 same-node C52 (g4c1) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0283 | concurrency-sweep / P8D8 C80/C112/C144/C192/C256 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0284 | concurrency-sweep / e2c C40 vs C44 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0285 | concurrency-sweep / e2j C44 (X1) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0286 | concurrency-sweep / garble-free C88/C96/C104/C112 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0287 | concurrency-sweep / llr21 config C80/C88/C96 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0288 | concurrency-sweep / llr37 C104 (x3) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0289 | concurrency-sweep / llr39 C112 | 源实验判定该优化无效或产生负收益。 |
| H0290 | concurrency-sweep / llr43 C108 | 源实验判定该优化无效或产生负收益。 |
| H0291 | concurrency-sweep / pc64 / wts64 C64 | 源实验判定该优化无效或产生负收益。 |
| H0292 | concurrency-sweep / ppdc C56/C64/C72/C80 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0293 | concurrency-sweep / q1 C44/C48/C52 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0294 | concurrency-sweep / t2f C40/C56/C72/C96 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0295 | concurrency-sweep / tb56n C56 -&gt; C64 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0296 | context-resend-decode-radix | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0297 | context-resend-decode-radix / llr12 (ours) | 源实验判定该优化无效或产生负收益。 |
| H0298 | context-resend-decode-radix / teammate P4D4 C40 B (decode radix, opt-in patch) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0299 | context-resend-decode-radix / teammate P4D4 C40 C (B + decode HiCache write_through) | 源实验判定该优化无效或产生负收益。 |
| H0300 | context-resend-decode-radix / teammate P8D4 C80 unpin decode (affinity prefill) + more decode KV | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0301 | context-resend-decode-radix / teammate P8D4 R2 + decode hit credit 0.5 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0302 | context-resend-decode-radix / teammate P8D8 C80 B2 (decode radix only) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0303 | context-resend-decode-radix / teammate P8D8 C80 B3 (B2 + decode session affinity both) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0304 | correctness / R03 -&gt; R05 (decode --disable-custom-all-reduce) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0305 | correctness / first real-acceptance run C40 output fulfilment | 改动尚未完成实际有效性与适用正确性验证。 |
| H0306 | correctness / llr35 real-acceptance check | 改动尚未完成实际有效性与适用正确性验证。 |
| H0307 | correctness / llr37 + patch v3 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0308 | correctness / llr44 (overlap off) | 未满足适用的正确性或质量约束。 |
| H0309 | correctness / llr48 (overlap off, decode custom AR off, async depth 1) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0310 | correctness / prefill MAF 0xfffffffff000 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0311 | correctness-gates / 128 x 16k long-context probe on the unfixed baseline | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0312 | correctness-gates / DCP4 PD gate pdBe-r5g (5 requests) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0313 | correctness-gates / DP2 x DCP2 PD, 40-concurrent sim-off checks (graph) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0314 | correctness-gates / E1 capped-pool gate (--max-total-tokens 300000) and same-cap control | 改动尚未完成实际有效性与适用正确性验证。 |
| H0315 | correctness-gates / aggregated TP4+DP4 GSM8K conc 64 vs conc 1 | 未产生有效的正向优化收益。 |
| H0316 | correctness-gates / garble probe sensitivity: 64 q burst vs 200 q continuous | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0317 | correctness-gates / llr35 (47.9k stack) at real acceptance | 改动尚未完成实际有效性与适用正确性验证。 |
| H0318 | correctness-gates / runshare burst smoke 64 x ~69.4k tokens | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0319 | cross-rank-fix / fix-01 (v1, dest-local rail only) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0320 | cross-rank-fix / fix-02 (v3 final, MC_IB_TIMEOUT=18) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0321 | cross-rank-fix / fix-03 (v4, MC_IB_TIMEOUT=20) | 源实验判定该优化无效或产生负收益。 |
| H0322 | cross-rank-fix / fix-05 (v3, MC_IB_TIMEOUT=24) | 源实验判定该优化无效或产生负收益。 |
| H0323 | cross-rank-fix / fix-06 (v3, roles swapped) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0324 | cross-rank-fix / our dcpx/ppda/llr stacks | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0325 | cross-rank-fix / repro-01 (first pair) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0326 | cross-rank-fix / repro-02 (base) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0327 | custom-ar-garble / PD v0.5.22 decode TP8 custom AR on | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0328 | custom-ar-garble / R03 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0329 | custom-ar-garble / R04 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0330 | custom-ar-garble / R05 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0331 | custom-ar-garble / R06 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0332 | custom-ar-garble / R07 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0333 | custom-ar-garble / agg mtp0-200 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0334 | custom-ar-garble / full llr35 + v3 (custom AR on) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0335 | custom-ar-garble / llr45 vs llr44 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0336 | custom-ar-garble / llr6 vs llr5 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0337 | custom-ar-garble / t2f vs t2e C40 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0338 | custom-ar-garble / t2f vs t2e C56 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0339 | custom-ar-garble / teammate 4+4 C80 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0340 | dcp-on-pd-enablement / T4b-T4d,T4f + 40-concurrent sim-off on DCP4 PD decode | 改动尚未完成实际有效性与适用正确性验证。 |
| H0341 | dcp-on-pd-enablement / pdBeperf-r4 A2 | 源实验判定该优化无效或产生负收益。 |
| H0342 | dcp-on-pd-enablement / pdE2 (DP2xDCP2 PD decode, graph, 40 concurrent) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0343 | dcp-on-pd-enablement / sharded-draft relayout on GPU (mode S) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0344 | dcp-on-pd-enablement / upstream-main-rocm-dcp4 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0345 | dcp-on-pd-enablement / upstream-main-rocm-dcp4-triton | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0346 | dcp-pack-fix / dcpx11 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0347 | dcp-pack-fix / dcpx6 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0348 | dcp-pack-fix / dcpx7b | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0349 | dcp-pack-fix / dcpx9 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0350 | dcp-pack-fix / dpax1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0351 | dcp-pack-fix / g3x1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0352 | dcp-pack-fix / sglang PR #46819 microbench (8192 rows) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0353 | dcp-step-levers / ATOM-PR209-decode-patches | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0354 | dcp-step-levers / PD-r5b-A1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0355 | dcp-step-levers / T10-keep-kv-b-bf16 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0356 | dcp-step-levers / T11-index-share-true-vs-false | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0357 | dcp-step-levers / T12-split-triton-sort-merge | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0358 | dcp-step-levers / T15-split-triton-radix-merge | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0359 | dcp-step-levers / T16-split-triton-radix-200K | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0360 | dcp-step-levers / T18-MoE-EP1-vs-EP4 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0361 | dcp-step-levers / T18-kvb-plus-split-on-vs-off-180K | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0362 | dcp-step-levers / T7-split-indexer-torch | 源实验判定该优化无效或产生负收益。 |
| H0363 | dcp-step-levers / a2a-vs-ag_rs | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0364 | dcp-step-levers / customAR-KV-cost | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0365 | dcp-step-levers / customAR-PD-r2-to-r4 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0366 | dcp-step-levers / customAR-mixed-smoke600 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0367 | dcp-step-levers / customAR-on-vs-off-decodebench-34K | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0368 | dcp-step-levers / pdE2-r2-r6-sim-off-gates-DP2xDCP2-PD-graph | 改动尚未完成实际有效性与适用正确性验证。 |
| H0369 | dcp-step-levers / trace-pdBeperf-r2-verify-bs24 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0370 | decode | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0371 | decode / DCP4 memory probe e7 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0372 | decode / S09 host DSA graph variant (v0.5.21) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0373 | decode / llr12 vs llr11 | 源实验判定该优化无效或产生负收益。 |
| H0374 | decode / llr13 vs llr11 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0375 | decode / llr14 vs llr13 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0376 | decode / llr24 probe C96 vs C80 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0377 | decode / llr4 vs llr3 | 源实验判定该优化无效或产生负收益。 |
| H0378 | decode / llr40 vs llr37 | 源实验判定该优化无效或产生负收益。 |
| H0379 | decode / llr41 vs llr37 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0380 | decode / llr45 vs llr44 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0381 | decode / llr50 vs llr37 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0382 | decode / llr52 vs llr37 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0383 | decode / llr6 vs llr5 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0384 | decode / t2f vs t2e (v0.5.19 cross-node P4D4) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0385 | decode / teammate 3P1D tokenizer workers | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0386 | decode / tw90 vs pf90 (same-node C48) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0387 | decode-admission-policy | 未产生有效的正向优化收益。 |
| H0388 | decode-admission-policy / X1 (observation) | 未产生有效的正向优化收益。 |
| H0389 | decode-admission-policy / llr14 CLIP_MAX_NEW_TOKENS_ESTIMATION=8 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0390 | decode-admission-policy / pc40c A1 runshare v1 (fresh) | 未产生有效的正向优化收益。 |
| H0391 | decode-admission-policy / pc40c A2 runshare v1 (warm) | 源实验判定该优化无效或产生负收益。 |
| H0392 | decode-admission-policy / pc40d A1 runshare v2 (fresh) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0393 | decode-admission-policy / pc48b prefill_complete (child) | 源实验判定该优化无效或产生负收益。 |
| H0394 | decode-admission-policy / tb56 A1 runshare v2 (fresh) | 源实验判定该优化无效或产生负收益。 |
| H0395 | decode-admission-policy / tb56 A2 runshare v2 (warm) | 源实验判定该优化无效或产生负收益。 |
| H0396 | decode-admission-policy / tb56 A3 runshare v2 (warm) | 源实验判定该优化无效或产生负收益。 |
| H0397 | decode-admission-policy / teammate a1-pcwb prefill_complete (child, second-hand) | 源实验判定该优化无效或产生负收益。 |
| H0398 | decode-admission-policy / teammate a1-spf C192 vs C176 (second-hand) | 未产生有效的正向优化收益。 |
| H0399 | decode-bench-tools-overview / tool1 vs real PD decode leg | 改动尚未完成实际有效性与适用正确性验证。 |
| H0400 | decode-bench-tools-overview / tool3 vs tool1 C4 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0401 | decode-bench-tools-overview / tool3 vs tool1 C8 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0402 | decode-dpa-vs-dcp | 源实验判定该优化无效或产生负收益。 |
| H0403 | decode-dpa-vs-dcp / DCP decode mem 0.90 / 0.92 cross-node (dcpx4 / dcpx3) | 源实验判定该优化无效或产生负收益。 |
| H0404 | decode-dpa-vs-dcp / DP2 x DCP2 decodebench vs DCP4, 131K | 源实验判定该优化无效或产生负收益。 |
| H0405 | decode-dpa-vs-dcp / PD decode KV usage, DCP4, C40 | 源实验判定该优化无效或产生负收益。 |
| H0406 | decode-dpa-vs-dcp / dcpx10 / dcpx12 (other DCP4 variants on the same fixed stack) | 源实验判定该优化无效或产生负收益。 |
| H0407 | decode-dpa-vs-dcp / dcpx11 vs dpax1 (same v0522 stack after the pack fix) | 源实验判定该优化无效或产生负收益。 |
| H0408 | decode-dpa-vs-dcp / dcpx6 cross-node decode-only swap (before transfer fixes) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0409 | decode-dpa-vs-dcp / decode output rate C40 (running x accept / step, 4 decode GPUs) | 源实验判定该优化无效或产生负收益。 |
| H0410 | decode-dpa-vs-dcp / fixed-N decode A/B, N=24, ~180K context (mixed server, graph mode) | 源实验判定该优化无效或产生负收益。 |
| H0411 | decode-dpa-vs-dcp / mixed (non-PD) DCP4 vs TP4 no DCP, AgentX c40, one 4-GPU server | 源实验判定该优化无效或产生负收益。 |
| H0412 | decode-dpa-vs-dcp / ppdc1 / ppdc3 (PP4 prefill + DCP4) | 源实验判定该优化无效或产生负收益。 |
| H0413 | decode-dpa-vs-dcp / ppdc2 (PP4 prefill + DCP4, best DCP) | 源实验判定该优化无效或产生负收益。 |
| H0414 | decode-dpa-vs-dcp / ppdc4 vs ppda1 (PP4 prefill, only decode leg switched) | 源实验判定该优化无效或产生负收益。 |
| H0415 | decode-dpa-vs-dcp / r-series pdBeperf-r4 A2 vs non-DCP PD baseline e2g A2 (same node) | 源实验判定该优化无效或产生负收益。 |
| H0416 | decode-dpa-vs-dcp / r-series pdBeperf-r5b A1 | 源实验判定该优化无效或产生负收益。 |
| H0417 | decode-dpa-vs-dcp / teammate equal-load step, 52 running | 源实验判定该优化无效或产生负收益。 |
| H0418 | decode-dpa-vs-dcp / teammate plan A (PP4 + DCP4) vs teammate PP4 + DPA4 | 源实验判定该优化无效或产生负收益。 |
| H0419 | decode-dpa-vs-dcp / teammate-kit S2 vs S1 (same node, PP4 prefill) | 源实验判定该优化无效或产生负收益。 |
| H0420 | decode-dpa-vs-dcp / teammate-kit S2n (S2 + mem 0.88 + empty_cache patch) | 源实验判定该优化无效或产生负收益。 |
| H0421 | decode-kv-capacity | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0422 | decode-kv-capacity / CUDA-graph max bs 64 -&gt; 16 (closed door) | 源实验判定该优化无效或产生负收益。 |
| H0423 | decode-kv-capacity / DSA index-K elision (closed door on v0.5.19/v0.5.21) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0424 | decode-kv-capacity / KV cell GLM-5.2 (v0.5.19) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0425 | decode-kv-capacity / KV cell GLM-5.2 (v0.5.22 4+4 stack, computed from startup lines) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0426 | decode-kv-capacity / MTP off capacity (closed door) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0427 | decode-kv-capacity / T2 sweep holding set C40/C56/C72/C96 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0428 | decode-kv-capacity / X1 C44 held-by-transfer share | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0429 | decode-kv-capacity / decode-mem-fraction llr33 (child) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0430 | decode-kv-capacity / decode-solo capacity probe (C0 control, V1 1P1D) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0431 | decode-kv-capacity / llr39 C112 vs llr37 C104 | 源实验判定该优化无效或产生负收益。 |
| H0432 | decode-kv-capacity / llr7/llr7r C80 binding test | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0433 | decode-kv-capacity / teammate 3P1D capacity model (second-hand) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0434 | decode-kv-capacity / teammate 3P1D decode mem 0.85 -&gt; 0.92 (second-hand) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0435 | decode-kv-capacity / teammate P8D8 residence ledger (second-hand) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0436 | decode-max-running-graph-bs | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0437 | decode-max-running-graph-bs / P8D8 probe (max-running 128, DP8) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0438 | decode-max-running-graph-bs / dcpx11 C56 (DCP4 decode, graph max 128 -&gt; 96, 13 sizes) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0439 | decode-max-running-graph-bs / e2j R2 C40 warm (capture 1..16 + host DSA graph variant) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0440 | decode-max-running-graph-bs / llr25 C96 (per-rank graph cap 80, K5, mem 0.93) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0441 | decode-max-running-graph-bs / llr31 C96 (per-rank graph cap 80, K3) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0442 | decode-max-running-graph-bs / llr9c C80 (DPA4, 11-size capture list) | 源实验判定该优化无效或产生负收益。 |
| H0443 | decode-max-running-graph-bs / q1 A2 C44 warm (decode max-running 64 -&gt; 96 + prefill mem 0.88) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0444 | decode-max-running-graph-bs / q1 A3 C48 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0445 | decode-mem-fraction | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0446 | decode-mem-fraction / L1 sweep 0.85..0.97 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0447 | decode-mem-fraction / S2n | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0448 | decode-mem-fraction / dcpx12 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0449 | decode-mem-fraction / e2c/e2g (0.95) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0450 | decode-mem-fraction / llr10 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0451 | decode-mem-fraction / llr17 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0452 | decode-mem-fraction / llr2 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0453 | decode-mem-fraction / llr25 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0454 | decode-mem-fraction / llr31 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0455 | decode-mem-fraction / llr33 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0456 | decode-mem-fraction / llr36 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0457 | decode-mem-fraction / llr45 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0458 | decode-mem-fraction / llr51 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0459 | decode-mem-fraction / llr8 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0460 | decode-mem-fraction / t6-mem092 (teammate) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0461 | deployment-shape | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0462 | deployment-shape / P8D8 cross-node TP8/DP8 C80 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0463 | deployment-shape / PP4xTP1 prefill bundle vs TP4/DPA4 prefill (DCP4 decode) C56 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0464 | deployment-shape / cross-node g3x1 C56 (A2) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0465 | deployment-shape / cross-node g4x1 / g4x2 C56 (A2) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0466 | deployment-shape / first AgentX baseline 1P1D P4D4 cross-node (v0.5.19) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0467 | deployment-shape / llr1 teammate 4+4 kit reproduced C80 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0468 | deployment-shape / llr37 best stack C104 mean of 3 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0469 | deployment-shape / ppda1 DPA4 decode vs ppdc4 DCP4 decode C80 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0470 | deployment-shape / same-node P4D4 triton + index_share C40 (v0.5.19) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0471 | deployment-shape / same-node P4D4 v0.5.21 warm protocol C40 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0472 | deployment-shape / teammate 1P1D C64 vs 2P1D C64 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0473 | deployment-shape / teammate 4+4 PP4 C80 vs 4+8 PP4 C112 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0474 | deployment-shape / teammate P8D4 + P-only affinity + graph bs 64 + decode mem 0.90 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0475 | deployment-shape / teammate P8D4 + R2 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0476 | deployment-shape / teammate P8D4 untuned C80 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0477 | deployment-shape / teammate agg TP4+DPA4 a3 C48 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0478 | deployment-shape / teammate agg TP8/DP8 t8c C128 | 源实验判定该优化无效或产生负收益。 |
| H0479 | deployment-shape / teammate agg a4 write_back + mem 0.92 C64 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0480 | deployment-shape / teammate agg a5 delayer cap 20 C64 | 源实验判定该优化无效或产生负收益。 |
| H0481 | deployment-shape / teammate agg a6b delayer 120 + mem 0.90 C64 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0482 | deployment-shape / teammate agg a7d DP spec-prefill coordination C64 | 源实验判定该优化无效或产生负收益。 |
| H0483 | deployment-shape / teammate agg b2 delayer piggyback C48 | 源实验判定该优化无效或产生负收益。 |
| H0484 | deployment-shape / teammate agg b4 session affinity off C48 | 源实验判定该优化无效或产生负收益。 |
| H0485 | dsv41-c320-aklr-integration / serving-arm comparisons | 未满足适用的正确性或质量约束。 |
| H0486 | dsv41-c320-reintegration | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0487 | dsv41-decode-bench-tool-nightly / source row | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0488 | dsv41-decode-kf-campaign / F-10 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0489 | dsv41-decode-kf-campaign / F-11 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0490 | dsv41-decode-kf-campaign / F-12 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0491 | dsv41-decode-kf-campaign / F-13 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0492 | dsv41-decode-kf-campaign / F-14 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0493 | dsv41-decode-kf-campaign / F-15 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0494 | dsv41-gemm-retune-nightly | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0495 | dsv41-gemm-retune-nightly / tool3 A/B pass1+pass2 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0496 | gap-analysis-vs-reference / llr1 = teammate kit unchanged on our nodes | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0497 | gap-analysis-vs-reference / ppda3 = ppda1 + router R2 (lever found by the gap analysis) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0498 | gemm-retune-decode / aiter fused-MoE tuner on BF16 draft MoE E=257 | 源实验判定该优化无效或产生负收益。 |
| H0499 | gemm-retune-decode / llr32 = llr29 + decode csv #1 (75 shapes) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0500 | gemm-retune-decode / llr35 = llr33 + decode csv #2 (49 FP8-draft shapes) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0501 | gemm-retune-decode / llr35r = replicate of llr35 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0502 | gemm-retune-decode / tuner microbench, csv #1 (N,K) classes vs torch-native candidate | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0503 | gemm-retune-prefill-bucketed | 改动尚未完成实际有效性与适用正确性验证。 |
| H0504 | gemm-retune-prefill-bucketed / bucket plan gl=1 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0505 | gemm-retune-prefill-bucketed / llr45 harvest | 改动尚未完成实际有效性与适用正确性验证。 |
| H0506 | gemm-retune-prefill-bucketed / teammate exact tune 5 shapes x M 4096/8192 | 源实验判定该优化无效或产生负收益。 |
| H0507 | glm52-case-study | 源实验判定该优化无效或产生负收益。 |
| H0508 | glm52-case-study / C40 start (09-18, cross-node P4D4, v0.5.19) | 源实验判定该优化无效或产生负收益。 |
| H0509 | glm52-case-study / dcpx11 (DCP4 after transfer fixes) | 源实验判定该优化无效或产生负收益。 |
| H0510 | glm52-case-study / dcpx6 (decode -&gt; DCP4 only) | 源实验判定该优化无效或产生负收益。 |
| H0511 | glm52-case-study / e2g A2 (v0.5.21 warm-stack protocol, C40) | 源实验判定该优化无效或产生负收益。 |
| H0512 | glm52-case-study / g3x1 A1 (cross-node RDMA rail i&lt;-&gt;i, G3, C56) | 源实验判定该优化无效或产生负收益。 |
| H0513 | glm52-case-study / llr1 (teammate 4+4 kit reproduced, C80) | 源实验判定该优化无效或产生负收益。 |
| H0514 | glm52-case-study / llr21 mean of 3 (pp-async 1 + PP comm overlap) | 源实验判定该优化无效或产生负收益。 |
| H0515 | glm52-case-study / llr24 (C96) | 源实验判定该优化无效或产生负收益。 |
| H0516 | glm52-case-study / llr35 mean of 2 (K3, FP8 draft, GEMM csvs, decode mem 0.95) | 源实验判定该优化无效或产生负收益。 |
| H0517 | glm52-case-study / llr37 mean of 3 (C104) = best stack | 源实验判定该优化无效或产生负收益。 |
| H0518 | glm52-case-study / llr48 garble-free settings best (C88) | 源实验判定该优化无效或产生负收益。 |
| H0519 | glm52-case-study / llr51 (decode mem 0.96, C104) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0520 | glm52-case-study / llr7 (index_share, kernel overlay, custom AR, TOPK_V2=false) | 源实验判定该优化无效或产生负收益。 |
| H0521 | glm52-case-study / ofg4b A2 (OffloaderV2 G4, C48) | 源实验判定该优化无效或产生负收益。 |
| H0522 | glm52-case-study / ppda1 C80 (PP4 prefill + DPA4) | 源实验判定该优化无效或产生负收益。 |
| H0523 | glm52-case-study / ppda3 (+ router R2) | 源实验判定该优化无效或产生负收益。 |
| H0524 | glm52-case-study / ppdc2 C72 (PP4 prefill + DCP4) | 源实验判定该优化无效或产生负收益。 |
| H0525 | glm52-case-study / same-node new-rule band mean (C56) | 源实验判定该优化无效或产生负收益。 |
| H0526 | glm52-case-study / same-node triton + index_share + HiCache (09-23) | 源实验判定该优化无效或产生负收益。 |
| H0527 | glm52-case-study / teammate llr37 + chunk-wait fix v3 (C104) | 源实验判定该优化无效或产生负收益。 |
| H0528 | glm52-dpa-kernel-e2e | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| H0529 | handoff:case-muse-agentx-colocated / case-muse-agentx-colocated | 旧汇总包含多轮未达到收录资格的实验，已合格 EP4 等有效证据由独立 Handoff 保留。 |
| H0530 | handoff:muse-fooww-prefix-reuse / muse-fooww-prefix-reuse | 原始独立 FOOWW 比较缺少适用输出正确性验证；已验收的公开配置组合证据另行保留。 |
| H0531 | handoff:pdx-muse-tp4-prefill-pipeline / pdx-muse-tp4-prefill-pipeline | 源干预未获得合格采用决定及适用的独立正确性证据。 |
| H0532 | handoff:pdx-muse-tp8-kernel-composition / pdx-muse-tp8-kernel-composition | 原组合端到端效果未获得适用的资格验证，独立通过验收的算子结果由新的具体 Handoff 保留。 |
| H0533 | handoff:pdx-muse-tp8-kv-topology / pdx-muse-tp8-kv-topology | 原汇总端到端实验未达到本轮实际效果及正确性验收标准。 |
| H0534 | handoff:pdx-muse-vllm-swa-replay / pdx-muse-vllm-swa-replay | 近似 replay 机制会改变输出，未满足精确推理优化的正确性要求。 |
| H0535 | hicache / 8-expert synthetic 154/274/450 GB | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0536 | hicache / CHUNK_GB=512 at 450 GB/rank (e2b4/e2c) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0537 | hicache / HC300+E1 (teammate) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0538 | hicache / HC500 (500 vs 250 GB/rank, teammate) | 源实验判定该优化无效或产生负收益。 |
| H0539 | hicache / HiCache on vs off, P8D8 C80 1200 s (teammate) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0540 | hicache / P26 HiCache load time per PP stage | 改动尚未完成实际有效性与适用正确性验证。 |
| H0541 | hicache / PR #42553 GTT host pool fit | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0542 | hicache / a1-wb write_back vs write_through (teammate) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0543 | hicache / hc50 (--hicache-size 50 vs 450) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0544 | hicache / k1 (360 vs 450 GB/rank) | 源实验判定该优化无效或产生负收益。 |
| H0545 | hicache / llr16 io direct / page_first_direct | 源实验判定该优化无效或产生负收益。 |
| H0546 | hicache / ppdc3 write_through vs ppdc1 write_back | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0547 | hicache / wts48 write_through_selective | 源实验判定该优化无效或产生负收益。 |
| H0548 | hicache / wts64 write_through_selective at C64 | 源实验判定该优化无效或产生负收益。 |
| H0549 | hicache-evict-headroom | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0550 | hicache-evict-headroom / E1 (SGLANG_EVICT_HEADROOM_TOKENS=524288) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0551 | hicache-evict-headroom / E1 capped-pool gate (300K tokens, headroom 64K) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0552 | hicache-evict-headroom / E1-r2 (replicate) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0553 | hicache-evict-headroom / E2 (SGLANG_HICACHE_NO_WRITE_FENCE=1) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0554 | hicache-evict-headroom / HC300+E1 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0555 | hicache-evict-headroom / HC500 (--hicache-size 500) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0556 | hicache-evict-headroom / HC500+E1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0557 | hicache-evict-headroom / llr37-v3 base | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0558 | image-provenance / node pool platform difference | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0559 | index-share-for-mtp | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0560 | index-share-for-mtp / DCP decodebench true vs false (34K, sim off) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0561 | index-share-for-mtp / e2d (true, fresh, debug agent + seed guard) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0562 | index-share-for-mtp / g4n1 A1 (true, no fix) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0563 | index-share-for-mtp / idxf1a A2 (true + idle fix) vs g4n3 A2 (false) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0564 | index-share-for-mtp / llr3 (llr1 + flag true both legs) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0565 | index-share-for-mtp / peer P8D8 off+fused on vs on+fused off | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0566 | index-share-for-mtp / t2f vs same-node triton + true (v0.5.19) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0567 | index-share-for-mtp / teammate aggregated '{}' (ON) vs false | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0568 | index-share-maf / c44c | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0569 | index-share-maf / c44d | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0570 | index-share-maf / dbge1a/dbge1b | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0571 | index-share-maf / dbge4a | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0572 | index-share-maf / dbge5a/dbge5b | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0573 | index-share-maf / dbge6a | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0574 | index-share-maf / e2d | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0575 | index-share-maf / g4n2/g4n2b/g4n1/g4n4 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0576 | index-share-maf / g4n3 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0577 | index-share-maf / idxf1a | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0578 | index-share-maf / idxf1b | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0579 | index-share-maf / idxf1c | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0580 | index-share-maf / v0519-on-x5 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0581 | jit-cache-warmup / P4D4 bring-up with CUDA-graph capture (v0.5.19) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0582 | jit-cache-warmup / P4D4 prefill / decode healthy (v0.5.19 kit) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0583 | jit-cache-warmup / P8D8 time to health (v0.5.19) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0584 | jit-cache-warmup / TMPDIR on NFS | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0585 | jit-cache-warmup / Triton cache inside the container | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0586 | jit-cache-warmup / bring-up noise across nodes | 改动尚未完成实际有效性与适用正确性验证。 |
| H0587 | jit-cache-warmup / cold Triton in benchmark warm-up | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0588 | jit-cache-warmup / cold vs warm bring-up (same-node P4D4, v0.5.21) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0589 | jit-cache-warmup / hung PD warm-up = dead schedulers | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0590 | jit-cache-warmup / ofg2h (same partial cache; stale lock already present) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0591 | jit-cache-warmup / ofg2h2 lock removed only | 源实验判定该优化无效或产生负收益。 |
| H0592 | jit-cache-warmup / ofg2h3 re-seed with cp -an | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0593 | jit-cache-warmup / seed new node from warm node | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0594 | jit-cache-warmup / two containers share one aiter dir | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0595 | jit-cache-warmup / weight-load straggler | 改动尚未完成实际有效性与适用正确性验证。 |
| H0596 | kernel-profiling-overview / llr7r profiled live replicate | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0597 | kernels / B4 = RB + DSA triton on P and D (dsa-backend-choice) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0598 | kernels / JIT grouped-topk =1 on v0.5.21 (triton-config-pitfalls) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0599 | kernels / absorb-bmm hand config at M=256 (triton-config-pitfalls) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0600 | kernels / kdc1 DCP overlay sparse+indexer | 源实验判定该优化无效或产生负收益。 |
| H0601 | kernels / llr18 decode graphs disabled for profiling (kernel-profiling-graphs) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0602 | kernels / llr19 rocprofv3 --attach (kernel-profiling-graphs) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0603 | kernels / llr28 = llr24 + per-M MLA bmm Triton configs (triton-config-pitfalls) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0604 | kernels / llr32 = llr29 + decode BF16 GEMM csv #1 (aiter-gemm-retune) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0605 | kernels / llr35 = llr33 + csv #2 (aiter-gemm-retune) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0606 | kernels / llr42 overlay fused indexer live | 源实验判定该优化无效或产生负收益。 |
| H0607 | kernels / llr5 = llr3 + overlay (kf-decode-overlay) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0608 | kernels / llr7 = llr6 + decode SGLANG_OPT_USE_TOPK_V2=false (topk-v2-gating) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0609 | kernels / llr7r = llr7 + profiling (kernel-profiling-graphs) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0610 | kernels / ppda2 = ppda1 + decode kernel overlay (kf-decode-overlay) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0611 | kernels / same-node triton + index_share (dsa-backend-choice) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0612 | kernels / sparse MLA prefill kernel, 6.2 GB pool (sparse-mla-2gib) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0613 | kf-campaign-dcp-indexer | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0614 | kf-campaign-dcp-indexer / KF driver (campaign node) | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0615 | kf-campaign-dcp-indexer / all-rows sweep rows 6..576 | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0616 | kf-campaign-dcp-indexer / kdb1 DPA overlay on DCP decode | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0617 | kf-campaign-dcp-indexer / kdc1 DCP sparse + DCP indexer | 源实验判定该优化无效或产生负收益。 |
| H0618 | kf-campaign-dcp-indexer / kde1 DCP indexer only | 源实验判定该优化无效或产生负收益。 |
| H0619 | kf-campaign-dcp-indexer / kdg1 DCP sparse only | 改动尚未完成实际有效性与适用正确性验证。 |
| H0620 | kf-campaign-dcp-indexer / real-input replay, 24 captured calls | 源实验判定该优化无效或产生负收益。 |
| H0621 | kf-campaign-dcp-indexer / serving-image driver run | 实际输出、路由或数值正确性未通过相应验收，性能结果未达公开标准。 |
| H0622 | kf-campaign-dcp-sparse / KF iter8 (best) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0623 | kf-campaign-dcp-sparse / kdb1 DPA overlay on DCP decode | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0624 | kf-campaign-dcp-sparse / kdc1 DCP sparse + DCP indexer | 源实验判定该优化无效或产生负收益。 |
| H0625 | kf-campaign-dcp-sparse / kde1 DCP indexer only | 源实验判定该优化无效或产生负收益。 |
| H0626 | kf-campaign-dcp-sparse / kdg1 DCP sparse only | 改动尚未完成实际有效性与适用正确性验证。 |
| H0627 | kf-campaign-fused-indexer / KF iter10 (campaign best), KF score | 改动尚未完成实际有效性与适用正确性验证。 |
| H0628 | kf-campaign-fused-indexer / kfc1 (DPA bundle + fused) vs kfb3 (DPA bundle), same-node P4D4 C56, TPOT mean ms | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0629 | kf-campaign-fused-indexer / llr22 (switch on) vs llr21 runs, PD 4+4 C80 EAGLE 5/1/6, score | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0630 | kf-campaign-fused-indexer / llr42 (fused live) vs llr37/llr37r, PD 4+4 C104 K3, score | 源实验判定该优化无效或产生负收益。 |
| H0631 | kf-campaign-fused-indexer / upstream PR #47276 form, TP8 120k conc 8, median ITL ms | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0632 | kf-campaign-indexer / kfa1/kfa2 vs kfb1/kfb2 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0633 | kf-campaign-indexer / llr3 -&gt; llr7 (second-hand stack) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0634 | kf-campaign-moe-mxfp4 / e2e DPA bundle (sparse+indexer+MoE) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0635 | kf-campaign-moe-mxfp4 / iter12 roofline | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0636 | kf-campaign-moe-mxfp4 / iter17/18 | 源实验判定该优化无效或产生负收益。 |
| H0637 | kf-campaign-moe-mxfp4 / iter2 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0638 | kf-campaign-moe-mxfp4 / iter6 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0639 | kf-campaign-moe-mxfp4 / iter8 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0640 | kf-campaign-moe-mxfp4 / pristine bench x2 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0641 | kf-campaign-sparse-mla / independent-iter5-eager | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0642 | kf-campaign-sparse-mla / kdb1 (DPA overlay on DCP) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0643 | kf-campaign-sparse-mla / kfb1/kfb2 vs kfa1/kfa2 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0644 | kf-campaign-sparse-mla / overlay CHECK in e2e server | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0645 | kf-campaign-sparse-mla / sglang PR #47278 e2e | 改动尚未完成实际有效性与适用正确性验证。 |
| H0646 | kf-decode-overlay / SGLANG_DSA_FUSE_TOPK=0 (upstream PR #36714 table) | 源实验判定该优化无效或产生负收益。 |
| H0647 | kf-decode-overlay / e2b4 -&gt; e2c built-in gfx950 fused indexer ON (v0.5.21) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0648 | kf-decode-overlay / kdc1 DCP KF sparse+indexer | 源实验判定该优化无效或产生负收益。 |
| H0649 | kf-decode-overlay / kde1 DCP KF indexer only | 源实验判定该优化无效或产生负收益。 |
| H0650 | kf-decode-overlay / kdg1 DCP KF sparse only | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0651 | kf-decode-overlay / kfb1/kfb2 vs kfa1/kfa2 (same-node DPA, 4 runs each) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0652 | kf-decode-overlay / kfc1 vs kfb3 KF fused indexer (same-node DPA) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0653 | kf-decode-overlay / llr22 KF fused indexer (no-op) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0654 | kf-decode-overlay / llr42 KF fused indexer live (module-path alias) | 源实验判定该优化无效或产生负收益。 |
| H0655 | kf-decode-overlay / llr5 (llr3 + overlay, kit TOPK_V2=true) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0656 | kf-decode-overlay / llr7 (llr6 + decode SGLANG_OPT_USE_TOPK_V2=false) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0657 | kf-decode-overlay / ppda2 (ppda1 + overlay SPARSE/INDEXER/MOE, TOPK_V2=false) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0658 | kf-decode-overlay / ppdc1 same-node DCP4, overlay on vs off | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0659 | kf-decode-overlay / teammate aggregated TP4 TOPK_V2=true (second-hand) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0660 | kf-overlay-integration / kdb1 vs kda1 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0661 | kf-overlay-integration / kdc1 vs kda1 | 源实验判定该优化无效或产生负收益。 |
| H0662 | kf-overlay-integration / kfb1/kfb2 vs kfa1/kfa2 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0663 | kf-overlay-integration / kfc1 vs kfb3 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0664 | kf-overlay-integration / llr22 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0665 | kf-overlay-integration / llr42 | 源实验判定该优化无效或产生负收益。 |
| H0666 | kf-overlay-integration / llr5 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0667 | kf-overlay-integration / llr7 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0668 | kf-overlay-integration / ppda2 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0669 | kf-overlay-integration / sglang PR #47276 (fused indexer, re-engineered) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0670 | kf-overlay-integration / sglang PR #47278 (sparse MLA, re-engineered) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0671 | kv-transfer / KV bytes per request (v0.5.21) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0672 | kv-transfer / MC_MAX_MR_SIZE=1 GiB | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0673 | kv-transfer / decode-only restart | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0674 | kv-transfer / e2f non-final event at launch (+ room shard) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0675 | kv-transfer / layer-group parallel transfer (PAR=k) | 源实验判定该优化无效或产生负收益。 |
| H0676 | kv-transfer / llr11/12/14 latency analysis | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0677 | kv-transfer / llr24 stage histograms (C96) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0678 | kv-transfer / llr7r NIC probe | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0679 | kv-transfer / transfer timeouts, best stack (overlap on, C104) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0680 | kv-transfer / transfer timeouts, overlap off (C88-C112) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0681 | measurement-discipline / garble-free settings C104 llr45r vs llr45 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0682 | measurement-discipline / identical argv on two nodes, same-node P4D4 C56 A1 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0683 | measurement-discipline / llr37 x3 C104 (best stack) | 未满足适用的正确性或质量约束。 |
| H0684 | measurement-discipline / llr51 = llr37 + decode mem 0.96, C104 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0685 | memory | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0686 | memory / S2m (child allocator-empty-cache) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0687 | memory / S2n (child allocator-empty-cache) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0688 | memory / dcpx12 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0689 | memory / dcpx3 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0690 | memory / dcpx4 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0691 | memory / llr10 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0692 | memory / llr17 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0693 | memory / llr2 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0694 | memory / llr25 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0695 | memory / llr31 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0696 | memory / llr33 (child) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0697 | memory / llr36 (child) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0698 | memory / llr39 (child decode-kv-capacity) | 源实验判定该优化无效或产生负收益。 |
| H0699 | memory / llr45 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0700 | memory / llr51 (child) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0701 | memory / llr8 (child) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0702 | memory / pf90 / pf92 (prefill) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0703 | memory / teammate prefill GC treatment (second-hand) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0704 | methodology / campaign-process: imported-idea runs | 未产生有效的正向优化收益。 |
| H0705 | methodology / measurement-discipline: identical argv on two nodes, same-node C56 A1 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0706 | methodology / measurement-discipline: replicate spread C104 | 未满足适用的正确性或质量约束。 |
| H0707 | methodology / tuning-flow: llr37 best stack C104 x3 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0708 | methodology / tuning-flow: llr48 suspected garble flags removed, C88 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0709 | misc / decode host thread probe (llr6/llr7r) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0710 | misc / sitecustomize kernel overlay | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0711 | model-intake / MTP off capacity (decode, mem 0.85) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0712 | model-intake / R05 vs R06 (NextN shared-experts fusion fix in vs out), spec_accept_length min per round, real acceptance, same-node 1P1D, custom all-reduce off | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0713 | model-intake / fork commit paired check (second-hand, commit message) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0714 | mtp-depth | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0715 | mtp-depth / llr24 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0716 | mtp-depth / llr25 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0717 | mtp-depth / llr27 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0718 | mtp-depth / llr30 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0719 | mtp-depth / llr31 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0720 | mtp-depth / llr33 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0721 | node-preflight / segfault-node | 改动尚未完成实际有效性与适用正确性验证。 |
| H0722 | node-preflight / x8d | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0723 | offloaderv2 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0724 | offloaderv2 / PP4 x TP1 prefill (ppdc1 and later) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0725 | offloaderv2 / g3x1 C60 / C64 (A3 / A4) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0726 | offloaderv2 / g3x1 G3K1 cross-node C56 A1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0727 | offloaderv2 / g3x1 G3K1 cross-node C56 A2 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0728 | offloaderv2 / g4p1 G4K1 prefetch step 2 C56 A2 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0729 | offloaderv2 / ofg2 G2K1 C48 A1 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0730 | offloaderv2 / ofg2h21 G2K1 C56 A2 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0731 | offloaderv2 / ofg2h22 G2K1 C64 A2 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0732 | offloaderv2 / ofg2h5 vs ofg2h17 G2K1 C56 A1 (same config, two nodes) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0733 | offloaderv2 / ofg3b G3K1 C48 A2 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0734 | offloaderv2 / ofg4b G4K1 C48 A2 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0735 | offloaderv2 / ofs0 G8K1 C48 A2 (same node as ref) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0736 | ops / child node-preflight: x8d on an ECC-degraded GPU | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0737 | ops / child storage-host-limits: ofg4h4 A1 after NUL-line record loss | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0738 | ops / vram-teardown: teammate reclaim with HiCache 250-500 GB/rank | 改动尚未完成实际有效性与适用正确性验证。 |
| H0739 | pdx-router-prefill-affinity / v187n3 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0740 | pp-comm-overlap | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0741 | pp-comm-overlap / llr14 config (llr14/llr14r/llr19) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0742 | pp-comm-overlap / llr20b | 源实验判定该优化无效或产生负收益。 |
| H0743 | pp-comm-overlap / llr21 config (llr21/llr21r/llr22) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0744 | pp-comm-overlap / llr44 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0745 | pp-comm-overlap / llr48 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0746 | pp-comm-overlap / teammate llr37 + v3 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0747 | prefill | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0748 | prefill / e2e chunk 65536 (C40) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0749 | prefill / g4k1 chunk 32768 -&gt; 65536 (DPA, C56) | 源实验判定该优化无效或产生负收益。 |
| H0750 | prefill / llr17b chunk 8192 -&gt; 4096 (C80) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0751 | prefill / llr38 chunk 8192 -&gt; 16384 (C96) | 源实验判定该优化无效或产生负收益。 |
| H0752 | prefill / llr7r profiled replicate (C80) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0753 | prefill / prefill GPU busy at C104 (teammate trace) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0754 | prefill / prefill miss decomposition 1P C112 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0755 | prefill / r4 A2 prefill token counters | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0756 | prefill / teammate DPA 4K -&gt; 8K per rank (P8D8 C80) | 源实验判定该优化无效或产生负收益。 |
| H0757 | prefill / teammate PP4 chunk 16k -&gt; 8k (C88) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0758 | prefill-complete-policy | 未产生有效的正向优化收益。 |
| H0759 | prefill-complete-policy / pc48 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0760 | prefill-complete-policy / pc48b A1 (fresh) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0761 | prefill-complete-policy / pc48b A2 (warm) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0762 | prefill-complete-policy / pc48b A2 vs q1 | 源实验判定该优化无效或产生负收益。 |
| H0763 | prefill-complete-policy / pc48e A2 vs q1 | 未产生有效的正向优化收益。 |
| H0764 | prefill-complete-policy / pc64 A1 (fresh) | 源实验判定该优化无效或产生负收益。 |
| H0765 | prefill-complete-policy / teammate a1-pcwb C192 (second-hand) | 源实验判定该优化无效或产生负收益。 |
| H0766 | prefill-complete-policy / upstream PR #40703 claim (official source) | 未产生有效的正向优化收益。 |
| H0767 | prefill-kv-capacity | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0768 | prefill-kv-capacity / llr53 (final stack llr37 + prefill mem 0.91) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0769 | prefill-kv-capacity / pf90 A2 (prefill mem 0.90, KV 2,541,376) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0770 | prefill-kv-capacity / pf92 A1 (prefill mem 0.92, KV 2,649,600) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0771 | prefill-kv-capacity / q1 A2 C44 (prefill mem 0.85 -&gt; 0.88 + decode max_running 96) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0772 | prefill-kv-capacity / q1 A3 (prefill KV 2,433,088, real model) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0773 | prefill-kv-capacity / teammate 2a: prefill mem 0.85 -&gt; 0.88 + HiCache 400/200, C160 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0774 | prefill-kv-capacity / teammate C1: prefill GPU KV 3,143,424 -&gt; 3,400,000 tok/rank, host fixed | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0775 | prefill-kv-capacity / x128p A2 (prefill 128 experts, KV 3,318,400) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0776 | prefill-kv-capacity / x8d2 A2 (decode 8 experts, decode KV +32.9 %) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0777 | prefill-kv-capacity / x8p A2 (prefill 8 experts, KV 3,670,016) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0778 | prefill-kv-capacity / x8pc (prefill 8 experts, KV capped 2,433,088) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0779 | prefill-mtp-seed / 1P(PP4 chunk 8k + prefill MTP)+1D C32 (teammate) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0780 | prefill-mtp-seed / 1P(PP4 chunk 8k + prefill MTP)+1D C64 (teammate) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0781 | prefill-mtp-seed / DCP seed remap real-acceptance check | 改动尚未完成实际有效性与适用正确性验证。 |
| H0782 | prefill-mtp-seed / a4-spf vs a4-spf2 (teammate, cold/warm drift in mode N) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0783 | prefill-mtp-seed / a5-pmtp vs a4-spf2 (teammate, warmed mode N) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0784 | prefill-mtp-seed / dcpx8c vs dcpx7b (ours, cross-node DCP4 decode, C56 A1) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0785 | prefill-mtp-seed / eager draft-step share, mode N (ours, code read + counters) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0786 | prefill-pp4-tp1 / dcpx11 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0787 | prefill-pp4-tp1 / dpax1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0788 | prefill-pp4-tp1 / llr1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0789 | prefill-pp4-tp1 / llr11 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0790 | prefill-pp4-tp1 / llr15 | 源实验判定该优化无效或产生负收益。 |
| H0791 | prefill-pp4-tp1 / llr17b | 源实验判定该优化无效或产生负收益。 |
| H0792 | prefill-pp4-tp1 / llr37 (best stack) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0793 | prefill-pp4-tp1 / llr38 | 源实验判定该优化无效或产生负收益。 |
| H0794 | prefill-pp4-tp1 / ppdc1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0795 | prefill-pp4-tp1 / ppdc2 C64 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0796 | prefill-pp4-tp1 / ppdc2 C72 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0797 | prefill-pp4-tp1 / ppdc3 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0798 | prefill-pp4-tp1 / ppdc4 C80 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0799 | prefill-pp4-tp1 / teammate 4+8 C112 PP4 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0800 | prefill-pp4-tp1 / teammate 4+8 C88 PP4 chunk 8k | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0801 | prefill-pp4-tp1 / teammate 66k cold request | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0802 | prefill-pp4-tp1 / teammate async depth 1 prefill-bound | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0803 | prefill-pp4-tp1 / teammate layer split 19/19/20/20 | 源实验判定该优化无效或产生负收益。 |
| H0804 | prefill-spf | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0805 | prefill-spf / a1-pcwb C192 (SPF + prefill_complete) | 源实验判定该优化无效或产生负收益。 |
| H0806 | prefill-spf / a1-spf C176 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0807 | prefill-spf / a1-spf C192 | 源实验判定该优化无效或产生负收益。 |
| H0808 | prefill-spf / a1-wb C176 (fcfs reference) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0809 | prefill-spf / a4-spf C176 (cold decode, new nodes) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0810 | prefill-spf / a4-spf2 C176 (warm) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0811 | prefill-spf / a5-pmtp C176 (SPF + prefill EAGLE flags, teammate's new baseline) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0812 | prefill-spf / llr37 C104 (best stack, includes SPF) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0813 | prefill-spf / ppdc1 C56 (our bundle incl. SPF) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0814 | profile-decode-side-prefill-shapes / p1g_bs16_isl110k_on_NOGRAPH | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0815 | profile-e2e-live-server / llr18 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0816 | profile-e2e-live-server / llr19 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0817 | profile-e2e-live-server / llr7r | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0818 | profile-pr51-50-54-c256 / PR #50 triton sparse MLA (p3, single run) | 源实验判定该优化无效或产生负收益。 |
| H0819 | profile-pr51-50-54-c256 / PR #54 AITER ASM MLA decode (b1) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0820 | profile-pr51-50-54-c256 / p0 node control vs published point | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0821 | rail-pinning / 1P1D P4D4 C32 pinned + affinity | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0822 | rail-pinning / 1P1D P4D4 C40 pinned + affinity | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0823 | rail-pinning / P8D8 sweep C80-C256 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0824 | rail-pinning / final 48.2k stack (llr37) | 该实验已由更新的合格证据或相同来源覆盖。 |
| H0825 | rail-pinning / preflight run1 (auto) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0826 | rail-pinning / team issue log: symmetric P8D8 DPA, no rank affinity, stock list | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0827 | rail-pinning / teammate: one NIC per rank, affinity off | 源实验判定该优化无效或产生负收益。 |
| H0828 | rail-pinning / teammate: shared ionic_0..7 + dest-local-rail Mooncake patch | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0829 | rail-pinning / v0.5.21 cross-node P4D4 GPUs 0-3 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0830 | root / g3x1 A1 / A2 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0831 | root / llr1 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0832 | root / llr27 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0833 | root / llr37 x3 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0834 | root / llr44 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0835 | root / llr48 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0836 | root / llr5 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0837 | root / llr51 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0838 | root / ppda1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0839 | root / ppda3 (R2) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0840 | root / start (09-18) | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H0841 | router / DP-rank affinity + per-GPU NIC pinning, ours 1P1D P4D4 C32/C40 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0842 | router / Dynamo-style first-pick prefill score, teammate P8D8 C80 (output tok/s/GPU) | 源实验判定该优化无效或产生负收益。 |
| H0843 | router / R1 guard release, teammate 3P1D C144 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0844 | router / R1 guard release, teammate P8D8 C80 (total tok/s/GPU) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0845 | router / R2 ppda3 vs ppda1 (ours, child) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0846 | router / R2 teammate P8D4 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0847 | router / R2 teammate P8D8 (output tok/s/GPU) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0848 | router / R3 tiered cache directory, teammate shadow mode | 改动尚未完成实际有效性与适用正确性验证。 |
| H0849 | router / R4 effective-work prefill score, teammate P8D8 C80 (output tok/s/GPU) | 源实验判定该优化无效或产生负收益。 |
| H0850 | router / decode hit credit 0.5, teammate P8D4 C80 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0851 | router / decode radix + session affinity both, ours llr12 vs llr11 | 源实验判定该优化无效或产生负收益。 |
| H0852 | router / prefill session affinity, teammate 3P1D C144 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0853 | router / prefill session affinity, teammate P8D8 C80 (output tok/s/GPU) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0854 | router / session affinity off, teammate aggregated TP4 C48 | 源实验判定该优化无效或产生负收益。 |
| H0855 | router-r2-decode-demand | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0856 | router-r2-decode-demand / ppda3 vs ppda1 (ours) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0857 | router-r2-decode-demand / ppda3 vs teammate reference kit 4+4 C80 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0858 | router-r2-decode-demand / teammate 1P1D C88 request weight 1,000,000 vs 0 (extension) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0859 | router-r2-decode-demand / teammate 3P1D C144 t1b-r2 vs t1-r1aff | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0860 | router-r2-decode-demand / teammate 3P1D failing-rank incident | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0861 | router-r2-decode-demand / teammate 4+8 C88 R2 + request weight vs R2 (extension) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0862 | router-r2-decode-demand / teammate P8D4 + R2 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0863 | router-r2-decode-demand / teammate P8D8 C80 R2 vs A0 (43-min window, output tok/s/GPU) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0864 | runtime-patch-delivery / NextN fusion fix: idempotent applier + thin layer | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0865 | runtime-patch-delivery / public-harness delivery plan | 改动尚未完成实际有效性与适用正确性验证。 |
| H0866 | runtime-patch-delivery / v0.5.21 mount: _absorb_bmm_config -&gt; None | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0867 | same-node-colocation / C1 topology check (relaxed loader) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0868 | same-node-colocation / C2 round 6 port block, stride 1 (29001/29002) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0869 | same-node-colocation / C2 teammate 2P1D v0.5.22 prefills 27201/27202 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0870 | same-node-colocation / C3 client URL mirror | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0871 | same-node-colocation / C4 R015 fixed ports inside ephemeral range | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0872 | same-node-colocation / C6 /health start gate | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0873 | same-node-colocation / C8 node-IP hairpin | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0874 | same-node-colocation / C9 --ipc host + shared INFERA_NODEPORT_RANGE | 改动尚未完成实际有效性与适用正确性验证。 |
| H0875 | same-node-colocation / child samenode-pid-collision: DECODE_PID_OFFSET=30000 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0876 | same-node-hip-ipc / Mooncake #4340 pair test | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0877 | same-node-hip-ipc / R043 arm c (microbench) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0878 | same-node-hip-ipc / R043 arm h (microbench) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0879 | same-node-hip-ipc / g3x1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0880 | same-node-hip-ipc / g4c1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0881 | same-node-hip-ipc / g4h1 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0882 | same-node-hip-ipc / g4x1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0883 | same-node-hip-ipc / g4x2 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0884 | same-node-hip-ipc / idxf1a | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0885 | same-node-hip-ipc / idxf1b | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0886 | same-node-hip-ipc / idxf1c | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0887 | samenode-pid-collision / DCP4 kit / decode-only probes, two containers per node | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0888 | samenode-pid-collision / R011 a5 legacy on decode only | 源实验判定该优化无效或产生负收益。 |
| H0889 | samenode-pid-collision / R011 default IPC + private PID, prefill up | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0890 | samenode-pid-collision / R012 census | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0891 | samenode-pid-collision / R012 decode solo, prefill down | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0892 | samenode-pid-collision / R013 legacy both legs (v0.5.19) | 源实验判定该优化无效或产生负收益。 |
| H0893 | samenode-pid-collision / R014 socket-squat test | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0894 | samenode-pid-collision / R016 IPC matrix (no model) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0895 | samenode-pid-collision / R020 PID-guard table | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0896 | samenode-pid-collision / R020 e1a / e2b2 legacy both legs (v0.5.21) | 源实验判定该优化无效或产生负收益。 |
| H0897 | samenode-pid-collision / R022 --pid host on a managed node | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0898 | samenode-pid-collision / R022 PID-offset pair test | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0899 | samenode-pid-collision / e1c / e2b4 / e2c with DECODE_PID_OFFSET=30000 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0900 | samenode-pid-collision / pool node: second RCCL server on GPU4-7 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0901 | samenode-pid-collision / round 16 start gate | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0902 | samenode-pid-collision / round 9 GPU swap | 源实验判定该优化无效或产生负收益。 |
| H0903 | samenode-pid-collision / rounds 7/8 vs 15 (2026-09-22) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0904 | samenode-pid-collision / teammate 3P1D kit: per-instance PID_OFFSET 30000 / 60000 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0905 | sender-queue-shard | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0906 | sender-queue-shard / dcpx6 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0907 | sender-queue-shard / dcpx7 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0908 | sender-queue-shard / dcpx7b | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0909 | sender-queue-shard / e2e | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0910 | sender-queue-shard / e2f | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0911 | sender-queue-shard / g4xb5 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0912 | sender-queue-shard / g4xm3 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0913 | sender-queue-shard / g4xm4 | 源实验判定该优化无效或产生负收益。 |
| H0914 | shape-4plus4-pp4-dpa4 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0915 | shape-4plus4-pp4-dpa4 / llr1 kit reproduction C80 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0916 | shape-4plus4-pp4-dpa4 / llr10 decode mem 0.93 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0917 | shape-4plus4-pp4-dpa4 / llr11 prefill pp-async-batch-depth 1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0918 | shape-4plus4-pp4-dpa4 / llr12 decode radix + session affinity both | 源实验判定该优化无效或产生负收益。 |
| H0919 | shape-4plus4-pp4-dpa4 / llr14 decode SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8 (3-run config mean 42,689) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0920 | shape-4plus4-pp4-dpa4 / llr21 prefill SGLANG_PP_COMM_OVERLAP=1 (mean of 3) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0921 | shape-4plus4-pp4-dpa4 / llr23 C88 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0922 | shape-4plus4-pp4-dpa4 / llr24 C96 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0923 | shape-4plus4-pp4-dpa4 / llr27 MTP K3 (sim 2.99) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0924 | shape-4plus4-pp4-dpa4 / llr29 K3 + draft FP8 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0925 | shape-4plus4-pp4-dpa4 / llr3 index_share both legs | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0926 | shape-4plus4-pp4-dpa4 / llr32 aiter BF16 GEMM csv #1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0927 | shape-4plus4-pp4-dpa4 / llr33 decode mem 0.95 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0928 | shape-4plus4-pp4-dpa4 / llr35/llr35r GEMM csv #2 (mean 47,897) | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0929 | shape-4plus4-pp4-dpa4 / llr37 C104 (single) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0930 | shape-4plus4-pp4-dpa4 / llr37 C104 mean of 3 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0931 | shape-4plus4-pp4-dpa4 / llr39 C112 | 源实验判定该优化无效或产生负收益。 |
| H0932 | shape-4plus4-pp4-dpa4 / llr43 C108 | 源实验判定该优化无效或产生负收益。 |
| H0933 | shape-4plus4-pp4-dpa4 / llr44 minus PP comm overlap at C104 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0934 | shape-4plus4-pp4-dpa4 / llr48 overlap-off / custom-AR-off settings at C88 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0935 | shape-4plus4-pp4-dpa4 / llr5 KF decode kernel overlay | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0936 | shape-4plus4-pp4-dpa4 / llr51 decode mem 0.96 at C104 | 改动尚未完成实际有效性与适用正确性验证。 |
| H0937 | shape-4plus4-pp4-dpa4 / llr6 decode custom all-reduce on | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0938 | shape-4plus4-pp4-dpa4 / llr7 decode TOPK_V2=false | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0939 | shape-4plus4-pp4-dpa4 / llr9c coarse 11-size graph capture list | 源实验判定该优化无效或产生负收益。 |
| H0940 | shape-4plus4-pp4-dpa4 / ppda1 (own stack, DPA4 decode, C80) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0941 | shape-4plus4-pp4-dpa4 / ppda3 (ppda1 + router R2) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0942 | shape-4plus4-pp4-dpa4 / teammate 4+4 C64 (second-hand) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0943 | shape-4plus4-pp4-dpa4 / teammate 4+4 C80 (second-hand) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0944 | shape-4plus4-pp4-dpa4 / teammate llr35 stack + PP chunk-wait patch v3 at C104 (second-hand) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0945 | shape-pd-ratio-instances | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0946 | shape-pd-ratio-instances / 1P1D C32 (12 GPU) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0947 | shape-pd-ratio-instances / 1P1D C64 (12 GPU) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0948 | shape-pd-ratio-instances / 1P1D C88 (12 GPU) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0949 | shape-pd-ratio-instances / 2P(PP4)+1D(TP8) C176 (16 GPU) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0950 | shape-pd-ratio-instances / 2P(PP4)+1D(TP8) C192 (16 GPU) | 源实验判定该优化无效或产生负收益。 |
| H0951 | shape-pd-ratio-instances / 2P(TP4)+1D(TP8) C176 (16 GPU), v0.5.21 | 源实验判定该优化无效或产生负收益。 |
| H0952 | shape-pd-ratio-instances / 2P1D C128 (16 GPU) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0953 | shape-pd-ratio-instances / 2P1D C176 (16 GPU) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0954 | shape-pd-ratio-instances / 2P1D C64 (16 GPU) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0955 | shape-pd-ratio-instances / 2P1D C96 (16 GPU) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0956 | shape-pd-ratio-instances / 2P8+1D8 and 4P4+1D8 C80 (24 GPU), v0.5.19 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H0957 | shape-pd-ratio-instances / 3P(TP4)+1D(TP8) C176 (20 GPU), v0.5.21 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0958 | shape-pd-ratio-instances / 4+4 PP4 C64 (8 GPU) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0959 | shape-pd-ratio-instances / 4+4 PP4 C80 (8 GPU) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0960 | shape-pd-ratio-instances / 4+8 PP4 C112 (12 GPU) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0961 | shape-pd-ratio-instances / 4+8 PP4 C88 (12 GPU) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0962 | shape-pd-ratio-instances / External GB300 3xPP4 + DEP8 (12:8) C264 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0963 | shape-pd-ratio-instances / P28 P:D&gt;1 / DEP decode on our 4+4 stack | 改动尚未完成实际有效性与适用正确性验证。 |
| H0964 | shape-same-vs-cross-node | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0965 | shape-same-vs-cross-node / first same-node P4D4 kit C40 fast, HiCache off | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0966 | shape-same-vs-cross-node / g3x1 cross-node C56 + OffloaderV2 group 3 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0967 | shape-same-vs-cross-node / g4c1 same-node C52 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0968 | shape-same-vs-cross-node / g4x1 cross-node C56 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0969 | shape-same-vs-cross-node / g4x2 cross-node C56 replicate | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0970 | shape-same-vs-cross-node / idxf1a/b/c same-node C56 (3 nodes) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0971 | shape-same-vs-cross-node / ppda1 cross-node PP4+DPA4 C80 vs same-node S1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0972 | shape-same-vs-cross-node / ppdc2 cross-node PP4+DCP4 C72 vs same-node S2n | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0973 | shape-same-vs-cross-node / v0.5.19 same-node tilelang midpoint vs cross-node t2f | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0974 | shell-harness-traps / expert8 bring-up | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0975 | sim-acceptance-waiver / P8D8 three-deployment table | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0976 | sim-acceptance-waiver / llr35 stack real-acceptance check | 改动尚未完成实际有效性与适用正确性验证。 |
| H0977 | sim-acceptance-waiver / single-server real-acceptance check, kit decode flags | 改动尚未完成实际有效性与适用正确性验证。 |
| H0978 | sim-acceptance-waiver / t2e teardown | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0979 | sim-acceptance-waiver / v0.5.19 decode custom AR garble | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0980 | sparse-mla-2gib | 改动尚未完成实际有效性与适用正确性验证。 |
| H0981 | sparse-mla-2gib / chunked/32,4,2 (3 views &lt;= 2 GB), 6.2 GB pool | 源实验判定该优化无效或产生负收益。 |
| H0982 | sparse-mla-2gib / config sweep best single/64,4,2 (small pool) | 源实验判定该优化无效或产生负收益。 |
| H0983 | sparse-mla-2gib / per-2GiB-segment launches + LSE combine | 改动尚未完成实际有效性与适用正确性验证。 |
| H0984 | sparse-mla-2gib / prod, pool 0.3 GB | 改动尚未完成实际有效性与适用正确性验证。 |
| H0985 | sparse-mla-2gib / prod, pool 1.9 GB | 改动尚未完成实际有效性与适用正确性验证。 |
| H0986 | sparse-mla-2gib / prod, pool 2.3 GB | 改动尚未完成实际有效性与适用正确性验证。 |
| H0987 | sparse-mla-2gib / prod, pool 6.2 GB (production per-layer size) | 改动尚未完成实际有效性与适用正确性验证。 |
| H0988 | sparse-mla-2gib / prod, pool 90 GB, fully random placement | 改动尚未完成实际有效性与适用正确性验证。 |
| H0989 | sparse-mla-2gib / quick sweep best single/32,4,2 (90 GB pool) | 源实验判定该优化无效或产生负收益。 |
| H0990 | sparse-mla-2gib / tilebase-noclaim/64,4,2, 6.2 GB pool | 源实验判定该优化无效或产生负收益。 |
| H0991 | sparse-mla-2gib / tilebase/32,4,2 (claimed range), 6.2 GB pool | 源实验判定该优化无效或产生负收益。 |
| H0992 | spec-decoding | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0993 | spec-decoding / llr26 (decode SGLANG_GLM_NEXTN_MOE_PTPC=1, K5) vs llr24 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0994 | spec-decoding / llr27 (K3 EAGLE 3/1/4 both legs, sim 2.99) vs llr24 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0995 | spec-decoding / llr29 (K3 + FP8 draft experts) vs llr27 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0996 | spec-decoding / llr3 (index_share true both legs) vs llr1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0997 | spec-decoding / llr33 (decode mem 0.93 -&gt; 0.95) vs llr32 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H0998 | spec-decoding / llr34 (MXFP4 draft instead of FP8) vs llr32 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H0999 | spec-decoding / llr35 (GEMM retune csv #2: 49 FP8-draft shapes) vs llr33 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| H1000 | spec-decoding / real acceptance offline, AgentX-like synthetic (40 req), K5 / K3 greedy | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1001 | spec-decoding / teammate a5-pmtp (prefill MTP) vs a4-spf, fresh decode | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1002 | spec-decoding / teammate decode HiCache on top of decode radix (P4D4 C40) | 源实验判定该优化无效或产生负收益。 |
| H1003 | storage-host-limits / R023-inferencex-symlink | 未产生有效的正向优化收益。 |
| H1004 | storage-host-limits / g4xm4-A1 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1005 | storage-host-limits / llr20 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1006 | storage-host-limits / login-host-loss-10-12 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1007 | storage-host-limits / ofg2h3-A1-client-cache | 未产生有效的正向优化收益。 |
| H1008 | storage-host-limits / ofg4h4-A1-C64 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1009 | storage-host-limits / ofg4h4-A2-C64 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1010 | storage-host-limits / t2f-c128-attempt1 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1011 | storage-host-limits / wts48-A1 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1012 | sweep-heterogeneous-isl-batch / c64_one300k vs c64_all70k_control | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1013 | sweep-heterogeneous-isl-batch / smokeA2_bimodal_c64 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1014 | sweep-heterogeneous-isl-batch / smokeA_bimodal | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1015 | sweep-isl-300k-fraction-c64 / c64_all70k_control | 改动尚未完成实际有效性与适用正确性验证。 |
| H1016 | sweep-isl-300k-fraction-c64 / c64_one300k (earlier) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1017 | sweep-isl-300k-fraction-c64 / flagbug 0 % | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1018 | sweep-isl-300k-fraction-c64 / flagbug 50 % | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1019 | sweep-tp4-highconc-ep / C160 (23 attempt dirs, 17 with --max-running-requests; pack-up text says 12; mf 0.97-0.98) | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1020 | sweep-tp4-highconc-ep / C192/224/256/288 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1021 | tool-fake-input-decode / r22 control | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1022 | tool-fake-input-decode / r24/r25 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1023 | tuning-flow / first pack-up 1P1D same-rail C40 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H1024 | tuning-flow / g3x1 cross-node C56 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1025 | tuning-flow / llr1 reproduce teammate 4+4 kit C80 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H1026 | tuning-flow / llr24 C96 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1027 | tuning-flow / llr27 K3 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1028 | tuning-flow / llr37 C104 x3 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1029 | tuning-flow / llr44 PP comm overlap off C104 | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H1030 | tuning-flow / llr48 garble-free C88 | 改动尚未完成实际有效性与适用正确性验证。 |
| H1031 | tuning-flow / llr7 C80 (KF kernels + custom AR + top-k) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1032 | tuning-flow / ppda1 / ppda3 own stack vs reference | 原始汇总涉及多轮未达到公开标准的尝试；已合格证据按独立条目保留。 |
| H1033 | tuning-flow / ppdc2 PP4 prefill + DCP4 C72 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1034 | tuning-flow / q1 C48 (v0.5.21 same-node, warm protocol) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1035 | version-migration / c44a | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1036 | version-migration / c44b | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1037 | version-migration / c44c | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1038 | version-migration / c44d | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1039 | version-migration / c44e | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| H1040 | version-migration / e2g A1 (target recipe, fresh, C40) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1041 | version-migration / e2g A2 (same stack, warm, C40) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1042 | version-migration / v0.5.22 vs v0.5.21 image, aggregated TP4+DP4 attention (teammate) | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1043 | warm-stack-protocol / e1c (fresh, relaxed config) vs v0.5.19 fresh reference | 未产生有效的正向优化收益。 |
| H1044 | warm-stack-protocol / e2g A2 vs e2g A1 (same stack, warm after flush vs fresh), same-node P4D4 C40 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1045 | warm-stack-protocol / llr37 x3 fresh A1-only, C104 (best stack) | 未满足适用的正确性或质量约束。 |
| H1046 | workload-concurrency / S2 C80 ISL distribution | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1047 | workload-concurrency / concurrency-sweep (child) best | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| H1048 | workload-concurrency / warm-up first wave e2b4 | 改动尚未完成实际有效性与适用正确性验证。 |

## Muse 原始运行补充审查

| 编号 | 什么 | 为啥不收录 |
| --- | --- | --- |
| M0001 | muse-run:sglang:a07-capacity-admission-balanced-screen-136 / sglang a07-capacity-admission-balanced-screen-136 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0002 | muse-run:sglang:a09-c96-balanced-screen-136 / sglang a09-c96-balanced-screen-136 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0003 | muse-run:sglang:a10-ulysses-off-c96-screen-136 / sglang a10-ulysses-off-c96-screen-136 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0004 | muse-run:sglang:a14-compact-a4-c128-screen-136 / sglang a14-compact-a4-c128-screen-136 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0005 | muse-run:sglang:a14b-compact-a4-c96-screen-136 / sglang a14b-compact-a4-c96-screen-136 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0006 | muse-run:sglang:a17b-capacity-lazy-int64-c128-screen-136 / sglang a17b-capacity-lazy-int64-c128-screen-136 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0007 | muse-run:sglang:a18-a14-replicate-c96-screen-136 / sglang a18-a14-replicate-c96-screen-136 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0008 | muse-run:sglang:a19-mixed-chunk-c96-screen-136 / sglang a19-mixed-chunk-c96-screen-136 | 源实验判定该优化无效或产生负收益。 |
| M0009 | muse-run:sglang:a20-dp2-tp4-c96-screen-136 / sglang a20-dp2-tp4-c96-screen-136 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0010 | muse-run:sglang:a21-best-c96-official-136 / sglang a21-best-c96-official-136 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0011 | muse-run:sglang:a22-ulysses-on-c96-official-136 / sglang a22-ulysses-on-c96-official-136 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0012 | muse-run:sglang:a23-v2-splits-c96-official-136 / sglang a23-v2-splits-c96-official-136 | 出现缓存抖动或运行阻塞，实验未证明有效优化。 |
| M0013 | muse-run:sglang:a24-a21-replicate-c96-official-136 / sglang a24-a21-replicate-c96-official-136 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0014 | muse-run:sglang:b02-c64-screen-136 / sglang b02-c64-screen-136 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0015 | muse-run:sglang:b04-c96-original-official-136 / sglang b04-c96-original-official-136 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0016 | muse-run:sglang:dcp-r2smoke / sglang dcp-r2smoke | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0017 | muse-run:sglang:dcp-t7 / sglang dcp-t7 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0018 | muse-run:sglang:infx1106-tp4-c40-o139r1a-c40 / sglang infx1106-tp4-c40-o139r1a-c40 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0019 | muse-run:sglang:infx1106-tp4-c40-o139r6-c40 / sglang infx1106-tp4-c40-o139r6-c40 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0020 | muse-run:sglang:infx1106-tp4-c40-v3139s2-c40 / sglang infx1106-tp4-c40-v3139s2-c40 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0021 | muse-run:sglang:infx1106-tp4-c48-o139nr48-c48 / sglang infx1106-tp4-c48-o139nr48-c48 | 源实验判定该优化无效或产生负收益。 |
| M0022 | muse-run:sglang:infx1106-tp4-c56-o139nr56-c56 / sglang infx1106-tp4-c56-o139nr56-c56 | 源实验判定该优化无效或产生负收益。 |
| M0023 | muse-run:sglang:infx1106-tp4-ep-c56-ch8k-c56 / sglang infx1106-tp4-ep-c56-ch8k-c56 | 源实验判定该优化无效或产生负收益。 |
| M0024 | muse-run:sglang:infx1106-tp4-ep-c56-h1-c56 / sglang infx1106-tp4-ep-c56-h1-c56 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0025 | muse-run:sglang:infx1106-tp4-ep-c56-swa25-c56 / sglang infx1106-tp4-ep-c56-swa25-c56 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0026 | muse-run:sglang:infx1106-tp4-ep-c57-v063 / sglang infx1106-tp4-ep-c57-v063 | 源实验判定该优化无效或产生负收益。 |
| M0027 | muse-run:sglang:infx1106-tp4-ep-c58-ch12k / sglang infx1106-tp4-ep-c58-ch12k | 源实验判定该优化无效或产生负收益。 |
| M0028 | muse-run:sglang:infx1106-tp4-ep-c58-ch14k-v063 / sglang infx1106-tp4-ep-c58-ch14k-v063 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0029 | muse-run:sglang:infx1106-tp4-ep-c58-ch18k-ulpoff-v063 / sglang infx1106-tp4-ep-c58-ch18k-ulpoff-v063 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0030 | muse-run:sglang:infx1106-tp4-ep-c58-ch18k-v063 / sglang infx1106-tp4-ep-c58-ch18k-v063 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0031 | muse-run:sglang:infx1106-tp4-ep-c58-ch18k-v063-r3 / sglang infx1106-tp4-ep-c58-ch18k-v063-r3 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0032 | muse-run:sglang:infx1106-tp4-ep-c58-ch20k / sglang infx1106-tp4-ep-c58-ch20k | 源实验判定该优化无效或产生负收益。 |
| M0033 | muse-run:sglang:infx1106-tp4-ep-c58-ch20k-ulpoff-v020 / sglang infx1106-tp4-ep-c58-ch20k-ulpoff-v020 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0034 | muse-run:sglang:infx1106-tp4-ep-c58-ch24k-ulpoff-v020 / sglang infx1106-tp4-ep-c58-ch24k-ulpoff-v020 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0035 | muse-run:sglang:infx1106-tp4-ep-c58-dfsw-v063 / sglang infx1106-tp4-ep-c58-dfsw-v063 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0036 | muse-run:sglang:infx1106-tp4-ep-c58-h1-c58 / sglang infx1106-tp4-ep-c58-h1-c58 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0037 | muse-run:sglang:infx1106-tp4-ep-c58-h2-c58 / sglang infx1106-tp4-ep-c58-h2-c58 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0038 | muse-run:sglang:infx1106-tp4-ep-c58-h3 / sglang infx1106-tp4-ep-c58-h3 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0039 | muse-run:sglang:infx1106-tp4-ep-c58-h4 / sglang infx1106-tp4-ep-c58-h4 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0040 | muse-run:sglang:infx1106-tp4-ep-c58-h5 / sglang infx1106-tp4-ep-c58-h5 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0041 | muse-run:sglang:infx1106-tp4-ep-c58-hc400-c58 / sglang infx1106-tp4-ep-c58-hc400-c58 | 源实验判定该优化无效或产生负收益。 |
| M0042 | muse-run:sglang:infx1106-tp4-ep-c58-hrrn-c58 / sglang infx1106-tp4-ep-c58-hrrn-c58 | 源实验判定该优化无效或产生负收益。 |
| M0043 | muse-run:sglang:infx1106-tp4-ep-c58-lpm-v063 / sglang infx1106-tp4-ep-c58-lpm-v063 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0044 | muse-run:sglang:infx1106-tp4-ep-c58-pdi20-c58 / sglang infx1106-tp4-ep-c58-pdi20-c58 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0045 | muse-run:sglang:infx1106-tp4-ep-c58-pdi20-r2 / sglang infx1106-tp4-ep-c58-pdi20-r2 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0046 | muse-run:sglang:infx1106-tp4-ep-c58-pdi20-r3 / sglang infx1106-tp4-ep-c58-pdi20-r3 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0047 | muse-run:sglang:infx1106-tp4-ep-c58-ulpoff-v020 / sglang infx1106-tp4-ep-c58-ulpoff-v020 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0048 | muse-run:sglang:infx1106-tp4-ep-c58-ulpoff-v020-r2 / sglang infx1106-tp4-ep-c58-ulpoff-v020-r2 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0049 | muse-run:sglang:infx1106-tp4-ep-c58-ulpoff-v063 / sglang infx1106-tp4-ep-c58-ulpoff-v063 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0050 | muse-run:sglang:infx1106-tp4-ep-c58-ulpoff-v190-r1 / sglang infx1106-tp4-ep-c58-ulpoff-v190-r1 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0051 | muse-run:sglang:infx1106-tp4-ep-c58-v020h1 / sglang infx1106-tp4-ep-c58-v020h1 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0052 | muse-run:sglang:infx1106-tp4-ep-c58-v020h2 / sglang infx1106-tp4-ep-c58-v020h2 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0053 | muse-run:sglang:infx1106-tp4-ep-c58-v020h3 / sglang infx1106-tp4-ep-c58-v020h3 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0054 | muse-run:sglang:infx1106-tp4-ep-c58-v063-nch32 / sglang infx1106-tp4-ep-c58-v063-nch32 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0055 | muse-run:sglang:infx1106-tp4-ep-c58-v063h1 / sglang infx1106-tp4-ep-c58-v063h1 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0056 | muse-run:sglang:infx1106-tp4-ep-c58-v063h2 / sglang infx1106-tp4-ep-c58-v063h2 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0057 | muse-run:sglang:infx1106-tp4-ep-c58-v063h3 / sglang infx1106-tp4-ep-c58-v063h3 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0058 | muse-run:sglang:infx1106-tp4-ep-c58-v063h4 / sglang infx1106-tp4-ep-c58-v063h4 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0059 | muse-run:sglang:infx1106-tp4-ep-c58-v190h1 / sglang infx1106-tp4-ep-c58-v190h1 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0060 | muse-run:sglang:infx1106-tp4-ep-c59-v063 / sglang infx1106-tp4-ep-c59-v063 | 源实验判定该优化无效或产生负收益。 |
| M0061 | muse-run:sglang:infx1106-tp4-ep-c59-v063-r2 / sglang infx1106-tp4-ep-c59-v063-r2 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0062 | muse-run:sglang:infx1106-tp4-ep-c60-hrrn-c60 / sglang infx1106-tp4-ep-c60-hrrn-c60 | 源实验判定该优化无效或产生负收益。 |
| M0063 | muse-run:sglang:infx1106-tp4-fooww-c40-b06f1-c40 / sglang infx1106-tp4-fooww-c40-b06f1-c40 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0064 | muse-run:sglang:infx1106-tp4-fooww-c40-o139nrf-c40 / sglang infx1106-tp4-fooww-c40-o139nrf-c40 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0065 | muse-run:sglang:infx1106-tp4-fooww-c40-o139r1b-c40 / sglang infx1106-tp4-fooww-c40-o139r1b-c40 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| M0066 | muse-run:sglang:infx1106-tp4-fooww-c40-v3139s1-c40 / sglang infx1106-tp4-fooww-c40-v3139s1-c40 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| M0067 | muse-run:sglang:infx1106-tp4-ms-foow-c40-v026m1-c40 / sglang infx1106-tp4-ms-foow-c40-v026m1-c40 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0068 | muse-run:sglang:infx1106-tp4-ms-foow-c56-m1-c56 / sglang infx1106-tp4-ms-foow-c56-m1-c56 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0069 | muse-run:sglang:infx1106-tp4-ms-nofoow-c40-v026m0-c40 / sglang infx1106-tp4-ms-nofoow-c40-v026m0-c40 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0070 | muse-run:sglang:infx1106-tp4-ms-nofoow-c56-m0-c56 / sglang infx1106-tp4-ms-nofoow-c56-m0-c56 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0071 | muse-run:sglang:infx1106-tp4-ms-ulyoff-c40-v026u1-c40 / sglang infx1106-tp4-ms-ulyoff-c40-v026u1-c40 | 源实验判定该优化无效或产生负收益。 |
| M0072 | muse-run:sglang:infx1106-tp4-nb-c40-r3a-c40 / sglang infx1106-tp4-nb-c40-r3a-c40 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0073 | muse-run:sglang:infx1106-tp4-nb-c40-smi1-c40 / sglang infx1106-tp4-nb-c40-smi1-c40 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0074 | muse-run:sglang:infx1106-tp4-nb-c40-v003a3-c40 / sglang infx1106-tp4-nb-c40-v003a3-c40 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0075 | muse-run:sglang:infx1106-tp4-nb-c40-v117a1-c40 / sglang infx1106-tp4-nb-c40-v117a1-c40 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0076 | muse-run:sglang:infx1106-tp4-nb-c40-v117a2-c40 / sglang infx1106-tp4-nb-c40-v117a2-c40 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0077 | muse-run:sglang:infx1106-tp4-nb-c52-h1-c52 / sglang infx1106-tp4-nb-c52-h1-c52 | 源实验判定该优化无效或产生负收益。 |
| M0078 | muse-run:sglang:infx1106-tp4-nb-c56-fcfs-c56 / sglang infx1106-tp4-nb-c56-fcfs-c56 | 源实验判定该优化无效或产生负收益。 |
| M0079 | muse-run:sglang:infx1106-tp4-nb-c56-hrrn-c56 / sglang infx1106-tp4-nb-c56-hrrn-c56 | 源实验判定该优化无效或产生负收益。 |
| M0080 | muse-run:sglang:infx1106-tp4-nb-c56-mr28-c56 / sglang infx1106-tp4-nb-c56-mr28-c56 | 源实验判定该优化无效或产生负收益。 |
| M0081 | muse-run:sglang:infx1106-tp4-nb-c56-pdi16-c56 / sglang infx1106-tp4-nb-c56-pdi16-c56 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0082 | muse-run:sglang:infx1106-tp4-nb-c56-pdi32-c56 / sglang infx1106-tp4-nb-c56-pdi32-c56 | 源实验判定该优化无效或产生负收益。 |
| M0083 | muse-run:sglang:infx1106-tp4-nb-c56-ulyoff-c56 / sglang infx1106-tp4-nb-c56-ulyoff-c56 | 源实验判定该优化无效或产生负收益。 |
| M0084 | muse-run:sglang:infx1106-tp4-nb-c56-wb-c56 / sglang infx1106-tp4-nb-c56-wb-c56 | 源实验判定该优化无效或产生负收益。 |
| M0085 | muse-run:sglang:infx1106-tp4-nb-c60-fcfs-c60 / sglang infx1106-tp4-nb-c60-fcfs-c60 | 源实验判定该优化无效或产生负收益。 |
| M0086 | muse-run:sglang:infx1106-tp4-nb-c60-h1-c60 / sglang infx1106-tp4-nb-c60-h1-c60 | 源实验判定该优化无效或产生负收益。 |
| M0087 | muse-run:sglang:infx1106-tp4-nb-c60-hrrn-c60 / sglang infx1106-tp4-nb-c60-hrrn-c60 | 源实验判定该优化无效或产生负收益。 |
| M0088 | muse-run:sglang:infx1106-tp4-nb-ep4perm-c40-r3b-c40 / sglang infx1106-tp4-nb-ep4perm-c40-r3b-c40 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0089 | muse-run:sglang:infx1106-tp4-nb-ep4perm-c40-v026e1-c40 / sglang infx1106-tp4-nb-ep4perm-c40-v026e1-c40 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0090 | muse-run:sglang:infx1106-tp4-nb-pdi48-c40-v003p3-c40 / sglang infx1106-tp4-nb-pdi48-c40-v003p3-c40 | 源实验判定该优化无效或产生负收益。 |
| M0091 | muse-run:sglang:infx1106-tp4-nb-si50-c40-v003s3-c40 / sglang infx1106-tp4-nb-si50-c40-v003s3-c40 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0092 | muse-run:sglang:infx1106-tp4-nb-si50-c40-v117s1-c40 / sglang infx1106-tp4-nb-si50-c40-v117s1-c40 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0093 | muse-run:sglang:infx1106-tp8-jrp2-c112-x1c-c112 / sglang infx1106-tp8-jrp2-c112-x1c-c112 | 源实验判定该优化无效或产生负收益。 |
| M0094 | muse-run:sglang:infx1106-tp8-jrp2-c112-x2c-c112 / sglang infx1106-tp8-jrp2-c112-x2c-c112 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0095 | muse-run:sglang:infx1106-tp8-ourrecipe-c112-nx1a-c112 / sglang infx1106-tp8-ourrecipe-c112-nx1a-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0096 | muse-run:sglang:infx1106-tp8-ourrecipe-c112-o139i1a-c112 / sglang infx1106-tp8-ourrecipe-c112-o139i1a-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0097 | muse-run:sglang:infx1106-tp8-ourrecipe-c112-v3056s1-c112 / sglang infx1106-tp8-ourrecipe-c112-v3056s1-c112 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0098 | muse-run:sglang:infx1106-tp8-ourrecipe-c112-x1a-c112 / sglang infx1106-tp8-ourrecipe-c112-x1a-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0099 | muse-run:sglang:infx1106-tp8-ourrecipe-c112-x2a-c112 / sglang infx1106-tp8-ourrecipe-c112-x2a-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0100 | muse-run:sglang:infx1106-tp8-ourrecipe-cap139a1-c112 / sglang infx1106-tp8-ourrecipe-cap139a1-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0101 | muse-run:sglang:infx1106-tp8-ourrecipe-cap139a2-c112 / sglang infx1106-tp8-ourrecipe-cap139a2-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0102 | muse-run:sglang:infx1106-tp8-ourrecipe-cap139b1-c128 / sglang infx1106-tp8-ourrecipe-cap139b1-c128 | 源实验判定该优化无效或产生负收益。 |
| M0103 | muse-run:sglang:infx1106-tp8-ourrecipe-cap139c96-c96 / sglang infx1106-tp8-ourrecipe-cap139c96-c96 | 源实验判定该优化无效或产生负收益。 |
| M0104 | muse-run:sglang:infx1106-tp8-ourrecipe-jrp2-c112-v3056s2-c112 / sglang infx1106-tp8-ourrecipe-jrp2-c112-v3056s2-c112 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0105 | muse-run:sglang:infx1106-tp8-prof-a-load-nx1 / sglang infx1106-tp8-prof-a-load-nx1 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0106 | muse-run:sglang:infx1106-tp8-swafly-c112-x1b-c112 / sglang infx1106-tp8-swafly-c112-x1b-c112 | 源实验判定该优化无效或产生负收益。 |
| M0107 | muse-run:sglang:infx1106-tp8-swafly-c112-x2b-c112 / sglang infx1106-tp8-swafly-c112-x2b-c112 | 源实验判定该优化无效或产生负收益。 |
| M0108 | muse-run:sglang:official-20261027T042930Z-c1 / sglang official-20261027T042930Z-c1 | 缺少符合公开标准的正向优化、独立有效比较或必要对照；原始结果保留在来源工作区。 |
| M0109 | muse-run:sglang:pp-ear3-c96s-v3017p01-c96 / sglang pp-ear3-c96s-v3017p01-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0110 | muse-run:sglang:pp-ear3-fooww-c96s-v3017pf1-c96 / sglang pp-ear3-fooww-c96s-v3017pf1-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0111 | muse-run:sglang:pp-hcdh-v3120 / sglang pp-hcdh-v3120 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0112 | muse-run:sglang:pp-hcdhsv-v3120 / sglang pp-hcdhsv-v3120 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0113 | muse-run:sglang:pp-hcdhsv-v3120-rep / sglang pp-hcdhsv-v3120-rep | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0114 | muse-run:sglang:pp-hcdhsvea4-v3120 / sglang pp-hcdhsvea4-v3120 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0115 | muse-run:sglang:pp-hcdhsvg-nolog-v3120 / sglang pp-hcdhsvg-nolog-v3120 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0116 | muse-run:sglang:pp-hcdhsvg-v3120 / sglang pp-hcdhsvg-v3120 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0117 | muse-run:sglang:pp-hcdhsvgr-v3120 / sglang pp-hcdhsvgr-v3120 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0118 | muse-run:sglang:pp-hcdhsvgr-v3120-rep / sglang pp-hcdhsvgr-v3120-rep | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0119 | muse-run:sglang:pp-hcdhsvgrear3-v3120 / sglang pp-hcdhsvgrear3-v3120 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0120 | muse-run:sglang:pp-r3-c96s / sglang pp-r3-c96s | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0121 | muse-run:sglang:pp-r3-c96s-v3073 / sglang pp-r3-c96s-v3073 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0122 | muse-run:sglang:pp-r4-c96s / sglang pp-r4-c96s | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0123 | muse-run:sglang:pp-r4b-c96s-v3073 / sglang pp-r4b-c96s-v3073 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0124 | muse-run:sglang:pp-r5h-c96s-v3073 / sglang pp-r5h-c96s-v3073 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0125 | muse-run:sglang:pp-r5h-v3135b / sglang pp-r5h-v3135b | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0126 | muse-run:sglang:pp-r5hp3428-c96s-v3073 / sglang pp-r5hp3428-c96s-v3073 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0127 | muse-run:sglang:pp-r5hsv-v3135b / sglang pp-r5hsv-v3135b | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0128 | muse-run:sglang:pp-r5hsv-v3135c / sglang pp-r5hsv-v3135c | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0129 | muse-run:sglang:pp-r6p3428-c128-v3135b / sglang pp-r6p3428-c128-v3135b | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0130 | muse-run:sglang:pp-r6p3428-v3135b / sglang pp-r6p3428-v3135b | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0131 | muse-run:sglang:pp-r6p3428hc-pdi1-v3135c / sglang pp-r6p3428hc-pdi1-v3135c | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0132 | muse-run:sglang:pp-r6p3428hc-v3135b / sglang pp-r6p3428hc-v3135b | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0133 | muse-run:sglang:pp-r6p3428hcdh-v3135b / sglang pp-r6p3428hcdh-v3135b | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0134 | muse-run:sglang:pp-r6p3428hcsv-v3135b / sglang pp-r6p3428hcsv-v3135b | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0135 | muse-run:sglang:pp-r6p3428hcsv2-v3135b / sglang pp-r6p3428hcsv2-v3135b | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0136 | muse-run:sglang:pp-t7 / sglang pp-t7 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0137 | muse-run:sglang:pp-t8 / sglang pp-t8 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0138 | muse-run:sglang:reaggregation-metadata-20261028 / sglang reaggregation-metadata-20261028 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0139 | muse-run:sglang:smoke-20261027T041704Z-c1 / sglang smoke-20261027T041704Z-c1 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0140 | muse-run:sglang:tp8-1020best-c112-nx1b-c112 / sglang tp8-1020best-c112-nx1b-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0141 | muse-run:sglang:tp8-1020best-c112-o139i1b-c112 / sglang tp8-1020best-c112-o139i1b-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0142 | muse-run:sglang:tp8-1020best-c112-o139i2b-c112 / sglang tp8-1020best-c112-o139i2b-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0143 | muse-run:sglang:tp8-c96s / sglang tp8-c96s | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0144 | muse-run:sglang:tp8-c96s-v3073 / sglang tp8-c96s-v3073 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0145 | muse-run:sglang:tp8-c96s-v3135b / sglang tp8-c96s-v3135b | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0146 | muse-run:sglang:tp8hicoal / sglang tp8hicoal | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0147 | muse-run:sglang:tp8hicoal-c96s-v3012a1-c96 / sglang tp8hicoal-c96s-v3012a1-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0148 | muse-run:sglang:tp8hicoal-c96s-v3012a2-c96 / sglang tp8hicoal-c96s-v3012a2-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0149 | muse-run:sglang:tp8hicoal-c96s-v3012a3-c96 / sglang tp8hicoal-c96s-v3012a3-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0150 | muse-run:sglang:tp8hicoal-c96s-v3120 / sglang tp8hicoal-c96s-v3120 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0151 | muse-run:sglang:tp8hicoal-c96s-v3120-rep / sglang tp8hicoal-c96s-v3120-rep | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0152 | muse-run:sglang:tp8hicoal-c96s-v3135b / sglang tp8hicoal-c96s-v3135b | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0153 | muse-run:sglang:tp8hicoal-fooww-c112-v3012g1-c112 / sglang tp8hicoal-fooww-c112-v3012g1-c112 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0154 | muse-run:sglang:tp8hicoal-fooww-c112-v3017g3-c112 / sglang tp8hicoal-fooww-c112-v3017g3-c112 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0155 | muse-run:sglang:tp8hicoal-fooww-c112-v3017g4-c112 / sglang tp8hicoal-fooww-c112-v3017g4-c112 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0156 | muse-run:sglang:tp8hicoal-fooww-c112o-v3017g5-c112 / sglang tp8hicoal-fooww-c112o-v3017g5-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0157 | muse-run:sglang:tp8hicoal-fooww-c112o-v3017g6-c112 / sglang tp8hicoal-fooww-c112o-v3017g6-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0158 | muse-run:sglang:tp8hicoal-fooww-c128-v3012g2-c128 / sglang tp8hicoal-fooww-c128-v3012g2-c128 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0159 | muse-run:sglang:tp8hicoal-fooww-c96o-v3017f5-c96 / sglang tp8hicoal-fooww-c96o-v3017f5-c96 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0160 | muse-run:sglang:tp8hicoal-fooww-c96o-v3017f6-c96 / sglang tp8hicoal-fooww-c96o-v3017f6-c96 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0161 | muse-run:sglang:tp8hicoal-fooww-c96o-v3063a5-c96 / sglang tp8hicoal-fooww-c96o-v3063a5-c96 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0162 | muse-run:sglang:tp8hicoal-fooww-c96o-v3074f1-c96 / sglang tp8hicoal-fooww-c96o-v3074f1-c96 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0163 | muse-run:sglang:tp8hicoal-fooww-c96o-v3074f2-c96 / sglang tp8hicoal-fooww-c96o-v3074f2-c96 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0164 | muse-run:sglang:tp8hicoal-fooww-c96s-v3012f1-c96 / sglang tp8hicoal-fooww-c96s-v3012f1-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0165 | muse-run:sglang:tp8hicoal-fooww-c96s-v3012f2-c96 / sglang tp8hicoal-fooww-c96s-v3012f2-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0166 | muse-run:sglang:tp8hicoal-fooww-c96s-v3063a1-c96 / sglang tp8hicoal-fooww-c96s-v3063a1-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0167 | muse-run:sglang:tp8hicoal-fooww-c96s-v3063a2-c96 / sglang tp8hicoal-fooww-c96s-v3063a2-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0168 | muse-run:sglang:tp8hicoal-fooww-c96s-v3063a3-c96 / sglang tp8hicoal-fooww-c96s-v3063a3-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0169 | muse-run:sglang:tp8hicoal-fooww-c96s-v3063a4-c96 / sglang tp8hicoal-fooww-c96s-v3063a4-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0170 | muse-run:sglang:tp8hicoal-fooww-c96s-v3074f3-c96 / sglang tp8hicoal-fooww-c96s-v3074f3-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0171 | muse-run:sglang:tp8hicoal-fooww-hfull165-c96o-v3074k1-c96 / sglang tp8hicoal-fooww-hfull165-c96o-v3074k1-c96 | 源实验判定该优化无效或产生负收益。 |
| M0172 | muse-run:sglang:tp8hicoal-fooww-hfull165-c96o-v3074k2-c96 / sglang tp8hicoal-fooww-hfull165-c96o-v3074k2-c96 | 源实验判定该优化无效或产生负收益。 |
| M0173 | muse-run:sglang:tp8hicoal-fooww-hfull165s75-c96s-v3074l1-c96 / sglang tp8hicoal-fooww-hfull165s75-c96s-v3074l1-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0174 | muse-run:sglang:tp8hicoal-fooww-rs-c96s-v3063r1-c96 / sglang tp8hicoal-fooww-rs-c96s-v3063r1-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0175 | muse-run:sglang:tp8hicoal-fooww-rs-c96s-v3063r2-c96 / sglang tp8hicoal-fooww-rs-c96s-v3063r2-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0176 | muse-run:sglang:tp8hicoal-fooww-sdma1-c112o-v3003g10-c112 / sglang tp8hicoal-fooww-sdma1-c112o-v3003g10-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0177 | muse-run:sglang:tp8hicoal-fooww-sdma1-c112o-v3003g12-c112 / sglang tp8hicoal-fooww-sdma1-c112o-v3003g12-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0178 | muse-run:sglang:tp8hicoal-fooww-sdma1-c112o-v3003g9b-c112 / sglang tp8hicoal-fooww-sdma1-c112o-v3003g9b-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0179 | muse-run:sglang:tp8hicoal-fooww-sdma1-c112o-v3039g8-c112 / sglang tp8hicoal-fooww-sdma1-c112o-v3039g8-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0180 | muse-run:sglang:tp8hicoal-fooww-sdma1-c112o-v3063g7-c112 / sglang tp8hicoal-fooww-sdma1-c112o-v3063g7-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0181 | muse-run:sglang:tp8hicoal-fooww-sdma1-c96o-v3039s6-c96 / sglang tp8hicoal-fooww-sdma1-c96o-v3039s6-c96 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0182 | muse-run:sglang:tp8hicoal-fooww-sdma1-c96o-v3039s7-c96 / sglang tp8hicoal-fooww-sdma1-c96o-v3039s7-c96 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0183 | muse-run:sglang:tp8hicoal-fooww-sdma1-c96o-v3063s5-c96 / sglang tp8hicoal-fooww-sdma1-c96o-v3063s5-c96 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0184 | muse-run:sglang:tp8hicoal-fooww-sdma1-c96s-v3063s1-c96 / sglang tp8hicoal-fooww-sdma1-c96s-v3063s1-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0185 | muse-run:sglang:tp8hicoal-fooww-sdma1-c96s-v3063s2-c96 / sglang tp8hicoal-fooww-sdma1-c96s-v3063s2-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0186 | muse-run:sglang:tp8hicoal-fooww-sdma1-ext1jrp-c112o-v3003k2-c112 / sglang tp8hicoal-fooww-sdma1-ext1jrp-c112o-v3003k2-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0187 | muse-run:sglang:tp8hicoal-fooww-sdma1-extattn1-c112o-v3003e3-c112 / sglang tp8hicoal-fooww-sdma1-extattn1-c112o-v3003e3-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0188 | muse-run:sglang:tp8hicoal-fooww-sdma1-extattn1-c112o-v3003e3b-c112 / sglang tp8hicoal-fooww-sdma1-extattn1-c112o-v3003e3b-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0189 | muse-run:sglang:tp8hicoal-fooww-sdma1-extattn1-c112o-v3003n1-c112 / sglang tp8hicoal-fooww-sdma1-extattn1-c112o-v3003n1-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0190 | muse-run:sglang:tp8hicoal-fooww-sdma1-extattn1-c112o-v3003n2-c112 / sglang tp8hicoal-fooww-sdma1-extattn1-c112o-v3003n2-c112 | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0191 | muse-run:sglang:tp8hicoal-fooww-sdma1-extattn1-c128o-v3003h1-c128 / sglang tp8hicoal-fooww-sdma1-extattn1-c128o-v3003h1-c128 | 源实验判定该优化无效或产生负收益。 |
| M0192 | muse-run:sglang:tp8hicoal-fooww-sdma1-jrp-c96o-v3039j2-c96 / sglang tp8hicoal-fooww-sdma1-jrp-c96o-v3039j2-c96 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0193 | muse-run:sglang:tp8hicoal-fooww-sdma1-jrp-c96o-v3039j3-c96 / sglang tp8hicoal-fooww-sdma1-jrp-c96o-v3039j3-c96 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0194 | muse-run:sglang:tp8hicoal-fooww-sdma1-jrpcap-c96o-v3063k1-c96 / sglang tp8hicoal-fooww-sdma1-jrpcap-c96o-v3063k1-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0195 | muse-run:sglang:tp8hicoal-fooww-sdma1-sptbo2-c112o-v3003t2a-c112 / sglang tp8hicoal-fooww-sdma1-sptbo2-c112o-v3003t2a-c112 | 源实验判定该优化无效或产生负收益。 |
| M0196 | muse-run:sglang:tp8hicoal-fooww-sdma1-sptbo2-c112o-v3003t2b-c112 / sglang tp8hicoal-fooww-sdma1-sptbo2-c112o-v3003t2b-c112 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| M0197 | muse-run:sglang:tp8hicoal-fooww-sdma1-ulys-c96o-v3063u1-c96 / sglang tp8hicoal-fooww-sdma1-ulys-c96o-v3063u1-c96 | 源实验判定该优化无效或产生负收益。 |
| M0198 | muse-run:sglang:tp8hicoal-fooww-swa10big-c112-v3017u1-c112 / sglang tp8hicoal-fooww-swa10big-c112-v3017u1-c112 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0199 | muse-run:sglang:tp8hicoal-fooww-swa10big-c112-v3017u2-c112 / sglang tp8hicoal-fooww-swa10big-c112-v3017u2-c112 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0200 | muse-run:sglang:tp8hicoal-fooww-swa10big-c128-v3017u3-c128 / sglang tp8hicoal-fooww-swa10big-c128-v3017u3-c128 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0201 | muse-run:sglang:tp8hicoal-hswa125-c96s-v3012s1-c96 / sglang tp8hicoal-hswa125-c96s-v3012s1-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0202 | muse-run:sglang:tp8hicoal-mstats-c96s-v3012m1-c96 / sglang tp8hicoal-mstats-c96s-v3012m1-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0203 | muse-run:sglang:tp8hicoal-mstats-c96s-v3012m2-c96 / sglang tp8hicoal-mstats-c96s-v3012m2-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0204 | muse-run:sglang:tp8hicoal-swa10cap-c96s-v3012b1c-c96 / sglang tp8hicoal-swa10cap-c96s-v3012b1c-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0205 | muse-run:sglang:tp8hicoal-swa10cap-c96s-v3012b2c-c96 / sglang tp8hicoal-swa10cap-c96s-v3012b2c-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0206 | muse-run:sglang:tp8hicoal-swa30-c96s-v3012c1-c96 / sglang tp8hicoal-swa30-c96s-v3012c1-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0207 | muse-run:sglang:tp8hicoal-swa30-c96s-v3012c2-c96 / sglang tp8hicoal-swa30-c96s-v3012c2-c96 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0208 | muse-run:sglang:tp8hicoalea-c96s-v3120 / sglang tp8hicoalea-c96s-v3120 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0209 | muse-run:sglang:tp8hicoalea-c96s-v3120-rep / sglang tp8hicoalea-c96s-v3120-rep | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0210 | muse-run:sglang:tp8hicoalear2-c96s-v3120 / sglang tp8hicoalear2-c96s-v3120 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0211 | muse-run:vllm:a2-r31-synccheck-c40 / vllm a2-r31-synccheck-c40 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0212 | muse-run:vllm:b1-r32-fmoe9-c58-off / vllm b1-r32-fmoe9-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0213 | muse-run:vllm:c1-r33-ret16k-c58-off / vllm c1-r33-ret16k-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0214 | muse-run:vllm:c2-r34-ret16k-c40 / vllm c2-r34-ret16k-c40 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0215 | muse-run:vllm:d1-r32-fmoe9-rep-c58-off / vllm d1-r32-fmoe9-rep-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0216 | muse-run:vllm:d2-r35-fmoe9-c40 / vllm d2-r35-fmoe9-c40 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0217 | muse-run:vllm:e1-r36-diag3-c58-off / vllm e1-r36-diag3-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0218 | muse-run:vllm:e1b-r6-c40 / vllm e1b-r6-c40 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0219 | muse-run:vllm:e2-r26-exthost-base-c40 / vllm e2-r26-exthost-base-c40 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0220 | muse-run:vllm:e2-r8-cacheaware-c40 / vllm e2-r8-cacheaware-c40 | 源实验判定该优化无效或产生负收益。 |
| M0221 | muse-run:vllm:e3-r9-spf-c40 / vllm e3-r9-spf-c40 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| M0222 | muse-run:vllm:e4-r10-ep4perm-c40 / vllm e4-r10-ep4perm-c40 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0223 | muse-run:vllm:e5-r9b-spfv2-c40 / vllm e5-r9b-spfv2-c40 | 配置、工作负载或测量条件不满足可比性要求，无法确认独立收益。 |
| M0224 | muse-run:vllm:f1-r6-nohost-c58-off / vllm f1-r6-nohost-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0225 | muse-run:vllm:f1-r7-host1024-c58-off / vllm f1-r7-host1024-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0226 | muse-run:vllm:f2-r38-si20-c40 / vllm f2-r38-si20-c40 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0227 | muse-run:vllm:f6-r14-c1log-c40 / vllm f6-r14-c1log-c40 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0228 | muse-run:vllm:g1-r13-psi24-c58-off / vllm g1-r13-psi24-c58-off | 增益尚未得到足够证据，或处于测量波动范围。 |
| M0229 | muse-run:vllm:g3-r16-c1fix-s256-c40 / vllm g3-r16-c1fix-s256-c40 | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| M0230 | muse-run:vllm:hd3-nohost-g47-1122t1141-b-c58-off / vllm hd3-nohost-g47-1122t1141-b-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0231 | muse-run:vllm:hd3-r28-split-g03-1122t1141-c58-off / vllm hd3-r28-split-g03-1122t1141-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0232 | muse-run:vllm:hd3-r28-split-g03-1122t1141-r2-c58-off / vllm hd3-r28-split-g03-1122t1141-r2-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0233 | muse-run:vllm:hd4-nohost-g47-1122t1707-a-c58-off / vllm hd4-nohost-g47-1122t1707-a-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0234 | muse-run:vllm:hd4-nohost-g47-1122t1707-b-c58-off / vllm hd4-nohost-g47-1122t1707-b-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0235 | muse-run:vllm:hd4-r28-split-g03-1122t1707-c58-off / vllm hd4-r28-split-g03-1122t1707-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0236 | muse-run:vllm:hd4-r28-splitgc-g03-1122t1707-c58-off / vllm hd4-r28-splitgc-g03-1122t1707-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0237 | muse-run:vllm:i1b-r17-c1fix2-s256-c58-off / vllm i1b-r17-c1fix2-s256-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0238 | muse-run:vllm:i3-r18-arc-h1024-c58-off / vllm i3-r18-arc-h1024-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0239 | muse-run:vllm:j1-r18a-arc-h512-c58-off / vllm j1-r18a-arc-h512-c58-off | 源实验判定该优化无效或产生负收益。 |
| M0240 | muse-run:vllm:j2-r18b-lru-h512-c58-off / vllm j2-r18b-lru-h512-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0241 | muse-run:vllm:k2-c1fix-s0-c40 / vllm k2-c1fix-s0-c40 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0242 | muse-run:vllm:k2-c1fix-s256-c40 / vllm k2-c1fix-s256-c40 | 增益尚未得到足够证据，或处于测量波动范围。 |
| M0243 | muse-run:vllm:m1-r19-gemm6-c40 / vllm m1-r19-gemm6-c40 | 增益尚未得到足够证据，或处于测量波动范围。 |
| M0244 | muse-run:vllm:m3-r19-gemm6-c40 / vllm m3-r19-gemm6-c40 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0245 | muse-run:vllm:n1-r20-iter-c58-off / vllm n1-r20-iter-c58-off | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| M0246 | muse-run:vllm:n3-r20-iter-c58-off / vllm n3-r20-iter-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0247 | muse-run:vllm:o2-r21-gemm6-c58-off / vllm o2-r21-gemm6-c58-off | 增益尚未得到足够证据，或处于测量波动范围。 |
| M0248 | muse-run:vllm:p1-r22-mnbt32k-c40 / vllm p1-r22-mnbt32k-c40 | 源实验判定该优化无效或产生负收益。 |
| M0249 | muse-run:vllm:p3-r6-base-c40 / vllm p3-r6-base-c40 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |
| M0250 | muse-run:vllm:q1-r23-mnbt8k-c40 / vllm q1-r23-mnbt8k-c40 | 增益尚未得到足够证据，或处于测量波动范围。 |
| M0251 | muse-run:vllm:q2-r23-mnbt8k-c40 / vllm q2-r23-mnbt8k-c40 | 增益尚未得到足够证据，或处于测量波动范围。 |
| M0252 | muse-run:vllm:r2-r25-mnbt4k-c40 / vllm r2-r25-mnbt4k-c40 | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0253 | muse-run:vllm:rc5-g03-base-p2-1121t2306-c58-off / vllm rc5-g03-base-p2-1121t2306-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0254 | muse-run:vllm:rc5-g03-base-p3-1121t2306-c58-off / vllm rc5-g03-base-p3-1121t2306-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0255 | muse-run:vllm:rc5-g03-hostonly-p1-1121t2306-c58-off / vllm rc5-g03-hostonly-p1-1121t2306-c58-off | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0256 | muse-run:vllm:rc5-g03-hostonly-p4-1121t2306-c58-off / vllm rc5-g03-hostonly-p4-1121t2306-c58-off | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0257 | muse-run:vllm:rc5-g47-hostonly-p2-1121t2306-c58-off / vllm rc5-g47-hostonly-p2-1121t2306-c58-off | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0258 | muse-run:vllm:rc5-g47-hostonly-p3-1121t2306-c58-off / vllm rc5-g47-hostonly-p3-1121t2306-c58-off | 测量未建立超过波动范围的有效收益，或效果没有得到复验确认。 |
| M0259 | muse-run:vllm:rc5-g47-replay-p1-1121t2306-c58-off / vllm rc5-g47-replay-p1-1121t2306-c58-off | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0260 | muse-run:vllm:rc5-g47-replay-p4-1121t2306-c58-off / vllm rc5-g47-replay-p4-1121t2306-c58-off | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0261 | muse-run:vllm:rca-off-1121t0413 / vllm rca-off-1121t0413 | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0262 | muse-run:vllm:rca-ref-1121t0413 / vllm rca-ref-1121t0413 | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0263 | muse-run:vllm:rcc-base-1121t0413-c58-off / vllm rcc-base-1121t0413-c58-off | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0264 | muse-run:vllm:rcc-on-1121t0413-c58-off / vllm rcc-on-1121t0413-c58-off | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0265 | muse-run:vllm:rcc2-base47-1121t0734-c58-off / vllm rcc2-base47-1121t0734-c58-off | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0266 | muse-run:vllm:rcc2-on03-1121t0734-c58-off / vllm rcc2-on03-1121t0734-c58-off | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0267 | muse-run:vllm:rcn-base-1121t1357-c58-off / vllm rcn-base-1121t1357-c58-off | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0268 | muse-run:vllm:rcn-base-1121t1835-c58-off / vllm rcn-base-1121t1835-c58-off | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0269 | muse-run:vllm:rcn-on-1121t1357-c58-off / vllm rcn-on-1121t1357-c58-off | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0270 | muse-run:vllm:rcn-on-1121t1835-c58-off / vllm rcn-on-1121t1835-c58-off | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0271 | muse-run:vllm:rcr-base-1121t1357-c58-off / vllm rcr-base-1121t1357-c58-off | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0272 | muse-run:vllm:rcr-base-1121t1835-c58-off / vllm rcr-base-1121t1835-c58-off | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0273 | muse-run:vllm:rcr-on-1121t1357-c58-off / vllm rcr-on-1121t1357-c58-off | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0274 | muse-run:vllm:rcr-on-1121t1835-c58-off / vllm rcr-on-1121t1835-c58-off | 近似机制改变模型输出，缺少符合该解法要求的正确性证据。 |
| M0275 | muse-run:vllm:s1-r7-rep-c58-off / vllm s1-r7-rep-c58-off | 运行崩溃、资源不足、挂起或测量未满足有效性要求。 |
| M0276 | muse-run:vllm:s2-r9b-spfv2-c40 / vllm s2-r9b-spfv2-c40 | 源实验判定该优化无效或产生负收益。 |
| M0277 | muse-run:vllm:sd-nohost-g47-1122t2309-a-c58-off / vllm sd-nohost-g47-1122t2309-a-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0278 | muse-run:vllm:sd-nohost-g47-1122t2309-b-c58-off / vllm sd-nohost-g47-1122t2309-b-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0279 | muse-run:vllm:sd-r28-diag-g03-1122t2309-c58-off / vllm sd-r28-diag-g03-1122t2309-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0280 | muse-run:vllm:sd-r28-diagp1ho-g03-1122t2309-c58-off / vllm sd-r28-diagp1ho-g03-1122t2309-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0281 | muse-run:vllm:sd2-nohost-g47-1123t0345-a-c58-off / vllm sd2-nohost-g47-1123t0345-a-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0282 | muse-run:vllm:sd2-nohost-g47-1123t0345-b-c58-off / vllm sd2-nohost-g47-1123t0345-b-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0283 | muse-run:vllm:sd2-r28-diag-g03-1123t0345-c58-off / vllm sd2-r28-diag-g03-1123t0345-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0284 | muse-run:vllm:sd2-r28-ret16k-budget-g03-1123t0345-c58-off / vllm sd2-r28-ret16k-budget-g03-1123t0345-c58-off | 历史模拟验收或请求异常条件下的性能记录缺少适用的独立正确性验证。 |
| M0285 | muse-run:vllm:z1-r29-flyextpg-c40 / vllm z1-r29-flyextpg-c40 | 仅有探索性短测或探针观察，缺少该改动的合格正向比较。 |

## llying 专家知识增量的后续实验排除

| 编号 | 什么 | 为啥不收录 |
| --- | --- | --- |
| L001 | GLM D71 #48302 直接注册的独立吞吐优化 | 三臂同节点复测没有确认独立吞吐收益，源 PR 关闭。有效 ROCM700A 配置单独收录。 |
| L002 | GLM D63 之前的稳态 profiling 归因 | 源记录后续修正为 benchmark 预热或小 batch 时段。保留有明确时间边界的诊断范例，排除错误稳态归因。 |
| L003 | GLM #71278 打包 AG 的整机优化主张 | 新 nightly 吞吐差在波动内，旧结果偏负；仅收录后续实测有效的独立 microbench。 |
| L004 | GLM SGLang FP4 indexer 极长上下文或未通过 parity 的泛化 | 源实验仍有精度边界或合成输入失败，保留已通过相应验证的独立 vLLM 和 FP4 stride 范围。 |
| L005 | GLM D65 decode AITER 后端切换 | 源记录该尝试产生负向吞吐结果，未纳入有效解法。 |
| L015 | GLM D66 K4 MTP 增加步数 | 组合配置 C136 同节点 −2.2%，未通过吞吐收益 gate。 |
| L006 | DS E14/E15 静态 HIP 队列完整 DI 比较 | 实验首轮偏差使原比较失效，随后进行有效预热复测。 |
| L007 | DS E19 P 静态 HIP 队列完整 DI 部署 | 预热后的同节点 ABA 超过有效噪声但结果无正收益。单引擎 E20 的独立有效 split AG/RS 范围另行收录。 |
| L008 | DS #72381 仅辅助通信流优先级 | 默认运行时高优先级请求分配普通硬件队列，独立收益没有证明，源 PR 关闭。 |
| L009 | DS T4 首轮构建/镜像切换 | 队列参数被 env 与 arm 加载顺序覆盖，实际三轮相同旧镜像；比较失效，T4R 另行核对。 |
| L010 | DS #74895 小 batch 和 decode512 的重叠路径 | 小批量路径为负向或存在永久权重重排代价。仅收录有合格证据的大批量范围。 |
| L011 | DS 最新 EX example 的性能结果 | 运行与部分正确性检查成功，但吞吐大幅下降且 D KV transient/headroom、step slope 和 graph coverage 的归因未完成，性能优化未通过。 |
| L012 | DS #72389 单独的吞吐增益主张 | 草稿精度正确性测试通过，独立吞吐增益未测出，保留必要适用性和实际精度验证。 |
| L013 | DS 原 #72388/#72385 未通过数值或实际路径检查的较早试验 | 旧记录继续排除。后续独立同节点暖机 ABA 的合格组件测量作为实际新证据收录。 |
