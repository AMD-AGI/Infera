# Inference Wiki 中文审阅清单

这份文档随 PR 临时提供。编号 `H001`–`H133` 只用于把下表与 SVG 对齐，Wiki 的正式 ID 仍是各条目的目录名。

| 审阅对象 | 数量 | 统计单位 |
| --- | ---: | --- |
| Task | 14 | 9 个原生任务模板、5 个 Tool Task |
| Workflow | 2 | 原生多任务流程，同样带 `agent_sys_type:task`。与上面的 Task 合计 16 |
| 专家优化路径 | 16 | 6 篇专题内的可执行经验卡，含适用信号、辨别实验或决策条件 |
| Example / Handoff | 133 | 独立的公开 handoff 入口。归档副本和任务内镜像不重复计数 |
| 按模型组织的示例页 | 13 | 4 个案例集入口、9 个详细页面，引用 handoff 或既有公开示例 |
| 图谱决策路由 | 23 | 根据观测信号提出竞争假设和首个辨别实验 |
| GLM-5.2 历史主题与变体 | 17 / 172 | 历史目录的专题分组与主表行 |
| 补充对照 | 86 | Muse、DeepSeek-V4.1 和路由的另一份对照目录，按各自的证据粒度统计 |

[打开 SVG 原图](relationships.zh-CN.svg)。图上半部是 Wiki 条目之间的实际引用，下半部按主题列出所有历史变体，并展示变体如何接入图谱。

<details>
<summary>展开关系图</summary>

![Inference Wiki 条目关系及历史变体](relationships.zh-CN.svg)

</details>

- 蓝色实线是 Workflow 文档指向可复用 Task 的引用。每个 Workflow 的内部步骤数来自 YAML。它们的运行依赖由各自的原生 DAG 定义。
- 绿色实线和紫色虚线分别来自 Task 和 Workflow 的 `Examples and handoffs` 章节。共 59 条显式关系，触达 45 个独立 handoff。图中的另外 88 个 handoff 在这些章节里没有直接引用，仍可通过模型案例、图谱或 handoff 索引访问。
- 历史变体的每个点对应一条主表记录。状态颜色沿用原有归一化结论，细节以原始记录为准。SVG 节点与下方表格采用同一套编号或 ID。

## Task 与 Workflow

`tasks/` 下有 9 个可导出的原生任务和 5 个 Tool。Tool 是 Task 的子类，共用任务文档模板，通过 `kind:tool` 和 `agent_sys_type:task` 标识。`workflows/` 另有 2 个可导出的原生多任务编排，均带 `agent_sys_type:task`。任务页面描述输入、操作和验收，链接到可复查的 Handoff。Workflow 用任务节点、依赖和分支组织整轮工作。 [任务索引](../tasks/README.md) · [工作流索引](../workflows/README.md)

### 原生 Task

| 现有 ID | 用途 | 入口 |
| --- | --- | --- |
| `agentx_experiment_review` | 核对实验资料和对照条件，输出可复算的结果、证据边界及因果判断。 | [原生任务](../tasks/agentx_experiment_review/README.md) |
| `research_report_task` | 并行查阅模型、引擎或硬件原始资料，再用独立审阅核对结论与出处。 | [原生任务](../tasks/research_report_task/README.md) |
| `decode_bench_tool_build` | 构建或复用 fake-input decode、逐算子和 in-process decode 工具，核对各自复现的测量范围。 | [原生任务](../tasks/decode_bench_tool_build/README.md) |
| `calibprof_server_profile` | 捕获并校准线上 profiling，保留 P/D、rank、符号归因及未归因事件。 | [原生任务](../tasks/calibprof_server_profile/README.md) |
| `kernel_profiling` | 结合 graph-on 耗时与实际 shape，归因主要算子并扫描 decode 负载。 | [原生任务](../tasks/kernel_profiling/README.md) |
| `gemm_retune` | 按真实 GEMM shape 调参，核实配置是否命中，再检查 serving 收益。 | [原生任务](../tasks/gemm_retune/README.md) |
| `operator_workset_extraction` | 从实际负载提取代表性算子输入，规定参考实现、正确性及计时边界。 | [原生任务](../tasks/operator_workset_extraction/README.md) |
| `kf_kernel_optimization` | 围绕真实 workset 搜索候选实现、独立复测，并验证接回 serving 的实际效果。 | [原生任务](../tasks/kf_kernel_optimization/README.md) |
| `di_web_report` | 将经核对的 Muse 对照数据和分析做成可携带的 HTML 报告。 | [原生任务](../tasks/di_web_report/README.md) |

### Tool Task

| 现有 ID | 用途 | 入口 |
| --- | --- | --- |
| `wiki-lookup` | 按瓶颈、标签或历史配置查询专家决策、证据及尝试记录。 | [操作与示例](../tasks/wiki-lookup/README.md) |
| `tooling-preflight` | 检查 Agent System、Docker 和插件等组件在实际启动环境里的可用性。 | [操作与示例](../tasks/tooling-preflight/README.md) |
| `serving-smoke` | 每次有效配置变更后，用一次 curl completion 和一条新 needle 做快速检查。 | [操作与示例](../tasks/serving-smoke/README.md) |
| `rdma-mooncake` | 逐节点核对 RDMA 能力、rail、GID、实际传输模式及 GPU 内存注册，并检查 GEM 适用条件。 | [操作与示例](../tasks/rdma-mooncake/README.md) |
| `queue-residence` | 对齐队列边界、请求人口和过界率，用 Little’s Law 估算停留时间并与 trace 交叉验证。 | [操作与示例](../tasks/queue-residence/README.md) |

### Workflow

| 现有 ID | 用途 | 入口 |
| --- | --- | --- |
| `serving-optimization` | 明确约束并建立基线，反复实验、分析、选方向和优化，最后验收满足任务目标的配置。 | [通用优化工作流](../workflows/serving-optimization/README.md) |
| `dsv41-c320-decode-kernels` | 以 SGLang DeepSeek-V4.1 Flash 2P1D、C320 的 decode TPOT 为目标，串起端到端测量、trace 和 profiling、workset、in-process 对拍、Forge、serving 复测与 AKLR 集成。 | [C320 工作流](../workflows/dsv41-c320-decode-kernels/README.md) |

## 专家优化路径

6 个章节下有 16 张专家卡片。卡片从当前观察切入，交代如何区分原因、先试哪一步，以及什么证据支持继续。它们和结构化决策、历史尝试可以引用同一份 Handoff。 [路径索引](../graph/paths/README.md)

| 主题 | 专家路径 | 主要判断或首次实验 |
| --- | --- | --- |
| 工作点和并发扫描 | [夹逼吞吐悬崖](../graph/paths/workload-and-sweeps.md#bracket-the-throughput-cliff) | 取拐点前、中、后各一点，统一预热和统计窗口，将长请求失败、每秒完成轮数及输入输出吞吐纳入比较。 |
| 工作点和并发扫描 | [保留可信基线](../graph/paths/workload-and-sweeps.md#preserve-a-trustworthy-reference) | 核对有效镜像、精度、GPU 布局和负载，对齐冷启动或热态测量，在候选收益接近波动时补做交错对照。 |
| 部署与并行 | [确定 P/D 配比与放置](../graph/paths/deployment-layout.md#size-and-place-the-prefill-and-decode-pools) | 用分角色容量、排队和真实传输指标决定是否调整 P:D、同机/跨机或复制数，每个比较控制其余变量。 |
| 部署与并行 | [用 PP 与 chunking 平衡 Prefill](../graph/paths/deployment-layout.md#rebalance-prefill-with-pp-and-chunking) | 同卡数下比较 TP/DPA 与 PP，同时检查各 rank 的 KV 占用、阶段气泡和长短请求的完成情况。 |
| 部署与并行 | [选择 Decode 的 TP、DPA、DCP 与 EP](../graph/paths/deployment-layout.md#choose-decode-tp-dpa-dcp-and-ep) | 先量化 KV 分片与复制、rank 负载、collective 和 step 耗时，再扫描合格的吞吐峰值。 |
| KV 容量、分层与路由 | [通过精度和分层释放 KV 容量](../graph/paths/cache-and-routing.md#recover-kv-capacity-with-precision-and-tiering) | 分别定位 P 和 D 的 KV 压力，在相同负载下检查换精度、HiCache 或专家权重 offload 对命中、驱逐和拷贝的影响。 |
| KV 容量、分层与路由 | [区分 Decode 分配限制与碎片化](../graph/paths/cache-and-routing.md#distinguish-decode-allocation-from-fragmentation) | 对齐 CUDA Graph 捕获后的可用块、已保留和已分配内存，分别统计 prealloc、transfer、running。 |
| KV 容量、分层与路由 | [平衡前缀局部性与 token 需求](../graph/paths/cache-and-routing.md#balance-prefix-locality-and-token-demand) | 分开检查 router 元数据、P 前缀命中和 D 复用，按 rank 对比 token 需求、prealloc 与尾延迟。 |
| 传输、CPU 与通信 | [拆解 KV 传输与打包](../graph/paths/system-bottlenecks.md#isolate-kv-transfer-and-packing) | 用同一 request ID 串起 P 完成、发送排队、打包、post 和完成事件，并用 rail 字节计数核实链路负载。 |
| 传输、CPU 与通信 | [减少 CPU 派发空档](../graph/paths/system-bottlenecks.md#remove-cpu-dispatch-gaps) | 把 CPU 线程采样和调度状态与 GPU 空档对齐，区分主机线程饱和、设备事件阻塞和申请不到 batch。 |
| 传输、CPU 与通信 | [缩短关键路径上的通信](../graph/paths/system-bottlenecks.md#reduce-communication-on-the-critical-path) | 跨 rank 对齐形状与事件，拆分 collective 实际耗时和上游晚到，验证 overlap 或自定义 collective 的事件依赖。 |
| Profiling、GEMM 与算子 | [按假设选择测量工具](../graph/paths/decode-and-kernels.md#match-the-measurement-tool-to-the-hypothesis) | 调度问题用保留真实服务调度的 fake-input，完整 forward 用 in-process，对单个算子用真实形状回放，最终收益回到关闭 profiler 的 DI A/B。 |
| Profiling、GEMM 与算子 | [调优 GEMM 并验证配置命中](../graph/paths/decode-and-kernels.md#retune-gemms-and-verify-table-selection) | 从实际 fallback 提取并按频率加权 shape，核对调优后的配置被正确挂载、合并和 dispatch。 |
| Profiling、GEMM 与算子 | [按 serving 收益决定是否保留算子](../graph/paths/decode-and-kernels.md#retain-a-kernel-only-when-it-moves-serving) | 先用算子耗时占比与调用覆盖率估收益上限，再用独立 workset 验证、确认实际 dispatch，最后做端到端对照。 |
| 推测解码与正确性 | [调整推测深度和 CUDA Graph 覆盖](../graph/paths/correctness.md#tune-speculative-depth-and-graph-coverage) | 对齐真实接受率、draft/verify/extend 耗时、eager 回退和 capture 后内存，分别检验深度和精度变量。 |
| 推测解码与正确性 | [候选发生错误时定位触发条件](../graph/paths/correctness.md#treat-a-correctness-failure-as-a-decision) | 里程碑或最终验收用真实接受率、跨 chunk 长短输入、缓存命中和 rank 不均的对照收窄故障，并保留失败记录。 |

## Example / Handoff 清单

133 条正式 handoff 按 `main_propose` 分组。图上的 `H001`–`H133` 与表格编号一致，链接使用 Wiki 的目录 ID。标题保留源页面用语，便于核对。可从条目进入环境、结果、复现、注意事项和来源段落。

### 端到端运行（91 条）

| 图中编号 | Handoff ID | 证据页标题 |
| --- | --- | --- |
| H001 | [`acceptance-measurement`](../handoffs/acceptance-measurement/README.md) | Real vs simulated acceptance; measuring acceptance |
| H003 | [`allocator-empty-cache`](../handoffs/allocator-empty-cache/README.md) | Caching-allocator reserve growth and the all-rank empty_cache patch |
| H005 | [`best-stack-garble`](../handoffs/best-stack-garble/README.md) | Case: the 48k stack garbles under real acceptance |
| H006 | [`bottleneck-history`](../handoffs/bottleneck-history/README.md) | How the binding stage moved during the campaign |
| H008 | [`campaign-process`](../handoffs/campaign-process/README.md) | Campaign process: idea ranking ledger, adversarial research, debug loop, agent teams, pack-up and upstream |
| H009 | [`capacity-probe-truncation`](../handoffs/capacity-probe-truncation/README.md) | Causal capacity probe: synthetic expert truncation on one leg + capped control |
| H010 | [`case-best-stack-llr37`](../handoffs/case-best-stack-llr37/README.md) | Best stack llr37 (48,204 mean of 3 at C104) and its composition |
| H011 | [`case-crossnode-g3x1`](../handoffs/case-crossnode-g3x1/README.md) | Phase 3 (10-19..10-22): transfer instrumentation, index_share MAF fix, cross-node g3x1 25.5k |
| H012 | [`case-dcp-decode-leg`](../handoffs/case-dcp-decode-leg/README.md) | Phase 4 (10-21..10-23): DCP4 decode leg, transfer fixes, PP4 prefill, verdict DPA4 |
| H013 | [`case-llrepro-48k`](../handoffs/case-llrepro-48k/README.md) | Phase 5 (10-23..10-28): reproduce the 4+4 kit, stack one variable at a time to 48.2k |
| H014 | [`case-muse-agentx-colocated`](../handoffs/case-muse-agentx-colocated/README.md) | Muse Spark AgentX, aggregated SGLang campaign on MI355X |
| H015 | [`case-teammate-campaigns`](../handoffs/case-teammate-campaigns/README.md) | Parallel teammate campaigns (09-21..10-28, second-hand) |
| H016 | [`case-v0519-start`](../handoffs/case-v0519-start/README.md) | Phase 1 (09-18..09-23): v0.5.19 starting point, garble root cause, first sweeps |
| H017 | [`case-v0521-samenode`](../handoffs/case-v0521-samenode/README.md) | Phase 2 (10-09..10-19): v0.5.21 same-node capacity push to 23.8k |
| H018 | [`cluster-preemption`](../handoffs/cluster-preemption/README.md) | Cluster allocation and preemption |
| H019 | [`concurrency-sweep`](../handoffs/concurrency-sweep/README.md) | Concurrency sweep; re-sweep after every stack change |
| H020 | [`context-resend-decode-radix`](../handoffs/context-resend-decode-radix/README.md) | Whole-context re-send each turn; decode radix / prefix reuse |
| H021 | [`correctness`](../handoffs/correctness/README.md) | Correctness under performance tuning |
| H023 | [`cross-rank-fix`](../handoffs/cross-rank-fix/README.md) | Cross-rank transfer failures: dest-local rail, dest-pinned HCA, MC_IB_TIMEOUT=18 |
| H024 | [`custom-ar-garble`](../handoffs/custom-ar-garble/README.md) | Case: decode custom all-reduce garbles the MTP path |
| H025 | [`dcp-on-pd-enablement`](../handoffs/dcp-on-pd-enablement/README.md) | Porting DCP to a new DSA/MLA model under PD (checklist) |
| H026 | [`dcp-pack-fix`](../handoffs/dcp-pack-fix/README.md) | DCP pack fix: cached device metadata + priority stream (+23.8 %) |
| H027 | [`dcp-step-levers`](../handoffs/dcp-step-levers/README.md) | DCP decode step levers (custom AR, kv_b BF16 q-rep, split indexer, a2a) |
| H028 | [`decode`](../handoffs/decode/README.md) | Decode leg |
| H029 | [`decode-admission-policy`](../handoffs/decode-admission-policy/README.md) | Decode admission / allocation policy (runshare cap, prefill_complete) — rejected |
| H031 | [`decode-dpa-vs-dcp`](../handoffs/decode-dpa-vs-dcp/README.md) | Decode layout: DP-attention (DPA4) vs decode context parallel (DCP4) |
| H032 | [`decode-kv-capacity`](../handoffs/decode-kv-capacity/README.md) | Decode KV capacity: sizing and what binds it |
| H033 | [`decode-max-running-graph-bs`](../handoffs/decode-max-running-graph-bs/README.md) | Decode max-running and CUDA-graph capture set |
| H034 | [`decode-mem-fraction`](../handoffs/decode-mem-fraction/README.md) | Decode --mem-fraction-static |
| H035 | [`decode-step-anatomy`](../handoffs/decode-step-anatomy/README.md) | Decode step anatomy and operator cost model |
| H036 | [`deployment-shape`](../handoffs/deployment-shape/README.md) | Deployment shape and topology |
| H038 | [`dsv41-c320-baseline`](../handoffs/dsv41-c320-baseline/README.md) | DeepSeek-V4.1-Flash SGLang PD AgentX C320 baseline |
| H040 | [`dsv41-c320-reintegration`](../handoffs/dsv41-c320-reintegration/README.md) | DeepSeek-V4.1-Flash C320 Forge reintegration and MX_QK guard |
| H050 | [`glm52-case-study`](../handoffs/glm52-case-study/README.md) | GLM-5.2 case study: the 20.7k -> 48.2k climb |
| H051 | [`glm52-dpa-kernel-e2e`](../handoffs/glm52-dpa-kernel-e2e/README.md) | GLM-5.2 DPA kernel overlay and measured serving comparison |
| H052 | [`glm52-p8d8-gem-kv`](../handoffs/glm52-p8d8-gem-kv/README.md) | GLM-5.2 P8D8 GEM-backed KV and RDMA accounting |
| H053 | [`hicache`](../handoffs/hicache/README.md) | Prefill HiCache (host KV tier) |
| H054 | [`hicache-evict-headroom`](../handoffs/hicache-evict-headroom/README.md) | Eviction headroom (E1) and the write-back fence |
| H055 | [`image-provenance`](../handoffs/image-provenance/README.md) | Image provenance: in-image commits, not tags |
| H056 | [`index-share-for-mtp`](../handoffs/index-share-for-mtp/README.md) | index_share_for_mtp_iteration (reuse DSA top-k across draft steps) |
| H057 | [`index-share-maf`](../handoffs/index-share-maf/README.md) | Case: index_share decode memory access fault |
| H058 | [`jit-cache-warmup`](../handoffs/jit-cache-warmup/README.md) | JIT caches, graph capture time and warm-up hangs |
| H060 | [`kernels`](../handoffs/kernels/README.md) | Kernels and kernel configs |
| H067 | [`kf-decode-overlay`](../handoffs/kf-decode-overlay/README.md) | Custom decode kernel overlay (sparse MLA, indexer logits/top-k, MoE) |
| H068 | [`kf-overlay-integration`](../handoffs/kf-overlay-integration/README.md) | KF kernels back into SGLang: the sitecustomize overlay, its e2e A/B results, and an overview of the six GLM-5.2 campaigns |
| H069 | [`kv-transfer`](../handoffs/kv-transfer/README.md) | KV transfer (Mooncake over RDMA / HIP IPC) |
| H070 | [`measurement-discipline`](../handoffs/measurement-discipline/README.md) | Measurement discipline: is a delta real? |
| H071 | [`memory`](../handoffs/memory/README.md) | GPU memory budget and KV capacity |
| H072 | [`methodology`](../handoffs/methodology/README.md) | Methodology: tuning flow, measurement discipline, bottleneck localization |
| H075 | [`mtp-depth`](../handoffs/mtp-depth/README.md) | MTP depth K3 (EAGLE 3/1/4) vs K5 (5/1/6) |
| H076 | [`muse-ep4-expert-placement`](../handoffs/muse-ep4-expert-placement/README.md) | Static per-layer EP4 expert placement from expert-hit histograms (Muse Spark, TP4/EP4 C40): EP wait 1.39 -> 0.72 ms/step in-server, e2e 51,003.4 vs 50,485.2 (+1.0 %, one run) |
| H077 | [`muse-fooww-prefix-reuse`](../handoffs/muse-fooww-prefix-reuse/README.md) | FOOWW: free out-of-window SWA slots so hybrid-SWA prefix hits survive (+5.4 / +5.8 / +6.3 % same-node, Muse TP4 C40) |
| H078 | [`muse-tp4-decode-step-anatomy`](../handoffs/muse-tp4-decode-step-anatomy/README.md) | Muse Spark TP4/EP4 C40 verify-step anatomy (1106 image): VERIFY 42.6 ms at bs 26, MoE at the HBM ceiling |
| H079 | [`muse-tp4-scratch-crash`](../handoffs/muse-tp4-scratch-crash/README.md) | Muse TP4 mid-run abort `HSA_STATUS_ERROR_OUT_OF_RESOURCES` (4/6 runs on one node): scratch allocation at ~0.2 GB free; `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` runs clean |
| H081 | [`offloaderv2`](../handoffs/offloaderv2/README.md) | OffloaderV2: stream MoE expert weights from host to buy prefill KV |
| H082 | [`ops`](../handoffs/ops/README.md) | Operations: bring-up, images, nodes, hygiene |
| H083 | [`pdx-case-muse-agentx-vllm`](../handoffs/pdx-case-muse-agentx-vllm/README.md) | Muse vLLM transfer and phase milestones |
| H084 | [`pdx-muse-tp4-c58-operating-point`](../handoffs/pdx-muse-tp4-c58-operating-point/README.md) | Muse SGLang cache recovery moves the concurrency knee |
| H085 | [`pdx-muse-tp4-c58-public-sweep`](../handoffs/pdx-muse-tp4-c58-public-sweep/README.md) | Muse public C40 and C58 sweep evidence |
| H087 | [`pdx-muse-vllm-exact-prefill`](../handoffs/pdx-muse-vllm-exact-prefill/README.md) | Muse vLLM prefill batch cap and host metadata |
| H088 | [`pdx-muse-vllm-host-tier-stalls`](../handoffs/pdx-muse-vllm-host-tier-stalls/README.md) | Muse vLLM host-tier stalls, LRU and recompute |
| H089 | [`pdx-muse-vllm-swa-replay`](../handoffs/pdx-muse-vllm-swa-replay/README.md) | Muse vLLM SWA replay and exactness boundary |
| H090 | [`pdx-router-prefill-affinity`](../handoffs/pdx-router-prefill-affinity/README.md) | Prefill affinity and router metadata eviction |
| H091 | [`pp-comm-overlap`](../handoffs/pp-comm-overlap/README.md) | SGLANG_PP_COMM_OVERLAP=1 (PP tensor comm on a dedicated stream) |
| H092 | [`prefill`](../handoffs/prefill/README.md) | Prefill leg |
| H093 | [`prefill-complete-policy`](../handoffs/prefill-complete-policy/README.md) | Late decode allocation: --disaggregation-decode-allocation-policy prefill_complete (rejected) |
| H094 | [`prefill-kv-capacity`](../handoffs/prefill-kv-capacity/README.md) | Prefill device KV / prefix-cache capacity as the lever |
| H095 | [`prefill-mtp-seed`](../handoffs/prefill-mtp-seed/README.md) | PD + MTP: the prefill must carry the decode's EAGLE flags (draft KV seed) |
| H096 | [`prefill-pp4-tp1`](../handoffs/prefill-pp4-tp1/README.md) | PP4 x TP1 prefill instead of TP4/DP4-attention prefill |
| H097 | [`prefill-spf`](../handoffs/prefill-spf/README.md) | Shortest-prefill-first schedule policy |
| H102 | [`rail-pinning`](../handoffs/rail-pinning/README.md) | Same-rail NIC pinning on rail-isolated fabrics |
| H103 | [`root`](../handoffs/root/README.md) | PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on MI355X, SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip) |
| H104 | [`router`](../handoffs/router/README.md) | Router and request placement |
| H105 | [`router-r2-decode-demand`](../handoffs/router-r2-decode-demand/README.md) | R2: pick the decode DP rank by in-flight input/KV demand |
| H106 | [`runtime-patch-delivery`](../handoffs/runtime-patch-delivery/README.md) | Delivering engine patches: runtime mounts, overlays, kit hooks |
| H107 | [`same-node-colocation`](../handoffs/same-node-colocation/README.md) | Same-node P and D containers: PID, port and IPC collisions |
| H108 | [`same-node-hip-ipc`](../handoffs/same-node-hip-ipc/README.md) | Same-node KV over HIP IPC/XGMI and its unexplained slowness |
| H109 | [`samenode-pid-collision`](../handoffs/samenode-pid-collision/README.md) | Case: the same-node 'RCCL init race' was a PID-namespace collision (ROCr @hsa<pid> socket, CLR same-PID guard) |
| H110 | [`sender-queue-shard`](../handoffs/sender-queue-shard/README.md) | Sender transfer-queue sharding (one active worker per DP) |
| H111 | [`shape-4plus4-pp4-dpa4`](../handoffs/shape-4plus4-pp4-dpa4/README.md) | Best shape: 4+4 PP4xTP1 prefill + TP4/DPA4 EAGLE decode, cross-node |
| H112 | [`shape-pd-ratio-instances`](../handoffs/shape-pd-ratio-instances/README.md) | P:D ratio and instance count (1P1D, 2P1D, 3P1D, P:D>1, DEP decode) |
| H113 | [`shape-same-vs-cross-node`](../handoffs/shape-same-vs-cross-node/README.md) | Same-node vs cross-node legs: the KV path decides |
| H114 | [`shell-harness-traps`](../handoffs/shell-harness-traps/README.md) | Shell and harness traps |
| H115 | [`sim-acceptance-waiver`](../handoffs/sim-acceptance-waiver/README.md) | Simulated acceptance waives correctness |
| H116 | [`sparse-mla-2gib`](../handoffs/sparse-mla-2gib/README.md) | Triton sparse MLA slow path when the KV pool tensor > 2 GiB |
| H117 | [`spec-decoding`](../handoffs/spec-decoding/README.md) | Speculative decoding (EAGLE / NextN MTP) |
| H118 | [`storage-host-limits`](../handoffs/storage-host-limits/README.md) | Disks, quotas and login-host limits |
| H129 | [`tuning-flow`](../handoffs/tuning-flow/README.md) | PD-AgentX tuning flow for a new model (ordered), incl. the objective per phase |
| H130 | [`version-migration`](../handoffs/version-migration/README.md) | Engine version migration: relax, then step back |
| H131 | [`warm-stack-protocol`](../handoffs/warm-stack-protocol/README.md) | Fresh vs warm stack protocol (A1 fresh, flush, A2 scored) |
| H132 | [`workload-concurrency`](../handoffs/workload-concurrency/README.md) | Workload and concurrency (closed-loop AgentX) |

### 分析（18 条）

| 图中编号 | Handoff ID | 证据页标题 |
| --- | --- | --- |
| H004 | [`analysis-toolkit`](../handoffs/analysis-toolkit/README.md) | Per-run analysis toolkit (llsum, bneck, qseries, isl_series, jsonl_score, argdiff, extract_pd_stats) |
| H007 | [`bottleneck-localization`](../handoffs/bottleneck-localization/README.md) | Locate the binding PD stage (queue states, Little's law) |
| H039 | [`dsv41-c320-load-shapes`](../handoffs/dsv41-c320-load-shapes/README.md) | DeepSeek-V4.1-Flash C320 load and workset shapes |
| H042 | [`dsv41-calibprof-c320-decode`](../handoffs/dsv41-calibprof-c320-decode/README.md) | dsv41-calibprof-c320-decode: calibrated rocprofiler window of the DeepSeek-V4.1-Flash SGLang 1.0 PD D engine at AgentX c320 (MI355X) |
| H047 | [`gap-analysis-vs-reference`](../handoffs/gap-analysis-vs-reference/README.md) | Reproduce the stronger reference, then gap-analyze stage by stage |
| H059 | [`kernel-profiling-overview`](../handoffs/kernel-profiling-overview/README.md) | Kernel profiling overview: where to profile (bench vs live), graph-mode attribution via an eager twin, per-phase split, communication share, and what each ROCm profiler can see — decision guide and index |
| H086 | [`pdx-muse-tp4-prefill-pipeline`](../handoffs/pdx-muse-tp4-prefill-pipeline/README.md) | Muse SGLang prefill pipeline stalls and separate collapse |
| H098 | [`profile-decode-side-prefill-shapes`](../handoffs/profile-decode-side-prefill-shapes/README.md) | Decode-side "prefill" shapes: operator shapes and hot-op ranking of TARGET_VERIFY / DRAFT_EXTEND_V2 on the PD decode leg (GLM-5.2) |
| H099 | [`profile-e2e-live-server`](../handoffs/profile-e2e-live-server/README.md) | E2E profiling on the live PD server: torch/kineto windows, stack sampling, node probes, boundary shims, fault tools, and the verify-graph visibility problem |
| H100 | [`profile-ep8-c256-decode`](../handoffs/profile-ep8-c256-decode/README.md) | Kernel profile: GLM-5.2 decode, TP8 / EP8 / DP-attention, C=256, ISL 70k / OSL 10k (in-process bench) |
| H101 | [`profile-pr51-50-54-c256`](../handoffs/profile-pr51-50-54-c256/README.md) | Kernel profile: TP8 / EP1 / DP-attention / C=256 decode with three candidate kernel PRs (#51, #50, #54) — backend gate, ceiling, deltas |
| H119 | [`sweep-heterogeneous-isl-batch`](../handoffs/sweep-heterogeneous-isl-batch/README.md) | Heterogeneous-ISL batches in the in-process decode bench: feature, F1-F4 findings, verification runs (GLM-5.2) |
| H120 | [`sweep-isl-300k-fraction-c64`](../handoffs/sweep-isl-300k-fraction-c64/README.md) | 300K-ISL fraction sweep at C=64 with the in-process decode bench (GLM-5.2, TP8 / EP1 / DP-attention) |
| H121 | [`sweep-isl-500k-fraction-c48`](../handoffs/sweep-isl-500k-fraction-c48/README.md) | 500K-ISL fraction sweep at C=48 (TP8 / EP1 / DP-attention) with the in-process decode bench |
| H122 | [`sweep-tp4-ep4-dpa`](../handoffs/sweep-tp4-ep4-dpa/README.md) | TP4 / EP4 decode sweep, DP attention off vs on, C = 4..24 (in-process decode bench, GLM-5.2) |
| H123 | [`sweep-tp4-highconc-ep`](../handoffs/sweep-tp4-highconc-ep/README.md) | TP4 / DP-attention high-concurrency decode sweep: EP off (ep1) vs EP on (ep4), C = 64 / 96 / 128 (+ C >= 160 infeasibility) |
| H124 | [`sweep-tp4-noep-dpa`](../handoffs/sweep-tp4-noep-dpa/README.md) | TP4 / EP1 (no expert parallel) / DP-attention decode sweep, C=4..48, with a same-node EP4 control (GLM-5.2, in-process bench) |
| H125 | [`sweep-tp8-ep8-vs-ep1`](../handoffs/sweep-tp8-ep8-vs-ep1/README.md) | TP8 DP-attention decode sweep: EP8 vs EP1 at C=48..320, and its link to the C=256 kernel profiles |

### 进程内运行（5 条）

| 图中编号 | Handoff ID | 证据页标题 |
| --- | --- | --- |
| H030 | [`decode-bench-tools-overview`](../handoffs/decode-bench-tools-overview/README.md) | Decode bench / profiling tools: which of the three tool families answers which question (overview) |
| H043 | [`dsv41-decode-bench-tool-nightly`](../handoffs/dsv41-decode-bench-tool-nightly/README.md) | DSv4.1-Flash decode bench tools (tool3 whole-step, tool2 per-op) ported to SGLang 1.0 nightly 5d521f0d2a, MI355X |
| H126 | [`tool-fake-input-decode`](../handoffs/tool-fake-input-decode/README.md) | Tool 1: fake-input decode through the real SGLang server (fake KV transfer backend + `--fake-prefill` client) |
| H127 | [`tool-inprocess-step-bench`](../handoffs/tool-inprocess-step-bench/README.md) | Tool 3: in-process whole-step decode bench (TpModelWorker + EAGLEWorkerV2, synthetic KV, simulated acceptance) |
| H128 | [`tool-perop-microbench`](../handoffs/tool-perop-microbench/README.md) | Tool 2: per-operator decode/prefill micro-bench inside SGLang (a teammate's, AKLR repo) — second-hand, code-read only |

### 辅助（4 条）

| 图中编号 | Handoff ID | 证据页标题 |
| --- | --- | --- |
| H022 | [`correctness-gates`](../handoffs/correctness-gates/README.md) | Correctness gates with real acceptance |
| H073 | [`misc`](../handoffs/misc/README.md) | Miscellaneous diagnostics and instrumentation |
| H074 | [`model-intake`](../handoffs/model-intake/README.md) | Model intake: characterize a new model before tuning (dtype inventory, KV cell, compute budget, feature switches, silent defaults) |
| H080 | [`node-preflight`](../handoffs/node-preflight/README.md) | Node preflight and health |

### KernelForge（15 条）

| 图中编号 | Handoff ID | 证据页标题 |
| --- | --- | --- |
| H002 | [`aiter-gemm-retune`](../handoffs/aiter-gemm-retune/README.md) | Retune untuned GEMM shapes harvested from the live log |
| H037 | [`dsv41-c320-aklr-integration`](../handoffs/dsv41-c320-aklr-integration/README.md) | DeepSeek-V4.1-Flash C320 AKLR contribution and dispatch |
| H041 | [`dsv41-c320-workset-parity`](../handoffs/dsv41-c320-workset-parity/README.md) | DeepSeek-V4.1-Flash C320 graph-bucket parity |
| H044 | [`dsv41-decode-kf-campaign`](../handoffs/dsv41-decode-kf-campaign/README.md) | dsv41-decode-kf-campaign: DSv4.1-Flash decode KernelForge rounds 1-3, overlay integration, c320 AgentX e2e on the nightly and AKLR 0.5.23 images, AKLR submission (MI355X) |
| H045 | [`dsv41-decode-worksets-kfcap`](../handoffs/dsv41-decode-worksets-kfcap/README.md) | DSv4.1-Flash decode operator worksets (5 ops, real-routing / real-indexer capture kfcap_v3121), SGLang 1.0 nightly PD D engine, MI355X |
| H046 | [`dsv41-gemm-retune-nightly`](../handoffs/dsv41-gemm-retune-nightly/README.md) | DSv4.1-Flash PD decode GEMM retune on SGLang 1.0 nightly (aiter Triton MXFP8 W32X32 tiles, MI355X): no step gain, REJECTED |
| H048 | [`gemm-retune-decode`](../handoffs/gemm-retune-decode/README.md) | Decode GEMM retune from live-log fallbacks (aiter BF16 a16w16): csv #1 75 shapes +0.9 %, csv #2 49 FP8-draft shapes neutral |
| H049 | [`gemm-retune-prefill-bucketed`](../handoffs/gemm-retune-prefill-bucketed/README.md) | Prefill GEMM retune by padded-M buckets: 3,523 untuned exact-M shapes -> 38 gl=1 tuner rows (GLM-5.2, plan, not run) |
| H061 | [`kf-campaign-dcp-indexer`](../handoffs/kf-campaign-dcp-indexer/README.md) | KF campaign: DCP4 split indexer (owned-page logits + local top-2048 + all_gather merge) — 2.39x synthetic, slower in-model |
| H062 | [`kf-campaign-dcp-sparse`](../handoffs/kf-campaign-dcp-sparse/README.md) | KF campaign: DCP4 decode sparse MLA (Triton split-K over owned slots + LSE, 64 all-gathered heads) |
| H063 | [`kf-campaign-fused-indexer`](../handoffs/kf-campaign-fused-indexer/README.md) | KF campaign: gfx950 fused decode DSA indexer (rows <= 48) - exact 1.33-1.40x operator, no end-to-end gain |
| H064 | [`kf-campaign-indexer`](../handoffs/kf-campaign-indexer/README.md) | KF campaign: DSA indexer logits + top-2048 (gluon paged-MQA logits + sgl-kernel top-k, MTP verify rows) |
| H065 | [`kf-campaign-moe-mxfp4`](../handoffs/kf-campaign-moe-mxfp4/README.md) | KernelForge campaign: GLM-5.2 MXFP4 routed MoE (a4w4, EP1 decode), with the roofline directive |
| H066 | [`kf-campaign-sparse-mla`](../handoffs/kf-campaign-sparse-mla/README.md) | KF campaign: decode sparse MLA (Triton `triton_sparse_mla_fwd`, 64-head fp8, MTP verify rows) |
| H133 | [`workset-glm52-decode`](../handoffs/workset-glm52-decode/README.md) | GLM-5.2 decode operator workset (phase 2): profile -> distribution-weighted operator workset |

### 按模型组织的 13 页案例

4 页模型入口和 9 页详情页把同一模型的证据串成阅读和复现顺序。页面可以引用正式 handoff、任务资产和 Infera 现有公开示例。这里统计页面，上一表统计正式 handoff。

#### GLM-5.2

| 页面类型 | 页面 |
| --- | --- |
| 入口 | [GLM-5.2 案例集](../handoffs/by-model/glm52/README.md) |
| 详情 | [部署公开 SGLang 1P1D 配方](../handoffs/by-model/glm52/deployment.md) |
| 详情 | [工作负载与部署布局](../handoffs/by-model/glm52/workload-and-layouts.md) |
| 详情 | [KV 容量、亲和性与传输](../handoffs/by-model/glm52/kv-and-routing.md) |
| 详情 | [Decode 算子、推测解码与图](../handoffs/by-model/glm52/decode-operators.md) |
| 详情 | [MI355X 上的 AgentX 优化历史](../handoffs/by-model/glm52/tuning-history.md) |
| 详情 | [试验对照与候选晋级](../handoffs/by-model/glm52/trial-controls-and-promotion.md) |

#### Muse Spark Open

| 页面类型 | 页面 |
| --- | --- |
| 入口 | [SGLang 和 vLLM 案例集](../handoffs/by-model/muse-spark-open/README.md) |
| 详情 | [生成并校验 AgentX Web 报告](../handoffs/by-model/muse-spark-open/web-report.md) |

#### DeepSeek-V4.1-Flash

| 页面类型 | 页面 |
| --- | --- |
| 入口 | [从 live profiling 到 KernelForge 的案例集](../handoffs/by-model/deepseek-v4-1-flash/README.md) |

#### Qwen3.6-27B

| 页面类型 | 页面 |
| --- | --- |
| 入口 | [Profiling 与词表 softmax 案例集](../handoffs/by-model/qwen-3-6-27b/README.md) |
| 详情 | [采集覆盖范围明确的 SGLang profile](../handoffs/by-model/qwen-3-6-27b/profiling.md) |
| 详情 | [复现单算子 KernelForge workset](../handoffs/by-model/qwen-3-6-27b/kernel-forge.md) |

## 17 个主题和 172 条变体在架构中的位置

**它们是 Graph 下的历史尝试索引。** Wiki 架构中的 Handoff 保存原始实践，Task 规定可复用操作，Workflow 规定步骤与决策，Graph 负责从现象检索诊断路径和证据。17 个主题和 172 条变体是实现 Graph 历史检索所用的数据结构，来源于 GLM-5.2 的历史优化目录。它们位于 `graph/paths.json`，由 `utils/paths.py` 查询。

| 对象 | 行为与边界 | 正式入口 |
| --- | --- | --- |
| 专家优化路径 | 跨实验提炼某类瓶颈的信号、定位方法、干预和保留条件。一张卡可以吸收多个模型、主题和手法的证据 | [优化路径入口](../graph/paths/README.md) |
| 图谱诊断路由 | 输入症状，输出竞争假设、优先实验和判定条件，再通过证据节点回到 handoff | [决策路由](../graph/decisions.json) |
| 历史主题 | GLM-5.2 来源目录的分组键。主题附有辨别问题、首轮实验与读数，可用于按问题导航 | [结构化目录](../graph/paths.json) |
| 历史变体 | 原始主表的一行，属于一个主题。它保留干预、适用条件、原始结论、风险和证据引用。一行可能是多 knob 组合、多轮 A/B 或未执行提案 | [172 条及完整结果](../graph/paths/attempts.md) |
| Handoff | 某次实践或一组有记录的对照。一个 handoff 可被多条变体、诊断路由、Task 或 Workflow 复用 | [Handoff 索引](../handoffs/README.md) |

统一的入口仍是 Graph。当前数据的明确关联是 `主题 → 变体 → 图谱证据 → Handoff`。诊断路由也引用图谱证据。专家路径卡会在正文引用证据，目前没有把每张卡、每条诊断路由和每个主题逐项绑定的结构化字段。主题的名称和边界以来源为准。其他模型可以沿用变体的记录字段，并保留各自的实验边界。现有 [86 组跨布局对照](../graph/paths/other-attempts.md) 已采用单独的来源目录。

以 KV 为例，[专家路径「定位 KV 传输与 packing」](../graph/paths/system-bottlenecks.md#isolate-kv-transfer-and-packing) 提炼了如何区分排队、packing 和真实链路带宽。`kv-transfer` 主题下有 22 条历史变体，其中 `kv-transfer-17` 记录 DCP pack 修复。该变体与 `kv-wait-or-wire` 诊断路由都指向 [DCP pack fix handoff](../handoffs/dcp-pack-fix/README.md)。原试验组合约 +23.8%，该结果适用于其原始条件和改动，后续保留 producer 同步的上游实现需要独立验证。

### 17 个 GLM-5.2 主题

| 主题 | 变体数 | 覆盖范围 |
| --- | ---: | --- |
| [并发与工作负载](../graph/paths/attempts.md#concurrency) · `concurrency` | 2 | 在同一请求分布和测量窗口下夹逼吞吐悬崖。 |
| [部署位置与 P:D 配比](../graph/paths/attempts.md#deployment) · `deployment` | 13 | 比较 P/D 池规模、卡位与跨节点放置。 |
| [路由亲和与负载均衡](../graph/paths/attempts.md#router) · `router` | 12 | 区分缓存局部性、排队 token 与 rank 偏载。 |
| [Prefill 流水并行](../graph/paths/attempts.md#prefill-parallelism) · `prefill-parallelism` | 8 | 比较 PP 与各 stage 的等待、气泡和计算分配。 |
| [Prefill 调度与分块](../graph/paths/attempts.md#prefill-scheduling) · `prefill-scheduling` | 7 | 比较 chunk、调度预算和长请求的排队尾延迟。 |
| [Prefill 设备 KV 与前缀容量](../graph/paths/attempts.md#prefill-device-kv) · `prefill-device-kv` | 8 | 查设备缓存容量、命中和可复用前缀。 |
| [专家卸载与权重驻留](../graph/paths/attempts.md#expert-offload) · `expert-offload` | 6 | 测权重驻留、显存收益和重载代价。 |
| [Prefill HiCache 与主机 KV](../graph/paths/attempts.md#hierarchical-cache) · `hierarchical-cache` | 15 | 比较 CPU KV 分层、读写策略与复用。 |
| [Mooncake 传输与 KV 准备](../graph/paths/attempts.md#kv-transfer) · `kv-transfer` | 22 | 拆解 prealloc、准备、packing、传输和同步。 |
| [Decode DPA、DCP、TP、EP 布局](../graph/paths/attempts.md#decode-layout) · `decode-layout` | 12 | 按等 GPU 预算比较并行布局和瓶颈转移。 |
| [Decode 集合通信与 rank 协同](../graph/paths/attempts.md#decode-collectives) · `decode-collectives` | 8 | 用 rank 时序区分通信服务时间与到达偏差。 |
| [Decode 批量准入与 CUDA Graph 形状](../graph/paths/attempts.md#decode-graphs) · `decode-graphs` | 7 | 检查真实批次、捕获 bucket 和回退覆盖。 |
| [Decode 准入与 KV 分配](../graph/paths/attempts.md#decode-admission) · `decode-admission` | 6 | 对照 prealloc 队列、请求准入、空间与回收。 |
| [Decode 前端与主机 CPU](../graph/paths/attempts.md#decode-frontend) · `decode-frontend` | 6 | 核对线程、排队和 GPU launch 间隙。 |
| [MTP、投机解码与 draft 精度](../graph/paths/attempts.md#mtp) · `mtp` | 8 | 比较不同深度、真实接受长度和输出质量。 |
| [GEMM、Attention 与 KernelForge](../graph/paths/attempts.md#kernels) · `kernels` | 19 | 基于实际 dispatch 与 workset 优化并验证回接。 |
| [GPU 显存、KV 预算与 scratch](../graph/paths/attempts.md#memory-budget) · `memory-budget` | 13 | 检查 KV、workspace、临时缓冲和分配峰值。 |
| **合计** | **172** | 17 个来源主题的主表行。 |
