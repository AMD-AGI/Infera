# 经验教训（11-26 – 11-29）

每条：现象 → 排查方法 → 根因 → 解决 / 现状。失败或无结论的实验只在这里留结论，不保留其 arm / 补丁。

## 1. decode DP2 死锁（稳定性，最重要）
- **现象**：AgentX 预热段（低负载、大量 dummy 步）decode 挂住约 300 s 后 `RPC call to execute_dummy_batch timed out`；一张 decode 卡 100% 忙（自旋在 RCCL ReduceScatter），另一张 0%。约 1/4–1/5 的运行出现。
- **排查**：
  - `instr/coll_trace.py` 统计两 rank 设备集合通信次数与 forward 次数——完全一致，排除"集合通信漂移"（H1）。
  - `scripts/hang_bt.sh`（rocgdb `thread apply all bt` + /proc maps，按 "Phase warmup progress" 门控）、`scripts/graph_exec_probe.sh`（py-spy native 采样，区分 HIP 图执行器）、`scripts/fn_strings.py`（无符号库按引用字符串定位函数）。
  - 卡住的 rank：CPU 阻塞在 `hipGraphLaunch → GraphExecSegmented::Run → EnqueueSegment →` rocvirtual 阻塞等信号，GPU 空闲；对端 GPU 在 RCCL 里自旋。
  - 反汇编 libamdhip64 重定位表确认：`DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING` 只是流分配模式（不是执行器开关），`DEBUG_HIP_GRAPH_CLASSIC_PATH=1` 才切换到 GraphExecClassic。
  - 用合成请求（长共享前缀 + max_tokens=1）做快速复现器**没有复现**；只有真实 AgentX 预热能触发。
- **根因**：ROCm 10 HIP（libamdhip64 7.16.26361）分段图执行器在 breakable cudagraph + DP2 的这种调用序列下丢失一次推进（HIP 侧缺陷）。
- **解决 / 现状**：decode 加 `DEBUG_HIP_GRAPH_CLASSIC_PATH=1`（`arms/_d_classic_abrt.inc`），decode 每步固定 +2.7 ms、P 不变、端到端基本不变。之后约 17 次运行出现 1 次（11-28 R36），流水线会自动在 golden 上重部署重跑，测量仍有效。另有 12 次中 1 次经典执行器堆损坏崩溃，靠 `instr/abrt_bt.c`（LD_PRELOAD SIGABRT 回溯）被动抓取，尚未再现。待做：rocgdb 现场 + 给 ROCm 提 issue。
- **错误的尝试**（只留结论）：dp_never_pause（无效）、单队列（E1，无效）、`SEGMENT_SCHEDULING=0`（E2，不是执行器开关，结论无效）、Engram 内联（E4，无效）。

## 2. KFD 撤队列（userptr 内存被页迁移）
- **现象**：计分中整机 GPU 队列被撤，单次 1–30 s，P/D 都停；同机作业做内存规整时成片出现。
- **排查**：`scripts/kfd_evict_summary.py`（按计分窗口统计 ≥500 ms 撤队列）、host telemetry 里的 pgmigrate / compact_stall。
- **根因**：大块主机内存用 hipHostRegister / hipHostMalloc 注册给 GPU（libhsakmt 在 dGPU 上做成 userptr），页迁移触发 MMU notifier → KFD 撤队列直到重新验证。
- **解决**：UMBP 池（`instr/umbp_vmm_pool.c`）、Engram 表（`VLLM_ROCM_ENGRAM_HIP_VMM=1`）、OffloadingConnector 的 CPU 层（`instr/offload_vmm3.py`）都改为 HIP VMM 主机内存（hipMemCreate），并在 NUMA 节点间交替；THP 关。
- **教训**：412 GB VMM 全放在 GPU 所在的一个 NUMA 节点（offload_vmm2）时，该节点被挤满，引发 390 次撤队列的规整风暴（R33-A）→ 必须 NUMA 交替（offload_vmm3）。验收：计分窗口内撤队列 <1% 且无 >5 s；起栈阶段的撤队列不计。

## 3. 私有 CPU 缓存层 + 会话换 rank → 重算正反馈崩塌
- **现象**：OffloadingConnector（每个 P rank 私有 CPU 层）与"关会话绑定"或"会话绑定 + 负载上限"组合时吞吐跌到 25–32 万（R33 / R34 / R39）；P 的 GPU 本地命中 0.26–0.43，现算 8.7–10.8%（正常约 4%），TTFT 60–130 s；decode 接受长度正常（KV 内容没坏）。
- **排查**：server_metrics 的 `vllm:prompt_tokens_by_source`（本地 / 外部 / 现算）、router.log 的 `session affinity pick reason=` 计数、与两条单独有效的路线对比（R29 offload + 绑定 4.05%；R31 UMBP + 关绑定 4.31%）。
- **根因**：router 的 kv-aware 只根据 GPU 前缀缓存的 KV 事件打分，看不到 CPU 层。前缀被挤出 GPU、只在 CPU 层的会话被按负载换到另一个 rank → 那边私有 CPU 层没有 → 重算 → 那个 rank 更忙 → 更多会话被换走。UMBP 两 rank 共享，所以关绑定没事。
- **解决 / 现状**：router 跟踪 KV 事件的 medium（GPU / CPU），CPU 副本在时不从路由视图删除；vLLM 侧开 `self_describing_kv_events`（`arms/b6m.sh`）。R40 验证中。
- **教训**：这个结论在提交 R33 前就能从原理推出。组合两个改动前先做静态分析，写下预判。

## 4. 自己的作业互相拆容器
- **现象**：R27-A 计分第 45 分钟所有容器被删。
- **根因**：另一作业的自动重交只排除了坏节点列表，落到同一节点；流水线开头 `wrap down` 删除节点上所有 `lyl-dsv41-*` 容器。
- **解决**：`scripts/node_check.sh` 拒绝已有自己作业的节点、重交时 `-x` 自己在用的所有节点；仍然串行提交。

## 5. 补丁 / 构建没有生效却没发现
- OffloadingConnector VMM 第一版（offload_vmm.py）改的是 mmap 共享区域，但 ROCm 上 `_uses_shared_region()` 为 False，实际走 `torch.zeros(pin_memory=True)`，补丁空转（R32）→ 改为拦截那次分配（offload_vmm2/3）。**教训**：补丁要打印"实际生效"的日志行，运行期核对。
- FP4 dispatch 第一版判断条件写错（DSV4 的 a4w4 是 `use_mxfp4_w4a16` + DSV4 开关，不是 `use_mxfp4_w4a4`），空转；Triton `tl.arange` 参数需 constexpr。
- router 构建脚本先设 `REPO` 再 source `env.sh`，被覆盖为 kit 仓库，编出未改动的 router；发现于新单测"没出现"。改名 `ROUTER_REPO`，并在构建输出里核对新单测。
- waiter 用 `grep -c … || echo 0`，文件不存在时得到两行导致算术错误、永不触发，结果晚发现 1 小时 → 改 `cat … | grep -c`。

## 6. 流水线 / 环境的坑
- 不带 UMBP 时冒烟部署检查只有 7 项，而 GATE=0 / 重部署分支要求 ≥8 → 无数据（R34、R36 各一次）。`pipeline17/18` 的 `SMOKE_MIN_OK`。
- UMBP 服务启动失败时流水线会把 GMU 0.95 降到 0.92 重试（配置变了，结果不可比）；疑为上一段 428 GB VMM 池未释放完。待改：按原配置重试并保留每次 umbp.log。
- Errno 98（Infera 就绪探针端口 30090，P/D 同机 host 网络冲突）无害，每次都有。
- 节点间同配置差约 1%（P 满步可差 6%）→ 只认同节点对照。
- 调度：agentx QOS 偶尔连续分到不可达节点（JobLaunchFailure → JobHoldMaxRequeue），改投 hyperloom；节点上 containerd 快照目录缺失会让 docker pull 失败。

## 7. 判定无效 / 不可行的候选（只留结论）
| 候选 | 结论 | 依据 |
|---|---|---|
| P 每步 32k token（R22） | 无效 | 端到端 −0.6%：P 现算只 +1.3%，P KV −19%，单请求 prefill +72% |
| decode 图覆盖到 384 请求（F，R25） | 无效 | eager 步 GPU 时间与图相同，decode 步长不变；端到端 −0.7% |
| P 端 DBO（G） | 不可行 | vLLM 配置校验拒绝 Engram 模型（且 HANDOFF 早有记录——提候选前先查已判死条目） |
| RCCL 通道 / 协议 | 无效 | 已顶单条 xGMI 带宽 ~53 GB/s |
| P 两 rank 负载均衡改 router（E，早期） | 被关会话绑定替代 | 关绑定 +1.3% |
| SimpleCPUOffload（lazy） | 不做 | GLM 实测比写穿 OffloadingConnector 差 16–20%；私有池 |
| P 改 DP1×PP2 | 暂停 | ① Mooncake `shared-group set mismatch`（DSV4.1 跨层共享 KV，PP stage 只有部分共享组）；② KV 共享组只允许在第 8/14/20 层切；③ 默认 20/20 切分时 stage 1 从 bounded-replay 起点开始、residual 为空崩溃；④ DSpark 需辅助隐状态跨 PP 与末 stage embedding（`instr/dsv41_pp_aux2.py` 已解决这两项）；⑤ PP 不省权重显存（DP2 下 MoE 本就是跨 DP 的 TP2：每 rank 150.8 GiB = 专家一半 + 非专家；PP 两 stage 合计 290 GiB ≈ DP2 两卡合计），KV 容量不增 |
| gemm2 tile 重调 | 搁置 | aiter fused-MoE 调优器在本容器计时全为 0（399 个候选），预期约 1% |
| 消除 FP4 dispatch 反量化→再量化 | 搁置 | P 用的 a4w4 aux-sort 内核族把量化融在 GEMM1，无预量化入口 |
| 并发 c800 / c832 | 低于 c768 | b3/b4/b5 均如此（P 饱和、前缀缓存被挤） |
