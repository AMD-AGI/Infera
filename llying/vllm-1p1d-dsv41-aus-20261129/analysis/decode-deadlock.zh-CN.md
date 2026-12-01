# decode DP2 死锁（HIP 分段图执行器）分析（12-01）

结论先行：
- **三次死锁（d02 / d05 / d06）现场一致**：两 rank 回放的是**同一个 FULL 图描述符**（填充一致，无集合通信序列分歧）；一个 rank 卡在 `hipGraphLaunch`（经 rocprofiler-sdk 的 `graph_launch` 包装 → libamdhip64 `GraphExecSegmented::Run` 内 `sched_yield` 自旋），或图已提交但 GPU 永不完成；另一个 rank 已进入下一步，卡在 CPU 侧 `sync_cudagraph_and_dp_padding`（gloo all-reduce）。
- **触发条件**：torch 2.13+rocm10 在 `libtorch_cpu.so` 导出 `rocprofiler_configure`，所以每个 vLLM 进程在 HSA 初始化时都会注册 rocprofiler-sdk 工具（Kineto）。镜像又设了 `ROCPROFILER_QUEUE_INTERPOSITION=0`，于是**每个 HW 队列都是 ROCr InterceptQueue**，即使从未开始 profile 也是如此（decode.log 里有 `[queue-intercept] ... falling back to system-memory ring`）。分段执行器复用池化信号；InterceptQueue/rocprofiler 在主机侧补做完成信号（晚到的递减）。两者叠加会让分段图的启动等不到信号，这是已知问题，见 rocm-systems PR #15544、issue #16486，后者的运行时提交与我们的 25e14349 相同。
- **最小复现（n04-29 空闲卡）**：2 rank 微基准（多流图 + RCCL，CPU 每步 gloo 同步，一侧随机晚到）。在镜像默认环境下 **2/2 次挂住**（约 4.5k 步、约 10k 步），挂住时的形态与线上完全一致：一 rank 停在 `g.replay()`，另一 rank 停在 gloo all_reduce。`ROCPROFILER_REGISTER_ENABLED=0` 时 0 次挂住（两次各 600 s，共约 8 万步）。经典执行器同样 0 次（3.7 万步）。
- **建议修复（只改环境变量）**：decode 加 `ROCPROFILER_REGISTER_ENABLED=0`，保留分段执行器（不付经典执行器每步约 4.3 ms 的代价）。arm 是 `w/arms/c20-dfix.sh`（c17 + 该变量）。代价是 decode 的 torch profiler 没有 GPU kernel 轨迹。

## 1. 三次死锁的现场

数据来源：`w/logs/<run>/ax-try1/hang-dumps-decode/pyspy-{first,second}-*.txt`（两次快照间隔 60 s，内容相同，说明完全静止）、`gpu-*.txt`、`steplog-d/steps-r*.csv`（`VPD_STEPLOG_BEGIN=1`，B 行 = 进入 execute_model）。hang_watch2 没有 rocgdb 输出，所以拿不到 GPU 侧正在执行哪个 kernel / 哪个队列。

| 轮 | 预热时刻 | 卡在图里的 rank | 状态 | 对端 rank | 两侧描述符 |
|---|---|---|---|---|---|
| d02（c14） | 18 min，`execute_dummy_batch` 超时 | DP0（pid 541） | **dummy** 步，`run_fullgraph → CUDAGraph.replay → rocprofiler graph_launch → libamdhip64（GraphExecSegmented::Run，偏移约 0x1aadf7）→ sched_yield` 自旋 | DP1：上一步（同一 dummy 步）`hipGraphLaunch` 用了 **102.8 ms** 才返回，然后进入下一步 dummy，卡在 `sync_cudagraph_and_dp_padding`（gloo recv） | FULL, 6 tok, 1 req（两侧相同） |
| d05（c15） | 39 min，`sample_tokens` 超时 | DP1（pid 531） | **真实**步（2 个刚从 P 接过 KV 的新请求，12 tok）的图 `replay` **已返回**。主线程空闲，等下一个 RPC；`WorkerAsyncOutputCopy` 在 `synchronizeEvent` 上自旋，即这一步的 GPU 工作永不完成。EngineCore DP1 在 `step_with_batch_queue → _wait_for_output` | DP0：同一步是 dummy（填充到 FULL 12，4.6 ms 正常返回），随后进入真实步（24 tok），卡在 gloo 同步 | FULL, 12 tok, 2 req（相同） |
| d06（c17） | 35 min（日志记 41 min），`execute_dummy_batch` 超时 | DP1（pid 545） | **dummy** 步，栈与 d02 相同（rocprofiler graph_launch → GraphExecSegmented → sched_yield） | DP0：同一 dummy 步的 `hipGraphLaunch` 用了 **104 ms** 才返回，然后在下一步 dummy 卡在 gloo 同步 | FULL, 5 tok, 1 req（相同） |

共同点：
- 都是 FULL 图回放，两侧 `desc_toks / desc_reqs` 一致，所以**不是** dummy 与真实步走了不同的图或填充不一致。两侧走的是同一个捕获图，图内集合通信序列（AG → experts → RS / fp8_combine_g send/recv）相同。crusoe 的 `coll_trace` 也证明过计数一致。
- 都是"一侧 GPU 工作没被提交或没完成，另一侧 CPU 已经推进到下一步的 CPU 同步"。卡住的一侧要么在启动时等一个永远不来的信号（d02 / d06，CPU 侧变体），要么启动已返回但某段永远不被放行（d05，GPU 侧变体）。
- d02 / d06 的前一步，对端的 `hipGraphLaunch` 阻塞了约 100 ms 才恢复，紧接着本端永久卡住。
- rocm-smi：每次 8 卡里 4 张在用的卡都约 92–100% busy，两张 decode 卡都显示忙。和 crusoe 记录的"卡住一侧 GPU 0%"不同；因为没有 rocgdb，无法区分 RCCL 自旋和 CP 等待 barrier。

## 2. 触发因素排查

### 2.1 排除的
- **padding / 图尺寸不一致**：三次两侧描述符相同。DP 的 `sync_cudagraph_and_dp_padding` 每步都做 CPU all-reduce，dummy 步按对端的 token 数填充到同一个图。
- **我们的 in-graph send/recv（`instr/fp8_combine_g.py`）**：是否走 FP8 交换由 `sum(sizes) >= 1024` 决定，`sizes` 来自 dp_metadata，两侧取值相同。send/recv 的有无由 `sizes[p]` / `sizes[r]` 对称决定，组内顺序固定（先 send 后 recv，在 group_start/end 内）。三次死锁的图是 5 / 6 / 12 tok（×2 < 1024），**根本没走 fp8_combine_g**，用的是原生 RS。d_fp8_dispatch 的判断条件也对称。另外，crusoe 在这些补丁出现前就有同样的死锁（约 1/4–1/5）。
- **aux stream（AUX_PRIO / shared experts）**：shared expert 支路里没有集合通信。另外在 InterceptQueue 下 HIP 的队列优先级会被丢掉（日志原文 "priority and CU-mask from the descriptor are not preserved"），所以 AUX_PRIO 在 decode 实际不生效，也就不可能是诱因。crusoe 在 AUX_PRIO 之前同样死锁。
- **"纯 HIP 分段执行器缺陷"（crusoe 结论）**：只对了一半。见 2.2 和第 3 节：同一个执行器在去掉 rocprofiler 拦截后不再挂。

### 2.2 证据链：分段执行器 × rocprofiler-sdk 队列拦截
1. 线上卡住的启动栈中，`hipGraphLaunch` 由 `librocprofiler-sdk.so.1` 的 `rocprofiler::hip::graph::graph_launch` 包装，说明工具已注册并在跟踪图分发，而此时从未 `/start_profile`（`ax-try1/trace-d` 为空，PROFILE_AT=3300 未到）。
2. 镜像里 `torch 2.13.0+rocm10.0.0` 的 `libtorch_cpu.so` 导出 `rocprofiler_configure`。镜像 ENV 有 `ROCPROFILER_QUEUE_INTERPOSITION=0`（vLLM Dockerfile.rocm_base 的设定，走旧的 `hsa_amd_queue_intercept_create` 路径）。单卡探针（`analysis/dlk/probe.py`）验证：默认环境下一 import torch 并初始化 GPU，就打出 `[queue-intercept] ... profiling requires system-memory InterceptQueue`，decode.log / prefill.log 也有同样的行。设 `ROCPROFILER_REGISTER_ENABLED=0` 后这一行消失。设 `ROCPROFILER_QUEUE_INTERPOSITION=1` 后也消失（改走 inline interposition）。
3. 上游已知问题：rocprofiler 的拦截在提交时给完成信号 +1，由 completion-monitor 线程记录后再 −1。这个晚到的递减会破坏被复用的信号，**图启动挂住**（rocm-systems PR #15544：profiler 附着时要等同流叶子）。同一运行时提交 25e14349 的分段路径会把 device-resident ordering-edge 信号塞进段末 dispatch 的完成信号，profiler 拦截对它做主机 RMW 直接 abort（issue #16486，那里是开着 profile 时）。我们这个版本没开 profile 时不 abort，但拦截队列一直在，形态是丢一次推进。
4. 稳态里的"近似死锁"：分段执行器下，dummy 一侧的 `hipGraphLaunch` 每轮有 **约 800 次 90–130 ms 的阻塞**（b07 r1：789，b08 r1：869，d04 r1：740）。经典执行器只有 3–25 次（b04 / b05 / d01）。99% 发生在对端正做真实步时，即启动在等自己 GPU 的进度，而 GPU 在 RCCL 里等对端。b07 里还有 6 次两侧同时阻塞约 97 ms 后一起恢复，和 d02 / d06 死锁前一步的形态一样。线上死锁就是这条等待路径上的信号没回来。
5. 微基准复现（第 3 节）：默认环境 2/2 挂；去掉 rocprofiler 注册 0/2；经典执行器 0/1。默认环境下单次启动最长 820–920 ms，去掉注册后最长 50–60 ms，说明拦截让等待路径上的信号晚到甚至丢失。

### 2.3 为什么是 AgentX 预热段
预热段 `max_tokens=1`：大量请求只在 decode 做一步，两 rank 负载极不均，一侧长期跑 dummy（同一个小 FULL 图每 3–5 ms 回放一次），另一侧跑真实步。于是分段执行器"启动时等 GPU 进度"的路径每轮被走上千次。正式段两侧都满载、步长相近，这条路径少得多。crusoe 用合成请求没复现，原因同样是这条路径走得不够多。新补丁让 decode 步更短，dummy 回放更密，这可能是 AUS 上频率偏高（3/7）的原因；样本太少，不下结论。

## 3. 复现与对照（n04-29，GPU 2,3 / 6,7，容器 lyl-dlk-*）

脚本 `analysis/dlk/repro.py` + `run.sh`。设置：24 层，每层主流 AG → GEMM → 4×silu → send/recv 对 → RS，aux 流 GEMM fork/join；捕获成一个图。每步先过 gloo all-reduce（模拟 DP padding 同步），晚到的一侧在图前插 1–40 个 8k³ GEMM（模拟对端长真实步），`P_LATE=0.8`；单步超过 60 s 判为挂住。

| 运行 | 环境 | 结果 | 启动 >5 ms 次数 / 最长启动 |
|---|---|---|---|
| a-def | 镜像默认（分段 + InterceptQueue） | **挂**，约 4.5k 步：一 rank 停在 `g.replay()`，另一 rank 停在 gloo `all_reduce` | 约 60 / 855 ms |
| b-def | 同上 | **挂**，约 10.3k 步，形态同上 | 约 150 / 920 ms |
| a-noreg | `ROCPROFILER_REGISTER_ENABLED=0` | 600 s，39,112 步，不挂 | 16,008 / 60 ms |
| c-noreg | 同上（重复） | 约 20k 步时作业 37103 被 Slurm 抢占（03:58:39），此前不挂 | 约 8.2k / **308 ms（1 次）** |
| c-qi1 | `ROCPROFILER_QUEUE_INTERPOSITION=1` | 同上，约 20k 步被抢占，此前不挂 | 约 8.2k / 56 ms |
| b-classic | `DEBUG_HIP_GRAPH_CLASSIC_PATH=1` | 600 s，36,990 步，不挂 | 经典每次启动约 5 ms CPU / 131 ms |

单卡启动开销（`probe.py`，40 段 fork/join、约 500 节点）：分段默认 2.2 ms，分段 noreg 2.5 ms，经典 5.0 ms，interposition=1 2.5 ms。分段与经典之间的差距和线上每步约 4.3 ms 一致；noreg 相对默认没有实质差别（单次测量，±0.3 ms 量级）。

## 4. 修复候选（按代价排序）

库中与图 / 信号相关的环境变量（libamdhip64.so.7.16.26361-25e14349f2，strings）：`DEBUG_HIP_GRAPH_CLASSIC_PATH`、`DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING`（0=混合，1=轮转，2=DFS，只是分配模式）、`DEBUG_HIP_GRAPH_MIN_OVERLAP`（默认 2，过低重叠时折叠为单流）、`DEBUG_HIP_FORCE_GRAPH_QUEUES`（默认 4）、`DEBUG_HIP_GRAPH_BATCH_SIZE`、`DEBUG_HIP_GRAPH_DOT_PRINT`、`DEBUG_HIP_DYNAMIC_QUEUES`、`DEBUG_HIP_IGNORE_STREAM_PRIORITY`、`DEBUG_CLR_DISABLE_ORDERING_EDGE`、`ROC_EDGE_SIGNAL_POOL_SIZE`、`ROC_SIGNAL_POOL_SIZE`、`ROC_AQL_QUEUE_SIZE`、`ROC_ACTIVE_WAIT_TIMEOUT`、`ROC_CPU_WAIT_FOR_SIGNAL`、`HSA_KERNARG_POOL_SIZE`、`DEBUG_HIP_BLOCK_SYNC`。rocprofiler 一侧：`ROCPROFILER_QUEUE_INTERPOSITION`、`ROCPROFILER_REGISTER_ENABLED`（rocprofiler-register）、`ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS`。

1. **（推荐）decode 加 `ROCPROFILER_REGISTER_ENABLED=0`**：不注册任何工具，没有 InterceptQueue，分段执行器保留。微基准 0 挂、启动开销不变。代价：decode 腿的 torch profiler 没有 GPU kernel 轨迹，要看 decode kernel 就用 c18（经典）或临时去掉该变量。副作用：HW 队列不再被拦截，流优先级可能真正生效（取决于 `DEBUG_HIP_IGNORE_STREAM_PRIORITY` 默认值），AUX_PRIO 可能开始起作用，所以要看 decode 步拟合有没有变化。
2. `ROCPROFILER_QUEUE_INTERPOSITION=1`：改走 inline interposition，profiler 仍可用。但上游有 WAIT→WARMUP 卡住（rocm-systems #11623），镜像刻意设成 0，可能是版本缺修复。只在 1 不可接受时考虑，微基准结果见补记。
3. `DEBUG_CLR_DISABLE_ORDERING_EDGE=1`：只撤掉 device-resident ordering edge，拦截仍在。#15544 的晚到递减机制和它无关，预计不够；未测。
4. `DEBUG_HIP_GRAPH_MIN_OVERLAP` 调大或 `DEBUG_HIP_FORCE_GRAPH_QUEUES=1`（折叠为单流段）：减少跨队列信号，但拦截与信号复用仍在；未测，不推荐作为主修复。
5. vLLM 侧（dummy 步走 eager、在 dummy 图启动前先同步上一步）：能绕开"启动时等 GPU"的路径，但 eager dummy 要多付 CPU，同步会把对端的长步变成本端 CPU 阻塞（现在其实已经如此）。只在 1 无效时做。
6. 我们的补丁（fp8_combine_g 移出捕获、关 aux 流）：证据不支持（2.1），不建议。

另外：prefill 腿同样有 InterceptQueue。它不用 CUDA 图（c11 起 P 为 eager），不受这个死锁影响。但 vLLM #56521 指出 `ROCPROFILER_QUEUE_INTERPOSITION=0` 的 InterceptQueue 有 256 项暂存缓冲区堆溢出，可能就是 crusoe 经典执行器下 1/12 的堆损坏崩溃。是否给 P 也加 `ROCPROFILER_REGISTER_ENABLED=0`，单独做 A/B。

## 5. 验证方法

- arm：`w/arms/c20-dfix.sh` = c17 + `D_ENV_X+=(ROCPROFILER_REGISTER_ENABLED=0)`。
- 跑法：与 c17 相同（GATE=1 先过门禁）。建议 `PROFILE_AT=0`，因为 decode 已经拿不到 GPU 轨迹，也避免 profiler 在无工具时的未知行为。smoke 后检查 decode.log **没有** `[queue-intercept]` 行，作为生效判据。
- 判据：
  - 死锁：c14/c17 系分段执行器 3/7 轮死锁，每轮约 1–1.5 h 预热 + 正式。c20 连续 6 轮 0 次时，按 p≈0.4 估算偶然概率约 5%。若 3 轮内仍有 1 次，结论无效，转候选 2 / 5。
  - 近似死锁计数（更快的判据，单轮即可看）：steplog-d 中 dummy 且 90–130 ms 的步，c17 每轮 r1 约 750–870。若机制判断正确，c20 应明显下降，因为拦截不再拖慢等待路径上的信号。这条不依赖死锁本身是否发生，第一轮就能给出方向。
  - 性能：decode 拟合与 d04（19.6 + 0.258 ms×请求）对比，端到端与 d04 / d06 对比（同节点）。
- 死锁若再发生：把 `hang_watch2.sh` 换成 `hang_watch3.sh`（多一份 rocgdb `info queues/dispatches`）。我不改现有流水线文件，需要时在新流水线副本里改调用。

## 补记：统计强度与保留意见
- 默认环境：2 次运行分别在约 4.5k、10.3k 步挂住，平均约 7.4k 步一次。noreg 累计约 5.9 万步 0 次；按默认速率期望约 8 次，偶然为 0 的概率约 3e-4。interposition=1 只跑了约 2 万步（期望约 2.7 次，P(0)≈0.07），只算提示。经典执行器 3.7 万步 0 次。
- c-noreg 出现过 1 次 308 ms 的启动（a-noreg 最长 60 ms）。说明去掉拦截后分段执行器的等待路径仍可能偶尔变慢，不能排除分段执行器自身还有更低频的问题。所以 c20 必须在真实 AgentX 上按第 5 节验证，微基准不能替代。
- 微基准的图比 decode 小得多（约 500 节点、48 个集合通信 / 步，decode 约 43 层）。复现的是机制，频率不可直接换算。
- 12-01 03:58:39 作业 37103 被 Slurm 抢占（与此前 11-30 18:57 相同），c-noreg / c-qi1 被中断，同节点的基准作业也一并停止，不是本测试导致。复现脚本与日志：`analysis/dlk/`（`repro.py`、`run.sh`、`probe.py`、`log-*.txt`、`out-*.txt`）。
