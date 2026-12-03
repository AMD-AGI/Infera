# P 满步（16,384 token/rank）关键路径分解与每 token 节省候选（DSV4.1-Flash 1P1D，MI355X，2026-12-03，只读分析）

数据：
- k92 P kernel trace：`w/logs/cr-A-025-k92-pprof-diag-1202T1333/trace-p/*.json.gz`。任务里写的 `1203T1333` 目录不存在，实际是 `1202T1333`。配置为 c30（没有 k01/k02），rocprofiler 开着。
- k11 c960 逐步记录：`w/logs/cr-A-150-k11-c960-formal-1203T0941/steplog-p/*.csv`。
- AUS 负载下的 P trace 汇总：`raw/d05-*/analysis/trace-trace-p-*`。

工具：新写的 `scripts/p_step_breakdown.py`，流式解析，内存 < 1 GB。用法：`python3 -I scripts/p_step_breakdown.py TRACE --steps 1,2,3`。

## 0. 结论

- **P 满步的关键路径**（trace 中 3 个热的 16k 步，两 rank 平均，跨度 218.3 ms）：

  | 部分 | ms/步 | 占比 |
  |---|---|---|
  | MoE GEMM | 67 | 31% |
  | 稠密 GEMM | 41 | 19% |
  | MoE 段内主队列空等 | ≈30 | 14% |
  | sparse MLA | 19 | 9% |
  | mHC | 18 | 8% |

  MoE 段内主队列空等：主队列等 RCCL、等被堵住的共享专家、等 quant，合计约 30 ms。
- **最大且最便宜的浪费在 MoE 层的"头"和"尾"。** 20 个满 token MoE 层，每层主队列有两段空等：
  - 头：路由 top-k → 第一个 gemm1，**1.02–1.12 ms**；
  - 尾：最后一个 gemm2 → 残差加，**0.64–0.68 ms**。

  合计约 34 ms/步。头里约 0.44 ms 是**共享专家**：它和 `p_moe_chunk2` 的 comm 流落在**同一个硬件队列（trace 的 queue 2）**，排在第一段 dispatch（quant + AG1）前面，把 AG1 推迟了。
- **排序后的候选**（都不需要重建镜像，前 3 个是 Python 模块改动）：

  | # | 项 | 预期 ms / 16k 步 | 工作量 |
  |---|---|---|---|
  | 1 | 共享专家挪进 MoE 头 / 尾的空等窗口：gate_up 放在 AG1 期间，down 放在 RS3 期间，都在主流上 | **−5…−9**（−2…−4%） | 改 `p_moe_chunk2` + `SharedExperts`，约 1 天 |
  | 2 | 下一段的 MoE sort 提前到 comm 流（AG 之后） | −3…−4 | 中：要把 aiter `fused_moe` 拆成"排序 + 2stages" |
  | 3 | 分段不等长：首、尾段小，中段大，每段仍落在 16384 桶 | −3…−4 | 小：`p_moe_chunk2` 的 bounds |
  | 4 | hidden 的 AG1 提到路由之前（与路由 GEMM / top-k 重叠） | −2…−4 | 中高，与 #1 有交集 |
  | 5 | P 路由 top-k 也走 Triton `dsv4_topk`（`d_topk_single`，只改 env） | −1…−2 | 只改配置 → `arms/k25-k23-ptopk1.sh` |

  1+2+3 合计约 −10…−16 ms（P 满步 −4…−7%）。
- **只改配置的项里没有大收益。**
  - `MOE_CHUNKS=4`：每段 8192 token，落进 bm64 的调表行，按 11.4k 步里实测的 bm64 每 token 代价，MoE GEMM 约 +10%（+6–7 ms），大于头 / 尾省下的约 4 ms。
  - `MOE_CHUNKS=2`：AG1 和 RS 都翻倍，更差。
  - comm 流改普通优先级：有可能和主流落到同一个队列，AUS 微基准里每层慢 1.9 ms。
  - 所以只写了 #5 的 arm，收益小。

## 1. 16,384 token 满步分解（k92 trace，c30，全新 prompt）

口径：
- 每个基本时间段只算一次。主队列（queue 6）有 kernel 时，记到该 kernel 的类别。
- 主队列空闲而其它队列在算时，记为"[主队列空]"那一列。
- 只有 RCCL 在跑时，记为"通信暴露"。什么都没有时，记为"GPU 空闲"。
- 所以各行相加等于步长。"kernel 和"是原始 kernel 时间之和，包含被重叠掉的部分。
- 数字为 rank0 / rank1 的平均。

| 类别 | kernel 和 ms | 关键路径 ms | 占比 | 说明 |
|---|---|---|---|---|
| 稠密 GEMM（mxfp8 FlyDSL / bmm） | 40.8 | 40.8 | 18.7% | 只在 20 个满 token 层上大。每步：wq_b `mxpsh_128x256` 13.8、wo_a `bmm_a8w8` 10.4、wo_b `k8192` 9.7、Engram `k6144` 3.8（每个 Engram 层 1.9 ms）、wq_a/wkv `k5120` 2.7 |
| MoE GEMM2（a4w4 bm128 atomic） | 36.0 | 36.0 | 16.5% | 60 次/步（20 层 × 3 段），约 0.6 ms/次 |
| MoE GEMM1（a4w4 bm128） | 30.9 | 30.9 | 14.1% | 60 次/步，约 0.52–0.6 ms/次 |
| **MoE 通信暴露（AG / FP8 send-recv）** | 60.8 | **19.7** | **9.0%** | 每层 3 次 AG + 3 次 combine，68% 已被藏住。暴露的部分是 AG1（约 0.31 ms）、RS3（约 0.57 ms），以及第 0 层吸收的 DP 偏斜（rank0 第一个 AG 2.5 ms） |
| sparse MLA | 19.1 | 19.1 | 8.7% | 全新 prompt。上下文越长越多（见 §1.2） |
| mHC（mega_mhc / hc_prenorm / mhc_pre / post） | 18.1 | 18.1 | 8.3% | 满层每层 2 次 mega_mhc，约 0.4 ms/次 |
| GPU 空闲 | 10.3 | 10.3 | 4.7% | 几乎都在步开头约 11 ms 的元数据准备里（CPU 侧 gloo DP 同步 2.6 ms 等）。smoke 请求是串行到达的，所以没有被 async scheduling 盖住；生产上大概率被上一步盖住（见 §1.3） |
| **共享专家（aux 队列）暴露** | 13.4 | **8.9** | **4.0%** | 每层约 0.66 ms，其中约 0.44 ms 落在主队列空等里 |
| attention 前处理（FullCache：qnorm / RoPE / KV 插入） | 7.6 | 7.6 | 3.5% | k02 已去掉其中 Q 那一遍（生产已开） |
| MoE sort（opus sorting + mxfp4 sort） | 6.9 | 6.9 | 3.1% | 每段约 0.09–0.19 ms，在主队列上、夹在 GEMM 之间 |
| MoE 路由（gate GEMM Cijk + topkGatingSoftplusSqrt） | 5.1 | 5.1 | 2.3% | top-k 每个满层 0.108 ms |
| 其它小 kernel（元数据 / 逐元素 / Triton） | 5.7 | 5.7 | 2.6% | rank1 比 rank0 多约 4 ms |
| 激活量化 mxfp8（`_kernel`） | 2.2 | 2.2 | 1.0% | |
| indexer | 1.9 | 1.9 | 0.9% | 全新 prompt。上下文越长越多 |
| MoE 残差加（bf16 add） | 1.7 | 1.7 | 0.8% | |
| FP8 combine 的 quant / dequant-add 暴露 | 4.9 | 0.9 | 0.4% | |
| MXFP4 dispatch quant 暴露 | 2.9 | 0.8 | 0.3% | |
| Engram 后处理 / 哈希 | 0.8 | 0.8 | 0.4% | |
| Engram 查表 | 7.0 / 11.9 | 0.25 | 0.1% | 健康节点上几乎全部藏在侧队列 4 上 |
| compressor / SWA、norm、bf16 小 GEMM | 0.8 | 0.8 | 0.4% | |
| sampler / lm_head | ≈0 | ≈0 | 0% | P 每个请求只出 1 个 token，没有可见的采样 kernel |
| **合计（步跨度）** | | **218.3** | 100% | |

结构说明：
- 日志 `model.py:744`："Decoder SWA bounded replay"。第 20 层只为所有 token 写 KV；第 20 层其余部分和第 21–39 层只跑每个请求最后 128 个 token。
- 所以一步里只有 **20 个满 token 层**（每层的 MoE 分 3 段）。剩下 20 个"replay 层"的 MoE 每层只占约 0.07 ms，不走分段，它们的 AG/RS 各约 0.01 ms。
- 以前文档里"43 层 × …"的估算偏大约一倍。p-fp4-passthrough、p-smla-rope 的"每层省 X ms × 43"应改为 × 20。

### 1.1 一个满 token MoE 层的时间线（rank0，第 1 层，相对步开始，ms）

```
34.49  main: Cijk 路由 gate GEMM 0.11 → 34.60 topk 0.10
34.49  q2  : [共享专家] mxfp8 quant 0.08 → gate_up k5120 0.38 → silu 0.04 → down k2304 0.17   (到 35.15)
35.16  q2  : dispatch quant 0.03 → AG1 0.31 → quant → AG2 0.32 → quant → AG3 0.60      ← AG1 被共享专家推迟约 0.45 ms
35.52  main: sort(chunk1) 0.19 → gemm1 0.67 → gemm2 0.65 → sort → gemm1 0.60 → gemm2 0.63 → sort → gemm1 0.59 → gemm2 0.62
37.09  q2  : RS1 0.57 → dequant_add ; RS2 0.57 ; RS3 0.55 (39.67–40.22) → dequant_add
40.27  main: 残差加                                                                ← 尾：主队列空等约 0.64 ms
```

- 头（top-k 结束 → gemm1 开始）：约 1.0 ms = 共享专家剩下的约 0.44 + quant 0.03 + AG1 0.31 + sort 0.19。
- 尾（gemm2 结束 → 残差加）：约 0.64 ms = RS3 + dequant_add。
- comm 队列在 AG3 和 RS1 之间、以及 RS 之间，还各有 0.5–0.7 ms 空闲。

### 1.2 按到生产步长

steplog-p，k11 c960，满步（toks = 16384）：
- 拟合：dt = **226.7 + 72.6 ms/Mtok × ctx_sum**（rank1 为 227.8 + 73.6）。
- ctx 0–0.25M 时均值 234 ms，0.5–0.75M 时 268 ms。非满步（平均 5.5k token）也要约 190 ms（DP 锁步）。

把 trace 套到生产：
- 生产的截距（约 227 ms）比 trace 的 218 ms 多约 9–13 ms，而且生产还开了 k02（Q 那一遍约 −3–5 ms）。
- 0.5 Mtok 时多出的约 36 ms 基本都来自随上下文增长的 attention：
  - indexer 的 `pa_mqa_logits` 要扫全部压缩 KV；
  - sparse MLA 的 gather 也随上下文变多。
- 参照 AUS d05 负载 trace 的汇总：indexer 约 12 ms/步，sparse MLA 约 22 ms/步。
- 所以 0.5 Mtok 时的步（约 263 ms）≈ 本表 + attention 约 35 ms。MoE、稠密、mHC 这几项与上下文无关，下面候选省下的 ms 在任何上下文下都成立。

### 1.3 可信度

- **硬件队列。** ROCm trace 的 `stream` 是硬件队列号，这次只有 2/4/6/8 四个。
  - aux 流（`aux_prio`，高优先级）和 `p_moe_chunk2` 的 comm 流（高优先级）同在 queue 2。
  - ROCclr 在**建流时**从各优先级的队列池里分配硬件队列（每个池最多 `GPU_MAX_HW_QUEUES` 个，满了就复用引用数最少的那个）。rocprofiler 的 intercept 队列只改 HSA 队列的优先级，不改这个分配。
  - 所以推断生产（`ROCPROFILER_REGISTER_ENABLED=0`）里两者同样共用一个队列。这一点**没有直接证据**。
  - 旁证：生产截距比 trace 还长约 9–13 ms，说明 trace 里的这些空等在生产里没有消失。
- **profiler 本身也有影响。** 开着 profiler 时队列的硬件优先级没有被保留（c22 的说明），生产上 comm 流可能有真正的高优先级，RCCL 和 GEMM 的争用会略有不同。
- **样本小。** 每个 rank 只有 3 个热步，两 rank 的数字相差 < 3%。

## 2. 候选（按 收益 × 把握 ÷ 代价 排序）

没有重复已做或已排除的项：DBO、EP2+MegaMoE、RCCL channel、gemm2 变体、P 32k、P cudagraph、Engram 预取、k01、k02、PP2。

### #1 共享专家挪进 MoE 头 / 尾的空等窗口（只改 Python）

- **机制。**
  - 现在 `moe_runner.py:979-983`（快照 9c1d45c2）在 routed dispatch 之前，把共享专家整段排到 aux 流上（`shared_experts.py:142-161 maybe_forward_async`）。
  - aux 流和 `p_moe_chunk2` 的 comm 流共用一个硬件队列，所以 AG1 要等共享专家跑完。
  - 改法：
    1. 给 `SharedExperts.maybe_forward_async` 打补丁：分段条件成立时（与 `_plan` 判断相同）只登记输入，返回 True。
    2. 在 `p_moe_chunk2._chunked` 里：
       - 发完 K 个 prepare 以后，在**主流**上跑共享专家的 gate_up（含 mxfp8 quant），正好落在 AG1 的约 0.35 ms 里；
       - 发完最后一段的 finalize 以后、`comp.wait_event(done)` 之前，在主流上跑 silu + down，正好落在 RS3 的约 0.57 ms 里；
       - 最后在主流上 record `_output_ready_event`，让 runner 的 `wait()` 立即满足。
  - 备选：整段共享专家放到 comm 流上，排在 AG3 之后（comm 队列在那里有 0.5 ms 以上的空闲）。这样头能省 0.44 ms，但共享专家会和第 1、2 段的 GEMM 争 CU（GEMM 对 GEMM 基本是零和），净收益不确定，所以优先用主流拆分方案。
- **证据。**
  - 20 层头空等均值 1.02–1.12 ms，尾空等 0.64–0.68 ms。
  - 共享专家在 top-k 结束后还要跑约 0.44 ms，AG1 紧接着它开始（queue 2 上前后衔接，间隔 < 15 µs）。
  - 共享专家：gate_up 0.38 + quant 0.08 + silu 0.04 + down 0.17 ms。
- **预期。**
  - 头：1.0 → 约 0.65 ms。gate_up 和 AG1 并行时会因为 RCCL 抢 CU 慢 35–45%（dbo-feasibility 的微基准），按此打折。
  - 尾：down 藏在 RS3 里，基本不变。
  - 每层 −0.25…−0.45 ms × 20 = **−5…−9 ms / 16k 步（−2…−4%）**。
  - 如果实际上生产里 aux 和 comm 不在同一队列，收益就只剩"尾里那 0.2 ms"一块，约 −2…−4 ms。
- **工作量**：约 1 天。复用 `scripts/moe_chunk_test.py` 的 aux 替身做微基准，再做引擎同节点 A/B（看 steplog-p 拟合的截距）。
- **风险**：低到中。DBO 槽位、`enable_dbo` 不受影响（DBO 关着）；`_plan` 不成立的步（< 4096 token，以及 replay 层）保持原路径。
- **数值**：逐位一致。kernel 相同、输入相同，共享输出仍在原来的位置相加。

### #2 下一段的 MoE sort 提前到 comm 流（只改 Python）

- **机制。** 每段的 opus sorting（clear + P0 + P1 + P23）和 mxfp4 scale sort 现在都在主流上、紧挨着本段的 gemm1，每层约 0.37 ms。第 2、3 段的排序只依赖本段 AG 收齐的 topk id 和 scale，可以在 comm 流上紧跟 AG_k 执行，藏在上一段的 GEMM 下面。
- **改法。** 在 `p_moe_chunk2` 里对 aiter `fused_moe` 拆分调用：comm 流上先调 `moe_sorting` 和 scale sort，主流上再调 `fused_moe_2stages`，把排好的缓冲传进去。具体要按 aiter 0.1.29 的 `aiter/fused_moe.py` 核对拆分点，以及 `_make_mxfp4_metadata` 的 prequant 分支。
- **预期**：第 2、3 段每层约 0.18 ms → **−3…−4 ms/步**。第 1 段的排序在头的关键路径上，放哪条流都一样。
- **工作量**：中（2–3 天，主要是 aiter 内部接口）。
- **风险**：中（aiter 内部 API）。
- **数值**：逐位一致。

### #3 分段不等长（只改 Python）

- **机制。**
  - 头里的 AG1 和尾里的 RS3 与段长成正比：AG 约 48 GB/s、FP8 combine 约 49 GB/s，在这个尺寸上基本是带宽受限、近似线性。
  - 中段的 AG2 / RS2 有 0.5–0.7 ms 的 comm 空闲可以吸收。
  - 改为合计 token 的 27% / 46% / 27%（16k+16k 时为 8.7k / 15.4k / 8.7k）。每段都在 (8192, 16384] 之间，仍然落在 `get_padded_M` 的 16384 桶，用的还是同一套 bm128 tuned kernel。
  - 均匀路由下每个专家的 tile 数仍是 2+2+2，GEMM 工作量不变。
- **预期**：AG1 0.31 → 0.25，RS3 0.57 → 0.46，每层约 −0.17 ms → **−3…−4 ms/步**。与 #1 叠加时，尾窗口变短，但 down（约 0.2 ms）仍然放得下。
- **工作量**：小。给 `_chunked` 的 `bounds` 加 `VPD_P_MOE_CHUNK_SPLIT`，所有 rank 由同一份 dp_metadata 推出，保证集合通信匹配。
- **风险**：低。
- **数值**：每段仍是同一 kernel；gemm2 原本就用 atomics，跑两次本来也有约 1e-3 的差。

### #4 hidden 的 AG1 提到路由之前

- **机制。** 现在每段的 prepare 把 hidden、topk ids 和 weights 一起发，所以 AG1 必须等路由（gate GEMM 0.11 + top-k 0.10 ms）。可以把第 1 段 hidden 的 MXFP4 quant + AG 提前到 mHC pre-FFN 之后，与路由重叠；topk 另发一个小 AG（约 0.02 ms）。
- **预期**：每层约 −0.15…−0.2 ms → **−2…−4 ms**。与 #1 重叠：#1 做完以后，头里剩下的主要就是 AG1 和 sort。
- **工作量**：中高。要改 runner 的调用顺序（`moe_runner.py:985-1001` 的 gate → `_maybe_dispatch` → apply）和 `p_fp4_passthrough` 的打包方式。
- **风险**：中。
- 建议在 #1、#3 之后再看值不值得做。

### #5 P 路由 top-k 走 Triton `dsv4_topk`（只改 env，已写 arm）

- **机制。** 与 D 侧的 k07 相同（vllm#65742，`instr/d_topk_single.py`）。模块已经在两条 leg 上挂载，只是 env 开关 `VPD_D_TOPK1` 只开在 D 上。
- **证据**：HIP `topkGatingSoftplusSqrt<6,384>` 在 16k 行上 0.108 ms/次，每步 40 次，共约 2.3 ms。
- **预期**：**−1…−2 ms/步（0.5–0.8%）**。Triton kernel 是每行一个 1-warp 的 program，只在 ≤ 4096 行上计过时，16k 行的速度要实测。
- **数值**：非逐位一致，只在 2 ulp 的近似并列上不同，需要 GATE=1。
- arm：`w/arms/k25-k23-ptopk1.sh`。判据是 steplog-p 满步拟合截距对比 k23，端到端分不出这么小的差。

### 看过但不推荐

- **`MOE_CHUNKS=4`。**
  - 每段合计 8192 token → `get_padded_M` = 8192 → `dsv41_fp4_tuned_fmoe.csv` 的 bm64 行。
  - 同一 trace 的 11.4k 步里（每段约 7.6k）：gemm1 bm64 约 61.7 ns/token，bm128 约 47；gemm2 51 对 54.6。两者合计每 token +10%，约 +6–7 ms。
  - 头 / 尾省下的约 4 ms 抵不过。`MOE_CHUNKS=2` 则 AG1 和 RS 翻倍，更差。
- **分段本身的 GEMM 代价。** K=3 时每个专家多出约 0.5 个 tile/段的填充：gemm1 3 × 0.55–0.6 ms，对比 a07 不分段时 32k 的 1.19 ms，每层约 +0.7 ms，约 14 ms/步。这是重叠换来的成本，在 AG/RS 方案下没有便宜的办法消掉，记账用。
- **mHC 18 ms（8%）、稠密 GEMM 41 ms。** mega_mhc 在 16k 行上约 0.4 ms/次，约为带宽下限的 3 倍；稠密 mxfp8 GEMM 效率约 65%。都需要写 kernel，不便宜。vllm#69017 的 FlyDSL mHC 只针对 ≤ 1024 行。
- **步开头 10 ms 空闲。** 生产开着 async scheduling（日志 "Disabling NCCL for DP synchronization when using async scheduling"），CPU 每步 157 ms，GPU 约 220 ms，下一步的准备应当被上一步盖住。
  - 如果要确认，可以在 P 上只开 `VPD_STEPLOG_BEGIN=1`，对照 B 行与上一步 S 行的时间差。
  - 生产截距比 trace 多出的 9–13 ms 可能部分来自这里，值得做一次诊断，但不列为候选。
- **残差加、dequant-add 融合**：约 1.7 ms，收益小，排在最后。

## 3. 建议顺序

1. 先做 #1 + #3，都改在 `p_moe_chunk2` 一个模块里。用 `moe_chunk_test.py` 做逐位一致检查和微基准，再与 k23 做同节点 A/B（P 满步拟合截距、P 排队、TTFT）。预期 P 满步 −8…−13 ms。
2. #5 的 arm 可以随时插队做 P 拟合筛选（GATE=1），不要指望端到端可见。
3. #2 在 #1 之后做。#4 视 #1 之后头里还剩多少空等再定。

## 附：复现

```
python3 -I opt/llying/vllm-1p1d-dsv41-aus-20261129/scripts/p_step_breakdown.py \
  w/logs/cr-A-025-k92-pprof-diag-1202T1333/trace-p/dp0_*.json.gz --steps 1,2,3
```

第 0 步是冷步（952 ms，Engram 首次触碰）。11.4k token 的步要用 `--tokens 11398` 这类精确值。

来源（ROCclr 队列池行为）：
- [ROCm/clr rocclr/device/device.cpp](https://github.com/ROCm/clr/blob/develop/rocclr/device/device.cpp)
- [ROCm/TheRock#10241](https://github.com/ROCm/TheRock/issues/10241)
- [ROCm/ATOM#2604](https://github.com/ROCm/ATOM/pull/2604)
