3: 数据：
4: - k92 P kernel trace：`w/logs/cr-A-025-k92-pprof-diag-1202T1333/trace-p/*.json.gz`。任务里写的 `1203T1333` 目录不存在，实际是 `1202T1333`。配置为 c30（没有 k01/k02），rocprofiler 开着。
5: - k11 c960 逐步记录：`w/logs/cr-A-150-k11-c960-formal-1203T0941/steplog-p/*.csv`。
6: - AUS 负载下的 P trace 汇总：`raw/d05-*/analysis/trace-trace-p-*`。
7: 
8: 工具：新写的 `scripts/p_step_breakdown.py`，流式解析，内存 < 1 GB。用法：`python3 -I scripts/p_step_breakdown.py TRACE --steps 1,2,3`。
9: 
10: ## 0. 结论
11: 
12: - **P 满步的关键路径**（trace 中 3 个热的 16k 步，两 rank 平均，跨度 218.3 ms）：
13: 
14:   | 部分 | ms/步 | 占比 |
15:   |---|---|---|
16:   | MoE GEMM | 67 | 31% |
17:   | 稠密 GEMM | 41 | 19% |
18:   | MoE 段内主队列空等 | ≈30 | 14% |
19:   | sparse MLA | 19 | 9% |
20:   | mHC | 18 | 8% |
21: 
22:   MoE 段内主队列空等：主队列等 RCCL、等被堵住的共享专家、等 quant，合计约 30 ms。
23: - **最大且最便宜的浪费在 MoE 层的"头"和"尾"。** 20 个满 token MoE 层，每层主队列有两段空等：
24:   - 头：路由 top-k → 第一个 gemm1，**1.02–1.12 ms**；
25:   - 尾：最后一个 gemm2 → 残差加，**0.64–0.68 ms**。
26: 
27:   合计约 34 ms/步。头里约 0.44 ms 是**共享专家**：它和 `p_moe_chunk2` 的 comm 流落在**同一个硬件队列（trace 的 queue 2）**，排在第一段 dispatch（quant + AG1）前面，把 AG1 推迟了。
28: - **排序后的候选**（都不需要重建镜像，前 3 个是 Python 模块改动）：
29: 
30:   | # | 项 | 预期 ms / 16k 步 | 工作量 |
31:   |---|---|---|---|
32:   | 1 | 共享专家挪进 MoE 头 / 尾的空等窗口：gate_up 放在 AG1 期间，down 放在 RS3 期间，都在主流上 | **−5…−9**（−2…−4%） | 改 `p_moe_chunk2` + `SharedExperts`，约 1 天 |
33:   | 2 | 下一段的 MoE sort 提前到 comm 流（AG 之后） | −3…−4 | 中：要把 aiter `fused_moe` 拆成"排序 + 2stages" |
34:   | 3 | 分段不等长：首、尾段小，中段大，每段仍落在 16384 桶 | −3…−4 | 小：`p_moe_chunk2` 的 bounds |
35:   | 4 | hidden 的 AG1 提到路由之前（与路由 GEMM / top-k 重叠） | −2…−4 | 中高，与 #1 有交集 |
36:   | 5 | P 路由 top-k 也走 Triton `dsv4_topk`（`d_topk_single`，只改 env） | −1…−2 | 只改配置 → `arms/k25-k23-ptopk1.sh` |
37: 
38:   1+2+3 合计约 −10…−16 ms（P 满步 −4…−7%）。
39: - **只改配置的项里没有大收益。**
40:   - `MOE_CHUNKS=4`：每段 8192 token，落进 bm64 的调表行，按 11.4k 步里实测的 bm64 每 token 代价，MoE GEMM 约 +10%（+6–7 ms），大于头 / 尾省下的约 4 ms。
41:   - `MOE_CHUNKS=2`：AG1 和 RS 都翻倍，更差。
42:   - comm 流改普通优先级：有可能和主流落到同一个队列，AUS 微基准里每层慢 1.9 ms。
43:   - 所以只写了 #5 的 arm，收益小。
44: 
45: ## 1. 16,384 token 满步分解（k92 trace，c30，全新 prompt）
46: 
47: 口径：
48: - 每个基本时间段只算一次。主队列（queue 6）有 kernel 时，记到该 kernel 的类别。
49: - 主队列空闲而其它队列在算时，记为"[主队列空]"那一列。
50: - 只有 RCCL 在跑时，记为"通信暴露"。什么都没有时，记为"GPU 空闲"。
51: - 所以各行相加等于步长。"kernel 和"是原始 kernel 时间之和，包含被重叠掉的部分。
52: - 数字为 rank0 / rank1 的平均。
53: 
54: | 类别 | kernel 和 ms | 关键路径 ms | 占比 | 说明 |
55: |---|---|---|---|---|
56: | 稠密 GEMM（mxfp8 FlyDSL / bmm） | 40.8 | 40.8 | 18.7% | 只在 20 个满 token 层上大。每步：wq_b `mxpsh_128x256` 13.8、wo_a `bmm_a8w8` 10.4、wo_b `k8192` 9.7、Engram `k6144` 3.8（每个 Engram 层 1.9 ms）、wq_a/wkv `k5120` 2.7 |
57: | MoE GEMM2（a4w4 bm128 atomic） | 36.0 | 36.0 | 16.5% | 60 次/步（20 层 × 3 段），约 0.6 ms/次 |
58: | MoE GEMM1（a4w4 bm128） | 30.9 | 30.9 | 14.1% | 60 次/步，约 0.52–0.6 ms/次 |
59: | **MoE 通信暴露（AG / FP8 send-recv）** | 60.8 | **19.7** | **9.0%** | 每层 3 次 AG + 3 次 combine，68% 已被藏住。暴露的部分是 AG1（约 0.31 ms）、RS3（约 0.57 ms），以及第 0 层吸收的 DP 偏斜（rank0 第一个 AG 2.5 ms） |
60: | sparse MLA | 19.1 | 19.1 | 8.7% | 全新 prompt。上下文越长越多（见 §1.2） |
61: | mHC（mega_mhc / hc_prenorm / mhc_pre / post） | 18.1 | 18.1 | 8.3% | 满层每层 2 次 mega_mhc，约 0.4 ms/次 |
62: | GPU 空闲 | 10.3 | 10.3 | 4.7% | 几乎都在步开头约 11 ms 的元数据准备里（CPU 侧 gloo DP 同步 2.6 ms 等）。smoke 请求是串行到达的，所以没有被 async scheduling 盖住；生产上大概率被上一步盖住（见 §1.3） |
63: | **共享专家（aux 队列）暴露** | 13.4 | **8.9** | **4.0%** | 每层约 0.66 ms，其中约 0.44 ms 落在主队列空等里 |
64: | attention 前处理（FullCache：qnorm / RoPE / KV 插入） | 7.6 | 7.6 | 3.5% | k02 已去掉其中 Q 那一遍（生产已开） |
65: | MoE sort（opus sorting + mxfp4 sort） | 6.9 | 6.9 | 3.1% | 每段约 0.09–0.19 ms，在主队列上、夹在 GEMM 之间 |
66: | MoE 路由（gate GEMM Cijk + topkGatingSoftplusSqrt） | 5.1 | 5.1 | 2.3% | top-k 每个满层 0.108 ms |
67: | 其它小 kernel（元数据 / 逐元素 / Triton） | 5.7 | 5.7 | 2.6% | rank1 比 rank0 多约 4 ms |
68: | 激活量化 mxfp8（`_kernel`） | 2.2 | 2.2 | 1.0% | |
69: | indexer | 1.9 | 1.9 | 0.9% | 全新 prompt。上下文越长越多 |
70: | MoE 残差加（bf16 add） | 1.7 | 1.7 | 0.8% | |
71: | FP8 combine 的 quant / dequant-add 暴露 | 4.9 | 0.9 | 0.4% | |
72: | MXFP4 dispatch quant 暴露 | 2.9 | 0.8 | 0.3% | |
73: | Engram 后处理 / 哈希 | 0.8 | 0.8 | 0.4% | |
74: | Engram 查表 | 7.0 / 11.9 | 0.25 | 0.1% | 健康节点上几乎全部藏在侧队列 4 上 |
75: | compressor / SWA、norm、bf16 小 GEMM | 0.8 | 0.8 | 0.4% | |
76: | sampler / lm_head | ≈0 | ≈0 | 0% | P 每个请求只出 1 个 token，没有可见的采样 kernel |
77: | **合计（步跨度）** | | **218.3** | 100% | |
78: 
79: 结构说明：
80: - 日志 `model.py:744`："Decoder SWA bounded replay"。第 20 层只为所有 token 写 KV；第 20 层其余部分和第 21–39 层只跑每个请求最后 128 个 token。
81: - 所以一步里只有 **20 个满 token 层**（每层的 MoE 分 3 段）。剩下 20 个"replay 层"的 MoE 每层只占约 0.07 ms，不走分段，它们的 AG/RS 各约 0.01 ms。
82: - 以前文档里"43 层 × …"的估算偏大约一倍。p-fp4-passthrough、p-smla-rope 的"每层省 X ms × 43"应改为 × 20。
83: 
84: ### 1.1 一个满 token MoE 层的时间线（rank0，第 1 层，相对步开始，ms）
85: 
86: ```
87: 34.49  main: Cijk 路由 gate GEMM 0.11 → 34.60 topk 0.10
88: 34.49  q2  : [共享专家] mxfp8 quant 0.08 → gate_up k5120 0.38 → silu 0.04 → down k2304 0.17   (到 35.15)
89: 35.16  q2  : dispatch quant 0.03 → AG1 0.31 → quant → AG2 0.32 → quant → AG3 0.60      ← AG1 被共享专家推迟约 0.45 ms
90: 35.52  main: sort(chunk1) 0.19 → gemm1 0.67 → gemm2 0.65 → sort → gemm1 0.60 → gemm2 0.63 → sort → gemm1 0.59 → gemm2 0.62
