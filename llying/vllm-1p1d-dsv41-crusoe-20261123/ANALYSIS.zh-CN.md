# DeepSeek-V4.1-Flash 1P1D（crusoe）b3 瓶颈分析与可尝试方案（11-28）

配套：`HANDOFF.zh-CN.md`（逐轮记录与判定）、`EXPERIMENT.zh-CN.md`。口径与 `../vllm-1p1d-dsv41-20261120/ANALYSIS.zh-CN.md` 相同：
引擎指标取自正式计分阶段的 `server_metrics_export.csv`（`scripts/compare_runs.py`，分位数由各 rank 分桶合并后插值，均值为 sum/count，只有均值可以逐段相加）；
P 的逐步数据来自 steplog（`scripts/pfull_run.sh`），算子占比来自计分窗口内约 5.3 s 的 torch profile（`analysis/trace-*.txt`）。

## 1. 数据来源

| | c704 | c768 | c832 |
|---|---|---|---|
| run ID（R24，同一节点 v3-236，作业 323844） | `pd1p1d-c704-b3-r24-1127T2014` | `pd1p1d-c768-b3-r24-1127T2159` | `pd1p1d-c832-b3-r24-1127T2346` |
| 配置 | b3 = r1-capacity + a4w4 + Engram/UMBP HIP VMM + shared expert 重叠（AUX_PRIO）+ decode 经典 HIP 图执行器 + P FP4 dispatch | 同左 | 同左 |
| 环境 | 节点无其他作业，整场 KFD 撤队列 0，UMBP 100% 可用 | 同左 | 同左 |

## 2. 总体指标

| | c704 | **c768** | c832 |
|---|---|---|---|
| 总吞吐 tok/s/GPU | 520,055 | **534,310** | 506,740 |
| 输出吞吐 tok/s/GPU | 3,894 | 4,016 | 3,841 |
| TTFT p50 / p90（s） | 3.11 / 10.29 | 5.03 / 14.25 | 12.72 / 33.82 |
| 单用户解码 p50（tok/s） | 32.2 | 30.6 | 31.4 |
| 完成请求（计分 1 h） | 59,373 | 62,479 | 59,198 |
| λ = P 完成数 / 3,640 s（请求/s） | 16.37 | **17.24** | 16.35 |
| 每请求平均 token（含缓存） | 126k | 123k | 123k |


与 11-23 的 AUS 基线（c640 471,698，λ 14.99）相比，λ 平台从约 15 提到约 17.2（+15%），来自 P 每步更快（a4w4、shared expert 重叠、FP4 dispatch）。

## 3. 每 rank 的处理批与排队（均值；括号 p50 / p90）

| | c704 | c768 | c832 |
|---|---|---|---|
| P 正在处理 | 3.4（2 / 8） | 3.6（2–3 / 8） | 3.6（2 / 8） |
| P 排队 | 27（14 / 66–69） | 47（32–37 / 102–108） | **126（112–115 / 244–249）** |
| P KV 使用率 | 0.037 | 0.040 | 0.043 |
| D 正在处理 | 236（252 / 285） | 257（276 / 310） | 235（253 / 327） |
| D 排队 | 4.7 | 4.6 | 4.2 |
| D KV 使用率 | 0.67（p90 0.80） | 0.72（p90 0.87） | 0.66（p90 0.92） |

利特尔定律核对（D）：λ × D decode 时间均值 ÷ 2 = 16.37×28.8/2 = 236、17.24×29.7/2 = 256、16.35×28.7/2 = 235，与实测一致（误差 <1%）。
**D 有效批在 c768→c832 不再增长（257→235），λ 同步下降，按 8.3 节判据 P 已饱和；D 自身未到上限（KV 均值 0.66–0.72、排队约 4.5）。**

## 4. TTFT 均值分解（s）

| | router TTFT | P 排队 | P 处理（含 UMBP 加载） | D 排队 + 首步 | 其余 |
|---|---|---|---|---|---|
| c704 | 4.74 | 3.17（67%） | 0.71（15%） | 0.76（16%） | 0.10 |
| c768 | 6.89 | 5.33（77%） | 0.72（10%） | 0.72（10%） | 0.12 |
| c832 | 16.82 | **15.28（91%）** | 0.75（4%） | 0.69（4%） | 0.10 |

Mooncake P→D 传输 p90 63–65 ms，router 与前端约 0.1 s：都不是瓶颈。

## 5. P 侧缓存构成与现算量（服务端 `vllm:prompt_tokens_by_source`，P 两 rank 合计）

| | c704 | c768 | c832 |
|---|---|---|---|
| GPU 本地命中 | 77.9% | 74.4% | 67.3% |
| UMBP 命中 | 17.9% | 21.2% | 27.8% |
| 现算 | 4.15% | 4.34% | **4.84%** |
| UMBP 对 GPU 未命中的命中率 | 0.812 | 0.830 | 0.852 |
| P 计分窗口现算 token（steplog） | 320M | 343M | 364M |
| **每完成请求现算 token** | 5,390 | 5,500 | **6,150** |

- 会话绑定生效（router `session_affinity: Prefill`，c768 下 61,051 次 hit / 10,213 次 new / 0 次过期），所以 GPU 本地命中下降不是路由跳 rank，而是同一 rank 上会话增多、前缀被挤出 GPU 缓存。
- c768→c832：现算占比 4.34% → 4.84%（相对 +11.5%），每请求现算 +12%；P 现算只能再多 6%，于是完成请求 −5%（1.06/1.12 ≈ 0.95）。
- 前缀命中率的"微小下降"（95.7% → 95.2%）对应的是 P 负载 +12%：P 只算未命中的部分，未命中率的相对变化才是关键。
- PD 下上一轮在 decode 上生成的输出 token 从未进过 P 的缓存，是 P 必须重算的下限的一部分；B300 828k 的 P 侧现算也有 4.7%（`../vllm-1p1d-dsv41-20261120/vs-b300-dynamo-828k/ANALYSIS.zh-CN.md`）。因此 c768 的 4.34% 离"容量导致的额外重算"只剩不到 1 个百分点，c832 才明显超出。

## 6. P 的时间去了哪里

P 满步（16,384 token / rank）均值：b2 343 ms → b3 302 ms（c704）/ 306 ms（c768）/ 310 ms（c832）；满步占比 68% / 82% / 92%；P 现算 45.9k / 48.8k / 51.1k tok/s/rank。
拟合 dt = a + b·ctx_sum：a ≈ 266–277 ms，b ≈ 75–85 ms/Mtok（每步上下文和 0.42 Mtok 时约占 33 ms）。

P rank 0 profile（b3，R23-B，5.27 s 窗口，GPU busy 89%）：

| 类别 | 占窗口 | 主要 kernel |
|---|---|---|
| 通信（RCCL） | **36%** | `ncclDevKernel_Generic_1`：hidden all-gather（FP4 后约 0.9 ms）、topk 权重 / id all-gather、**bf16 reduce-scatter（16k 步约 3.2–3.4 ms，单条 xGMI ~53 GB/s 顶格）** |
| MoE GEMM | 17% | FlyDSL `gemm1_a4w4`（约 40% FP4 峰值）/ `gemm2_a4w4`（约 15%，bf16 原子写回） |
| 其他（注意力相关、逐元素） | 17% | `fusedDeepseekV4FullCacheKernel`、`_kernel` 等 |
| dense GEMM | 8% | FlyDSL `bpreshuffle_mxfp8`、`bmm_a8w8_mxscale`、`flydsl_mxpsh` |
| sparse MLA | 5% | AITER Triton `_sparse_mla_fp8`（约 50% fp8 峰值） |
| mHC | 约 4% | AITER `mega_mhc_kernel`（约 70% HBM 带宽） |
| FP4 dispatch 往返 | 约 3% | `_mxfp4_to_bf16` + `_dynamic_mxfp4_quant` + kernel 内再量化 |
| indexer / Engram / 排序门控 | 约 2% / 1.5% / 1.3% | `_pa_mqa_logits_mxfp4`、`_engram_lookup_kernel`、`opus_moe_sorting` |

## 7. 主要发现

1. **b3 的峰值在 c768（534,310），瓶颈是 prefill 的现算能力。** c832 时 P 满步占 92%、TTFT 91% 是 P 排队，D 有效批反而下降。
2. **P 是"每 token 成本 × 每请求现算量"的乘积问题。** 两个方向都有空间：每 token 成本里通信仍占 36%（主要是 bf16 reduce-scatter）；每请求现算量在 c832 因缓存被挤占而 +12%。
3. **decode 有余量。** KV 使用率均值约 0.7、排队约 4.5；decode 图覆盖、CPU 都不是瓶颈（R25）。
4. **换后端空间很小。** 本快照里 DSV4.1 prefill 可选的其他实现大多需要 EP、只在 decode 或图模式下生效、被 Engram 挡住、或不支持 DSV4.1 注意力的 sink / extra segment；除 MoE 通信外，单项都在 1–3% 以内（第 8.4 节）。

## 8. 可尝试方案

### 8.1 进行中：P 的 MoE combine 改为 FP8 交换（候选 H，`instr/p_fp8_combine.py`）

- 微基准 16k 步 combine 1.77 vs 3.38 ms（−47%），MoE 输出相对误差 1.7%；门禁 gsm8k 0.975、needle 16k / 128k 全对。
- R27b（v3-209，c768）计分窗口前 36 分钟：P 满步均值 269 ms（b3 同并发 306 ms，−12%，上下文略短，待按拟合校正）。R28 在 c832 / c896 扫描，看峰值是否右移。
- 预期：P 满步 −8–12%，c768 端到端 +4–7%，峰值并发右移。

### 8.2 KV 缓存层：UMBP vs vLLM 原生 CPU offload

| | UMBP（当前） | OffloadingConnector（写穿，GLM-5.2 用） | SimpleCPUOffload（lazy，NV B300 用） |
|---|---|---|---|
| 写入时机 | 写穿（eager），实测写入量约为新算 KV 的 14 倍（`vs-b300-dynamo-828k` 分析） | 每个新算满块写穿，LRU | 只在 GPU 空闲队列头附近把未备份块异步拷出；DSV4.1 的 bounded-replay SWA 不下放 |
| 池 | 独立进程，两 DP rank 共享一个 449 GB 池，64 KiB 页 | 每个 worker 私有，`cpu_bytes_to_use` 总量 | 每 rank 私有（B300 每 rank 50–70 GiB） |
| PD 组合 | MultiConnector[Mooncake, UMBP] | GLM 生产在用 MultiConnector[Mooncake, Offloading] | B300 用 [Nixl, Simple] |
| PP 支持 | **不支持**（`umbp/connector.py:130` 直接 NotImplementedError） | 支持 | 支持 |
| 实测参考 | 本项目 | GLM：比 Simple lazy 高 16–20%（33.2k vs 28.7k，重算约 5% vs 14%） | B300 的高命中来自更大的 GPU 前缀缓存（GPU 93%、主机 2%），主机层几乎不起作用 |

判断：
- **命中率上限有限**：c768 现算 4.34%，离"必须重算"的下限不到 1 个百分点；SimpleCPUOffload 的私有池还丢了 UMBP 的跨 rank 共享，GLM 实测 lazy 明显更差。所以 Simple 不会比 UMBP 命中更高。
- **可能的收益在搬运成本**：UMBP 写入量约为新算 KV 的 14 倍，可能挤占 PCIe 和 P 侧时间；OffloadingConnector 写穿只写新块。
- **它是 PP 的前提**：UMBP 不支持 PP，要试 PP 必须先把缓存层换成 OffloadingConnector。
- 计划：同节点 A/B，A = b4（UMBP），B = b4 + MultiConnector[Mooncake, OffloadingConnector（约 450 GB，LRU）]，在峰值并发比较现算占比、P 处理时间、端到端。另一个只改配置的便宜对照是 UMBP 的 `lazy_offload`（`arms/r2-lazy.sh`，从未实测）。

### 8.3 P 改为 PP2（GLM-5.2 的 prefill 用 TP1 × PP4）

- 收益来源：**PP2 去掉了每层的 MoE all-gather / reduce-scatter**（当前 P 时间的 36%，H 之后约 25%），层间只在 stage 边界传一次激活；每卡只放一半层的权重，空出的显存全部给 KV，**而且两卡共用一个前缀缓存**（不再按 DP rank 拆分会话），同时消除两 rank 负载不均和会话粘性问题。
- 代价：流水线气泡（GLM PP4 实测 stage 间等待 6–10%），以及 stage 切分不均。
- 阻碍（快照代码，均需改动）：
  1. UMBP 不支持 PP → 先完成 8.2 的切换。
  2. P 上的 DSpark 草稿模型需要目标模型的辅助隐状态跨 PP 传递：`supports_aux_hidden_states_over_pp` 对 DSV4.1 为 False，加载时会报错（`eagle3_utils.py:37-48`）；草稿 KV 必须随目标 KV 发到 decode，P 不能关 DSpark。
  3. Mooncake 从 PP2 的 P 传到 DP2 的 D：DSV4.1 打包的 KV 行若不是按页连续会直接报错（`mooncake_connector.py:1810-1822`），需实测。
  4. decoder SWA bounded replay 要求最后一个 KV 源层之后的层都在同一 stage，否则静默关闭；需要调 `VLLM_PP_LAYER_PARTITION`。
- 预估：H 之后 P 每步再省约 20–25% 的通信，扣掉气泡 6–10%，P 吞吐 +10–20%；外加缓存容量的收益（c832 以上更明显）。**这是剩余最大的结构性收益，但属于代码项目**：先在 burst 上做无 DSpark、无 UMBP 的 PP2 起服务测试，确认模型、Engram、OffloadingConnector、Mooncake 都能在 PP 下工作，再做 DSpark 的辅助隐状态传递。

### 8.4 算子后端（静态排查结论）

| 类别 | 现用 | 可选项 | 判断 |
|---|---|---|---|
| MoE GEMM（17%） | FlyDSL a4w4 | a8w4（关 A4W4_DSV4）、Triton a16w4 / W4A8、aiter_mega_moe（需 EP，实测满步 −35%） | 都更慢或有布局风险；gemm2 在 M=16k–32k 的 tile / 写回重调可能 **+1.5–3%** |
| MoE 通信（36%） | AgRs（MoE 实为跨 DP 的 TP2） | mori / DeepEP / nixl_ep（都需 EP；2 rank、top-6/384 时约 97% token 要发两边，字节数不变）、quick-reduce（只能做 all-reduce）、AITER custom AG/RS（只在图模式 + `dp` 组） | 现有选项 **约 0**；AITER `MegaMoeTP`（AG→GEMM→RS 融合持久 kernel，`ag_rs` + fp8 通信）未接入 vLLM，理论上可盖住通信 **10–15%**，风险高 |
| sparse MLA（5%） | AITER Triton fp8 | FlyDSL sparse MLA（不支持 sink / extra segment，DSV4.1 用不了）、gather + OPUS | 约 0 |
| dense GEMM（8%） | FlyDSL mxfp8（已调优） | Triton、hipBLASLt | ≤1%（只有 lm_head 未调优） |
| mHC（4%） / Engram（1.5%） / indexer（2%） | 已是最快路径或已重叠 | — | 约 0 |
| FP4 dispatch 往返（3%） | 反量化 → kernel 内再量化 | FlyDSL 接受未排序的预量化 MXFP4 | **+2–3%**，需改 aiter |

### 8.5 其他

- router 会话绑定加负载上限（P 某 rank 排队明显更多时允许迁移会话，迁移那一轮从 UMBP 加载）：+1–2%，需改 Rust router；若走 PP2 则不需要。
- P:D 配比固定 2:2；decode KV 使用率约 0.7，D 合并到 1 卡放不下，不考虑 3:1。

## 9. 执行顺序

1. **H（R27b / R28）判定** → 有效则 b4，并用 R28 定新峰值并发。
2. **缓存层 A/B**：b4 + OffloadingConnector（替代 UMBP），同节点、峰值并发；顺带记录 UMBP 与 Offloading 的主机写入量和 P 处理时间。无论结果如何，它是 PP 的前提。
3. **PP2 可行性**（burst，短作业）：P `--pipeline-parallel-size 2`、无 DSpark、OffloadingConnector，确认起服务与 P→D 传输；然后实现 DSV4.1 的辅助隐状态跨 PP 传递，过门禁，同节点 A/B。
4. 低风险小项按需插空：gemm2 tile 重调、FP4 往返消除、router 负载上限。

## 附：OffloadingConnector 在本镜像里的锁页方式（11-28 补充）

快照 `v1/kv_offload/cpu/gpu_worker.py:240-300` / `host_register.py`：CPU 层是一块 mmap 区域，再分块 `cudaHostRegister`（ROCm 上即 `hipHostRegister`）锁页——
**这是 KFD userptr 内存**，正是 EXPERIMENT 4.11 里同机作业内存规整时导致整机 GPU 队列被撤的那类内存（UMBP 池、Engram 表都为此改成了 HIP VMM）。
每个 DP 引擎（world_size = TP×PP = 1）各自按 `cpu_bytes_to_use` 分配，不跨 rank 共享。因此：
- 在无同机作业的节点上做机制 A/B 可以直接用；
- 若要采纳，需把这块区域改成 HIP VMM 主机内存（参照镜像里 `VLLM_ROCM_ENGRAM_HIP_VMM` 的实现），否则稳定性回退。
