# D（decode）步关键路径分解与降本候选（DSV4.1-Flash 1P1D，MI355X，k24 = DSpark k=2，2026-12-04，只读分析）

数据：
- k93 D kernel trace（`w/logs/cr-A-240-k93-dprof-diag-1204T0211/trace-d/*.json.gz`，两个 DP rank，03:16:50–03:17:01 UTC，生产 AgentX c960 负载）。41 个 FULL graph 窗口，去掉第 0 个和最后一个（无后续间隙），每 rank **39 步**。
- 同轮 steplog-d、decode.log / decode.cmd；生产对照 A/220（k24 c960）、A/230（k24 c1024）的 steplog-d。
- 工具：新写 `scripts/d_step_breakdown.py`（复用 `p_step_breakdown.events` 流式解析，内存 < 1 GB）：
  `python3 -I scripts/d_step_breakdown.py <trace.json.gz> --skip-first 1 --layers`

## 0. 结论

- **一步 = 76.2 ms**（两 rank 相同）= FULL graph 目标模型 70.4 ms + 图外间隙 5.8 ms（目标 lm_head、拒绝采样、DSpark 草稿前向、草稿采样）。
  trace 里每 rank 341–360 请求、1,023–1,080 token/步，ctx_sum 约 60 M token/rank（平均每请求约 170k）。
- **MoE 一项就占 61%（46.7 ms）**：
  - GEMM1 18.8 ms + GEMM2 10.3 ms，合计 29.1 ms；
  - RCCL 11.7 ms，在经典图执行器下完全暴露；
  - 路由 2.3 ms、sort 1.5 ms、量化 0.9 ms、共享专家暴露 0.9 ms。
  注意力相关（稠密 GEMM、sparse MLA、indexer、prep）占 24%，mHC 占 6%。
- **MoE GEMM 受权重带宽限制，基本是固定成本。**
  - 每层每 rank 要读 3.61 GB 的 MXFP4 专家权重：384 个专家在约 2,070 个 gathered token、top-6 下全部被激活。
  - 实测约 5.1 TB/s，是 8 TB/s 峰值的 63%。算力只用到约 0.65 PFLOPS，不到 FP8 峰值的 15%。
  - 在每个专家约 64 个 token 以内（约 4.1k gathered，k=2 时约 680 请求/rank），GEMM 时间几乎不随 token 增长。
- **步长的其余约 55% 与 token 数成正比**（RCCL、稠密 GEMM、sparse MLA、mHC、lm_head）；indexer 与上下文长度成正比。
  - 按 kernel 推算：固定部分约 34 ms，每请求约 0.118 ms。
  - steplog 拟合：k93 为 30 + 0.126，A/220 为 20.6 + 0.155。上下文随请求数一起增长，所以拟合截距偏低、斜率偏高。
  - 因此加并发只能摊薄约 45% 的固定部分；要提吞吐，必须降低每 token 的通信 / 稠密 / mHC 成本，同时压缩固定的 MoE 读权重时间。
- **新发现（便宜的）**：
  1. **D 的 MoE AG 与 combine 全部走 RCCL**（每次约 31 µs 固定开销 + 约 41 GB/s）。aiter IPC custom AG/RS 虽然已经初始化（AG 上限 32 MB），但一次都没被用上：trace 里没有任何 aiter 集合通信 kernel。
  2. **共享专家与路由 gate GEMM 同时起跑、抢 CU**：路由 GEMM 21 µs 变成 59 µs，而它在关键路径上，每层多约 38 µs，合计约 1.5 ms/步。
  3. D 的 MoE GEMM1 / GEMM2 变体从来没有在 decode 的 M 上搜索过。
- **排序后的候选**（详见第 4 节）：

  | # | 项 | 预期 ms/步（占 76 ms 的比例） | 工作量 | 数值 |
  |---|---|---|---|---|
  | 1 | MoE dispatch AG / FP8 combine 改走 aiter IPC custom AG（只在 FULL graph 均匀批上） | −1.5…−3（2–4%） | 小 patch（d_fp8_dispatch / fp8_combine_g） | 逐位一致 |
  | 2 | 共享专家推迟到 dispatch 量化之后再启动，路由 GEMM 不再被抢 CU | −1.0…−1.5（1.3–2%） | 小 patch | 逐位一致 |
  | 3 | D MoE GEMM1/GEMM2 现成变体在 M≈1.8–2.2k 上的微基准，然后选用 | −1…−3（1.3–4%） | GPU 微基准（burst）+ 已有 p_gemm2_variant 式 patch | atomic 顺序级，过 gsm8k |
  | 4 | D MoE dispatch 改 MXFP4（AG 字节 −49%） | −1.5…−2.5，但 a4w4 GEMM1 的速度未知 | env 为主 + 图捕获检查 | **改数值，过 gsm8k** |
  | 5 | MoE sort 单 kernel（`VLLM_ROCM_AITER_MOE_DISPATCH_POLICY=1`） | −0.6…+0.3（不确定） | 只改 env | 可能改 GEMM2 atomic 顺序，过 gsm8k |
  | 6 | GEMM2 列切分 + kick 的 combine 重叠（d-moe-overlap 已有原型） | −1.5…−3 | 中高 | atomic 顺序级 |

  - 1+2+3 叠加预计 −3.5…−7 ms，即步长 −5…−9%；在请求数固定时，D 吞吐约 +5…+10%。
  - 数值不变或只有 atomic 顺序差异的项优先。

## 1. 每步关键路径分解（两 rank 平均，39 步，跨度 76.21 ms）

**口径。**
- 步 = FULL graph 窗口加上到下一个窗口开始前的间隙，和 steplog-d 的 dt 对应。
- 经典 HIP graph 执行器会把一条依赖链轮流排到硬件队列 2/4/6/8 上，所以这里"队列 ≠ 角色"。
- 因此按整卡并集计时：每个基本时间段记给优先级最高的那个活动 kernel。MoE、注意力链优先于共享专家，共享专家优先于 Engram 查表。只有 RCCL 在跑时记为通信；什么都没在跑时记为空闲。
- 各行相加等于步长。两 rank 每行差 < 0.4 ms。

| 类别 | 关键路径 ms/步 | 占比 | 说明（每次中位数） |
|---|---|---|---|
| **MoE GEMM1**（`mfma_moe1_..._afp8_wfp4_t64x128x256`） | 18.76 | 24.6% | 目标层 455–462 µs/次 × 40；草稿层 141–144 µs × 3（草稿 MoE：128 专家，top-3） |
| **MoE 通信（RCCL AG + FP8 combine）** | 11.71 | 15.4% | 86 次/步，每次约 133 µs，**完全暴露**。AG 约 130 µs（5.5 MB/rank：MXFP8 hidden + E8M0 + topk）；combine 约 133 µs（5.46 MB FP8 send/recv） |
| **MoE GEMM2**（`gemm2_a4w4_port_..._bm64_bn256_nt_atomic`） | 10.32 | 13.5% | 248–254 µs/次 |
| 稠密注意力 GEMM（MXFP8） | 7.72 | 10.1% | wq_b `mxpsh_192x256` 57 µs；wo_b `bmm t96x256` 56 µs；wo_a `bmm t192x256` 45 µs；wq_a/wkv `bmm t64x128x256` 20 µs；每类各 40 次，外加草稿 |
| mHC（mega_mhc ×2/层 + post / head） | 4.45 | 5.8% | mega_mhc 46–47 µs/次 × 80 |
| sparse MLA decode（FlyDSL，c33） | 4.35 | 5.7% | 108 µs/次 × 38（另有 1 层 55 µs、草稿 3 层 39 µs） |
| indexer：mqa logits（mxfp4） | 3.23 | 4.2% | 每步 8 个 indexer 层，300–415 µs/次 |
| indexer：radix top-k + pack | 1.38 | 1.8% | k512 103–116 µs/次 × 8，k2048 72 µs × 1 |
| **MoE 路由（gate GEMM + dsv4 top-k）** | 2.28 | 3.0% | hipBLASLt `Cijk_..._BSS_MT64x64x256`（bf16 → fp32）：**单独跑 21 µs，与共享专家同时起跑时 59 µs**（第 1.2 节） |
| lm_head（bf16 Cijk） | 1.87 | 2.5% | 目标约 1.0 ms（1,035 行 × 129,280 词表，约 1.3 PFLOPS）；草稿约 0.87 ms |
| MoE sort（opus 4 个 kernel + mxfp4 scale sort） | 1.50 | 2.0% | 约 35 µs/层，每个 kernel 5–11 µs |
| 其它小 kernel（元数据、逐元素、拷贝） | 1.51 | 2.0% | 大多在步首约 0.9 ms 的输入准备里 |
| 激活量化 mxfp8（`_kernel` / `add_rmsnorm_quant`） | 1.25 | 1.6% | 144 次/步，约 6 µs/次 |
| 注意力 prep（qnorm / RoPE / KV 插入） | 1.23 | 1.6% | 27 µs/次 |
| GPU 空闲 | 1.10 | 1.4% | 目标窗口内 0.97 ms，间隙内 0.12 ms |
| 共享专家暴露（gate_up / silu / down） | 0.88 | 1.2% | kernel 合计 3.33 ms，74% 藏在路由 + AG 下面 |
| MoE dispatch 量化 + combine 量化 / 反量化加 | 0.86 | 1.1% | |
| 拒绝采样 / gumbel 采样 | 0.56 | 0.7% | |
| Engram（后处理 + 查表） | 0.47 | 0.6% | 查表 0.65 ms，几乎全部藏在第 0 层的 mHC 下面（健康节点） |
| MoE 残差加 | 0.37 | 0.5% | |
| compressor、indexer 的 q/k rope | 0.41 | 0.5% | |
| **合计** | **76.21** | 100% | |

按阶段汇总：

| 阶段 | ms/步 | 占比 |
|---|---|---|
| 目标模型前向（FULL graph，40 层） | 70.4 | 92.4% |
| 目标 lm_head + 拒绝采样 + 下一步准备 | 1.43 | 1.9% |
| DSpark 草稿（3 层 + 草稿 lm_head 0.87 + 采样 0.24） | 4.37 | 5.7% |
| 其中 MoE 合计（含草稿）：GEMM 29.1 + 通信 11.7 + 路由 / sort / 量化 / 加 5.0 + 共享暴露 0.9 | 46.7 | 61.3% |

### 1.1 一层的时间线（rank0，第 5 步，30.03–31.52 ms，非 indexer 层）

```
mega_mhc(pre-attn) 46 → wq_a bmm 20 → quant → wq_b mxpsh 58 → prep 27 → sparse MLA 107 → wo_a bmm 45 → quant → wo_b bmm 56
→ mega_mhc(pre-FFN) 46 → quant
   ├ q4: router Cijk 59(!) → dsv4_topk 7 → mxfp8 quant 7 → RCCL AG 138 → sort ×5 35 → GEMM1 429 → GEMM2 233 → quant 7 → RCCL combine 159 → dequant_add 5
   └ q6: shared gate_up bmm 66 → silu 7 → down mxpsh 20            （和路由 / AG 并行）
→ 残差加 9 → 下一层 mega_mhc …
```

- 一层约 1.55 ms，其中 MoE 链约 1.10 ms：路由 74 + AG 138 + sort 35 + GEMM 662 + combine 171 + 残差加 9（µs）。
- indexer 层再多约 0.7 ms（mqa logits 300–420 + radix top-k 100–260 µs）。
- 除了共享专家与路由 / AG 并行，整条链是串行的：主队列以外的队列只是同一条链被分到别的队列上。

### 1.2 共享专家拖慢路由 gate GEMM

| 两 rank 合计 | 次数 | 路由 GEMM 中位 |
|---|---|---|
| 没有并发 kernel | 895 | **20.8 µs** |
| 共享专家 gate_up 在 3 µs 内同时起跑 | 2,287 | **59.0 µs** |
| gate_up 晚于路由 > 3 µs 起跑 | 98 | 24.5 µs |

- 共享专家的 gate_up 同样从 39 µs 变成 64 µs。两者同时起跑，平分 CU。
- 路由在关键路径上（路由 → top-k → 量化 → AG），共享专家不在关键路径上，所以每层白白多出约 38 µs，40 层约 **1.5 ms/步**。

## 2. 什么随请求 / token 增长，什么随上下文增长，什么是固定的

**MoE 的并行方式**（decode.cmd：`--data-parallel-size 2 --tensor-parallel-size 1`，没有 `--enable-expert-parallel`）：
- `FusedMoEParallelConfig.make` 走 `use_ep=False` 分支，`flatten_tp_across_dp` 后 **MoE TP=2 跨两个 DP rank**。
- 每个 rank 持有全部 384 个专家，但只有一半 intermediate（2304 → 1152）：
  - w13 `[384, 2×1152, 5120]`，w2 `[384, 5120, 1152]`，MXFP4 + E8M0 scale。
  - 每层 2.41 + 1.20 = 3.61 GB/rank。40 层 × 3.61 GB ≈ 134 GiB，与日志 "Model loading took 149.41 GiB" 吻合。
- decode.log："Falling back to AllGather+ReduceScatter dispatch/combine"（AgRsAll2AllManager，用 dp 组）。
- 我们的补丁：
  - `d_fp8_dispatch`：MXFP8 AG，GEMM1 直接吃 fp8；
  - `fp8_combine_g`：PyNccl FP8 send/recv 交换，代替 bf16 reduce-scatter。
- aiter 行选择：gathered token 走 `get_padded_M` 分桶。
  - trace（约 2,070 token）落在 **4096 桶**：`flydsl_moe1_afp8_wfp4_bf16_t64x128x256_w4_gui_fp8` + `flydsl_moe2_layout_afp8_wfp4_bf16_t64x256x128_atomic_nt_sbm64`。
  - ≤ 2,048 token（≤ 341 请求/rank）落在 **2048 桶**，用另一套：`..._t64x128x256_w3_bnt0_gui` + `flydsl_moe2_afp8_wfp4_bf16_t64x128x128_atomic`。
  - steplog 在 341/342 请求处没有可见的跳变，说明两套行的成本相近。

| 部分 | ms/步（trace） | 增长规律 | 证据 / 推算 | 折算每请求（k=2，3 token） |
|---|---|---|---|---|
| MoE GEMM1 + GEMM2 | 29.1 | **基本固定**（读权重） | 每层 3.61 GB / 0.71 ms ≈ 5.1 TB/s（GEMM1 5.3、GEMM2 4.8 TB/s；HBM 峰值 8 TB/s）。FLOPs：GEMM1 每层 293 GFLOP，即 0.65 PF；GEMM2 147 GFLOP，即 0.58 PF；分别是 FP8 峰值的 13% / 12%。算术强度约 122 FLOP/B，远低于拐点约 600。微基准 n=1500/rank（3,000 gathered）为 749 µs/层，这里 2,070 gathered 为 706 µs/层：token 多 45%，时间只多 6% | ≈ 1 µs |
| RCCL（AG + combine） | 11.7 | 每次约 31 µs 固定（共 2.7 ms）+ 与 token 成正比（9.0 ms） | 约 41 GB/s，单条 xGMI 链路；d-moe-overlap 测得半包 105 µs / 整包 179 µs | ≈ 26 µs |
| 稠密注意力 GEMM | 7.7 | 与 token 成正比（算力受限） | M=1,035 时 wq_b / wo_b / wo_a 约 1.5 PFLOPS（FP8 峰值的 30%） | ≈ 22 µs |
| sparse MLA | 4.35 | 与 token 成正比，**与上下文无关**（每行固定 128 SWA + 512 top-k） | | ≈ 13 µs |
| mHC | 4.45 | 与 token 成正比 | mega_mhc 每次读写约 84–126 MB，只有约 2 TB/s | ≈ 13 µs |
| indexer（logits + top-k） | 4.8 | **与 Σ上下文成正比** | 4.8 ms / 60 M = 0.08 ms/Mtok；steplog 多元拟合的上下文系数 0.04–0.08 ms/Mtok，吻合 | 170k 上下文时 ≈ 14 µs |
| lm_head + 采样 | 2.4 | 与 token 成正比 | | ≈ 7 µs |
| 草稿其余（3 层） | 3.3 | 大多与 token 成正比 | 草稿 MoE GEMM 0.67 ms 是固定的 | ≈ 8 µs |
| 路由 / sort / 量化 / prep / 小 kernel | 约 8.5 | 大多与 token 成正比；路由的竞争损失 1.5 ms 近似固定 | | ≈ 15–20 µs |
| 步首准备、空闲 | 约 2.5 | 固定 | | — |
| **合计** | 76.2 | 固定 ≈ 34 ms + 0.118 ms × 请求数 | 355 请求时 = 76 ms ✓ | ≈ 118 µs |

**能不能换掉主导的 MoE 成本：**

- **EP2 + all-to-all**：每个 token 的 6 个专家落在两个 rank 上，全在本地的概率只有 1/64，所以约 98% 的 token 仍要发到对端，combine 也要把对端的部分和送回来，通信字节和现在的 AG/RS 相同。
  每 rank 读的权重字节也相同（一半专家 × 完整 I）。此外还要加上专家热度不均（步长取较慢的 rank），而且 aiter 的 `expert_mask` 路径实测更慢（d-moe-overlap：E_half 52 vs 32 ms）。P 上的 EP2 + aiter_mega_moe 慢 35%。**不建议。**
- **换 GEMM1 tile**：平均每个专家 32 token，t64 tile 有一半是空的，但瓶颈在读权重、不在算力。
  - t32 会让一半专家要 2 个 M tile，权重读两遍，更差；t128 和 t64 一样只读一遍。
  - 要变快只能提高 kernel 的有效带宽（5.1 → 6+ TB/s，第 3 节的微基准），上限约 −6 ms（假设到 6.5 TB/s）。
- **FP8 / FP4 选择**：权重已经是 MXFP4，字节数最少，不能再降。
  - 激活精度（a8 / a4）不影响读权重，只影响 AG 字节（第 4 节 #4）。
  - combine 改 FP4 精度风险太大（部分和）。
- **结构性的唯一办法是摊薄**：同一份权重服务更多 token（更大 batch，或更多 draft token）。但 0.118 ms/请求的可变部分占步长的 55%，所以加并发收益很小（A/230：c1024 时 D 输出 tok/s 不变）。

## 3. 现成替代实现（镜像内 / 上游），按 kernel 族

图例：**试过**＝已在 LOG / analysis 里实测；"镜像"＝镜像 9c1d45c2 里已有，可以用 env / 配置或小补丁切换。镜像的 aiter 源码不在共享盘上，行名来自 decode.log 的 `[aiter] [fused_moe] using 2stage` 日志；vLLM 开关按共享盘上相近的快照（upstream-20261119）核对，正式用之前需在镜像里 grep 确认。

| kernel 族（每步 ms） | 现用 | 镜像里现成的替代与开关 | 上游 | 状态 |
|---|---|---|---|---|
| MoE GEMM1（18.8） | FlyDSL a8w4 `flydsl_moe1_afp8_wfp4_bf16_t64x128x256_w4_gui_fp8`（4096 桶），来自 `dsv41_fp4_tuned_fmoe.csv` | ① 同族的其它行：2048 桶 `t64x128x256_w3_bnt0_gui`，8192 桶 `t128x128x256_bnt0_gui_fp8`，1024 桶 `t32x128x256_w3_gui_fp8`；名字里的 tile / w / bnt / fp8 都可改。② a4w4 路径（`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`，即 P 用的 `gemm1_a4w4`），**改数值**。③ `AITER_CONFIG_FMOE` 换整张表（不推荐）。fp4 权重的 MoE 在镜像里只有 FlyDSL 一族（日志里所有桶都是 `flydsl_moe1/2_*`），没有 CK / asm 的替代 | aiter `comm_fused_moe`（GEMM2 + RS 单 kernel，本 shape 没有调参）；MegaMoeTP（kopt，独占整卡，未接入 vLLM） | **decode 的 M 从没搜过**；aiter tuner 在容器里计时全 0 |
| MoE GEMM2（10.3） | `flydsl_moe2_layout_afp8_wfp4_bf16_t64x256x128_atomic_nt_sbm64` | layout 族：BM 16/32/64/128 × BN 128/256/512 × epilog atomic/reduce/scatter × `_nt` / `_persist` / `_sbmNN` / `_spNNN`，以及 env `MXFP4_G2_BHOIST/ASCALE_PF/BF16_LDS/SPART`；非 layout 族 `flydsl_moe2_afp8_wfp4_bf16_t64x128x128_atomic`（2048 桶在用）。`flydsl_mxmoe_g2_*` 族要求 BK=256，不适用 | 同上 | 只搜过 P（≥12k token，最好的 +4–8%，`p_gemm2_variant`）；**D 没搜过** |
| MoE sort（1.5） | opus 多阶段（Clear / P0 / P1 / P23）+ mxfp4 scale sort | `VLLM_ROCM_AITER_MOE_DISPATCH_POLICY=1`（单 kernel，无 workspace）/ `2`（强制多阶段），只改 env | vllm#39177 | 没试 |
| MoE 通信（11.7） | dispatch：`d_fp8_dispatch` MXFP8 + PyNccl AG；combine：`fp8_combine_g` PyNccl send/recv | ① **aiter IPC custom AG/RS**：dp 组已初始化（decode.log："input pool 128 MiB; cutoffs AG 32 MiB, RS 64 MiB"），`cuda_communicator.all_gatherv` 在均匀尺寸 + FULL graph 时会走它，但 trace 里 0 次（原因待查，第 4 节 #1）。② MXFP4 dispatch（`VPD_P_FP4_DISPATCH2` / `p_fp4_passthrough`，P 在用），改数值。③ GEMM2 列切分 + kick / SDMA（`d_moe_overlap_bench.py` 原型）。④ `NCCL_SYMM_MEM`（列在 all-reduce 后端里，ROCm 上未见生效） | GLM G49（aiter AG/RS 进 FULL graph + gluon logits，decode 每步 −6.3%）；G25 FP4 dispatch（+0.6%）；G36 topk 打进量化缓冲区（我们已经是每层 1 次 AG） | ③ 微基准做过（−1.3…−4 ms，没实现）；①② 在 D 上都没试 |
| 共享专家（暴露 0.9，kernel 合计 3.3） | aux 流（`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536`，`AUX_STREAM_PRIORITY=1`） | `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`（并进 routed MoE）**在 DP>1 下被代码拒绝**（`deepseek_v4/amd/model.py`："not supported with data parallelism"）；关 aux 流会串行化（每层 +90 µs） | — | aux 流已采纳（c1）；启动时机没调过（第 4 节 #2） |
| MoE 路由 gate GEMM（2.3） | hipBLASLt `Cijk_..._BSS_MT64x64x256`（bf16 → fp32） | P trace 里有 `_rocm_fp32_router_gemm`（自写 kernel），D 为什么走 hipBLASLt 需要在镜像源码里确认 | — | 没试 |
| 路由 top-k | Triton `_dsv4_topk`（c32） | — | vllm#65742 | **已采纳**（c32 / k07） |
| `flydsl_mxpsh` GEMM（wq_b、共享专家 down；2.5） / `bmm_a8w8_mxscale`（wq_a、wo_a、wo_b、共享专家 gate_up；约 7.6） | aiter FlyDSL MXFP8，`[aiter] mxscale bpreshuffle ... untuned on gfx950; heuristic picks` | 启发式选的 tile 不同（日志里不同 graph 大小选了不同的 `t64x128x256` / `t112x128x128` / `mxpsh_96x256`），可以用 `gemm_bench.py` 做同类的 tile 扫描；`VLLM_ROCM_USE_AITER_FP4BMM`（wo_a 改 FP4 bmm，改数值）；hipBLASLt FP8 / CK bpreshuffle（GLM G43 不更快） | — | 没试（tuner 不可用） |
| lm_head（1.9） | hipBLASLt bf16 | 在线 FP8 量化（GLM G33 是 dense 层在线 FP8，+3–4%），改数值 | — | 没试 |
| mega_mhc（4.45） | aiter Mega-MHC（≥1k 行） | tilelang `mhc_pre_big_fuse` / `hc_prenorm`（第 0 层在用）；FlyDSL mHC #69017 只在 129–256 / ≤1024 行生效 | vllm#69017、aiter#8373（已关闭） | #69017 **已否决**（d-mhc-flydsl） |
| sparse MLA decode（4.35） | FlyDSL `sparse_mla_decode_fp8_h64`（c33） | aiter Triton（原路径） | vllm#68996、aiter#8366 | **已采纳**（c33） |
| indexer `_pa_mqa_logits_mxfp4`（3.2） | vLLM 自带 mxfp4 Triton（`indexer_kv_dtype: mxfp4`，`indexer_sparse_logits: true`） | fp8 indexer KV + aiter / gluon fp8 logits（字节翻倍，和 G32 方向相反） | **sglang#47897 gluon paged MQA logits（fp8 K，2.1 倍）**：要移植到 mxfp4 K（`v_cvt_scalef32_pk_*_fp4`）才能用 | 没做；glm52-mining 判为 ~0 的前提（"AITER AG/RS 已在图里"）不成立，见上 |
| indexer `radix_topk_one_block_decode`（1.4） | 镜像的 radix top-k（k512 / k2048） | `--kernel-config sparse_indexer_topk_backend`（auto / cooperative / persistent / per_row / aiter / torch），但 DSV4.1 AMD 路径是否读这个开关要在镜像源码里确认 | GLM G26：Triton top-k v3 143 → 70 µs | 没试 |
| `fusedDeepseekV4FullCache`（1.2）、量化、小 kernel | vLLM 融合算子 | `pass_config` 里 `fuse_qk_norm_rope_kvcache` 等已开 | — | — |
| 拒绝 / gumbel 采样（0.56） | vLLM Triton | — | — | 小，不值得做 |
| 整层 monokernel（`--monokernel`，`deepseek_v41/amd/mono_decode.py`） | — | 最多 48 行、需要 `fp8_ds_mla` KV、按 TP 设计 → **不适用**（我们每 rank 约 1,000 行、DP） | — | — |

**D MoE 变体微基准是否可行：可行，约半天脚本 + 一次 burst 作业（单 GPU 约 20 分钟）。**
- 在 `w/scripts/gemm2_variant_bench.py`（P 用，a4w4 separated）上派生 `d_moe_variant_bench.py`，改动如下：
  - 走 a8w4 interleave 路径：`quant_dtype_a = fp8 per_1x32`，`gate_mode` 用 gui；输入预先量化成 MXFP8 再传 `a1_scale`，与 `d_fp8_dispatch` 的 passthrough 一致。
  - token 取 1,800 / 2,048 / 2,070 / 2,400 / 3,000，路由用均匀分布和 lognormal σ=0.6 两种。
  - 在 `_make_mxfp4_metadata` 处同时换 kernelName1 和 kernelName2。
  - 变体集合：
    - 2048 / 4096 / 8192 三个桶的整行；
    - GEMM1：`t64x128x256_{w3,w4}{,_bnt0}_gui{,_fp8}`、`t32x128x256_w4_gui_fp8`、`t128x128x256_bnt0_gui_fp8`；
    - GEMM2：layout 族 `t64x256x128_atomic_nt_sbm64`、`_sp201`、`t64x128x128_atomic_sbm64`、`t32x256x128_atomic_nt_sbm32`、`t64x256x128_reduce_nt_sbm64`，以及非 layout 族 `t64x128x128_atomic`。
  - 输出各变体相对现用行的中位耗时和 l2rel。
- 选中的变体用 `p_gemm2_variant.py` 的映射机制，挂一个只开 D 的 `VPD_D_MOE_VARIANT`。
- 判据：GEMM1+2 在 2,070 token 上 ≤ 650 µs/层（现在 706 µs，即 −8%）才值得上机。

## 4. 候选（按 收益 × 把握 ÷ 代价 排序）

没有重复已排除的项：NVFP4 / FP4 KV、异步调度、D DP 均衡、aiter 调优表、#69017、EP / MegaMoE、DBO。
换算：请求数固定时，D 吞吐 ∝ 1/步长；trace 的 76 ms 步上 −1 ms 约 +1.3%，c960 的 68 ms 步上约 +1.5%。

### #1 MoE AG / combine 改走 aiter IPC custom AG（逐位一致，小 patch）

- **机制。**
  - 86 次 RCCL/步，每次约 31 µs 固定开销 + 约 41 GB/s；FULL graph 里两 rank 的 token 数相同（DP padding）。
  - aiter custom AG（IPC 直读对端 + 信号）的固定开销是几 µs 级，dp 组上已经初始化好，但从来没被用上：trace 里没有任何 aiter 集合通信 kernel，CPU 侧只有 c10d send/recv（gloo DP 同步）。
- **改法。**
  1. 先查清 `all_gatherv` 为什么没走 `_can_use_aiter_ag_rs`。可能是 9c1d45c2 的条件不同，或者 `should_custom_ag` 对 int32 topk_ids / fp32 weights 的尺寸、对齐不通过。
  2. 在 `d_fp8_dispatch` 里，对 FULL graph 的均匀批把 fp8 hidden、scale、ids、weights 打成一个 bf16 view 的缓冲区，调用 `aiter_ar_comm.custom_all_gather`。
  3. `fp8_combine_g` 的 send/recv 交换改成"每个 rank 贡献发给对端的那半"的 custom AG：字节相同，逐位一致。
- **预期**：固定开销 31 → 约 10 µs，86 次约 −1.8 ms；如果 IPC 拷贝带宽高于 RCCL 的 41 GB/s，还有额外收益。合计 **−1.5…−3 ms（2–4%）**。
- **代价 / 风险**：小 patch（约 1 天，可以复用 `d_moe_overlap_bench.py` 的 DP2 环境做逐位一致检查 + 计时）。
  风险是 aiter IPC 在 graph 里的缓冲区注册（`register_graph_buffers`），以及 CU 读对端内存期间对其它 kernel 的影响（这里是串行链，影响小）。
- **steplog 判据**：截距 −1.5…−2 ms；如果带宽也提高，斜率还会再降约 0.003–0.008 ms/请求。trace 里应看不到 `ncclDevKernel` 出现在 MoE 层内。

### #2 共享专家推迟到 dispatch 量化之后（逐位一致，小 patch）

- **机制。** 第 1.2 节：路由 gate GEMM 与共享专家 gate_up 同时起跑，从 21 µs 拖到 59 µs，40 层约 1.5 ms。
- **改法。**
  - 在共享专家的 aux 流起点加一个 event：主流发完 dispatch 量化（`dynamic_per_group_scaled_quant`）之后再 record，aux 流 wait 这个 event 后才开始。
  - 这样共享专家只和 AG 重叠：RCCL kernel 占的 CU 很少，共享专家约 92 µs < AG 130 µs。
  - 挂点：`SharedExperts.maybe_forward_async`，或在 runner 里把它延后到 `_maybe_dispatch` 之后。
- **预期**：**−1.0…−1.5 ms（1.3–2%）**。如果 AG 被共享专家拖慢（d-moe-overlap 观察 (d) 有互拖），要扣掉，所以先做微基准。
- **风险。**
  - 生产用的分段执行器把 aux 流映射到哪个硬件队列，可能和经典执行器不同，竞争程度也可能不同。
  - 只能用同节点 A/B 的 steplog 截距判断，D 上不能抓 trace（rocprofiler + 分段执行器会死锁）。
- **备选**：把共享专家整段挪到 combine 窗口（RS 约 133 µs）里并行，效果相同。

### #3 D MoE GEMM1/GEMM2 现成变体微基准 → D 变体 patch

- **机制。** GEMM1 5.3 TB/s、GEMM2 4.8 TB/s（峰值 8）；镜像里有大量现成变体（第 3 节），decode 的 M 从没搜过。
- **预期。**
  - 参照 P 的 gemm2 搜索（最好的变体快 4–8%）：GEMM2 −5…−10% → −0.5…−1 ms。
  - GEMM1 如果有更好的 w / bnt 组合 −3…−8% → −0.6…−1.5 ms。
  - 合计 **−1…−3 ms**。
- **代价**：脚本约半天，加一次 burst（第 3 节）；patch 复用 `p_gemm2_variant.py`，加 D 映射。
- **数值**：atomic 累加顺序级（约 1 bf16 ulp），过 gsm8k。
- **steplog 判据**：截距下降（这部分是固定成本），斜率不变。
- **脚本已就绪（12-04，未运行）**：`w/scripts/d_moe_variant_bench.py` + `.sh`，运行方法、变体集合、只给 D 用的替换设计见 `d-moe-variants.zh-CN.md`。注意每 rank 的 hidden 是 5120。

### #4 D MoE dispatch 改 MXFP4（改数值）

- **机制**：AG 字节 5,328 → 2,768 B/token；AG 约 130 → 约 80 µs，43 层约 −2.2 ms。
- **改法**：D 腿开 `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1` + `VPD_P_FP4_DISPATCH2=1`（`d_fp8_dispatch` 会自动让位），或者用 `p_fp4_passthrough`。
- **要先确认三件事。**
  1. p_fp4_dispatch2 / mxfp4_quant_rt 在 FULL graph 下能否捕获（它是为 P 的 eager 写的）。
  2. a4w4 GEMM1 在 4096 / 2048 桶的耗时：现在的 a8w4 是专门为 D 调过的 kernel；a04 曾因 GEMM1 直接吃 MXFP8 从 554 µs 降到 408 µs，FP4 路径有可能回退。
  3. 反量化 → 再量化的额外 kernel，约 0.3–0.5 ms。
- **预期**：净 **−1…−2 ms**，不确定性大。改数值（GEMM1 激活从 fp8 变成 fp4，与 P 相同），**必须过 gsm8k**。GLM 上同一项是 +0.6%。
- **steplog 判据**：斜率约 −0.005 ms/请求（AG 字节与 token 数成正比）。

### #5 MoE sort 单 kernel（只改 env）

- `VLLM_ROCM_AITER_MOE_DISPATCH_POLICY=1`：opus 多阶段 4 个 kernel（约 28 µs/层）换成单 kernel。
- auto 在 2k token 时选了多阶段，说明 aiter 认为这时多阶段更快，所以收益方向不确定：**−0.6…+0.3 ms**。
- 只改 env，可以和其它候选一起做一轮筛选。排序结果的行顺序可能改变 GEMM2 的 atomic 累加顺序，所以要过 gsm8k。
- **判据**：截距变化。

### #6 GEMM2 列切分 + kick 的 combine 重叠（已有原型）

- d-moe-overlap 微基准：−1.3…−2.9 ms（RCCL），SDMA 版 −2…−4 ms。当时假设引擎里 RCCL 只有 9.4 ms，实测是 11.7 ms 且完全暴露，所以收益应偏上沿。
- 与 #1 部分重叠：#1 降低固定开销以后，可藏的部分变少。
- 工作量中高（aiter `_stage2_override` 私有钩子），建议在 #1、#3 之后再评估。

### 长期（需要写 kernel，暂不排）

- indexer mxfp4 logits（3.2 ms，约 2.4–3.3 TB/s 有效带宽）+ radix top-k（1.4 ms），随上下文增长：
  - 把 sglang#47897 的 gluon 思路移植到 mxfp4 K，预计 −1.5…−2 ms；
  - top-k 与 logits 融合，省掉 176 MB fp32 logits 的写回读出。
- mega_mhc 4.45 ms（约 2 TB/s）：带宽下限约为现在的 1/3，−2…−3 ms，需重写。
- lm_head 在线 FP8（目标 + 草稿 1.9 ms）：−0.8…−1 ms，改数值，中等代价。
- 路由 gate GEMM 自身（单独跑也要 21 µs，权重只有 3.9 MB）：换 `_rocm_fp32_router_gemm` 或 split-K，−0.4 ms。

## 5. trace 的代表性

- **步长一致。** trace 的步周期 76.2 ms（355 请求），同轮 steplog 350–399 请求档均值 77.3 ms；生产 A/220（k24 c960）在 354 请求时为 73.1 ms，A/230 为 73.7 ms。
  经典图执行器 + rocprofiler 大约慢 3–4%，主要是 kernel 时间，不是 launch 间隙（图内 GPU 空闲只有 1.3%）。
- **请求数偏高。** trace 每 rank 341–360 请求，c960 的平均为 303（A/220）。
  - MoE 在 trace 里走 4096 桶的行，≤341 请求的步走 2048 桶的另一套 kernel，但 steplog 在边界处没有跳变。
  - 与 token 成正比的部分在 303 请求时按比例缩小，固定部分（MoE GEMM 约 29 ms）占比更大：在 68 ms 步里约 43%。
- **执行器差异。**
  - 经典执行器把一条链分到 4 个硬件队列上，共享专家与路由 / AG 的并发由它决定。生产的分段执行器的队列映射可能不同，所以 #2 的幅度要以生产 A/B 为准。
  - RCCL 的完全暴露两种执行器相同：依赖链本身就是串行的。
- **样本。** 每 rank 39 步、3 s，两 rank 各项差 < 0.4 ms。上下文约 170k/请求，是 AgentX 稳态。

## 附：复现

```
cd opt/llying/vllm-1p1d-dsv41-aus-20261129
python3 -I scripts/d_step_breakdown.py ../../../w/logs/cr-A-240-k93-dprof-diag-1204T0211/trace-d/dp0_*.json.gz --skip-first 1 --layers
```

- 路由 GEMM 与共享专家的并发统计、AG / combine 的拆分，是本文用一次性 python 片段（stdlib）从同一份 trace 算出来的，口径见第 1.2 节。
- MoE 行名来自 decode.log 的 `[aiter] [fused_moe] using 2stage` 日志。
