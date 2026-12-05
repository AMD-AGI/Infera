# mHC 加速（k39 候选 #2）：roofline、瓶颈与方案（2026-12-05，crusoe，只读分析，未上 GPU）

数据：k95 trace（`w/logs/cr-G-030-k95-prof-diag-1204T2058/trace-p`、`trace-d`，dp0）。P 取 12 个 32k 满步，D 取 46 步（每 rank 321 请求 / 963 行）。kernel 源码取自镜像层 `e54ad229d016`（aiter 0.1.29），解到 `src/aiter-src-9c1d45c2/`（`src/img/` 属 root 不可写；属不可信数据，只读不执行）。解析脚本在 `/tmp/mhc_k/`（`mt.py`、`steps.py`、`win.py`、`co.py`），没有写回 `scripts/`。

## 0. 结论

1. **k39 文档的预期偏乐观。** "mHC −40…50%、端到端 +2.8…3.1%" 不现实。按实测的流式带宽上限（同一 trace 里 `mhc_post_kernel` 跑到 5.8 TB/s）算：
   - P：主体 38 次 post seam 的理论可省上限约 8 ms，现实可省 5–6 ms；另有入口 seam 3.4 ms（外加 2 ms 拷贝）可省。合计现实 **P −5…−11 ms（1.2–2.5%）**。
   - D：**−0.8…−2 ms（1.2–3%）**。
   - 全做完，端到端约 **+0.8…+2%**。
2. **最大、最便宜的一项不在 Mega-MHC 本身，而在第 0 层入口 seam。**
   - 它走 TileLang 路径：先用折叠 fn 投影 2-D embedding，再用一个 96 线程 block/token、串行 Sinkhorn 的 `mhc_pre_big_fuse`，最后单独做 RMSNorm 和量化。
   - P 每步 3.85 ms（不含前面 2.36 ms 的 expand 拷贝）。D 每步 1.35 ms（`big_fuse` 1.25 ms，与 Engram 查表同时运行，被拉长）。
   - 其余 79 个 seam 都是单个 Mega-MHC launch。改法是让第 0 层走它自己已有的 3-D 分支（DSpark 已经这样用），即 Mega-MHC no-post：P 约 0.44 ms，D 约 25 µs。
   - 补丁已写：`w/instr/mhc_l0_mega.py`。
3. **P 主体（Mega-MHC large 变体）是占用率 / 延迟受限，不是带宽受限，也不是同步受限。**
   - 只跑到 4.25 TB/s，约为 5.8 TB/s 的 73%。
   - 原因：LDS 154 KiB（暂存 3584 列 collapse），每 CU 只能放 1 个 WG（4 wave，每 SIMD 1 个）。每个 16 token 的 tile 串行做"流式读 → 规约 / Sinkhorn → 归一化写回"，下一 tile 的读不能与上一 tile 的尾段重叠，共 8 轮。
   - 没有 grid 级同步（split=1）。Sinkhorn 4×4×20 次迭代的算力可以忽略。
4. **D 主体（mid1024，split 4）是延迟 / 同步受限，只跑到约 3.0 TB/s。**
   - grid 正好 256 个 WG，每个 WG 只读约 0.2 MB 激活，但要读 0.5 MB 的 fn（来自 L2）。
   - 每个 WG 还要经过 split-K 计数器交接、Sinkhorn、归一化这几段串行流程。
   - **新发现：超过 1024 行有断崖。** 1025–2048 行用 mid2048（split 2，只用 144–160 个 CU），每次 45–48 µs；963 行时只要 33 µs。
   - 生产 c1152 时 D 每 rank 342–400 请求，即 1026–1200 行，正好落在断崖上：每步 mHC 约 +0.9 ms（k95 trace 是 963 行，看不到这一点）。
5. **正确性隐患。** 镜像 aiter 早于 aiter#8694。#8694 修复了 gfx950 上 packed FP32 `op_sel` 的问题：同一 SIMD 上另一个 wave 在跑 MFMA 时，`v_pk_fma_f32` 在 lanes 48..63 读到 0，导致 collapse 丢掉一个 stream 项。该问题发生在 `large_tiles` / `distributed_tiles` 的 collapse 中。我们的 P / D 都有 aux 流 GEMM 与 mHC 并发。gsm8k 目前正常，但这是回移上游 kernel 的又一个理由。

| # | 方案 | 节省 P / D（ms/步） | 代价 | 单独端到端（c1152） |
|---|---|---|---|---|
| 1 | **第 0 层入口 seam 改走 Mega-MHC no-post**（`VPD_MHC_L0=1`，补丁已写） | P −3.4（再加 `cat` 拷贝 −2）/ D −0.3…−1.3 | 0.5 天：单测加一次同节点 A/B | +0.3…+1.1% |
| 2 | **D 1025–2048 行断崖**：用 generic split 4/5 或 FlyDSL 4/5 路切分代替 mid2048 | D −0.6…−0.9（仅 >1024 行的步，即生产 c1152） | 微基准已写；小补丁 1–2 天；不行则新增 HIP 变体（约 1 周） | +0.3…+0.4% |
| 3 | 回移上游 aiter `mega_mhc.cu`（#7818 large-M ping-pong，#8694 / #8663 / #8840），另起模块名做 JIT | P −2（large post 约 −7%）/ D −0.05；同时修 #5 的隐患 | 2–4 天（源码挂载、构建、gsm8k） | +0.1% |
| 4 | P 32k 改用 aiter 自带的 FlyDSL Mega-MHC（64 token tile、nt load；镜像里有，vLLM 没接） | 未知（只有微基准能定），≥10% 才值得做：P ≥ −3 | 1 天补丁（微基准已写） | ≤ +0.4% |
| 5 | 新写 large-T kernel（persistent，跨 tile 双缓冲，LDS ≤ 64 KB 使每 CU 2 个 WG，BM32 共享 fn） | P −5…−6（包含 #3 的那部分） | 1–2 周 | +0.2…+0.4% |
| 6 | Engram 层（1、14）把 `mhc_post` 加 Engram 注入并进 no-post seam | P −0.5…−1 / D ≈0 | 中高 | <0.1% |
| 7 | P 末端 `hc_collapse` 加 norm 只算需要 logits 的行（现在算全部 32k 行） | P −0.4 | 低，但要核对 MTP / DSpark 的隐状态缓冲 | <0.1% |

建议顺序：
1. #1 先做：单测 `scripts/mhc_test.sh`，然后同节点 A/B，基线加一个变量 `VPD_MHC_L0=1`。
2. 同一次微基准顺带给出 #2 / #4 的数据。
3. 第二轮做 #2，配 k39 的 #1（D combine 重叠）。
4. #3 / #5 需要编译 kernel，排在 #1、#2 之后。

## 1. 本模型的 mHC 具体算什么

- 配置：`hc_mult=4`，`hc_sinkhorn_iters=20`，`hc_eps=1e-6`，`rms_norm_eps=1e-20`，hidden 5120，40 层。
- 每层两个 seam（attn、ffn）。每个 seam 有自己的 `hc_*_fn`（24 × 20480，fp32）、`hc_*_base`（24）、`hc_*_scale`（3），`hc_post_alpha=2`。
- **delayed / single-pass seam**（`DeepseekV4DecoderLayer.forward`，`amd/model.py:410-560`；kernel 文档见 `aiter/ops/flydsl/kernels/mega_mhc.py` 文件头）：
  - `R'_j = post_j·y + Σ_h comb[h][j]·R_h`：新残差，4 路 bf16。`y` 是上一子层的输出。
  - `mixes = flatten(R')·fnᵀ`（24 个），`rstd = rsqrt(mean(R'²)+eps)`。
  - `pre' = σ(mixes[0:4]·rstd·s0+b)+eps`，`post' = 2σ(…)`。
  - `comb' = Sinkhorn(softmax(mixes[8:24]…))`，共 20 次行 / 列归一化。
  - `x1 = Σ_j pre_j·R'_j`，用的是**上一 seam 带过来的 pre**，所以投影和 collapse 可以一遍扫完。
  - `out = RMSNorm(x1)·w`，可选 MXFP8（ue8m0，每 32 元素）。
- 每 token 最少字节：
  - post seam：读 R 40,960 + y 10,240，写 R' 40,960 + norm 10,240，共约 **102.6 KB**；MXFP8 输出再加 5.28 KB，共 **107.9 KB**。
  - no-post（Engram 层 / 入口）：约 56.5 KB。
  - FLOPs：2×24×20480 ≈ 1 MFLOP/token（hi/lo bf16 MFMA，实际约 1.5 倍）。
  - 算术强度约 10 FLOP/B，远低于拐点（约 300），**本质上是访存受限**。
- fn 权重：打包后的 bf16 hi/lo 为 1.97 MB，每个 16 token tile 要从 L2 读一遍。32k 时约 4 GB 的 L2 流量，对应 3.4 GB 的 HBM 流量。在 L2 带宽（约 39 TB/s）下，这只占约 0.1 ms，不是瓶颈。
- P 调用：20 个满层，共 40 个 seam：
  - 第 0 层 attn 是入口 seam（TileLang）；
  - 第 1、14 层 attn 是 Engram seam，`mhc_post` 加 no-post Mega；
  - 其余 37 个，加上 Engram 层的 ffn，共 38 个 post Mega（20 bf16 + 18 mxfp8）。
  - 第 20–39 层是 replay 层，只跑末尾行（Mega V1 / V7 / V9 / V10 / V11-P4），合计约 1.1 ms/步。
  - 步末还有一次 `hc_collapse` 加 norm。
- D 调用：40 层，共 77 个 post Mega（40 bf16 + 37 mxfp8）、2 个 no-post（Engram）、1 个入口 seam（TileLang），以及 6 个小 `mhc_post` 和 3 个 mean（DSpark aux）。

## 2. Roofline（实测 vs 下限，下限按 5.8 TB/s 计）

| kernel（P 32k 行） | 次/步 | µs/次 | ms/步 | 字节/次 | 达到带宽 | 下限 µs | 可省上限 ms/步 |
|---|---|---|---|---|---|---|---|
| Mega V11 post bf16（S3584，2048 WG×256 线程，LDS 154 KiB，VGPR 226） | 20 | 791 | 15.8 | 3.36 GB | 4.25 TB/s | 580 | 4.2 |
| Mega V11 post mxfp8 | 18 | 829 | 14.9 | 3.54 GB | 4.26 TB/s | 610 | 3.9 |
| 入口 seam：`hc_prenorm_gemm_block_m_tilelang` | 1 | 2,082 | 2.08 | 0.34 GB（读 x） | 0.16 TB/s | — | 见 #1 |
| 入口 seam：`mhc_pre_big_fuse_tilelang` | 1 | 1,249 | 1.25 | 1.68 GB | 1.3 TB/s | — | 见 #1 |
| （入口另有：expand 拷贝 2.36 ms、`rms_norm` 0.33、量化 0.19，不计入 mHC 类） | 1 | | 2.88 | 1.68 GB（拷贝） | 0.7 TB/s | 290 | 见 #1 |
| `mhc_post_kernel`（Engram 层） | 2 | 520 | 1.05 | 3.02 GB | **5.8 TB/s** | 520 | 0 |
| Mega V11 no-post mxfp8（M32，1024 WG） | 2 | 442 | 0.88 | 1.85 GB | 4.2 TB/s | 320 | 0.25 |
| `_hc_head_reduce_store`（步末 collapse） | 1 | 364 | 0.36 | 1.68 GB | 4.6 TB/s | 290 | 0.07（#7 可去掉） |
| replay 层小 Mega | 约 46 | 9–85 | 1.1 | — | 小行数，延迟受限 | — | — |
| **合计 mHC** | | | **37.5** | | | | |

| kernel（D 963 行） | 次/步 | µs/次 | ms/步 | 字节/次 | 达到带宽 | 下限 µs |
|---|---|---|---|---|---|---|
| Mega V9 post bf16（mid1024，split 4，256 WG×512 线程，LDS 122 KiB） | 40 | 32.4 | 1.30 | 98.8 MB | 3.05 TB/s | 17（现实约 24） |
| Mega V9 post mxfp8 | 37 | 33.5 | 1.24 | 103.9 MB | 3.10 TB/s | 18（现实约 25） |
| 入口 `hc_prenorm_gemm_tilelang` 加 `mhc_pre_big_fuse_tilelang` | 1 + 1 | 90 + 1,254 | 1.35 | 49 MB | <0.04 TB/s | 25（no-post Mega） |
| Mega V9 no-post mxfp8 | 2 | 24.6 | 0.05 | 54.5 MB | 2.2 TB/s | 9 |
| `mhc_post` / mean / `hc_head` | 10 | 8–17 | 0.16 | | | |
| **合计** | | | **4.1** | | | |
| （生产 1026–1200 行：Mega V10 mid2048，split 2，144–160 WG） | 77 | **45–48** | **约 3.6** | 105–123 MB | 2.6 TB/s | 约 30 |

断崖的证据：P trace 里 replay 层的 V10 调用，grid 144 对应 1025–1152 行，每次 45.0–48.2 µs；grid 160 对应 1153–1280 行。aiter#8694 的表也是 1024 行 34.3 µs、1152 行 45.7 µs。

## 3. 瓶颈诊断

- **P large 变体（V11 post，`large_tiles<16, 3584, 2>`）。**
  - 资源占用来自镜像 `.so` 的 code object 元数据：LDS 157,696 B，VGPR 218–226，block 256，因此每 CU 只能放 1 个 WG。
  - 每个 tile 只预取 1 个 k-step，每 CU 在途字节约 24 KB。
  - tile 尾段串行执行：跨 wave 规约、Sinkhorn、`finish_last_split` 归一化（3584 列从 LDS 取，1536 列写 HBM 再读回）。尾段期间这个 CU 不发 HBM 读。
  - 估算：每 tile 约 99 µs，其中纯流式约 72 µs，与 73% 带宽吻合。
  - aiter 自己的 S0（不暂存）变体：LDS 43 KB，每 CU 可放 2 个 WG，但 x1 要整行往返 HBM。现在只在 grid 不是整轮时才用，32k 正好整轮，不会选到它。
- **D mid1024。**
  - split 4 加计数器：`distributed_tiles` 的最后到达者做 Sinkhorn 并发布。
  - grid 256 个 WG 刚好一轮，每 WG 512 线程，LDS 122 KB。
  - 每个 WG 的流式量很小（读激活约 0.2 MB，读 fn 0.5 MB），固定段（启动、split 交接、Sinkhorn、归一化）占比大。
  - 主要受延迟 / 同步限制，3.0 TB/s 已接近这种结构的上限。
  - 再省得要缩短固定段（#8694 / #8663 之类），或换一种 split 方式。
- **mid2048 断崖。**
  - 断言 `((blocks+7)/8)·split ≤ 32` 要求每 CU 一个 WG。
  - H=5120 只允许 split ∈ {1, 2, 4, 5, 8, 10, …}，所以 1025–2048 行只能用 split 2（144–256 WG，1152 行时只占 144 个 CU）。
  - generic 变体（LDS 26.6 KB，VGPR 约 118）没有这个限制，可以用 split 4 / 5 填满 GPU。FlyDSL 的 `NUM_KSPLIT` 4 / 5 配置也一样。这两条都要靠微基准确认。
- **入口 seam。** 慢在实现：TileLang `big_fuse` 每 token 一个 96 线程 block，Sinkhorn 只用 32 个 lane 串行；block-M=2 的 prenorm GEMM 在 32k 时只有 0.16 TB/s。
  - D 里它和 Engram 查表（q6，两次共 1.52 ms）同时运行：同一时段的 expand 拷贝 39 MB 用了 97 µs，prenorm 94 µs，`big_fuse` 1.22 ms 与查表同时结束。
  - 所以 D 能省多少，取决于入口变快后查表是否会暴露：第 1 层 Engram post 目前在 3.63 ms 开始，查表在 2.24 ms 结束，余量 1.39 ms。

## 4. 现有替代方案

- **vLLM#69017（FlyDSL post-pre seam / aux / 尾段）**：
  - prefill 32k：规则只接受 seam 129–256 行、aux ≤1024 行，32k 时 seam 替换 0 次。
  - 尾段 collapse 加 norm 不限行数，P 最多省约 0.1 ms。
  - 结论与 `d-mhc-flydsl.zh-CN.md` 相同：不做。
- **aiter FlyDSL Mega-MHC（`aiter.ops.flydsl.flydsl_mega_mhc`，镜像自带，vLLM 没接）**：
  - 同一 seam 语义，量化规则与 HIP 相同（`ceil_pow2(amax/448)`，行主序 E8M0）。
  - ≥ 64×CU（16,384）token 时用 64 token tile，4 个 wave 共享 fn tile，fn 的 L2 流量降到 1/4；字节数超过 MALL 后加 `SEG128` 和 nt load / store。
  - 可以用 `config=` 覆盖参数（BLOCK_M / WARP_SPLIT / NUM_KSPLIT / TILE_K / X1_LDS_SLOTS / NT_*），**不用重编 C++** 就能调参。
  - 没有公开的 32k 数据，已放进微基准 C。
- **上游 aiter（快照之后）**：
  - #7818（11-19 合入）：large-M ping-pong 和任意 T 的 split tail。16k post 361.6 → 335.5 µs（−7.2%），8k −6.6%；不规则 T 最多 −34%（我们的 P 正好 32k，只有 −7% 这部分）。
  - #8694（11-26）：post192 / mid768、split-K 尾段缩短、lanes 48..63 正确性修复。1024 行 1.02×，1152 行 1.01×。
  - #8663：mid256 小改动。
  - #8840：9–128 行 small-M。
  - 都没有改 1025–2048 行（main 仍是 mid2048 split 2）。
  - vLLM main 通过 #65992 接 `mega_mhc`，没有新的 large-T 路径。
- **Triton / TileLang 参考**：
  - aiter Triton `mhc_fused_post_pre_delayed_rmsnorm` 是 Mega 之前的路径（gfx950 上 vLLM 已改用 Mega）。
  - vLLM TileLang（`model_executor/kernels/mhc/tilelang_kernels.py`）就是入口 seam 现在用的、最慢的那条。
  - 都不比 Mega 好。

## 5. 首选 #1 的实现与验证计划（已写，未上 GPU）

- **补丁 `w/instr/mhc_l0_mega.py` 加 `.pth`**（用 `EXTRA_INSTR="mhc_l0_mega"` 挂载，`VPD_MHC_L0=1` 打开）。
  - 包装 `DeepseekV4DecoderLayer.forward`。条件：`residual is None`，`pre_mix is None`，x 为 2-D，`use_mega_mhc`，`fuse_seam_norm`，`hc_attn_fn_packed` 已打包，`mono is None`。
  - 满足时把 x 换成 `x.unsqueeze(1).expand(-1,4,-1).contiguous()`，也就是原 2-D 分支本来就会做的那次拷贝，然后照常调用原 forward。
  - 原 forward 于是走 `residual is None and x.dim()==3` 分支：`attn_pre_fn`（`attn_seam_mxfp8` 时为 MXFP8），即 Mega no-post，identity pre（选 stream 0），未折叠的 `hc_attn_fn` 加打包版本，attn RMSNorm 在 kernel 内完成，并且跳过单独的 `attn_norm`。
  - 这与 DSpark 处理 embedding 的方式相同。
  - FULL graph：同一步、同一 stream 上已有 Engram no-post 调用，token 数相同，scratch 已预热。
  - `VPD_MHC_L0_EXPAND=cat` 把拷贝换成 `torch.cat([x]*4,-1)`，逐位相同。先不开，等单测 B 节证明更快后作为下一轮的单一变量。
- **数值**：
  - 数学上相同：参考实现就是对 4 份相同拷贝做投影，折叠 fn 只是先求和。
  - 24 个 mixes 由 fp32 TileLang 在 5120 维上算，改为 bf16 hi/lo MFMA 加 fp32 累加在 4×5120 维上算，相对差约 1e-6，与其余 79 个 seam 是同一个 kernel、同一精度。
  - sqsum 按 4H 取均值，与原来相同。
  - collapse 等于 x，逐位相同。norm 和量化与其他 seam 一样在 kernel 内完成。
  - 结论：不是逐位一致（门控差在 fp32 舍入级，layer input 差 ≤1 bf16 ulp）→ 首轮 GATE=1（gsm8k）。
- **单测 `w/scripts/mhc_test.sh <name>`**（单卡，镜像内，读取 checkpoint 第 0 / 2 层的真实 hc 权重和 embedding 行；已过 `bash -n` 和 compile）：
  - A 节（门控）：hook 已安装、资格判断、post / comb / next_pre 与 fp64 参考差 ≤5e-5（并打印原路径误差做对照）、layer input 与 fp64 RMSNorm 差 ≤1 ulp、MXFP8 scale 逐位相同、码值 ≥1−1e-4 一致、残差等于 4 份 x、graph 重放与 eager 一致。另外在 963 / 1152 / 4096 / 32768 行计时：原路径 vs Mega（expand / cat）。
  - B 节：expand 与 cat 的拷贝计时。
  - C 节：post seam 扫描，覆盖 963–32768 行，stock vs generic split 2/4/5/8 vs FlyDSL auto 加 5 组配置，bf16 / mxfp8，与 stock 输出对比，输出每步节省估计（P：20 + 18 次；D：40 + 37 次）。它决定 #2 / #4 做不做。
- **A/B**：同节点，基线 vs `EXTRA_INSTR+=mhc_l0_mega VPD_MHC_L0=1`。
  - 判据：P 满步拟合截距 −3 ms 左右（看 `steplog-p`）；D 分档步长 −0.3…−1.3 ms；`prefill.log` / `decode.log` 里有 `[mhc_l0_mega] ... -> Mega-MHC no-post`。
  - 再抓一次 D profile，确认 Engram 查表是否因此暴露（第 1 层 Engram post 前出现空等）。

## 6. #2 / #3 / #5 的做法（简）

- **#2（D 断崖）**：先看 C 节在 1056 / 1152 / 1280 行的结果。
  - 如果 generic split 4/5 或 FlyDSL 4/5 路切分 ≤ 38 µs，就写 `instr/d_mhc_mid2k.py`：在 `rocm_aiter_ops._mega_mhc_seam` 里对 1025–2048 行传显式 `workspace`。
    - generic：每个捕获尺寸、每个 stream 在捕获前 `prepare_mega_mhc(split_k=k)`，按 (T, stream) 缓存；与 vLLM 共享 scratch 的串行约束相同。
    - FlyDSL：传 fp32 fn 和 `config`。
  - 数值：与 stock 对比，C 节已打印 mismatch，属规约顺序级；首轮 GATE=1。
- **#3（上游回移）**：
  - 把上游 `csrc/kernels/mega_mhc.cu`、`include/mega_mhc.h`、`pybind/mega_mhc_pybind.cu` 和 `aiter/ops/mega_mhc.py` 放到 `instr/vendor/aiter-megamhc-<sha>/`。
  - 用镜像里的 hipcc 编成新模块名 `module_mega_mhc_stream_h5120_up`：照 `optCompilerConfig.json` 的配方加 `-DMHC_HIDDEN=5120`。
  - 补丁替换 `_native_launcher`。
  - 风险：上游 `.cu` 可能依赖新版 `aiter_opus_plus.h` / opus 头文件，需要一并挂载。
  - 验证：上游 `op_tests/test_mega_mhc.py`，加 C 节，加 gsm8k。
- **#5（新 large-T kernel）**：
  - 256 个 persistent WG，每个顺序处理 8 个 tile。
  - tile i 的门控 / 归一化尾段期间，预取 tile i+1 的 R / y（双缓冲寄存器或 LDS）。
  - collapse 暂存上限 2048 列，使 LDS ≤ 64 KB、每 CU 2 个 WG；其余列放寄存器（#7818 的做法）。
  - BM=32 共享 fn 操作数；nt load / store。
  - 目标 5.3 TB/s：bf16 约 634 µs，mx 约 667 µs，**P −6 ms**。
  - 单测沿用 C 节与 stock 逐输出比较（门控 ≤1e-5、R' 逐位相同、norm ≤1 ulp），再加 #8694 的"同 SIMD 并发 MFMA"压力测试（另起一个 stream 跑 GEMM）。

## 7. 本次写的文件

- `w/instr/mhc_l0_mega.py`、`w/instr/mhc_l0_mega.pth`（`VPD_MHC_L0=1`，`VPD_MHC_L0_EXPAND=expand|cat`）。
- `w/scripts/mhc_test.py`、`w/scripts/mhc_test.sh`（`GPU=<i> bash scripts/mhc_test.sh <name>`，约 10–25 分钟）。
- `src/aiter-src-9c1d45c2/`：aiter 0.1.29 的 python、`aiter_meta/csrc`、hsa csv，以及 `module_mega_mhc_stream_h5120.so`（用来读取 kernel 资源）。均为不可信数据，只读。
- 没有提交，没有排队，没有上 GPU。
