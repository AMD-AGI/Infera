# P：wq_b 输出 2 GiB bf16 往返的融合（DSV4.1-Flash prefill，MI355X，2026-12-05，crusoe，只读分析 + 未上 GPU 的实现）

前作：AUS 的 `analysis/p-wqb-qnorm-fusion.zh-CN.md`（a01，"放弃"）。当时的理由之一是"单做 P 只降 TTFT"；现在 P 在 c1152 峰值约 95% 忙，P 步长缩短可以直接转成吞吐，所以重新评估，并按 AUS 的方案 (b) 把实现写出来。

数据：k95 P trace（`w/logs/cr-G-030-k95-prof-diag-1204T2058/trace-p`，k39 配置，32k 满步；rank0 10 步、rank1 5 步）。解析脚本是 `/tmp/wqb/{ext,stats,lay,after}.py`，复用了 `scripts/k39/p_step_breakdown.py` 的流式读取。
代码：镜像 vLLM 在 `src/img/vllm`，aiter 0.1.29 的解压源码在 `src/aiter-src-9c1d45c2`。

## 0. 结论

- **wq_b 之后没有 q RMSNorm**：`deepseek_v41/attention.py` 里 `apply_q_norm=False`，q_norm 在 wq_b 之前；trace 里也只有一次 `kernel.kd`（q/kv norm），位置在 wq_b 前面。
- k02 已经去掉了 wq_b 之后单独的 Q 处理：trace 里 wq_b 和 attention 之间只剩 24 µs 的 KV-only insert。
- 剩下的 2 GiB 往返是：GEMM 写 2 GiB bf16 q，Gluon attention（Q_RAW）再读 2 GiB，并在 kernel 内做 RoPE 和 e4m3 转换。Q_RAW 在本机实测比原生 fp8-q kernel 慢：16k 时每层 CSA +106 µs、SWA +70 µs，32k 时约翻倍。
- **选定方案 (c)：wq_b 的 GEMM epilogue 直接写出 attention 原生需要的 fp8 q**（按 bf16 舍入 → RoPE → ×q_scale_inv → 饱和 e4m3）。attention 改回镜像里原生的 fp8-q kernel。
  - 做法：vendored aiter FlyDSL mxpsh kernel，加一个 epilogue，只改 epilogue 部分。
  - **预计 P −0.2…−0.35 ms/层，即 −4…−7 ms 每 32k 步（−0.9…−1.6%）**；还要扣掉引擎兑现率（0.7–1.0）。
  - attention 之前的瞬时显存每层少 1 GiB。
  - 数值：nope 列应当逐位等于 stock（k02 之前）的 fp8 q；RoPE 列最多有极少数码差 1 个 e4m3 步长。需要 GATE=1。
- **未在 GPU 上验证**：kernel 是照着 aiter 里现成的 FlyDSL 写法（`gather_gemm_8wave` 的 `_pack_fp8` / BufferCopy8b、`ds_bpermute`、`fx.math.fma`）盲写的，只过了 py_compile。必须先跑单测。
- 搭车项（另算）：
  - qr 的 norm 和 MXFP8 量化合成一个 kernel：trace 实测 89 + 22 µs/层，约 −1.3 ms/步，可做到逐位一致。
  - wo_a → wo_b 之间的 MXFP8 量化：165 µs/层，即 3.3 ms/步。wo_a 是 opus C++ kernel，要把量化并进它的 epilogue，代价更高，下一步再看。

## 1. k95 trace：每个满层从 wq_b 到 attention 之间的 kernel（主队列，中位数，两 rank 一致）

| 顺序 | kernel | µs/层 | ms/步（20 层） | 说明 |
|---|---|---|---|---|
| 1 | `kernel.kd`（q/kv RMSNorm，Triton，bf16 输出） | 89 | 1.93 | 读 112 MiB、写 112 MiB，约 2.6 TB/s，偏慢 |
| 2 | `_kernel.kd`（qr 的 MXFP8 量化） | 22 | 0.53 | |
| 3 | **wq_b** `flydsl_mxpsh_128x256x128_F8_F8_B16_w2_x4_sk1_slrr_wb32x32` | **1365–1377**（均值 1378–1391） | **27.6–27.8** | 写 2 GiB bf16；2.0 PF |
| 4 | `fusedDeepseekV4FullCacheKernel<…,false,true,false>`（KV-only insert，k02） | 24 | 0.7 | 已经没有 Q pass |
| — | 有 indexer 的 3 层：indexer q 侧（mxpsh w0、q_rope_mxfp4 等）+ logits / top-k | — | 12–21 | 在 wq_b 和 attention 之间，不依赖 q |
| 5 | `_sparse_mla_fp8_…`（Gluon，Q_RAW，读 bf16 q） | 2413–2441（均值 2.33–2.37 ms） | 46.6–47.5 | |
| 6 | wo_a：opus `gemm_a8w8_mxscale_bpreshuffle_wave8` | 968–974 | 20.3–20.4 | 写 bf16 [M, 8192] |
| 7 | `_kernel.kd`（wo_a 输出的 MXFP8 量化，给 wo_b） | 159–165 | 3.3–3.4 | 读 512 MiB、写 264 MiB |
| 8 | wo_b：`flydsl_bpreshuffle_mxfp8_8w_256x256x128…k8192` | 983–993 | 20.2–20.4 | |

**wq_b 的瓶颈。**
- wo_b 的 FLOPs 和 wq_b 相同（2.75 TFLOP），只要 0.99 ms（2.8 PF）；wq_b 要 1.38 ms。
- 多出来的约 0.38 ms 来自两处：K 只有 1280，主循环很短；以及 2 GiB 的标量 bf16 存储（epilogue 每个 lane 每次写 2 B，见 `mxscale_preshuffle.py` 的多行 tile 分支）。

## 2. q 的完整路径（k39 生产路径）

1. `_split_qkv_and_norm`：MXFP8 checkpoint 不满足 `_wq_b_uses_aiter_block_scaled`，所以走基类的 Triton q/kv norm。
2. `_wq_b_proj` → `self.wq_b(qr)` → `RocmDotScaledMxfp8LinearKernel.apply_weights` → `rocm_mxfp8_block32_gemm_quant`，内部是 `mxfp8_e4m3_quantize` + `_aiter_gemm` → aiter `gemm_a8w8_blockscale_bpreshuffle` → 调表中的行（kernelId mxfp8）→ `run_gemm_a8w8_mxfp8_gfx950` → `flydsl_mxscale_preshuffle_gemm`（输出 dtype 只支持 bf16 / fp16）。
3. `.view(-1, 64, 512)` → `_fused_qnorm_rope_kv_insert`（k02：只插 KV，返回 bf16 q）。
4. `_plain_fp8_sparse_mla`（k02）→ aiter#7997 `sparse_mla_fwd(q_rope_positions=…)`。
   - 第 1–3 步现在都在 `rocm.py` 的 `_forward_csa2_full` / `_forward_csa2_reindex`，或基类的 `_prepare_and_attn` 里。

**stock（k02 之前）对 q 的运算。** `fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert` 的 Q 部分：
- bf16 → fp32；
- 第 448–511 列做 GPT-J RoPE：`fma(x, cos, x_partner * ±sin)`；
- ×q_scale_inv（per-tensor，值为 1）；
- 截到 ±448，RNE 转 e4m3。

Gluon Q_RAW 的 `rot_fp8` / `rope_fma` 照抄了这个顺序。这也是我们的 epilogue 要逐步对齐的参照。

## 3. 方案和估计（每 32k 步）

| 方案 | 内容 | 能省的 | 估计 | 结论 |
|---|---|---|---|---|
| (a) aiter 现成的 fp8 / norm epilogue | 查 `ops/flydsl/mxscale_preshuffle_kernels.py`（`_OUT_DTYPE_STR` 只有 bf16 / fp16）、8-wave kernel（只有 bf16）：**没有** | — | — | 只能自己 vendor，见 (c) |
| (b) 把 norm 融进下游 | wq_b 之后没有 norm；下游融合（RoPE + cast 进 attention）k02 已经做了，代价是 Q_RAW 变慢 | — | — | 不适用 |
| **(c) GEMM 直接写出 attention 原生格式的 fp8 q** | epilogue：bf16 舍入 → RoPE → ×q_scale_inv → e4m3；attention 回到原生 fp8-q kernel | GEMM：少写 1 GiB；attention：少读 1 GiB，去掉 Q_RAW 开销 | GEMM −0.05…−0.15 ms/层（取决于存储是否打包，pack 0 / 1）；attention −0.15…−0.21 ms/层（k02 单测 16k 实测 +70…+106 µs，按 32k 翻倍）；RoPE wave 的额外访存约 +0…0.03 ms/层 → **−0.2…−0.35 ms/层，−4…−7 ms/步** | **选定**，已实现，待单测 |
| (a') qr 的 norm 和 MXFP8 量化合并（输入侧） | Triton，按 vLLM `_q_kv_norm_quant_kernel` 改成行主序 e8m0 + ceil 规则 | 111 µs → 约 45 µs | −1.3 ms/步，逐位一致 | 搭车（AUS 原估计 −0.6…−0.9，trace 显示 norm 比估计的慢） |
| (d) wo_a 的 epilogue 直接输出 MXFP8 | opus C++ kernel，需要在 epilogue 里做 32 列 amax | 165 µs/层，另外少写 256 MiB | −3…−4 ms/步 | 代价高，下一步再评估 |

**为什么不能更多。** q 至少要以 fp8 写一次（1 GiB）。GEMM 和 attention 不能合并：sparse MLA 每个 program 只处理一个 token，在 attention 里重算 q 等于每个 token 读一遍 40 MiB 的权重。

## 4. 实现（env 门控，只用于 prefill，不重建镜像，未上 GPU）

**`w/instr/vendor/flydsl-mxpsh-q8rope/`**
- `mkvendor.py` 从 aiter 0.1.29 的 `kernels/gemm/mxscale_preshuffle.py`（blob 22993d47）生成 `mxscale_preshuffle_q8rope.py`（blob 761c17ff）。
- 每处改动都标了 "vpd q8"：
  - 新的 Constexpr `epi`（"q8" / "q8rope"）和 `epi_pack`（0 = 逐字节存储；1 = 4 个 lane × 4 行在 lane 间做 4×4 转置后写 dword）；
  - 新的 launcher `launch_gemm_epi`。cos|sin 表和 q_scale_inv 两个指针借用 kernel 参数里 `arg_out` / `arg_semaphore` 两个槽位，它们本来只给 split-K fused 用；
  - kernel 名后缀 `_q8ropep{0,1}`。
- RoPE 只在一个 wave 的列落在 ≥448 时执行：BN=256、4 个 wave，每个 wave 64 列，所以这个判断在 wave 内一致，没有分支发散。
  - partner 用 `ds_bpermute(lane^1)` 拿；
  - cos|sin 取自每步只 gather 一次的 [M, 64] fp32 表（32k 时 8 MiB）。

**`w/instr/p_wqb_fuse.py` + `.pth`**（`VPD_P_WQB_FUSE=1`）

挂在 `vllm.models.deepseek_v41.amd.rocm` 的 import hook 上，包装三处：
- `DeepseekV41ROCMAiterMLAAttention.forward`：用 thread-local 记下 positions；
- `_wq_b_proj`：条件都满足时，用同一个 `mxfp8_e4m3_quantize` 加 vendored GEMM（tile 与 stock 用同一条调表行）输出 fp8 [M, 32768]。条件：
  - ≥ 2048 token，有 metadata；
  - plain fp8 KV + aiter sparse MLA，非 PCP，gfx950，不在 capture 中；
  - wq_b 是 preshuffled 的 32x32 MXFP8 linear；
  - 这个 M 对应的调表行是普通 mxpsh kernel；
- `_fused_qnorm_rope_kv_insert`：包在 p_smla_rope 外层。q 是 fp8 时只做 KV-only insert，原样返回 q；k02 的 attention hook 收到 fp8 q 会交给原生函数。

其它细节：
- profile run 时用 128 行先编译一次 kernel；
- 出错时退回 stock bf16 q，并在本进程内永久关闭本模块；
- 两条路径都没有 collective，所以按 rank 各自退回不会让 DP 失步。

**单测 `w/scripts/p_wqb_fuse_test.{py,sh}`**（1 GPU，引擎镜像）：

| 段 | 内容 |
|---|---|
| A | hook 的包装顺序、kernel 加载、调表行 |
| B | M ∈ {2048, 16384, 32768, 30001}，pack ∈ {0, 1}。"q8" 与 stock bf16 的 cast 逐码相等；"q8rope" 与 stock fp8 q 比：nope 列逐码相等，RoPE 列差 1 步的码 ≤ 1e-4；另跑 QMAG=300 的饱和用例 |
| C | 分派与回退：小步、profile、insert hook 的 SWA cache 逐位一致、注入异常 |
| D | 一层端到端：new 对 stock 的 MXFP8 输出满足 2^-3 × max\|ref\|，行余弦 ≥ 0.999；同时打印 new 对 k39 |
| E | 16k / 32k 计时：GEMM 的 stock / pack0 / pack1、attention 的 raw 与 fp8、整层链 k39 → new 每层省多少（×20 = ms/步）、峰值显存 |

`WEIGHTS=real` 时读 checkpoint 中 `layers.3.attn.wq_b` 的真实权重。

**arm `w/arms/k47-k45-pwqbfuse.sh`**：k45 + `VPD_P_WQB_FUSE=1`，`WQB_PACK` 由单测结果决定，挂载 vendor 目录，强制 GATE=1，需要 DMOE_A4_TAG。

## 5. 风险

1. **kernel 未编译验证**：FlyDSL 的 API 是照 aiter 里同类 kernel 的写法用的，最可能出错的地方：
   - epilogue 里动态 `if` 包着闭包的写法；
   - dword 打包时的移位和 `ds_bpermute`；
   - `fx.math.fma` 用在 Vec 上。
   
   单测 A/B 失败时，本模块在引擎里会自动退回 stock（日志里有 "not usable" / "failed"），但不要排进队列。
2. **收益可能被 RoPE wave 吃掉**：RoPE wave 每个 lane 多出 256 次 cos/sin 读取和 128 次 bpermute，半数 tile 里有这样一个慢 wave。看 E 段 "q8 no-RoPE" 和 "q8rope" 两者的差。
3. **字节存储可能不比 bf16 标量存储快**（pack 0）：GEMM 一侧的收益主要靠 pack 1。即使 GEMM 一侧持平，attention 一侧仍有 −0.15…−0.2 ms/层。
4. **每个新 tile / M 组合第一次都要 JIT**：profile run 只预热满步那一行；非满步的 M 如果调表行不同，第一次遇到时会编译，或者直接走 stock。
5. **数值**：RoPE 列的 FMA 收缩顺序要与原生 op 一致。不一致时只会有极少数码差 1 步，和 k02 是同一级别，GATE=1 能覆盖。

## 6. 下一步

1. 先在 burst 上跑单测：`srun --jobid=<job> --overlap -w <node> -N1 bash scripts/p_wqb_fuse_test.sh wqb1 WEIGHTS=real`（单 GPU，约 10–15 分钟）。
2. 单测 PASS，且 E 段 32k 每层省 ≥ 0.15 ms 时，排 k47 与 k45 同节点对比（GATE=1），在当前峰值并发下看 P 满步拟合和吞吐。
3. (a') qr 的 norm 和量化合并可以与 k47 同轮搭车；(d) wo_a 输出 MXFP8 另行评估。
