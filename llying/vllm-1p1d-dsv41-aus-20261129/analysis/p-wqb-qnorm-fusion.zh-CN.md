# P：wq_b 输出 → q RMSNorm → fp8 融合的可行性（DSV4.1-Flash prefill，MI355X，2026-12-05，只读分析）

来源：LOG 12-05 06:30 一节（"wq_b 输出（2 GiB bf16 / 层）与 q RMSNorm + fp8 输出融合（P 约 −8…−12 ms）"）。这个估计出自 `analysis/dense-gemm-tuning.zh-CN.md` §5.1。
k39 的 P 满步分解见 `analysis/k39-step-breakdown.zh-CN.md` §2：wq_b `flydsl_mxpsh_128x256x128_w2_x4_sk1` 每层 1.38 ms，20 个满层合计 27.6 ms / 449 ms。

代码依据：
- vLLM nightly 9c1d45c2，源码在 `/perf_apps/liyingli/bench_agentx/vllm-src-9c1d45c2/vllm`，下文简写为 `vllm/`。
- aiter 0.1.29，源码在 `/perf_apps/liyingli/bench_agentx/aiter-src-9c1d45c2/aiter`，下文简写为 `aiter/`。`_version.py` 为 0.1.29，与镜像一致。
- 我们的 `w/instr/p_smla_rope.py`（k02），以及 `w/instr/vendor/aiter7997-b7c8a1cc/`。

本次只读代码，没有用 GPU，也没有跑引擎。k95 trace 在另一个集群上，本机没有，所以下面每个 kernel 的耗时都是按字节数估算的，或者引用已有文档。

## 0. 结论

**1. 原题的融合不做（no-go），因为前提不成立。**
- DSV4.1 在 wq_b **之后没有 q RMSNorm**。V4.0 才有逐头 RMSNorm（不带权重）。V4.1 的 q_norm 作用在 wq_b **之前**（q_lora_rank = 1280 那一维），见第 1 节。
- wq_b 之后原来那一遍 Q 处理（RoPE + fp8 转换）在 k39 里已经被 k02（`p_smla_rope`）去掉了：sparse MLA 直接读 bf16 q，在寄存器里做 RoPE 和 fp8 转换。
- 所以 −8…−12 ms 这个估计不成立。它默认"下游还会再读一遍 2 GiB"，还默认"输出可以完全不写"。实际上 q 至少要以 fp8 写出 1 GiB。

**2. 还剩下的可做空间有两项，都比原估计小。**

| 方案 | 做什么 | 每步节省（P 32k 满步） | 端到端 | 代价 | 数值 | 建议 |
|---|---|---|---|---|---|---|
| (a) qr 的 RMSNorm + MXFP8 量化合成一次 | wq_b **输入侧**：qr 的 RMSNorm 和 MXFP8 量化合成一个 kernel，attention 的 wq_b 和 indexer 的 wq_b 共用这份结果 | −0.6…−0.9 ms（0.15–0.2%） | ≈ +0.05%（低于噪声） | 约 1 天（Triton，改写现成 kernel） | 可做到逐位一致 | **做，但只作搭车项**，不单独占一轮 |
| (b) wq_b GEMM 的 epilogue 做 RoPE 并直接输出 fp8 q | GEMM 直接写出 RoPE 后的 per-tensor fp8 q（scale = 1），attention 改回读 fp8 q | −4…−8 ms（约 −1…−1.8%），中位估计约 −5 ms | c1152 约 +0.1…+0.3%，峰值约 0；TTFT −0.1…−0.2 s | 4–6 天（改 FlyDSL kernel，vendored） | 与 k02 同级：偶尔差 1 个 e4m3 码，需 GATE=1 | **有条件做**：先跑第 4.1 节的探针，达标后再排进 P 侧那一项 |
| (c1) GEMM 和 attention 合成一个 kernel | q 不落 HBM | — | — | 不现实 | — | 不做 |
| (c2) FlyDSL GEMM 的 bf16 输出改成宽存储 | 所有 bf16 输出的 GEMM 都受益 | 未知 | — | 改 kernel | 逐位一致 | 和 (b) 共用同一个探针，看到数字再说 |

**3. 优先级。**
- k39 的结论是"单独做 P 项只会降 TTFT，要和 D 项成对推进"。
- (b) 在 P 侧候选里排在 #3（48k 步）和 #5（共享专家窗口）之后，可以作为下一轮 D 项的配对 P 项。
- (b) 的附带好处：每个满层的瞬时激活少 1 GiB（32k 时 2 → 1 GiB；48k 时 3 → 1.5 GiB），对 #3（48k 步加 GMU 0.90）的显存余量有帮助。

**4. 主要风险。**
1. (b) 要改 aiter 的 FlyDSL kernel，而且要私有 vendor（模式和 k02 相同），新变体在每个 worker 的第一步会 JIT 编译。
2. 现在 epilogue 是逐元素标量存储，改输出 fp8 后，如果不把存储打包成宽存储，GEMM 那一侧的收益可能接近 0。
3. 数值不逐位一致，需要 GATE=1。
4. 单测里测到的收益在引擎里会被 aux 流重叠吃掉一部分。k02 是个反例：它的单测（按 ×20 层修正后）−4.1…−4.9 ms，引擎实测 −5.5 ms，基本全部兑现。但这一点不能保证对 (b) 也成立。

## 1. wq_b 之后现在的算子序列（k39 生产路径，每个满层，32,768 token/rank）

**配置。**
- P：TP1 / DP2。每 rank 64 个头，head_dim 512，其中 rope 64 维（第 448–511 列，GPT-J 成对）。
- `--kv-cache-dtype fp8_e4m3`，aiter sparse MLA，eager 模式。
- 模型维度：q_lora_rank = 1280，head_dim = 512。fused_wqa_wkv 的 N = 1792 = 1280 + 512；wq_b 的 N×K = 32768×1280（`dense-gemm-tuning` 第 1 节表）。

**代码路径。**
- 层的定义：`vllm/models/deepseek_v41/attention.py:474`，`self.q_norm = RMSNorm(self.q_lora_rank)`。
- `:475-482`，`wq_b = ColumnParallelLinear(q_lora_rank, n_heads*head_dim)`。
- CSA 层（有 compressor）：`vllm/models/deepseek_v41/amd/rocm.py:791-802`，`default_chain`：
  `_fused_wqa_wkv_gemm` → `_split_qkv_and_norm` → `_wq_b_proj(...).view(-1, 64, 512)` → `_fused_qnorm_rope_kv_insert`。
- 只有 indexer 的层：`rocm.py:858-862` 同上；没有 indexer 的层走基类 `attention.py:959-963`。

| # | 算子（kernel） | 代码 | 读 | 写 | 是否已融合 |
|---|---|---|---|---|---|
| 1 | q / kv RMSNorm（Triton `fused_q_kv_rmsnorm`，bf16 输出） | `rocm.py:928-934` 不满足条件时退回基类 `attention.py:904-935`。ROCm 上 `can_fuse_query_quant` 直接返回 False（`deepseek_v41/common/ops/query_quant.py:150`）；`_wq_b_uses_aiter_block_scaled` 只认 `Fp8BlockScaledMMLinearKernel`（`rocm.py:884-910`），MXFP8 checkpoint 不满足 | qr_kv 112 MiB | qr 80 MiB + kv 32 MiB（bf16） | 不融合 |
| 2 | qr 的 MXFP8 量化（vLLM Triton `_mxfp8_quant_triton_kernel`，1x32 e8m0，`ceil(log2(amax/448))`） | `rocm_native.py:607-615` → `rocm_block32_gemm.py:379-406`（大 M：`mxfp8_e4m3_quantize` + `_aiter_gemm`）；kernel 在 `mxfp8_utils.py:116-182` | 80 MiB | 40 MiB + 1.25 MiB scale | 不融合 |
| 3 | **wq_b GEMM**（aiter FlyDSL `flydsl_mxpsh_128x256x128_w2_x4_sk1`，fp32 累加，**bf16 输出**） | `rocm_block32_gemm.py:882-898` `_aiter_gemm` → `aiter.gemm_a8w8_blockscale_bpreshuffle` → `aiter/ops/gemm_op_a8w8.py:1242-1271` → `aiter/ops/flydsl/kernels/gemm/mxscale_preshuffle.py` | A 40 MiB + W 40 MiB | **q 32768×32768 bf16 = 2 GiB** | — |
| 3' | indexer wq_b（N 4096，每步只有约 4 个满层有）：对同一份 bf16 qr **再量化一次**（重复 #2） | `rocm.py:498-506` → `attention.py:1716-1725` → `self.wq_b(qr)` | 80 MiB | 41 MiB + 256 MiB | 不融合 |
| 4 | 原生路径：`fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert`，读 bf16 q → RoPE（第 448–511 列）→ ×1/q_scale → 写 fp8 q，同时插入 KV | `attention.py:1265-1281`（参数 `False` = 不做 q norm，见 `:1230` 的注释 "qr is normed before wq_b"） | 2 GiB | 1 GiB | **k02 已经去掉**：改为只插 KV 的 `fused_deepseek_v4_kv_rope_insert`，然后直接返回 bf16 q（`w/instr/p_smla_rope.py` 文档字符串第 6–17 行和 `_patch`） |
| 5 | sparse MLA prefill（aiter#7997 的 Gluon `_sparse_mla_fp8`，`Q_RAW` 变体：在寄存器里对 bf16 q 做 RoPE + ×1/q_scale + 饱和转 e4m3） | vendored `aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py:1061-1095`；每个 program 处理（行 × BLOCK_H 个头），q 只读一次 | q 2 GiB（bf16）+ KV | MXFP8 输出 | k02 |

**说明。**
- **wq_b 之后没有 RMSNorm。**
  - V4.0 的同一个 op 注释写的是 "Q side: per-head RMSNorm (no weight) + GPT-J RoPE"（`vllm/models/deepseek_v4/attention.py:757`）。
  - V4.1 明确传 `apply_q_norm=False`（`deepseek_v41/attention.py:1230`）；fp8 full-cache 分支最后一个参数也是 `False`（`:1279`）。
  - aiter#7997 的 kernel 里有 `APPLY_Q_NORM` 分支（`sparse_mla_fp8.py:1041` / `:1089`），那是给 V4.0 用的，我们不走。
  - k02 在 V4.1 上过了 gsm8k 0.985 / needle（LOG 307 行），也反过来证明 V4.1 不需要逐头 norm。
- **q 的量化方式**：per-tensor fp8，scale 固定为 1.0（`deepseek_v4/amd/rocm.py:165-181`，`_register_plain_fp8_kv_scales` 的三个 buffer 都是 `torch.ones(1)`）。
  - 所以"量化"在这里只是逐元素的饱和转换，没有 amax 规约。
- **k39 里 wq_b 之后关键路径上的 HBM 流量**：GEMM 写 2 GiB，attention 读 2 GiB。原来的第 4 步（读 2 + 写 1 GiB，约 0.75 ms/层 @32k，vllm#67800 的实测）已经不存在了。
  - p-step-breakdown 的"attention 前处理"一行和 k39 的"Engram / FullCache / compressor / norm 3.8 ms"也印证了这一点：k02 已经去掉了 Q 那一遍。

## 2. 是否逐头归一？GEMM tile 能否覆盖一个头？

- **V4.1 没有逐头归一**，所以 epilogue 融合不需要任何跨 tile 规约。wq_b 之后要做的只有两件事：
  1. 对第 448–511 列做 RoPE。GPT-J 是相邻两列成对，partner 在同一个 tile 内、相邻 lane 上。
  2. 乘以常数 1/q_scale（= 1）后饱和转 e4m3。
  
  两者都是逐元素（逐对）的，**和 tile 的 N 大小无关**。
- 作为参照：如果是 V4.0 的逐头 RMSNorm，就需要整个头（512 列）的平方和。
  - 现在调表选的是 `128x256x128`（BN = 256，`dense-gemm-tuning` 第 1 节），一个 tile 只有半个头。
  - 那样就必须让 BN ≥ 512（MXFP8 128×512 的累加器 = 每 WG 256 KiB fp32，寄存器装不下，只能分两段，或者走 LDS 做跨 wave 规约），或者两个 tile 之间做同步。
  - V4.1 不需要这些。
- **RoPE 列在 tile 里的位置。**
  - BN = 256 和头边界对齐（512 = 2 × 256）。只有 `by_n % 512 == 256` 的那一半 tile 里有 RoPE 列。
  - epilogue 的列号是 `col = by_n + wave*(BN/num_waves) + lane%16 + ni*16`（`mxscale_preshuffle.py:1421`；`num_waves = min(4, BN//16)` = 4，`:265`）。每个 wave 负责 64 列，所以第 448–511 列正好是一个 wave 的全部列。
  - 这个分支在 wave 内是一致的，没有发散；相邻列在相邻 lane 上，partner 可以用 `ds_bpermute(lane^1)` 拿到。这个 kernel 的小 M 路径已经在用同样的手法（`:1429`）。

## 3. 方案、字节数和现实的节省

换算口径：
- MI355X HBM 峰值约 8 TB/s。这类逐元素 / 存储型 kernel 实际约 4–5 TB/s（mhc-speedup 测到 4.25–5.8 TB/s）。
- 每步 20 个满层（第 21–39 层的 replay 层只跑 128 token/请求，忽略）。
- 引擎兑现率参考 k02：单测（×20 修正后）−4.1…−4.9 ms，引擎实测 −5.5 ms，按 0.7–1.0 计。

### (a) qr 的 RMSNorm + MXFP8 量化合成一次（输入侧，便宜）

**aiter 现成的 kernel：**

| aiter 接口 | 位置 | 能否直接用 |
|---|---|---|
| `fused_dual_rmsnorm_mxfp8_quant`（q：RMSNorm 加 MXFP8 1x32 e8m0，行主序 [M, K/32]；kv：RMSNorm 后 bf16，一次 launch） | `aiter/ops/triton/quant/fused_mxfp8_quant.py:108-198`，kernel 在 `_triton_kernels/quant/fused_mxfp8_quant.py:129-230` | 形状和 scale 布局都对得上（`rocm_native.py` 收行主序的 `QuantizedActivation`，`:565-597`）。**但数值不一致**：<br>① 它用 fp32 归一化结果直接量化，而原路径先把 qr 写成 bf16，再量化；<br>② scale 规则不同：aiter 的 `_mxfp8_quant_op`（`_triton_kernels/quant/quant.py:834-858`）是"amax 尾数进位到 2 的幂 → floor(log2) − 8"（OCP 规则，可能截到 ±448）；vLLM 是 `ceil(log2(amax/448))`（`mxfp8_utils.py:156-158`，不截断）。<br>部分组的 scale 会差一档。 |
| `fused_rms_mxfp8_quant`（只做 q） | 同一文件 `:52-105` | 同上 |
| `fused_qk_rmsnorm_group_quant`（CK，1x128 fp8 group） | `aiter/ops/fused_qk_rmsnorm_group_quant.py:60`；vLLM 只在 `Fp8BlockScaledMMLinearKernel` 时使用（`rocm.py:912-946`） | 不能用：我们是 MXFP8 32x32 的 checkpoint |
| `rmsnorm2d_fwd_with_dynamicquant` 等 | `aiter/ops/rmsnorm.py:270-330` | 不能用：per-token scale，不是 MXFP8 |
| `fused_rmsnorm_quant_gemm`（host 层面把 CK rmsnorm_quant 和 hipBLASLt 背靠背调用） | `aiter/ops/fused_norm_quant_gemm.py:39` | 不能用：per-tensor fp8 加 hipBLASLt，不是真正的融合 |

- **推荐做法**：照 vLLM 自己的 `_q_kv_norm_quant_kernel`（`deepseek_v41/common/ops/query_quant.py:37-95`，已经保留了"先舍入到 bf16"这一步）写一个 Triton kernel，只改两处：
  1. scale 布局改成行主序 [M, K/32]，不要 F8_128x4 swizzle；
  2. scale 规则换成 `mxfp8_utils.py:156-165` 的 ceil 规则和倒数缩放。
  
  这样输出与"`fused_q_kv_rmsnorm` + `mxfp8_e4m3_quantize`"**逐位一致**，可以用 `torch.equal` 验证。
- **字节数**（每个满层）：
  - 省掉 bf16 qr 的写（80 MiB）和再读（80 MiB），换成写 fp8（41 MiB）：净省约 120 MiB；
  - 有 indexer 的层再省一次重复量化（读 80 MiB，写 41 MiB，约 121 MiB）；
  - 另外少一次 launch。
- **时间**：约 25–40 µs/层 × 20，再加 indexer 层约 4 × 30 µs → **−0.6…−0.9 ms/步（0.15–0.2%）**。按 8 TB/s 峰值算的理论下限是 −0.35 ms。

### (b) wq_b epilogue 做 RoPE 并直接输出 fp8 q（需要改 kernel）

- **省掉的字节**（每个满层，32k）：
  - GEMM 写 2 GiB bf16 → 1 GiB fp8，少 1 GiB；
  - attention 读 q 2 GiB → 1 GiB，少 1 GiB；
  - 合计 2.15 GB。按 8 TB/s 是 0.27 ms，按 5 TB/s 是 0.43 ms。
- 但这两个 kernel 都不是纯带宽型，节省的时间要分开估：
  1. **attention 一侧**：回到读 fp8 q 的原生 `_sparse_mla_fp8`，即 `p_smla_rope.py` 里 fp8 q 走原函数的那条路径。Q_RAW 带来的额外开销就没有了。
     - vllm#67800 在 DEP8、32K/rank、64 头时测得 Q_RAW 下的 attention **+245 µs/层**，和我们的配置相同。
     - 我们 16k 的单测：k02 每层净省 203–247 µs，Q pass 约 0.37 ms → 反推 16k 时 Q_RAW 的额外开销约 0.10–0.15 ms，折到 32k 约 0.2–0.3 ms。
     - **合计 −0.2…−0.3 ms/层。**
  2. **GEMM 一侧**：
     - 现在 1.38 ms/层，约 2.0 PF。`dense-gemm-tuning` 已经确认这一行是调表最优，而且"每次要写 2 GiB bf16，K 又短"。
     - epilogue 是每个 lane 每次写 1 个元素的标量存储（`mxscale_preshuffle.py:1440-1458`，"multi-row tiles use masked scalar stores"）。直接把 2 字节存储改成 1 字节存储，存储指令数不会变。
     - 只有把 4 个 lane 的字节拼成一个 dword 再写（2 次 bpermute 后由 lane%4==0 写 32 位），才能拿到"少写 1 GiB"的收益：0.1–0.2 ms/层。
     - RoPE 只在 1/8 的列上做，加上 cos/sin 查表，约 +0.01…+0.03 ms。
     - **净 0…−0.2 ms/层**，取决于存储是否打包，而且要先用探针测出 epilogue 到底占多少（第 4.1 节）。
- **合计**：−0.2…−0.5 ms/层 × 20 → 单测口径 −4…−10 ms/步；乘上 0.7–1.0 的兑现率，**现实约 −4…−8 ms/步（−1…−1.8%），中位约 −5 ms**。
  - 按 k39 的闭环模型：P −1% → c1152 +0.13…0.26%，峰值约 0（D KV 是上限）。所以端到端约 **+0.1…+0.3%**，主要体现为 TTFT −0.1…−0.2 s。
- **附带收益**：
  - 每个满层 attention 前少 1 GiB 瞬时显存（48k 步时少 1.5 GiB），对 #3 有帮助。
  - 48k 步时，bf16 输出每行 64 KiB，触发 `FLYDSL_MAX_BYTES` 分块（`rocm_block32_gemm.py:878-890`，每块 2^31 / 65536 = 32768 行），wq_b 会被拆成 2 次 launch；fp8 输出每块 65536 行，不需要拆。
- **与原估计（−8…−12 ms）的差别**：
  - 原估计默认"省掉整个写出（0.42 ms/层）"，而且默认"下游还会再读一遍"；
  - 实际 q 至少要以 fp8 写出（GEMM 那一侧最多省一半），下游那一遍 k02 已经省掉了；
  - 剩下的主要是"让 attention 改回读 fp8"那 0.2–0.3 ms/层。

### (c) 其它

- **c1：GEMM 和 attention 合并，q 完全不落 HBM。** sparse MLA 每个 program 处理（1 个 token × BLOCK_H 个头），而且每个 token 的 KV 索引都不同，token 之间没法共享 wq_b 的权重（40 MiB fp8）。在 attention 里每个 token 重新算一次 q，就是每个 program 一次 GEMV，等于重复读权重。**不可行。**
- **c2：FlyDSL mxpsh 的 bf16 epilogue 改成宽存储**（先经 LDS 转置，或拼 lane 后写 b64 / b128）。对 wq_b、wo_b、共享专家等所有 bf16 输出的 GEMM 都有用，收益未知。它和 (b) 的存储打包是同一项工作，可以先由 (b) 的探针给出"epilogue 占比"再决定。
- **c3：不动 kernel，把 fp8 q 交给 indexer 等其它消费者。** 不适用：indexer 有自己独立的 wq_b（N = 4096），不读 attention 的 q。

## 4. 数值风险和门禁

**(a)** 按上面的写法可以逐位一致：qr 的 fp8 码和 e8m0 scale 都和原路径一样，wq_b 的两个输出 `torch.equal`。门禁按逐位一致的改动处理：GATE=1 跑一次 gsm8k 确认即可。
- 如果改用 aiter 的 `fused_dual_rmsnorm_mxfp8_quant`，就不再逐位一致：部分组的 scale 差一档，还可能截到 ±448。这时要按 (b) 的标准走门禁，**不推荐**。

**(b)** 参照的原生链路是：fp32 累加 → **舍入到 bf16**（GEMM 存储）→ 读回 fp32 → RoPE → ×1/q_scale → 饱和转 e4m3。
- epilogue 要严格按同样的顺序做：先舍入到 bf16，再升回 fp32，然后做 RoPE。cos/sin 取自同一个 fp32 `cos_sin_cache`，前 32 列是 cos、后 32 列是 sin，实现前要对照 aiter#7997 的 `_v4_rope_pair` 和原生 op 核对布局。
- 预期结果和 k02 同级：绝大多数 fp8 码相同，极少数因为 FMA 收缩或运算顺序差 1 个 e4m3 步长。k02 的实测是 1e-8 量级，输出相对 L2 为 3–4e-5。
- 风险点：
  1. RoPE 的 FMA 收缩顺序；
  2. 饱和截断（|x| > 448 时）是否和原 op 一致；
  3. M 不是 128 整数倍时，越界行不能写（epilogue 用 `num_records` 做了边界，`:1384-1389`）；
  4. positions 是 int64，要在 kernel 里按行读取。
- 门禁：
  - GATE=1：gsm8k ≥ 0.95（k39 基线约 0.98，k02 为 0.985）；needle 16k / 64k / 128k 32/32；kv-aware 8/8。
  - 单测先过第 5 节 B 段的界：
    - q 码逐位相同的比例 ≥ 1 − 1e-6，其余只差 1 个码；
    - attention MXFP8 输出最大绝对误差 ≤ 2^-3 × max|ref|，相对 L2 ≤ 1e-4，行余弦 ≥ 0.99999；
    - SWA cache 逐位一致。
  - 加一组大幅值的输入（QMAG 约 300，用来打到饱和区），不能出现 NaN 或 Inf。

### 4.1 先跑探针（只用现成脚本，1 GPU，约 30–45 分钟）

(b) 值不值得做，取决于两个数字。先测出来再决定：

1. **attention 一侧**：`scripts/p_smla_rope_test.sh probe32k TIME_NS=16384,32768 LAYERS=20`。
   - D 段会分别给出原生（fp8 q）和 k02（raw bf16 q）的 attention 耗时，两者之差就是 (b) 在 attention 一侧能拿回的部分。
   - 原生路径的 insert 本来就单独计时，可以直接扣掉。
2. **GEMM 一侧**：`scripts/gemm_bench.py`（或 dense_gemm_bench）跑 wq_b，M = 32768、N = 32768。
   - 对照两组：K = 1280，和 K = 128（只有一个 K 步，几乎全是 epilogue 和存储）。
   - K = 128 的耗时就是 epilogue 加存储的下限，它的大约一半是"打包写 fp8"最多能省的部分。
3. **判据**：(1) + (2)/2 ≥ 0.2 ms/层（即 ≥ 4 ms/步）才立项；低于这个值就只做 (a)，并把 (b) 降为搭车。

## 5. 如果做：实现方案（照现有 instr 模块的套路，env 门控，不重建镜像）

### 5.1 (a) `w/instr/p_qr_nq.py` + `p_qr_nq.pth`（`import p_qr_nq`），`VPD_P_QR_NQ=1`

- import hook 挂在 `vllm.models.deepseek_v41.amd.rocm` 上，和 `p_smla_rope` 一样用 meta-path finder。
- 包一层 `DeepseekV41ROCMAiterMLAAttention._split_qkv_and_norm`。下列条件都满足时走新 kernel，否则调原方法：
  - qr 是 2-D，M ≥ `VPD_P_QR_NQ_MIN_TOKENS`；
  - `self.wq_b`（以及 `self.indexer.wq_b`，如果有）的 `quant_method.kernel` 是 `RocmDotScaledMxfp8LinearKernel`（`rocm_native.py:464`），`weight_scale` 是 32x32 块（`weight_scale.shape[0] != weight.shape[0]`），并且 `supports_quantized_input` 为真；
  - 不在 capture 中。
- 新 kernel 输出 `QuantizedActivation(data=fp8 [M,1280], scale=uint8 [M,40] 行主序, orig_dtype=bf16, orig_shape=(M,1280), quant_key=kMxfp8Dynamic)` 和 bf16 的 kv，返回值是 `(qa, None, kv)`。
  - `rocm_native.apply_weights` 收到 QA 后直接调 `rocm_mxfp8_block32_gemm`，不再量化（`:577-597`）。
  - indexer 的 `_wq_b_proj` → `self.wq_b(qr)` 走同一个 kernel 类，也就共用这份 QA。
- 单测 A 段要逐一核对 qr 的所有消费者（grep `qr`：`_forward_csa2_full` / `_reindex` / 基类的 `_prepare_and_attn` → `indexer.forward_q` / `_wq_b_proj`），确认没有谁还把它当 bf16 张量用。
- 回退：抛异常时调原方法，之后整个进程都关闭本模块。没有 collective，所以每个 rank 各自回退不会让 DP 失步。

### 5.2 (b) `w/instr/p_wqb_fp8q.py` + `p_wqb_fp8q.pth`，`VPD_P_WQB_FP8Q=1`，与 k02 叠加

**kernel 部分**（vendor 目录 `w/instr/vendor/flydsl-mxpsh-ropefp8/`，附 SOURCE.txt，记录基线 blob）：

1. 复制 aiter 0.1.29 的 `ops/flydsl/kernels/gemm/mxscale_preshuffle.py`，以及启动器 `ops/flydsl/mxscale_preshuffle_kernels.py` 里需要的部分，用私有模块名加载，**不覆盖**镜像里的 aiter（做法同 k02）。加载前校验镜像里这两个文件的 blob。
2. `_launch_gemm_impl` 新增 `out_dtype == "fp8_rope"`：
   - 新参数：`arg_pos`（int64 [M]）、`arg_cs`（fp32 [maxpos, 64]）、`q_scale_inv`（f32）；constexpr `HEAD_DIM=512`、`ROPE_START=448`。
   - 只支持调表的那一行（128x256x128，sk1，没有 split-K）。其它配置在 Python 侧直接拒绝。
   - 在 `:1440-1458` 的多行 tile 分支里：
     - `acc` → bf16 → f32；
     - 如果 `(col % 512) >= 448`（wave 内一致）：用 `ds_bpermute(lane^1)` 取 partner，`j = (col%512 − 448)//2`，按行号 `row = bx_m + row_local + ii` 读 `pos[row]`，再读 `cs[pos, j]` / `cs[pos, 32+j]`，偶数列 `x0·c − x1·s`、奇数列 `x1·c + x0·s`；
     - 然后 ×q_scale_inv，截到 ±448，转成 e4m3（RNE）；
     - 存储：v1 用 1 字节存储（先保证正确性）；v2 用两次 bpermute 拼成 4 字节，由 lane%4==0 写 32 位（性能版）。
   - `c_nrec` / `_ebytes` 改为 1。
3. 启动器：编译缓存的键加上 `"fp8_rope"`。M 分块按 fp8 的行字节数算（每块 65536 行）。

**vLLM 部分**（import hook 挂在 `vllm.models.deepseek_v41.amd.rocm`）：

1. 包 `DeepseekV41ROCMAiterMLAAttention.forward`：把 `positions` 和 attn_metadata 是否可用记到 thread-local。
2. 包 `DeepseekV41ROCMAiterMLAAttention._wq_b_proj(qr, qr_scale)`：
   - 条件：沿用 k02 `_why_not` 的全部条件（≥ MIN_TOKENS、plain fp8 + aiter sparse MLA、非 PCP、gfx950、不在 capture、各项 shape / dtype），再加上：
     - wq_b 有 `weight_preshuffled`；
     - N = n_local_heads × 512；
     - q_scale 只有一个元素。
   - 满足时：qr 若是 bf16 就先 `mxfp8_e4m3_quantize`（和 (a) 叠加时直接用 QA），然后调 vendored kernel，返回 fp8 [M, 32768]。
   - 不满足时调原方法。
   - 三条调用路径（`rocm.py:794`、`:859`、`attention.py:960`）都经过这个方法。indexer 的 `_wq_b_proj` 是另一个类，不受影响。
3. 包 `_fused_qnorm_rope_kv_insert`，并且**要装在 k02 的 hook 外面**（照 k05 的 PARENT 链写法）：
   - q 是 fp8 时只调 `fused_deepseek_v4_kv_rope_insert`（k02 已经这样调，参数相同，`p_smla_rope.py:239`），然后返回 q；
   - 否则交给内层（k02 / 原生）。
   - 顺序很重要：k02 的 hook 遇到 fp8 q 会退回原方法，而原方法会把 fp8 q 当 bf16 再处理一遍。
4. `_plain_fp8_sparse_mla`：fp8 q 已经由 k02 的 hook 交给原函数（原生 fp8 kernel），不需要改。混合步里的 decode 行用同一个 fp8 q，原生路径本来就支持。
5. 回退：kernel 加载或调用失败时，改用原生 `wq_b(qr)` 得到 bf16 q，交给 k02 路径，之后整个进程关闭本模块。打一行日志并计数（n_fused / n_small / why）。
6. arm：`w/arms/kNN-k39-pwqbfp8q.sh` = k39 + `VPD_P_WQB_FP8Q=1`（只开 P，写在 P_ENV_X 里），挂载 vendor 目录。

## 6. 单测设计（2 GPU，引擎镜像，只挂 `w/`）

脚本 `w/scripts/p_wqb_fp8q_test.{py,sh}`，以 `p_smla_rope_test.py` 为模板：桩层（stand-in layer）、`make_step`、MALL 刷新加中位数计时都直接复用。两张卡并行跑，避免计时被数值检查干扰：

- **GPU A（数值）**：
  - **A 段（加载）**：hook 已安装，vendored kernel 能编译，blob 校验通过；k02 与本模块的包装顺序正确，本模块在外层。
  - **B 段（逐算子对拍）**：M ∈ {2048, 16384, 32768, 30001（不是 128 的整数倍）}，CSA / SWA 两种层。
    - 输入：真实形状的随机 wq_b 权重（fp8 + 32x32 e8m0 scale，经 `shuffle_weight` preshuffle），qr ~ N(0, 1)，positions 取 [0, 2^18) 的随机值，另外加上 0 和最大值。
    - (b)：
      - **参考链**是原生 GEMM（bf16）→ 原生 `fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert` 的 Q-only 模式（slot_mapping 为空），得到 fp8 q；
      - 和融合 kernel 输出的 fp8 q 比较：逐位相同的比例 ≥ 1 − 1e-6，其余只差 1 个码，打印分布；
      - 非 RoPE 列应当 100% 逐位一致（只有舍入到 bf16 再饱和转换）。
    - (a)：fp8 qr、e8m0 scale、bf16 kv 和 attention / indexer 两个 wq_b 的输出都要 `torch.equal`。
  - **C 段（端到端一层）**：insert + sparse MLA，三种路径——原生、k02、本模块。
    - MXFP8 输出最大绝对误差 ≤ 2^-3 × max|ref|，相对 L2 ≤ 1e-4，行余弦 ≥ 0.99999；
    - SWA cache 逐位一致；
    - QMAG = 300 时没有 NaN / Inf。
  - **D 段（分派）**：
    - MIN − 1 个 token、profile 空跑（metadata 为 None）时保持原路径；
    - 注入异常后回退结果和 k02 路径一致，并且模块之后保持关闭。
- **GPU B（计时）**：
  - 每层链路（norm → quant → wq_b → insert → sparse MLA），比较四种组合：原生、k02（k39 生产）、k02 + (a)、k02 + (b)、k02 + (a) + (b)。
  - M ∈ {16384, 32768, 49152}（49152 对应 #3 的 48k 步，同时检查 bf16 分块），CSA / SWA 两种层，取 REPS 次的中位数。
  - 每个子项单独列出：GEMM（bf16 / fp8 输出）、attention（raw / fp8 q）。
  - 步长估计 = 每层差 × 20 个满层。
  - 判据：
    - (b) 相对 k02 每层 ≥ 0.2 ms（@32k）；
    - (a) 每层 ≥ 20 µs；
    - 同时记录峰值显存（`torch.cuda.max_memory_allocated`），预期每层少 1 GiB。
  - 另外跑一组双进程（rank0 32k、rank1 用 12k–30k 的随机 M，对应 DP 锁步下的非满步），确认小步不会变慢。
- **通过以后**：
  1. GATE=1 门禁（gsm8k / needle / kv-aware）；
  2. 同节点 c1152 A/B（k39 对 k39 + 本项）：看 P 满步拟合的截距（目标 ≤ −3 ms）、TTFT，日志里 `[p_wqb_fp8q]` 的融合计数（满步应当全部走融合）。
  3. 按 k39 的规则，最好和同轮的一个 D 项一起上。

## 附：关键证据索引

- 没有逐头 q norm：`vllm/models/deepseek_v41/attention.py:1230`（`False,  # apply_q_norm: qr is normed before wq_b`）；对照 `vllm/models/deepseek_v4/attention.py:757`。
- q_norm 在 wq_b 之前：`deepseek_v41/attention.py:474-482`；`amd/rocm.py:791-802`。
- ROCm 的 MXFP8 路径：qr 的 RMSNorm 输出 bf16（`attention.py:904-935`，`query_quant.py:150` 在非 CUDA 上返回 False）→ 单独量化（`rocm_block32_gemm.py:379-406`，`mxfp8_utils.py:116-182`）→ FlyDSL GEMM 输出 bf16（`rocm_block32_gemm.py:882-898`；aiter `mxscale_preshuffle_kernels.py:38` 只支持 bf16 / fp16 输出）。
- epilogue 是标量存储：`aiter/ops/flydsl/kernels/gemm/mxscale_preshuffle.py:1350-1458`。
- q 的 scale 固定为 1：`vllm/models/deepseek_v4/amd/rocm.py:165-181`。
- k02 已去掉 Q pass：`w/instr/p_smla_rope.py` 文档字符串；vendored `sparse_mla_fp8.py:1061-1095`（Q_RAW）。
- k02 的实测：LOG 303 行（单测 16k 每层 −203 / −247 µs）、431–437 行（引擎 −5.5 ms/步）；vllm#67800 @32K：Q pass 748 → 24 µs，attention +245 µs（`analysis/p-smla-rope.zh-CN.md` 第 1 节）。
