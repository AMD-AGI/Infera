# Decode kernel 回移植：vllm#65742 / #68996 / #69017（DSV4.1-Flash 1P1D decode，2026-12-01，只读分析 + 新文件，未上 GPU）

对应 vllm-feature-survey.zh-CN.md 第 5 项。基线 c30（e06b：685,292 tok/s/GPU，c896）。decode 是瓶颈：decode-only 步 ≈ 20.1 + 0.237 ms × 每 rank 请求数，c896 稳态约 260 请求/rank → 约 81.7 ms/步；k=4 → 每请求 5 个 query token → 每 rank 每步约 1,300 行（FULL_DECODE_ONLY，`max_cudagraph_capture_size` 1728，超过的步走 eager）。

## 0. 结论

| PR | 状态 | 适用于快照 / 我们的配置 | 能否运行时补丁（不重建镜像） | 数值 | 预计 decode 步节省 | 文件 |
|---|---|---|---|---|---|---|
| vllm#65742 单 kernel DSV4 top-k（gfx950） | 11-25 合并 | 适用：快照 `dsv4_topk.py` 仍是 `is_cuda()` 门控，AITER MoE 分支走 HIP `topkGatingSoftplusSqrt` | **能**，纯 Python（Triton kernel 就在快照源码里） | 非逐位相同：专家 id 只在 2 ulp 近似并列时不同，权重差 ≤1.2e-7 | 约 0.6–0.7 ms（~0.8%） | `instr/d_topk_single.py`，c32 |
| vllm#68996 FlyDSL fp8 sparse MLA decode | 草稿，11-20 后未更新；依赖的 **aiter#8366 已于 11-21 被作者关闭、未合并** | 适用：正是我们的路径（fp8_e4m3 KV + AITER Triton sparse MLA + MXFP8/逆 RoPE 输出，64 头，每行 SWA 128 + top-k 512 = 640 ≤ 1024） | **有条件**：镜像 aiter 0.1.29 没有该 kernel；把 aiter#8366 的两个新文件挂进镜像即可，但 aiter#8366 的基线要求 **FlyDSL ≥ 0.5.0，镜像是 0.4.2** → 必须先在 GPU 上验证能否编译 | 非逐位相同：P 用 2 个 e4m3 项（比 Triton 的 1 项更接近 fp64），对 Triton 行余弦 ≥0.999 | 约 0.5 ms（~0.6%），前提是能编译 | `instr/d_smla_flydsl.py` + `instr/vendor/aiter8366-468965bd/`，c33 |
| vllm#69017 FlyDSL mHC seam / 辅助层 / 步末尾段 | 草稿；依赖的 **aiter#8373 同样 11-21 关闭未合并** | 基本不适用：seam 规则只在 129–256 行用 FlyDSL，aux-mean 只到 1024 行，我们每 rank ~1,300 行 → 仍走 Mega-MHC；只剩每步一次的尾段 | 不做：同样要 FlyDSL ≥0.5；vLLM 侧要改 `DeepseekV4DecoderLayer.forward` / `_run_layers` / `DeepseekV4Model.forward`（+415 行），猴补风险大 | bf16 舍入级 | ≈0.005–0.015 ms（尾段 1 次/步），可忽略 | 无 |

合计（c32 + c33 都生效）：约 1.1–1.2 ms/步，≈1.4% decode 步长，接近同配置噪声（~0.5%）的 3 倍；单项都在噪声附近，要用 steplog-d 的步拟合（斜率）判断，而不是只看 tok/s。

测试顺序（作业恢复后，都在同一节点的 GPU 2/3/6/7，不占部署用的 0,1,4,5）：
1. `scripts/decode_backport_test.sh t1 d_topk_single_test.py`（~2 min）。
2. `scripts/decode_backport_test.sh s1 d_smla_flydsl_test.py`（~5–10 min；第 0 步失败 = FlyDSL 0.4.2 编译不了 aiter#8366 → c33 取消，记录原因）。
3. c32 @ c896，GATE=1（与 e06b / 同节点 c30 对比 D 步拟合）。
4. 若 2 通过：c33 @ c896，GATE=1；c32 采纳后用 `PARENT=.../c32-dtopk1.sh` 叠加。

## 1. vllm#65742：DSV4 路由 top-k 改走单 kernel Triton（gfx950）

**改了什么**（+37/−27，两个文件）：
- `router/dsv4_topk.py`：新增 `dsv4_topk_platform_supported()`（CUDA，或 ROCm 且 `on_gfx950()`），替换 `can_use_dsv4_topk()` 里和 kernel 定义外面的 `current_platform.is_cuda()`。
- `router/fused_topk_bias_router.py`：`fused_topk_bias()` 在 AITER / 非 AITER 分支拆开之前先判断一次 `dsv4_topk`（sqrtsoftplus、无 hash 表、384/256 专家、top-6、renormalize、fp32 logits + fp32 bias），把 `get_moe_padding_mask()` 传进去。

**对我们**：
- 快照 `9c1d45c2` 两处都还是旧代码（`dsv4_topk.py:23`、`:38` 的 `is_cuda()`；`fused_topk_bias_router.py:170` 只在非 AITER 分支尝试）。我们 decode 是 `VLLM_ROCM_USE_AITER_MOE=1` → 每个非 hash MoE 层都落到 `vllm_topk_softplus_sqrt` → HIP `topkGatingSoftplusSqrt<6, 384, 4, 8, 64, false, int, int, float>`。
- d04（c17，k=4 @ c832）decode profile：21.9 µs × 1,400 次 / 35 步 = **40 次/步，0.88 ms/步**（a04 k=5：19.8 µs）。剩下 3 层是 hash 层，DSpark 草稿门（128 专家 top-3）不变。
- 注意：profile 里的 `radix_topk_one_block_decode`（~1.7%）是 indexer 的 top-512，不是 MoE 路由，这个 PR 不动它。

**节省估计**：PR 微基准（MI350X，图回放）Triton 3.2–3.7 µs（M ≤224），7.9 µs（M 4096）；HIP 8.6–10 µs / 15.7 µs。我们 ~1,300 行（若路由看到两个 DP rank 的行则 ~2,600）插值 Triton 约 5–6 µs。引擎内 HIP 实测 21.9 µs（比 PR 的单独测量高，有并发流），所以节省按 (21.9 − ~5.5) × 40 ≈ **0.65 ms/步**估，即 81.7 ms 的 ~0.8%，体现在步拟合的每请求斜率上（0.65 / 260 ≈ 0.0025 ms/请求）。PR 自己 DP8 实测 decode 步 −0.5–0.8 ms。

**数值**：PR 对 HIP kernel 3,360 万行扫描：专家集合只在两个专家的选择分数相差 ≤2 fp32 ulp 时不同（N(0,2²) 中 35 行），权重差 ≤1.2e-7（Triton `tl.log/tl.exp` 对 HIP fast-math）；padding 行两者都是 −1 / 0；GSM8K、GPQA-Diamond 不变。仍属"数值变化"→ 首跑 GATE=1。

**图捕获**：单次 Triton launch，grid = 行数，无 host 同步、无额外分配（两个输出张量来自图内存池，和 HIP 路径一样）；Triton JIT 在第一次 eager 调用（profile / 捕获前 warm-up）时编译。PDL 指令在 `launch_pdl` constexpr 后面，ROCm 上为 False，编译时剪掉（PR 已说明并在 MI355X 上跑过单测）。

**实现**（`w/instr/d_topk_single.py` + `.pth`，`VPD_D_TOPK1=1`，只给 decode 腿）：
- 导入钩子 1（`...router.dsv4_topk` 执行完后）：从模块自己的源码取出 `if current_platform.is_cuda():` 下面的 kernel 定义，去缩进后在模块命名空间里 exec（源码登记到 linecache，`triton.jit` 要靠 inspect 读源码）；`can_use_dsv4_topk` 换成同样条件、平台门换成 gfx950。只在 gfx950 生效。
- 导入钩子 2（`...fused_topk_bias_router` 执行完后）：模块里导入的 `can_use_dsv4_topk` 指向新版本（非 AITER 分支也随之生效）；`fused_topk_bias` 包一层：AITER MoE + sqrtsoftplus + 无 hash + `can_use` → `dsv4_topk(..., is_padding=get_moe_padding_mask(M), input_ids, bias_vl, image_sentinel_lo)`（PR 原代码），其余原样调用原函数。之后再 `from ... import fused_topk_bias` 的模块（`FusedTopKBiasRouter._compute_routing` 在同一模块里按名字查找）都拿到包装。
- 日志：`[d_topk_single] patched ...`（两个模块、每个进程）、前两次 `dsv4_topk on (M, 384) rows`。

**单测**（`w/scripts/d_topk_single_test.py`，单 GPU）：A 补丁生效 / AITER 分支确实走 dsv4_topk / 128 专家 top-3 仍走原函数；B 三种分布（N(0,2²)、N(0,12²)、0.5+N(0,1e-3²) 近似并列）× int32/int64 × M = 1…4096：与当前 HIP kernel 比，集合不同的行必须是 fp64 选择分数相对差 ≤5e-7 的近似并列，权重 ≤2e-6；C padding 行；D 图回放 == eager；E 40 次调用一图的计时（HIP vs Triton，给出每步节省）。

## 2. vllm#68996：fp8 sparse MLA decode 改走 aiter FlyDSL kernel

**改了什么**：
- `_aiter_ops.py`：`triton_sparse_mla_fwd` 新增 `max_keys_per_row` 参数；有这个上界、`VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA_FP8_DECODE=1`、行数 6–2048、aiter 的 `can_use_flydsl_sparse_mla_decode_fp8_h64(...)` 接受时，调用 `flydsl_sparse_mla_decode_fp8_h64(..., p_terms=2)`；每个（设备, 有无 extra 列表, 是否 MXFP8 输出）配置在第一次 eager 调用时 `warmup_...` 编译三种头分组（16/32/64 头/workgroup）；捕获中遇到没编译的配置 → 这个图用 Triton；编译失败 → 永久 Triton。
- `deepseek_v41/amd/rocm.py`：`_forward_decode` 计算 `decode_swa_width + topk_indices_buffer.shape[1]`（我们 128 + 512 = 640）一路传到 `_plain_fp8_sparse_mla`。prefill 不传上界，不变。
- 依赖 aiter#8366（新增 `aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py` 574 行 + `kernels/sparse_mla_decode_fp8_h64.py` 1,338 行 + `__init__` 懒加载条目）。

**对我们**：
- 正好是我们的路径：`--kv-cache-dtype fp8_e4m3`、`VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=1` → `DeepseekV41ROCMAiterMLAAttention._forward_decode` → `_aiter_sparse_mla` → `_plain_fp8_sparse_mla` → `rocm_aiter_ops.triton_sparse_mla_fwd` → aiter Triton `_sparse_mla_fp8_BLOCK_H_64_..._LAZY_LOG2_8_ADDR64_1`。快照里这几处签名与 PR 基线一致（`triton_sparse_mla_fwd` 已有 `dot_precision`、`out_mxfp8`，`_plain_fp8_sparse_mla` 相同），补丁可直接套用。
- kernel 的限制都满足：gfx950、TP1 注意力 64 头 × 512、e4m3 缓存 `[blocks, 2^k, 512]`（我们 block 128）共享一个 `[1]` fp32 scale、无 −1 的 int32 ragged 列表、`[64]` sink、逆 RoPE + MXFP8 输出；每行 ≤1024 key（640）。行数 ~1,300（图大小上限 1728）在 6–2048 内。
- d04 profile：`_sparse_mla_fp8` 94.2 µs × 43 次/步 = **4.05 ms/步**（~4.5%）。

**镜像里有没有**：`aiter-src-9c1d45c2`（= 镜像的 aiter 0.1.29，`aiter/ops/flydsl/` 67 个文件）**没有任何 FlyDSL sparse MLA decode**（无 `sparse_mla_decode_fp8_h64`、无 `can_use_flydsl_sparse_mla_decode_fp8_h64`）。aiter#8366 在 11-21 被作者关闭、未合并（同一天他关了 ~10 个 DSV4.1 FlyDSL PR，vllm#68996 自 11-20 起没更新）；main 上也没有这些文件。`gh` 访问 ROCm 组织被 SAML 挡住，但公共 git / raw 可读：PR head `468965bd` 的两个新文件已原样放到 `w/instr/vendor/aiter8366-468965bd/`（SOURCE.txt 记录来源与 sha256）。
- 新文件只依赖镜像已有的东西：`aiter.jit.utils.chip_info.get_cu_num / get_gfx_runtime`、`kernels/tensor_shim._run_compiled`（与镜像版本逐字相同）、`flydsl.compiler / flydsl.expr / flydsl._mlir`（镜像里其他 FlyDSL kernel 也这样导入）。不需要改 aiter 的 `__init__`：直接 `import aiter.ops.flydsl.sparse_mla_decode_fp8_h64`。
- **风险**：aiter#8366 的基线 `_MIN_FLYDSL_VERSION = 0.5.0`，PR 在 FlyDSL 0.5.0 上测；镜像 `flydsl==0.4.2`（dsv41-infera-vllm-20261119/logs/00-pull-inspect/image.txt）。kernel 用到 4 个镜像 aiter 里从未用过的 MLIR op：`rocdl.ds_read_tr8_b64`、`rocdl.global_load_async_lds`、`llvm.LoadOp`、`llvm.mlir_undef`，0.4.2 的 MLIR 绑定里有没有、`fx` API 是否兼容，只能上 GPU 试编译。单测第 0 步专门查这一点；不行就需要带 FlyDSL ≥0.5 的镜像（属于重建镜像，本次不做）。

**节省估计**：PR 表（MI355X，图回放，MALL 冷）Triton → FlyDSL：768 行 78.5 → 67.2 µs，1024 行 104 → 89.7，1536 行 154 → 133（1.15–1.18×）。按 ~13% 乘我们 4.05 ms/步 → **约 0.5 ms/步（~0.6%）**。PR 没有端到端数据；它的作者的端到端 AgentX 也标为"待补"。

**数值**：FlyDSL 用 `p_terms=2`（P 表示为两个 e4m3 之和，aiter 测对 fp64 余弦 >0.99999），Triton 是一个 e4m3 项（~0.9997）；PR 测两者 MXFP8 反量化后每行余弦最小 0.99901。空行（图 padding）两者都是 0。→ GATE=1。

**图捕获**：选择只看 host 元数据（形状、dtype、stride、指针、行数），每次回放一致；无 device 读、无同步；注意力层没有集合通信，单 rank 的选择不会让 DP 失步。编译发生在捕获前的 eager warm-up（`cudagraph_utils.py` 每个捕获大小先 `forward_fn(CUDAGraphMode.NONE)`，vllm.py:2095 把 `cudagraph_num_of_warmups` 置 1）。最大的捕获大小 1728 ≤ 2048，第一次 warm-up 就会编译两种配置（有 / 无 top-k 列表）。编译在每个 DP 进程里各做一次，启动多几秒。

**实现**（`w/instr/d_smla_flydsl.py` + `.pth`，`VPD_D_SMLA_FLYDSL=1`；可选 `VPD_D_SMLA_FLYDSL_ROWS=6,2048`、`VPD_D_SMLA_FLYDSL_PTERMS=2`）：
- 钩 `vllm.models.deepseek_v41.amd.rocm`：包 `DeepseekV41ROCMAiterMLAAttention._forward_decode`，按 PR 的公式算上界，放进 thread-local，调用期间有效（PR 是加参数一路传下去；这里不用改三个函数签名）。
- 包 `rocm_aiter_ops.triton_sparse_mla_fwd`：有上界时走 `flydsl_decode()`（照抄 PR 的 `_flydsl_sparse_mla_fp8_decode`，含 warm-up 记账与日志），接受则返回 None，否则原函数。torch.compile 追踪时不走（不会，注意力在自定义 op 里）。
- arm 用 `EXTRA_MOUNTS` 把两个 vendored 文件挂到 `/usr/local/lib/python3.12/dist-packages/aiter/ops/flydsl/`（引擎日志确认 aiter 在这个路径）。导入或编译失败 → 一条警告，全部留在 Triton（arm 会白跑，所以先跑单测）。
- 日志：`[d_smla_flydsl] patched ...`、`imported aiter.ops.flydsl.sparse_mla_decode_fp8_h64`、`FlyDSL fp8 sparse MLA decode: extra list=..., MXFP8 output=...`；如出现 `not compiled before capture` 说明那张图仍是 Triton。

**单测**（`w/scripts/d_smla_flydsl_test.py`，单 GPU，launcher 会挂 vendored 文件）：0 环境（flydsl 版本、4 个 MLIR op、导入、两种配置的编译）；1 分派（16 行接受；1 行、上界 1025、2049 行拒绝）；2 我们的形状（6/260/1300/1728/2048 行，block 128，有 / 无 top-k 列表，scale 1 与非 1，90% 行满窗 + 满 top-k，一行空）FlyDSL vs Triton 每行余弦 ≥0.998、有限、空行为 0；bf16 输出模式下两者对 fp64 参考的余弦 / 相对误差（应 FlyDSL 不差于 Triton）；3 图回放 == eager；4 计时（两个冷池 640 MB，20 次 launch 一图）→ ×43 层的每步节省。

## 3. vllm#69017：mHC seam / DSpark 辅助层 / 步末尾段改走 FlyDSL（不做）

**改了什么**：`VLLM_ROCM_USE_AITER_FLYDSL_MHC=1` 时（gfx950、hidden 5120、hc_mult 4）：
1. seam（post-mix + gate 投影 + Sinkhorn + collapse + RMSNorm）在 aiter 规则 `flydsl_mhc_post_pre_rmsnorm_preferred` 接受的行数（**129–256 行**）用一个 FlyDSL launch，1.14–1.16×；其余仍是 Mega-MHC。
2. DSpark aux 状态（层 37/38/39）：把 `mhc_post` + mean 并进下一层 seam（aux_mean 变体，规则 **1–1024 行**），1.5–2.1×；非 Engram、非 mono。
3. 步末尾：最后一次 post-mix + `hc_collapse_triton` + 最终 RMSNorm 一个 launch（2.0–2.4×；decoder replay 时只有 collapse + norm，1.5–1.8×）。
- vLLM 侧改 `mhc.py`（+253）、`model.py`（+162，`DeepseekV4DecoderLayer.forward`、`_run_layers`、`DeepseekV4Model.forward`、`process_weights_after_loading` 的预编译），每层多 3.9 MB 权重 pack。依赖 aiter#8373（三个新文件，同样 11-21 关闭未合并，同样要求 FlyDSL ≥0.5.0）。

**为什么对我们几乎没用**：
- 我们 decode 每 rank ~1,300 行（图大小 ≤1728）：seam 超出 129–256（aiter 自己测：≥288 行 FlyDSL 更慢，37–39% 带宽 vs Mega-MHC 44–64%），aux-mean 超出 1024（1152 行时 0.85×）。所以 d04 里 3.85 ms/步 的 `mega_mhc_kernel`（48.7 / 49.6 µs × ~79 次/步）**一次都不会换**。
- 只剩步末尾段，每步 1 次：1024 行 13.7 → 9.3 µs（已 post-mix）或 30.3 → 14.9 µs → **5–15 µs/步（<0.02%）**。
- 成本：FlyDSL 0.4.2 能否编译同样未知；要猴补 3 个模型方法 + 权重加载后的 pack 与预编译，数值在 bf16 舍入级变化（aux 隐状态影响 DSpark 接受率，要重测 AL）。收益远小于噪声 → 不实现。
- 如果以后 decode 每 rank 行数降到 ≤1024（例如更小的并发或更多 D rank），aux-mean 那一项才值得重看：3 个 aux 层 × (60 → 41 µs @1024 行) ≈ 0.06 ms/步，仍然很小。

## 4. 其他说明

- "other" 25% 里另外几项（`fusedDeepseekV4FullCacheKernel` 31.7 µs × 43、Engram 查表、indexer `pa_mqa_logits_mxfp4` + `radix_topk_one_block_decode`）不在这三个 PR 范围内。同一作者 11-20 关闭的 aiter#8369（"MXFP4 indexer top-512 without materialized logits"）、#8367（路由 GEMM + top-6 融合）针对的正是 indexer / 路由，但都未合并、也没有对应的 vLLM 接线 PR 可抄，本次不做。
- 这些都属于引擎补丁，正式提交前与现有 instr 补丁同等对待（需上游合入或豁免，PR_REVIEW_CHECKLIST:79）。#65742 已合入上游 main，是三者里合规性最好的。
- 没有改 w/ 下任何已有文件；新文件只有下面列出的这些。

## 文件

- `w/instr/d_topk_single.py`、`w/instr/d_topk_single.pth`（`VPD_D_TOPK1=1`）
- `w/instr/d_smla_flydsl.py`、`w/instr/d_smla_flydsl.pth`（`VPD_D_SMLA_FLYDSL=1`）
- `w/instr/vendor/aiter8366-468965bd/`（aiter#8366 的两个 kernel 文件 + 其 op 测试，SOURCE.txt）
- `w/scripts/d_topk_single_test.py`、`w/scripts/d_smla_flydsl_test.py`、`w/scripts/decode_backport_test.sh`（单 GPU，日志 `w/logs/d-backports/<name>.log`）
- `w/arms/c32-dtopk1.sh`（c30 + top-k）、`w/arms/c33-dsmla-flydsl.sh`（c30 或 `PARENT=c32` + FlyDSL sparse MLA，含 EXTRA_MOUNTS）

## 来源

- `gh pr view/diff --repo vllm-project/vllm 65742 / 68996 / 69017`（12-01 取）。
- ROCm/aiter#8366 / #8373：GitHub REST（未认证）与 raw.githubusercontent.com 的 PR head（468965bd / dfd57129）；状态 closed、merged_at null、closed_at 2026-11-21。
- 快照：`vllm-src-9c1d45c2/vllm/model_executor/layers/fused_moe/router/{dsv4_topk,fused_topk_bias_router}.py`、`vllm/models/deepseek_v41/amd/rocm.py`（`_forward_decode` 1186、`_aiter_sparse_mla` 1526）、`vllm/models/deepseek_v4/amd/rocm.py:184`、`vllm/_aiter_ops.py`（`triton_sparse_mla_fwd`）、`vllm/v1/worker/gpu/cudagraph_utils.py:500`、`vllm/config/vllm.py:2095`。
- `aiter-src-9c1d45c2/aiter/ops/flydsl/`（无 sparse MLA decode / mHC post-rmsnorm）；镜像 flydsl 0.4.2：`dsv41-infera-vllm-20261119/logs/00-pull-inspect/image.txt`。
- kernel 时间：`w/logs/d04-c17-k4-c832-n04/analysis/trace-trace-d-dp0_*.txt`、`w/logs/a04-c6-c768/analysis/trace-trace-d-dp0_*.txt`；步拟合与配置：LOG.zh-CN.md e06b、`w/logs/e06b-c30-dmnbt-c896-n10/decode.log`。
