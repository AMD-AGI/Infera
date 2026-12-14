# 评审：DeepSeek-V4.1 稀疏 MLA 的 Q RoPE + fp8 转换融合进 aiter 内核（vLLM 侧 + aiter 侧）

评审日期：2026-12-14（只在登录节点上读代码、跑 git；没有用 GPU、没有构建、没有跑测试）。

标注约定：**事实** = 已从代码或 git 核实（附 file:line 或命令）；**推断** = 基于代码的推理，尚未经 GPU 验证。
严重度：**必须修**（上游合入前必须解决）/ **建议改** / **可选**。

评审对象：

| 侧 | 对象 | 位置 |
|---|---|---|
| vLLM | fork 分支 `llying/dsv41-smla-fused-q-rope-main`，commit `a604363116`，父提交 `5a571ad7f7` | worktree `src/up/wt/rope` |
| vLLM | 实测时用的 overlay（image PR stack 上的 `3a1ed17873`） | `w-up/overlay/rope/vllm/*`（逻辑与 `a604363116` 相同，见 §1.1） |
| aiter | ROCm/aiter#7997 head `b7c8a1ccd`（基于 `95d211284`） | `src/up/aiter` 的 `refs/pr/7997` |
| aiter | 在 v0.1.31.post1 上的 rebase 结果（只有合并后的文件，没有 commit） | `w-up/pr-work/smla-rope/overlay-aiter-v0.1.31.post1/{base,merged}` |
| aiter | 在 v0.1.30.post2 上的 rebase 结果（实测所用） | `w-up/overlay/rope/aiter/*` |
| 基线 | vLLM main `bded28aa06`；aiter main `8cbcc5a85`（今天以 blobless 方式 fetch） | `src/up/wt/main`；`FETCH_HEAD` |

---

## 0. 结论速览

1. **数值上，非 q_norm 路径与原来"单独 Q pass"的语义一致（事实）。** aiter 内核对 Q 做的事情与 vLLM 的 `fusedDeepseekV4FullCacheKernel` 的 Q 分支相同：在 fp32 下对第 448..511 列做 GPT-J 交错 RoPE，乘以 `1/q_scale`，钳位到 ±448，转 e4m3（RNE）；cos/sin 缓存同样是 fp32 `[P,64]`、cos 在前 sin 在后。两者只在舍入上有差异（fma 收缩顺序）。KV-only 插入写出的 cache 字节与原来融合插入的 KV 一半逐位相同，vLLM 新测试对此有断言。
2. **vLLM 侧没有发现会导致错误结果的代码 bug。** 主要问题在于上游依赖和覆盖面：
   - vLLM main 固定使用 aiter `v0.1.31.post1`（`docker/Dockerfile.rocm_base:12`）。这个版本没有 `q_rope_positions`，所以在 main 上该功能是死代码，新加的 CI 测试会永远 skip（**必须修**：先理顺合入顺序）；
   - 共享的 `_plain_fp8_sparse_mla` 只根据 q 是不是 bf16 就判定"这是未做 RoPE 的原始 q"。对需要逐 head q-norm 的 DSV4（非 .1）来说，这个语义是错的，只是目前 DSV4 不会传 bf16 进来（**建议改**）；
   - 阈值看的是整步 token 数 `q.shape[0]`，所以混合步里的 decode 行也会走融合路径，并且会因为新加的 dtype 守卫失去 AKR decode 路径。D 当前的最大步是 512×3=1536，不受影响，但如果 SPEC_K≥3 或 max-num-seqs 调大，2048–2304 的 decode 步就会在 FULL_DECODE_ONLY 的 capture 范围内切到融合路径（**建议改**：门控加上 `num_decode_tokens == 0`）；
   - 2048 这个阈值没有扫描数据支撑；测试没有覆盖生产上实际使用的 MXFP8 输出和"一次分配、单循环"的 cache 布局（**建议改**）。
3. **aiter 侧的 rebase 忠实承载了 #7997（事实）。** merged 文件 = 把 #7997 按 git 3-way 自动合并到 v0.1.31.post1 的结果，再加我们的 3 处改动：`qpos_ptr` 加入 `do_not_specialize_on_alignment`、`q_scale` 设备检查、positions/cos_sin 连续性与设备检查。aiter main 上这两个源文件和测试文件与 v0.1.31.post1 **逐字节相同**（blob `2a27691b6`/`515f4e4e0`/`5fb0847ed`），所以 merged 文件可以直接用来提 aiter main 的 PR。只有测试文件与 main 有一处"末尾追加"冲突，很容易解决。
4. **q_norm 变体建议删掉（必须先决定）。** 没有任何调用方：DSV4.1 的 q norm 在 wq_b 之前，见 `attention.py:1284` 的 `apply_q_norm=False`。docstring 自己写着 "Unoptimised"，而且我们加的精度测试没过。从误差量级看（约 2.6 个 bf16 ulp），**推断**原因是舍入顺序（rsqrt 的实现和求和顺序不同），而不是结构性 bug，但还没验证。等以后要支持 DSV4（非 .1，需要 q-norm）时，再连同调用方和测试一起提。
5. **性能（事实，来自旧配方的单元测量日志 `w/logs/p-smla-rope/cr-001b-k02-unittest-1202T0849.log`，64 heads）：** 插入 kernel 从 207–387 µs 降到 14–19 µs；attention 变慢 37–107 µs（CSA +5–7%，SWA +16–21%）；每层净省 98–247 µs。我们的 1P1D 实测是 P 全步 −3%。in-kernel 那部分开销（尤其是 SWA 层）还有优化空间，需要先看 VGPR/spill 数据。
6. **上游顺序：** 先 aiter PR（以 aiter main 为目标，不是 amd-kernels）→ aiter 发版、vLLM bump `AITER_BRANCH` → 再 vLLM PR。两边都要署名 Fangzhou Ai（#7997 和 vllm#67800 的作者）。

---

## 1. vLLM 侧

### 1.1 改动概要（事实）

`git show --stat a604363116`：改了 6 个文件，+178/−6。

- `vllm/_aiter_ops.py`：
  - 新增 `sparse_mla_fuses_q_rope()`（4455–4461）：用 `inspect.signature` 检查 aiter 的 `sparse_mla_fwd` 有没有 `q_rope_positions` 参数，并用 `functools.cache` 缓存结果；
  - `triton_sparse_mla_fwd` 新增 `q_rope_positions/q_rope_cos_sin_cache` 参数（4609–4628）。给了这两个参数时，令 `fp8_q=True`（于是会传 `q_scale`、默认 `dot_precision="fp8"`），绕开 FlyDSL，并透传给 aiter（4675）。
- `vllm/envs.py`：新增 `VLLM_ROCM_AITER_SPARSE_MLA_FUSED_Q_ROPE_MIN_TOKENS`，默认 2048（170，1499–1501）。
- `vllm/models/deepseek_v4/amd/rocm.py`：共享的 `_plain_fp8_sparse_mla` 遇到 bf16 q 时传入 `q_rope_positions=positions, q_rope_cos_sin_cache=layer.rotary_emb.cos_sin_cache`（208–212）。
- `vllm/models/deepseek_v41/amd/rocm.py`：
  - `__init__` 里计算 `_fused_q_rope_min_tokens`（815–824）。条件是：plain fp8 KV、非 PCP、heads 属于 {8,16,32,64,128}、aiter 支持该选项；
  - `_fused_qnorm_rope_kv_insert`（1158–1176）：真实步（metadata 是 dict）且 `q.shape[0] >= 阈值` 时，只调用 `fused_deepseek_v4_kv_rope_insert` 插入 KV，然后原样返回 bf16 q；
  - `forward_mqa` 的 dtype 断言放宽（1372–1380）；
  - `_forward_decode` 的 AKR `sparse_mla_decode` 增加 `q.dtype == fp8` 守卫（1605）。
- 测试 `test_plain_fp8_fused_q_rope_matches_separate_q_pass`（`tests/kernels/attention/test_rocm_triton_attn_dsv4.py:3237–3335`），并在 `.buildkite/test_areas/kernels.yaml:668` 的 MI355 步骤里加入该测试。

实测用的 overlay 与这个 commit 逻辑相同（事实）：逐文件比较 `w-up/overlay/rope/{base,vllm}` 的 diff 和 `git show HEAD` 的 diff，envs/DSV4/DSV4.1 三个文件完全一致，`_aiter_ops.py` 只是装饰器在 hunk 里的位置不同。

**一个前提（事实）：** plain fp8 KV 在 ROCm 上要求 gfx950 并启用 aiter 稀疏 MLA，否则 `_register_plain_fp8_kv_scales` 会直接 raise（`deepseek_v4/amd/rocm.py:169–177`）。所以 `_plain_fp8_kv=True` 时 prefill/decode 一定走 `_forward_prefill_aiter` / `_aiter_sparse_mla`，不存在 bf16 原始 q 流进非 aiter 内核（`rocm_sparse_attn_prefill/decode`）的路径。`sparse_mla_fuses_q_rope()` 也只会在 aiter 已可用时才被求值（`and` 短路）。

### 1.2 数值等价性核对（事实，除非另有标注）

| 项 | 原来的单独 Q pass（vLLM `fusedDeepseekV4FullCacheKernel`，`csrc/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu`） | aiter 融合（`merged/sparse_mla_fp8.py`） |
|---|---|---|
| q-norm | DSV4.1 传 `apply_q_norm=False`（`deepseek_v41/attention.py:1284`） | 非 norm 路径不做 norm；vLLM 不传 `q_norm_eps` |
| RoPE 位置 | 448..511 列，GPT-J 交错，对 (2p, 2p+1) 成对旋转（.cu:899–921） | `j=(col-448)>>1`、`sin=cs_base+32+j`、偶数列 sin 取负（`rope_cs` 702–713，`rope_fma` 123–129） |
| cos/sin | fp32 `[max_pos,64]`，cos‖sin（op 检查，.cu:1080–1085） | wrapper 检查 fp32 `[P,64]`、行连续（`merged/sparse_mla.py:48–113`） |
| 计算精度 | fp32；编译器可能把 `x_e*c - x_o*s` 收缩成 fma | 显式 `fma(x, cos, x_pair*±sin)`，按作者说法与 Q kernel 编译后的收缩方式一致 |
| fp8 转换 | `x*scale_inv`，钳位 ±448，`__hip_fp8_e4m3`（.cu:131–155，924–931） | `quant_e4m3`：`clamp(x*inv_scale, ±448).to(float8e4nv)`（132–134） |
| scale | 主机预先算好的 `_flashinfer_fp8_q_scale_inv`（当前 = 1.0） | 内核里算 `1.0/q_scale`（1092–1093）。softmax 常数 `c=q_scale*k_scale*sm*log2e`，与 fp8-q 路径相同 |
| positions | int64，连续（op 检查） | wrapper 检查 int64、`[C]`、stride 1 |
| neox/gptj | DSV4 使用 `is_neox_style=False` | 只实现 GPT-J，没有 neox 开关 |

结论：两边语义一致，只在舍入上有差异。当前 `q_scale=1`，所以"内核里算倒数"与"主机预算倒数"完全相同；对一般的 scale，**推断**最多差 1 ulp，可以忽略。KV 字节逐位相同：vLLM 测试有 `torch.equal(kv_only_cache, cache)` 断言（3296 附近），旧配方日志里也是 "SWA cache bit-identical"。所以 P→D 传过去的 KV 内容不变。

### 1.3 问题清单

**V1【必须修】依赖顺序与 CI 覆盖：在 vLLM main 上，这个功能是死代码，新测试会永远 skip。**
- 事实：`src/up/wt/main/docker/Dockerfile.rocm_base:12` 是 `ARG AITER_BRANCH="v0.1.31.post1"`；v0.1.31.post1 的 `sparse_mla_fwd` 没有 `q_rope_positions`。新测试一开头就 `if not sparse_mla_fuses_q_rope(): pytest.skip(...)`（3253–3254）。`kernels.yaml:668` 加了测试，但在 AMD CI 上只会 skip。
- 影响：PR 合入时既没有功能，也没有 CI 证据；评审方会要求看到 kernel 已经合入的证据。
- 修复：按 §4 的顺序，aiter PR 合入 → aiter 发版 → bump `AITER_BRANCH` → vLLM PR 再 ready（可以先开 draft）。PR 描述里写清楚"旧 aiter 自动退回原路径"，并附上手工跑过的测试和性能日志。commit message 里的 `ROCm/aiter#7997` 要换成最终真正合入的那个 aiter PR 号。

**V2【建议改】`_plain_fp8_sparse_mla` 只凭 dtype 推断"原始 q"，这个语义对 DSV4（非 .1）是错的。**
- 事实：`deepseek_v4/amd/rocm.py:208–212`，只要 `q.dtype == bf16` 就传 `q_rope_positions`，内核只做 RoPE+cast。DSV4（非 .1）的 fp8 插入调用 `fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert` 时没有传 `apply_q_norm`（`deepseek_v4/attention.py:800–812`），而 schema 默认 `apply_q_norm=True`（`csrc/torch_bindings.cpp:464–468`），也就是说 DSV4 需要逐 head 的 RMSNorm。目前 DSV4 不会产生 bf16 q：它没有 override `_fused_qnorm_rope_kv_insert`，plain fp8 分支总是返回 `q_fp8`。所以**目前没有 bug**。
- 风险（推断）：以后如果有人照搬 DSV4.1 的门控去打开 DSV4，会悄悄漏掉 q-norm，精度回退却不报错。
- 修复：让调用方显式声明，例如给 `_plain_fp8_sparse_mla` 加一个参数 `q_rope: bool = False`，只有 DSV4.1 传 True；或者在 DSV4 的调用点断言 `q.dtype == float8_e4m3fn`。顺带在 DSV4.1 的门控里加上 `not self.rotary_emb.is_neox_style`（aiter 只支持 GPT-J）。

**V3【建议改】阈值看的是整步 token 数，混合步的 decode 行也会走融合路径，并失去 AKR decode。**
- 事实：门控条件是 `q.shape[0] >= self._fused_q_rope_min_tokens`（`deepseek_v41/amd/rocm.py:1158–1162`），`q` 包含 decode 行和 prefill 行。`_forward_decode` 新加了 `q.dtype == fp8` 守卫（1605），所以 bf16 q 的 decode 行不会走 AKR `sparse_mla_decode`，而是走 aiter 融合路径（这个守卫本身是必要的，否则 AKR 会收到 bf16 q）。AKR 只服务 ≤1024 行（`akr_routes.py:65` 的 `MAX_ROWS = 1024`；`akr_mla.py:71`）。
- 影响：
  - 我们的配方（事实，`w-up/arms/u12-full.sh:16–20`）：P 是 `cudagraph_mode NONE`，`--max-num-batched-tokens 32768`，没有 decode 行；D 是 `FULL_DECODE_ONLY`，`--max-num-seqs 512`，`--max-cudagraph-capture-size 2304`，`SPEC_K=2`。按每条序列 1+2 个 token 算，D 的最大步是 512×3=1536 < 2048，所以**当前配方下 D 不受影响**（推断，前提是 SPEC_K 就是投机 token 数）。
  - 但余量不大：如果 `SPEC_K≥3`（512×4=2048），或者 `max-num-seqs≥683`，D 的 decode 步就会进入融合路径，而且正好落在 capture 范围内（≤2304，见 §1.4）。也就是说，"decode 不受影响"只是配置上恰好成立，代码并不保证。
  - 非 PD 的聚合部署里，一个 ≥2048 token 的混合步（比如 500 个 decode + 1600 个 prefill）会让 ≤1024 行的 decode 部分失去 AKR 路径（推断：可能变慢，需要测）。
- 修复（二选一）：门控加上 `swa_metadata.num_decode_tokens == 0`（`DeepseekSparseSWAMetadata.num_decode_tokens` 是主机侧的 int，`sparse_swa.py:233`，不会引入同步；cudagraph capture 下也是静态值），更贴近"只对 prefill 全步生效"的意图；或者保持现状，但在 commit message 和注释里写明混合步的行为，并附上测量。

**V4【建议改】2048 阈值缺少数据支撑。**
- 事实：commit message 只说"默认 2048"。阈值的含义与 `_Q_PAD_COPY_MIN_TOKENS = 2048` 类似（`deepseek_v41/attention.py:111`）。现有的 kernel 数据（旧配方日志，64 heads）只有 N=8192/16384 两个点，两点都是净收益。insert 节省量和 attention 开销都大致与 N 成正比，所以 **推断** 在 1024–2048 之间可能仍有收益；小 C 时 aiter 会切 split，每个 split 都要重新加载 bf16 q 并重做 RoPE，开销可能反超。
- 修复：做 kernel 级扫描（§3.2），覆盖 T∈{256,512,1024,2048,4096,8192,16384,32768}、H_local∈{8,16,32,64}、CSA/HCA/SWA 三种层，把结果写进 PR。必要时阈值按 H 分档，或者改成模块常量。

**V5【建议改】测试没有覆盖生产路径和分派逻辑。**
- 事实：新测试的覆盖范围：
  - 只有 H=64；
  - 两块独立分配的 cache（`random_cache()` 调了两次，3267–3270），对应 aiter 的 TWO_LOOPS；
  - 输出只有 bf16（加 inv-RoPE）。

  而在 gfx950 上，DSV4.1 生产路径总是用 MXFP8 输出（`_alloc_attn_out` 1258–1278 返回 `QuantizedActivation`）。aiter 测试的注释说 vLLM 的两块 cache 是"页交错的一次分配"（main 版 `test_sparse_mla_fp8_two_caches`），对应单循环。测试没有走 `_plain_fp8_sparse_mla`，也没有走 `_fused_qnorm_rope_kv_insert` 的门控。容差是最大输出的 1 个 bf16 ulp（3334），见 A3 里关于脆弱性的说明。
- 修复：
  1. 参数化 `out_mxfp8 ∈ {None, (data, scale)}`，MXFP8 的容差参照 aiter，用 2^-3×max；
  2. 加一种"一次分配、页交错、共用 scale"的 cache 布局；
  3. H 增加 16/32（对应 TP>1）；
  4. 加一个轻量的分派测试：mock `sparse_mla_fuses_q_rope`，断言 ≥ 阈值时返回 bf16、< 阈值时返回 fp8、PCP 或旧 aiter 时返回 fp8；
  5. 把 `vllm/models/deepseek_v4/amd/rocm.py` 加进 `kernels.yaml` 该步骤的 `source_file_dependencies`（633–659）。目前 `_plain_fp8_sparse_mla` 所在的文件改了不会触发这个测试。

**V6【可选】KV-only 插入没有传 `self.kv_mxfp8`，也没有断言 int64。**
- 事实：新代码调用 `fused_deepseek_v4_kv_rope_insert` 时传了 7 个参数（1167–1175）。基类在 PCP/forward_kv 里都传 `self.kv_mxfp8`（`attention.py:831–842, 1188–1199`）。`kv_mxfp8` 只在 packed（uint8）cache 分支才起作用（.cu:1112–1121），对 fp8 cache 没有影响；op 本身也会检查 int64。
- 修复：为了和基类对称，把它补上，并加 `assert positions.dtype == torch.int64`，这样维护者以后不用再核对一次。

**V7【可选】env var 的取舍。**
- 事实：命名与 `VLLM_ROCM_AITER_FLYDSL_SPARSE_MLA_MIN_TOKENS` 一致，注册完整（TYPE_CHECKING 和字典里都有），会自动进入 `compile_factors()` 的哈希（`envs.py:2618` 起，不在 ignore 列表里，这是对的）。#67800 原来用的名字是 `VLLM_ROCM_FUSE_Q_ROPE_MIN_TOKENS`（`w-up/instr/p_smla_rope.py:20`）。
- 建议：vLLM 上游不太欢迎新增 env var，可以考虑先用模块常量（参照 `_Q_PAD_COPY_MIN_TOKENS`）；如果保留 env var，要写清楚"≤0 = 所有真实步都融合，>max_num_batched_tokens = 关闭"。

**V8【可选】可观测性与首次编译。**
- 事实：功能启用时没有日志。profile/dummy run 没有 metadata，所以 Q_RAW 内核变体要等到第一个 ≥2048 token 的真实步才 JIT 编译（`rocm.py` 里没有 warmup；旧配方文档 `p_smla_rope.py:39–40` 也记录了这一点）。
- 建议：加一行 `logger.info_once`，说明融合 Q RoPE 已对 ≥N token 的步启用，或者 aiter 不支持；在 PR 里给出冷启动后首个大请求的 TTFT（Triton 缓存清空时）；如有必要再加 warmup。

**V9【可选】版本探测方式。**
- 事实：用签名探测（`"q_rope_positions" in inspect.signature(...)`）简单可靠，用 `functools.cache` 缓存后只做一次 import。如果以后 aiter 删掉 `q_norm_eps`（见 A2），vLLM 不受影响，因为它没用这个参数。aiter 的所有 ValueError 条件（arch、fmt、geometry、dots、has_invalid、skip_reduce、heads、q_scale、cos_sin、positions、strides、devices、cache 可寻址）在 vLLM 调用点上都满足，**推断**运行时不会抛错。
- 建议：保持现状。可以另外请 aiter 暴露一个特性常量（比如 `SPARSE_MLA_FUSED_Q_ROPE = True`），比靠签名更明确。

### 1.4 CUDA graph 与 decode 的影响（事实 + 推断）

- 事实：`_fused_qnorm_rope_kv_insert` 在 capture 区域里执行；`_sparse_indexer_and_attn` 带 `@eager_break_during_capture`（`attention.py:1111`，rocm.py:1179；docstring 写明 "Only the latter runs in the eager break"，`attention.py:953`）。门控只依赖静态形状 `q.shape[0]` 和 init 时固定的配置。
- 推断：
  - 即使某个 ≥2048 的尺寸被 capture，capture 时和 replay 时走的分支、q 的 dtype 都相同（captured 部分只做 KV-only 插入；eager 部分每次 replay 都按同样的 bf16 q 调 aiter），所以是一致的，不需要加 `is_current_stream_capturing()` 判断；
  - aiter wrapper 只做主机侧检查，对 graph 安全；
  - P 是 eager 的（`cudagraph_mode NONE`），不涉及 graph。D 是 `FULL_DECODE_ONLY`，capture 到 2304，但在当前 `max-num-seqs 512 × (1+SPEC_K=2) = 1536` 的配置下，不会出现 ≥2048 的 decode 步。如果以后调大 SPEC_K 或 max-num-seqs，2048–2304 的 decode 尺寸就会在 capture 范围内走融合路径。按上面的分析这仍然是一致的，但 decode 的性能特征会变（V3）。要在 §3 里用 D 的步长直方图确认。
- 内存（推断，正面影响）：融合路径不再分配 `q_fp8`（T×H×512 字节）。16384 token×64 heads 时，每层少一块 512 MiB 的临时张量。

### 1.5 性能

- 事实（我们的 1P1D 实测，按任务说明）：P 全步 −3%，单引擎 32k-token 步约 −2%，吞吐变化在噪声范围内，GSM8K 通过。注意这是 **image PR stack + aiter v0.1.30.post2 overlay** 的组合（`w-up/arms/u14-rope.sh`），不是 vLLM main + aiter v0.1.31.post1，上游组合需要重新测（§3）。
- 事实（旧配方 kernel 级测量，64 heads，aiter#7997 on 0.1.29，`w/logs/p-smla-rope/cr-001b-k02-unittest-1202T0849.log:81–87`）：

| N, 层 | insert（µs） | attention（µs） | 每层节省 |
|---|---|---|---|
| 8192 csa | 212.4 → 14.5 | 750.6 → 787.7（+5%） | 98 µs |
| 8192 swa | 206.9 → 14.4 | 224.2 → 271.1（+21%） | 124 µs |
| 16384 csa | 382.2 → 19.2 | 1480.4 → 1586.9（+7%） | 203 µs |
| 16384 swa | 387.0 → 19.4 | 426.2 → 495.7（+16%） | 247 µs |

- 推断：
  - 收益来自不再对 Q 做一次完整的 HBM pass（读 bf16 再写 fp8），代价是 attention 读 bf16 q（字节数翻倍）以及 in-kernel 的 RoPE/cast；
  - SWA 层的 key 列表很短（2 个 tile），Q 准备没办法藏在 gather 后面，所以相对开销更大。

### 1.6 与最新 vLLM main（`bded28aa06`）的冲突（事实）

- `git diff --stat 5a571ad7f7 bded28aa06` 对本 commit 涉及的 6 个文件（另外还查了 `deepseek_v41/attention.py`、`akr_attn.py`、`akr_mla.py`、相关 .cu）输出为空；`git merge-tree --write-tree --merge-base=5a571ad7f7 bded28aa06 a604363116` 干净（exit 0）。**无冲突**。
- main 的 33 个新 commit 里有 7 个与 ROCm/DeepSeek 相关，但都没有动这些文件。

### 1.7 测试缺口（汇总）

1. MXFP8 输出 + inv-RoPE（生产配置）；
2. "一次分配、单循环"的 cache 布局；
3. H∈{16,32}；
4. 分派门控（阈值上下、PCP、旧 aiter、AKR 守卫）的单元测试；
5. `source_file_dependencies` 补上 `deepseek_v4/amd/rocm.py`；
6. 端到端：一个长上下文精度对比（teacher-forced logprob 差），而不只是 GSM8K（§3.1）。

---

## 2. aiter 侧

### 2.1 改动概要（事实）

#7997（`b7c8a1ccd`，作者 Fangzhou Ai，基于 `95d211284`）改了 3 个文件，+401/−14：

- `sparse_mla.py`：`sparse_mla_fwd` 新增 `q_rope_positions / q_rope_cos_sin_cache / q_norm_eps`；`_check_q_rope_fusion` 校验（只支持 gfx950、bf16 q、fp8_scalar、`qk_rope_head_dim=0`、`kv_lora_rank=512`、fp8 dots、`!has_invalid`、`!skip_reduce`、H∈{8..128}、单值 q_scale、fp32 `[P,64]` cos_sin、int64 `[C]` positions、q 末维 stride 为 1）；q_raw 时如果 gfx950 fp8 内核无法寻址 cache 就 raise，不会悄悄回退。
- `sparse_mla_fp8.py`（gfx950 Gluon 内核）：
  - 新增 `Q_RAW` 变体：在 `loop` 开头由 `qraw_issue` 发出 raw q 和 cos/sin 的全部 load，先发第一次 KV gather，再用 `qraw_finish` 做 RoPE 和 cast；
  - 寄存器内的 `swap_pairs` 取配对列；
  - `APPLY_Q_NORM` 变体（`q_raw_norm`/`rot_fp8`）在 ring 开始使用之前完成 norm（需要做行规约，经过 LDS），配对列用第二次 global load 取得；
  - TWO_LOOPS 时 q 在第一个循环里准备一次，两个循环共用。
- `op_tests/.../test_sparse_mla.py`：`test_sparse_mla_fused_q_rope`。C∈{1,64,1000}、H∈{16,64}、swa_only/two_lists、out_mode∈{bf16, inv_rope, inv_rope_mxfp8}；q_scale 只测了 1；容差是最大输出的 2^-7（mxfp8 为 2^-3）。

### 2.2 rebase 忠实度核对（事实）

| 比较 | 结果 |
|---|---|
| v0.1.31.post1：`merged` 相对 `base` 的内核 diff vs #7997 的内核 diff（只比较 +/− 行） | 只多了一处：`do_not_specialize_on_alignment=["pos_ptr"]` → `["pos_ptr", "qpos_ptr"]`（v0.1.31.post1 由 #8175 引入了这一参数，rebase 把 `qpos_ptr` 加了进去） |
| `git merge-tree --merge-base=95d211284 FETCH_HEAD(main) refs/pr/7997` 自动合并的两个源文件 vs `merged` | 内核：只差上面那一行；wrapper：只差我们新加的 `q_scale.device` 检查、positions/cos_sin 的 `stride==1` 检查、设备检查（`merged/sparse_mla.py:87–113`） |
| v0.1.30.post2 overlay（实测所用）vs 原始 `git show v0.1.30.post2:...` | 内核 diff 与 #7997 完全一致（v0.1.30.post2 没有 `do_not_specialize_on_alignment`，所以也没有 `qpos_ptr` 那一行）；wrapper diff 与 v0.1.31 的 rebase 完全一致 |
| `w-up/instr/vendor/aiter7997-b7c8a1cc` 的 3 个文件 | 与 `refs/pr/7997` 的 blob 一致（46dff4866 / 19f381d29 / 31a9ab001） |
| aiter main（`8cbcc5a85`）vs v0.1.31.post1 | `sparse_mla_fp8.py`/`sparse_mla.py`/`test_sparse_mla.py` 的 blob 相同（2a27691b6 / 515f4e4e0 / 5fb0847ed） |

结论：两个 rebase 都忠实承载了 #7997；新加的 3 处都是加固，没有改变语义。注意：
1. rebase 只以文件形式存在，没有 commit，也没有测试文件；
2. 实测数据来自 v0.1.30.post2 的版本（`qpos_ptr` 按对齐特化），上游实际会合入的是 v0.1.31.post1/main 的版本，需要重新测（§3）。

### 2.3 内核正确性核对（非 q_norm 路径）

事实（读代码）：
- **列划分**：`NOPE=448`、`ROPE_HALF=32`、`D=512`。WHOLE_ROWS 时 4 个 128 列的块里只有第 4 块（384..511）参与 RoPE（`qraw_finish` 737–758），前 384..447 列 cos=1、sin=0，结果不变；非 WHOLE_ROWS 时对整行 512 列都用 `rope_cs(0, D)` 计算，被 mask 的列同样 cos=1、sin=0。
- **交错**：`swap_pairs` 在寄存器里交换 2i 和 2i+1 列。q 的 dot 操作数布局 `DotOperandLayout(0, QK_MFMA, 16)` 中每条 lane 持有连续 16 个 k 元素，块起点是 16 的倍数，所以一对元素总在同一 lane 内；符号由 `gl.where((cq & 1)==0, -sin, sin)` 给出，偶数列 = `x_e·c − x_o·s`，奇数列 = `x_o·c + x_e·s`，正确。
- **cos/sin 索引**：`cs_base = qcs_ptr + pos*qcs_stride`，`pos = gl.load(qpos_ptr + row)`（每个 program 只处理一个 query 行）。
- **ragged/padding 掩码**：
  - 当 HEAD_BLOCKS>1 时，grid 会被补齐到 XCD 数的倍数，`row >= num_queries` 的 program 会在加载 q 和 positions 之前就 return（1074）；当 HEAD_BLOCKS==1 时 grid=(C,…)，不存在越界行；
  - split padding 的 program 也会提前 return（1076）；
  - 当 BLOCK_H<BLOCK_M（H=8 时）多出来的 head 行，`load_q` 用 mask 读成 0，它们的配对列也是 0；
  - 每行 key 数不同的 ragged 情况不影响 Q 准备；`has_invalid=False` 是强制要求（vLLM 的 ragged builder 保证没有 −1）。
- **fp8/scale**：`quant_e4m3` 与 vLLM 的 `packFp8E4M3x16` 一致；`c = q_scale·k_scale·sm_scale·log2e` 与 fp8-q 路径一致（1100–1102）。
- **TWO_LOOPS**：第一个循环返回 q（`q = st[3]`，909），第二个循环拿到 `qraw=None` 后直接复用，不会重复准备。

推断 / 待验证：
- `swap_pairs` 末尾的 `convert_layout` 是否真的是 no-op（不经过 LDS）。如果它被降成经过 LDS 的转换，它发生在 ring 已经开始使用之后（第一次 gather 已经发出），分配器会给它单独开 scratch，结果仍然正确，但 LDS 占用会增加，可能影响 occupancy。GPU 测试通过只能说明结果正确，说明不了没有额外开销。需要检查编译后的 TTGIR 有没有 `local_alloc`，以及 LDS 大小。
- positions 没有做 `pos < P` 的上界检查（vLLM 自己的 kernel 也没有），是否越界由调用方负责。

### 2.4 问题清单

**A1【必须修】rebase 只有文件，没有 commit 和测试；测试文件与 aiter main 冲突。**
- 事实：`git merge-tree` 显示 `op_tests/triton_tests/attention/test_sparse_mla.py` 有 CONFLICT（main 在末尾追加了 `test_fp8_dots_keep_the_softmax_tail`，#7997 也在末尾追加），两个源文件则能自动合并。
- 修复：基于 aiter main，cherry-pick `b7c8a1ccd` 并保留 Fangzhou Ai 的 author，把测试冲突解决成"两段都保留"；我们的 3 处加固单独放一个 commit；再按 A2/A3 处理。

**A2【必须修（先决定）】q_norm 变体：建议删除。** 详见 §2.5。

**A3【建议改】测试覆盖与容差的稳健性。**
- 事实：#7997 的测试只测了 q_scale=1、H∈{16,64}、两块独立分配的 two_lists，没有强制 split，也没有测错误路径。
- 推断：容差取最大输出的 1 个 bf16 ulp，这只有在 q code 翻转极其罕见时才站得住。docstring 声称约 1e-8 的 q code 会落在相邻的 e4m3 码上（作者的经验值，前提是 vLLM 的 HIP kernel 也是那样收缩 fma）。C=1000、H=64 时约有 3.3e7 个元素，期望约 0.3 次翻转。一旦编译器改变了收缩方式，翻转率就可能升高 1–2 个数量级，测试就会失败。种子是固定的，所以在同一平台上结果是确定的，但它对编译器版本很敏感。
- 修复：见 §2.8。容差改成"严格逐元素比较（≤1 bf16 ulp）的行占比 ≥99.99% + 全局 rel-L2 上限"，或者按 e4m3 步长推导误差上界。

**A4【建议改】性能与资源数据要随 PR 一起给出。**
- 事实：基线代码注释里写着两循环内核在 64 heads 时就会 spill（`merged/sparse_mla.py:570–571`）；`_fp8_plan` 因此在 two_loops 且 H=64 时改用 32 个 head 一个 block。旧配方测得 attention +5–21%（§1.5）。
- 推断：
  - WHOLE_ROWS（BLOCK_H=64、4 warps）时，从 `qraw_issue` 到 `qraw_finish` 之间，raw q 4 个块的 bf16 要占约 64 VGPR，cos/sin 约 32；原来的 fp8 q 只要约 32 VGPR。加上 [64,512] fp32 的 acc（约 128 VGPR），在 `waves_per_eu=2`（每条 lane 256 VGPR）下有 spill 风险；
  - 非 WHOLE_ROWS（BLOCK_H≤32）时，q 操作数在 key waves 之间是复制的，raw q 会被每个 wave 各读一次（来自 L1/L2），字节数是原来的 2 倍；
  - 小 C 切 split 时，每个 split 都要重做一遍 Q 准备。
- 修复：在 PR 里给出每个变体的 `n_regs/n_spills/shared/occupancy` 对比（Q_RAW vs fp8-q，覆盖 BLOCK_H∈{8,16,32,64}、单/双循环、split），以及 attention 内核在 C∈{2k,8k,32k}、SWA/CSA 下的耗时。之后可以考虑优化：比如先把不需要 RoPE 的 0..383 列 cast 掉，减少寄存器存活时间；需要实测权衡。

**A5【可选】内核 repr 区分不出 Q_RAW 变体。**
- 事实：`_sparse_mla_fp8_repr` 只用到 `BLOCK_H/ROPE_TAIL/LAZY_LOG2/ADDR64/HEAD_BLOCKS`（1001–1003），所以 rocprof 里 fp8-q 和 raw-q 的内核同名。
- 修复：显式加一个 `Q_RAW` constexpr（以及保留下来的话 `APPLY_Q_NORM`），并放进 repr。

**A6【可选】文档化数值约定。**
- docstring 里写清楚：参考实现是"fp32 GPT-J、`fma(x, cos, x_pair·±sin)`、`clamp·e4m3 RNE`"；"1e-8" 是经验值，依赖调用方 kernel 的编译方式；只支持 GPT-J；positions 越界由调用方负责。

**A7【可选】保留并在 PR 描述里说明我们新加的 3 处加固（`qpos_ptr` 不按对齐特化、设备检查、连续性检查）。**
- 推断：v0.1.30.post2 那版（实测用）没有 `qpos_ptr` 的去特化，`positions[num_decode_tokens:]` 起点不是 16 字节对齐时会多编译一个变体，最多引起一次 JIT 卡顿，不影响正确性。

### 2.5 q_norm 变体：修还是删？

事实：
- vLLM 没有调用方。DSV4.1 的标准路径是 `apply_q_norm=False`（`deepseek_v41/attention.py:1284`），vLLM 的改动不传 `q_norm_eps`。
- 需要它的只有 DSV4（非 .1）：fp8 插入使用默认的 `apply_q_norm=True`（`deepseek_v4/attention.py:800–812`）。但本次 vLLM 改动并没有为 DSV4 打开融合路径。
- 实现上，docstring 自己写着 "Unoptimised"（`merged/sparse_mla.py:928–929`）：配对列要做第二次 global load（`rot_fp8` 674–700），而且要在 ring 开始使用前经 LDS 做 `convert_layout`（`q_raw_norm` 760–804）。
- 我们加的测试 `test_sparse_mla_fused_q_norm_rope[1000-64-two_lists]` 在 GPU 上失败（max err 0.81 > tol 0.31）。这个测试文件没有保存在本地（在 `w-up/` 下搜不到），其余参数组合的结果也需要确认。

推断（原因分析）：
- tol 0.31 = 2^-7·max|ref|，所以 max|ref|≈40，误差约 2.6 个 bf16 ulp。如果是结构性错误（比如 RoPE 索引或 norm 位置错了），误差应该是 O(max|ref|) 的量级，而且 C 小的时候也会失败。
- 带 norm 后，每个元素都要乘 `rs`。vLLM 用 warp 蝶形求和加 `rsqrtf`，aiter 用 `gl.sum` 加 `gl.rsqrt`，两者的求和顺序和 rsqrt 实现不同，`rs` 会有约 1 ulp 的差异。这会让每个元素都有约 2–4e-6 的概率在 e4m3 舍入边界上翻转，3.3e7 个元素里就是约 100 次翻转；落在大的 q 分量或大的 V 上，就足以超过 1 个 bf16 ulp。只在最大的 C 和 two_lists 上失败，也符合这种统计特征。

诊断方法（要用 GPU，以后再做）：
- 用全是 ±1 的 q 和 `q_norm_eps=0`，这时 `rs=rsqrt(1)=1` 是精确的，q_norm 路径应当与非 norm 路径几乎逐位一致；如果仍有大误差，就是真 bug。
- 或者先在 torch 里做 norm，再走非 norm 的融合路径，和 q_norm 路径对比，把差异限定在 norm 本身。

建议：**从本次 aiter PR 中删掉 `q_norm_eps` 和 `APPLY_Q_NORM`**，包括 `q_raw_norm`、`rot_fp8`、wrapper 参数和 docstring。理由：
1. 没有调用方；
2. 没优化过，还多了一个 constexpr 变体和一段 LDS 路径；
3. 测试没过，原因也还没坐实；
4. 去掉之后 API 更小，评审更快。

vLLM 只检查 `q_rope_positions`，所以删掉不会影响 vLLM。等以后要为 DSV4（非 .1）打开融合时，再单独提一个 PR：带上调用方、优化过的实现（配对列在寄存器内取、norm 与 ring 的时序重新安排），以及基于上面诊断方法的测试。

如果一定要保留：至少把测试的参考实现改成和 vLLM kernel 一致（fp32 平方和、`/512 + eps`、rsqrt），容差改成按翻转统计的形式（§2.8），并在 PR 里说明这部分没有调用方。

### 2.6 性能（汇总）

- 收益和代价见 §1.5；资源风险见 A4。
- 推断：
  - 非 norm 路径没有额外的配对列 load（`swap_pairs` 在寄存器里完成）。cos/sin 是按 slice 布局做的带 mask 的 load，只有 64 个有效值，流量可以忽略；
  - 主要代价是 q 的字节数翻倍，以及 Q 准备的 ALU 落在第一个 tile 之前。长列表的 CSA/HCA 层可以把它藏起来，短列表的 SWA 层藏不住。

### 2.7 与 aiter main 的冲突（事实）

- aiter main `8cbcc5a85`（2026-12-13）上，三个相关文件与 v0.1.31.post1 逐字节相同（§2.2）；`95d211284..main` 期间动过这几个文件的提交：#6199（gfx942 fp8）、#7510、#8175（不按 positions 偏移重复编译）、#8036（测试分片）。
- 把 #7997 合到 main：两个源文件自动合并，测试文件一处冲突（末尾追加，很容易解决）。v0.1.31.post1 的 `merged/` 文件可以直接作为 aiter main PR 的源文件。

### 2.8 aiter PR 需要的测试

1. 正确性矩阵：C∈{1, 64, 1000, 4096}；H∈{8, 16, 32, 64, 128}（8 = head padding，128 = HEAD_BLOCKS>1 和行补齐）；cache 布局∈{swa_only, two_allocs(two loops), one_alloc(页交错、同一 scale，单循环，vLLM 生产路径)}；`kv_splits∈{None, 3}`；out∈{bf16, inv_rope, inv_rope_mxfp8}。
2. q_scale∈{1.0, 0.5, 0.37}，非 2 的幂用来检查 scale 的折叠是否正确。
3. 从一个更长的 int64 张量里取 positions 切片，起点是奇数偏移（覆盖 `qpos_ptr` 去对齐特化）；positions 取到接近 P−1。
4. q 的 head stride ≠ 512，比如取 `[C, H', 512]` 的前 H 个 head（`q_stride1` 是 constexpr，换布局要验证）。
5. 错误路径（只需要主机侧 raise，非常便宜）：fp8 q + q_rope、`has_invalid=True`、`skip_reduce=True`、H=24、q_scale 为 None 或多值、cos_sin 是 bf16 或 `[P,32]`、positions 是 int32 或不连续、只传 cos_sin 不传 positions、非 gfx950 时 skip 或 raise。
6. 容差：每个用例除了 `max_abs ≤ 2^-7·max|ref|` 之外，再加"超出容差的行 ≤ 1e-4"和"rel-L2 ≤ 1e-4"，避免编译器换收缩方式后测试变得脆弱。
7. 不回归：原有的 `test_sparse_mla_fp8_kernel`、`test_sparse_mla_fp8_two_caches` 全部通过（不传 q_rope 时 constexpr 路径和原来一样）。
8. 性能：在 op_benchmarks 里或 PR 描述中，对比"vLLM 风格的单独 Q kernel（或 torch 参考）+ fp8-q 内核"和"Q_RAW 内核"的耗时，并给出 §A4 的资源表。

### 2.9 目标仓库：aiter main，而不是 amd-kernels（事实 + 推断）

- 事实：
  - 被修改的内核就是 aiter 的 `aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py`；vLLM 通过 `aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd` 调用它（`_aiter_ops.py:4652`）；
  - vLLM 用 `AITER_BRANCH` 固定 aiter 版本（`Dockerfile.rocm_base:12`）；
  - amd-kernels（`Inferact/amd-kernels`，`docker/Dockerfile.rocm:608–612`）服务的是 AKR 路由（如 `rope_fp8_kv_insert`、`sparse_mla_decode`），只覆盖 ≤1024 行的 decode 规模（`akr_routes.py:65`）。
- 推断：把改动放到 amd-kernels 等于复制整个 prefill 内核，并另开一条 vLLM 调用路径，代价大、收益小。所以目标应该是 **aiter main**，然后等 aiter 发版、vLLM bump 版本。

---

## 3. 验证方案：main 与 main+change 各要测什么（两边都要装 aiter 文件）

配置（都基于 vLLM main `bded28aa06` 的 ROCm 镜像，aiter v0.1.31.post1）：

| 名称 | vLLM | aiter |
|---|---|---|
| A | main | 原版 v0.1.31.post1 |
| A′ | main + change，`VLLM_ROCM_AITER_SPARSE_MLA_FUSED_Q_ROPE_MIN_TOKENS=1000000000` | v0.1.31.post1 + `merged/` 两个文件（如果按 A2 删掉 q_norm，就用删减后的版本） |
| B | main + change（默认 2048） | 同 A′ |

### 3.1 正确性
1. A 与 A′ 的输出应当逐位相同：fp8-q 路径不应受 overlay 影响。用固定 prompt 做 greedy 输出对比，再在 kernel 级对 `_sparse_mla_fp8` 的输出做逐位比较。
2. B 与 A：
   - 在 8k/32k/128k 长上下文上做 teacher-forced logprob 对比（报告 top-1 logprob 的 max/mean 绝对差，以及 greedy 输出 token 的一致率）；
   - GSM8K（已经做过，换成上游组合后要重做）；
   - 加一项长上下文任务（例如 needle/RULER 的子集），因为每个 P 步都 ≥2048，要覆盖大量融合步。
3. P→D 的 KV 一致性：在 B 和 A 下，从 P 各 dump 几个 SWA cache block，应当逐位相同。

### 3.2 Kernel 级（rocprofv3 `--kernel-trace`，单个 P 引擎或独立脚本）
1. 每层的 `fused_deepseek_v4_*insert` 和 `_sparse_mla_fp8` 耗时，T∈{256, 512, 1024, 2048, 4096, 8192, 16384, 32768}，覆盖 CSA/HCA/SWA 三种层；H_local∈{64, 32, 16, 8}（对应 TP1/2/4/8，按我们支持的配置取）。用这些数据定阈值（V4）。
2. 编译元数据：Q_RAW 与 fp8-q 的 VGPR、spill、LDS、occupancy（A4）。

### 3.3 引擎级 / 端到端（1P1D，与现在的工作点相同，每个配置至少重复 3 次）
1. P：按步长分桶的步耗时直方图（2048/4096/8192/16384）、TTFT p50/p90/p99；再加一个更高 QPS 的点（P 是瓶颈的场景）。
2. D：ITL/TPOT 应当不变；确认 D 的步长直方图里没有 ≥ 阈值的步（V3）。
3. 吞吐（输出 tok/s），以及置信区间。
4. 冷启动：清空 Triton 缓存后，第一个 ≥2048 token 请求的 TTFT（V8）。
5. 显存：profile run 的峰值和 KV cache block 数，应当相同或略好（§1.4）。
6. 回退：用原版 aiter（A 的镜像）加 vLLM change 启动，应当与 A 完全一致（签名探测返回 False），确认在旧 aiter 上没有副作用。

---

## 4. 上游计划（顺序与署名）

0. **先联系作者（需要用户本人去做，本次评审没有在 GitHub 上留言）**：Fangzhou Ai 是 ROCm/aiter#7997（open、stale、与 main 冲突）和 vllm-project/vllm#67800（作者于 12-03 自行关闭）的作者。问他想自己更新 #7997，还是同意我们开一个新 PR 来替代（新 PR 引用 #7997）。
1. **aiter PR（目标 aiter main）**：
   - commit 1：cherry-pick `b7c8a1ccd`，保留 author 和原有 trailer，解决测试冲突；
   - commit 2（我们的）：3 处加固（§2.2），删除 q_norm 变体（A2），扩充测试（§2.8），PR 描述附上资源和性能数据（A4）。
   - 如果 aiter 用 squash 合并，就在 squash message 里加 `Co-authored-by: Fangzhou Ai <fangzhou.ai@amd.com>`，PR 描述写明 "Supersedes/rebases #7997"。
2. **aiter 发版并 bump vLLM 的 `AITER_BRANCH`**：通常由 AMD CI 维护者提交单独的 PR，或者随常规升级一起做。在这之前 vLLM 的测试只会 skip（V1）。
3. **vLLM PR**：
   - 可以在 aiter PR 开出后先开 draft，等版本 bump 之后再标 ready；
   - commit 里已经有 `Co-authored-by: Fangzhou Ai` 和 "Based on vllm-project/vllm#67800"；PR 描述同时链接 #67800 和最终的 aiter PR；
   - 合入前处理 V2/V3/V5（V4 至少附上扫描数据），可选项按评审意见处理；
   - 附上 §3 的正确性和性能数据，并说明旧 aiter 自动回退。
4. 后续（可选）：如果要为 DSV4（非 .1）打开融合，另开 aiter PR（带优化过的 q_norm 变体）和 vLLM PR（为 DSV4 加门控，加上 V2 的显式开关）。

---

## 附录：本次核对用到的命令（全部只读）

```text
git -C src/up/wt/rope show --stat HEAD; git show HEAD
git -C src/up/wt/main diff --stat 5a571ad7f7 HEAD -- <6 files>   # 输出为空
git -C src/up/wt/main merge-tree --write-tree --merge-base=5a571ad7f7 HEAD a604363116   # exit 0
git -C src/up/aiter fetch --filter=blob:none origin main   # FETCH_HEAD = 8cbcc5a85
git -C src/up/aiter rev-parse {v0.1.31.post1,FETCH_HEAD}:<3 files>   # blob 相同
git -C src/up/aiter merge-tree --write-tree --merge-base=95d211284 FETCH_HEAD refs/pr/7997   # 测试文件冲突
diff -u overlay-aiter-v0.1.31.post1/{base,merged}/*.py 与 git show refs/pr/7997 的 +/- 行逐行比较
```
