# 新 PR 审阅：[ROCm][MoE] decode MoE 的 FP8 combine 与 GEMM2 按列块重叠

- 提交：`374c13fd60`。分支 `llying/dsv41-decode-moe-overlap`，工作树 `src/up/wt/dmo`。
- 基线：nightly main `5a571ad7`，加上 #72385 的两个提交，以 cherry-pick 形式叠在上面：
  - `ddc810d2c2` = [#72385](https://github.com/vllm-project/vllm/pull/72385) 头 `a2e9f8a155`；
  - `9126c72ea9` = 后续修复 `bef7f914f1`。`git range-diff` 仅提交信息多了 cherry-pick 行。
- 本提交 9 个文件，+1192/−21。设计见 `PLAN-1212-k50.zh-CN.md` §7-8。
- 约定：
  - **事实** = 读代码 / git 已核实；**推断** = 未验证，均显式标注。
  - 行号指工作树 `src/up/wt/dmo`。
  - 严重度：**必须修** / **建议改** / **可选**。

---

## 0. 结论速览

1. **机制本身正确**（事实 + 推断）：
   - 侧流 fork/join 符合图捕获规范；
   - 所有分支判定都只依赖各 rank 一致的输入（env、权重形状、`M_total`、`dbo_enabled()`），各 rank 发出的 NCCL 调用序列相同，没有发现死锁路径；
   - 0-token rank 已处理并有测试；
   - 结果与整块 `fp8_combine` 逐字节相同（有测试）；
   - 不额外占用权重显存。
2. **必须修：与 #72385 的 AITER RS 优先级相反。**
   - 本 PR 的 env 写明"FP8 也替代 AITER RS"，`fp8_column_combine` 也不查 `_can_use_aiter_ag_rs`；#72385 则是 AITER 优先。
   - **在当前 main（Model Runner V2）上两者没有可观测差别**，因为 AITER AG/RS 永远不会打开（事实，见 #72385 审阅 §2）。
   - #71125 合入后，开 overlap 会把 `M_total ≥ FP8_MIN` 的 decode 步从 AITER bf16 RS 改成 FP8。其中 `FP8_MIN ≤ M < OVERLAP_MIN` 这一段是"不重叠的分组 FP8"，既有损又可能更慢。
3. **upstream 可接受性的主要风险**（建议改）：
   - (a) modular kernel 通过可变属性交接 combine，并提前 return、跳过 `_finalize`；
   - (b) 依赖 AITER 私有 API（`_fused_moe_impl`、`_stage2_override`、按位置解包的 `stage2_args`），而权重一旦重排就无法回退；
   - (c) w2 永久就地重排，形状不变、字节布局改变，所有调用每次都走 K 块 GEMM2，没有 combine 时还要多一次跨步拷贝。
4. **"不作用于 draft 模型"依赖 [#72389](https://github.com/vllm-project/vllm/pull/72389)**（事实）。在 upstream main 上，draft 的 MoE 同样拿到 `use_mxfp4_w4a4_dsv4=True`，满足全部条件，会被重排并走 overlap。提交信息里的说法在 main 上不成立。
5. **实测**（用户提供，PLAN §8.1）：
   - u16 吞吐 854,302，对比 k50 832,758 / 831,081（+2.6% / +2.8%），对比 u14 830,891 / 825,034；
   - 360 请求时 D step 66.9 ms，对比 k50 69.0 / 68.8、u14 68.5 / 69.1；
   - gsm8k 0.970。
   - 收益（约 2 ms/step）大于旧栈估计的 0.7–0.9 ms，需要用每层 profile 核实来源（§7）。

---

## 1. 改动概要（事实）

| 文件 | 内容 |
|---|---|
| `vllm/envs.py` L161-162、L1448-1465 | `VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS`（0/2/4，`env_with_choices`，默认 0）；`..._MIN_TOKENS`（默认 1024，按 DP 各 rank 求和的 token 数） |
| `device_communicators/fp8_combine.py` L183-301 | `exchange_rows`；`column_combine_stream`（`@cache`，最高优先级流，L218-222）；`Fp8ColumnCombine`：`add`（L271-288）、`finish`（L290-301） |
| `device_communicators/all2all.py` L196-219 | `AgRsAll2AllManager.fp8_column_combine`：FP8 关闭、BI 开启或 `num_tokens < FP8_MIN` 时返回 None；**不查 AITER RS** |
| `prepare_finalize/naive_dp_ep.py` L289-305 | `column_combine`：DBO 下或管理器不是 AgRs 时返回 None |
| `modular_kernel.py` L508-516 | `FusedMoEPrepareAndFinalizeModular.column_combine` 默认返回 None |
| `modular_kernel.py` L996-999 | `FusedMoEExpertsModular.gemm2_column_blocks=0`、`column_combine=None` 类属性 |
| `modular_kernel.py` L1769-1801 | `apply` 中设属性 → `_fused_experts(output_alias=None)` → 清属性 → `finish()` → `return output`，跳过 `_finalize` |
| `experts/rocm_aiter_moe.py` | `_write_moe_output` 遇到 `result is output` 直接返回（L321-323） |
|  | `rearrange_column_blocks_`（cycle-leader 就地置换 `[E,K,B]→[K,E,B]`，L518-541）、`column_blocks`（L544-559）、`_takes_model_dim`（L563-569）、`_gemm2_in_column_blocks`（L572-620） |
|  | `AiterExperts._stage2_override` 默认返回 None（L648-650），`apply` 传入（L794） |
|  | `AiterMxfp4Experts`：`_gemm2_column_blocks_unsupported`（L1106-1146）、`process_weights_after_loading` 中重排 w2 与 scale（L1148-1174）、`_stage2_override`（L1176-1186） |
| `vllm/_aiter_ops.py` | `_rocm_aiter_fused_moe_stage2_override`（L479-535，直接调 `aiter.fused_moe._fused_moe_impl`，"Not a custom op"）；`fused_moe_supports_stage2_override`（L3461-3471，`inspect.signature`）；`rocm_aiter_ops.fused_moe(..., stage2_override=None)`（L4339-4349） |
| `.buildkite/test_areas/kernels.yaml` L892-910 | 新的顶层步骤 ":amd: (MI355) AITER MoE Combine Overlap"（mi355_2） |
| `tests/kernels/moe/test_decode_moe_combine_overlap.py`（612 行） | 重排即块转置；块等于 shuffle 后的列切片；按块 GEMM2 对比 AITER（M=4/300/1345，K=2/4）；默认关闭；MK 交接（mock）；两卡 column combine 对比 `fp8_combine`（eager + 图）；两卡 DP MoE 在 FP8 误差内 |

`_gemm2_column_blocks_unsupported` 的放行条件（事实，L1106-1146）：

- DSV4.1 a4w4，且不是 SITU；
- DP>1，且无 EP、无 LoRA、无融合共享专家、无 w2 bias；
- FP8 combine 开启，BI 关闭；
- w2 / scale 连续，`H == hidden_dim_unpadded`，`H % (K·128) == 0`，scale 是 2 维的 `[E·H, S]`，`E·(H/K) % 256 == 0`；
- AITER 的 `_fused_moe_impl` 支持 `_stage2_override`。

---

## 2. 关键机制核实

### 2.1 每次调用实际走的路径（事实；"#71125 后"一列为推断）

设 `M = M_total`（DP 各 rank 之和），`FP8_MIN = VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS`，`OV_MIN = ..._OVERLAP_MIN_TOKENS`。只要层被重排（PARTS>0），GEMM2 **每次都**分 K 块执行。

| M 区间 | GEMM2 之后 | combine | 当前 main（MRV2） | #71125 合入后（推断） |
|---|---|---|---|---|
| `M < FP8_MIN` | `output.view(M,K,w).copy_(blocks.transpose(0,1))`（L619） | `_finalize` → `moe_combine` | RCCL bf16 RS | uniform FULL 图走 AITER RS |
| `FP8_MIN ≤ M < OV_MIN` | 无拷贝 | `finish()`：K 次量化 + 一次分组 a2a + K 次 dequant，不重叠 | FP8（与整块 `fp8_combine` 逐字节相同） | **仍是 FP8，替代了 AITER RS** |
| `M ≥ OV_MIN` | 无拷贝 | 块 i 在侧流上做量化 → a2a → dequant，与 GEMM2(i+1) 重叠 | FP8 + 重叠 | FP8 + 重叠，替代了 AITER RS |
| DBO 开启 | 同第一行 | `_finalize` | 同第一行 | 同第一行 |

我们的 arm 里 `FP8_MIN = OV_MIN = 1024`，所以中间一段为空。PR 的默认值是 FP8_MIN 0、OV_MIN 1024，中间一段就是 `[0, 1024)`，也就是低并发 decode 的全部步。

### 2.2 图捕获安全（事实 + 推断）

- `add` 的执行顺序（L280-286）：
  1. `stream.wait_stream(compute)`：fork，侧流等待 GEMM2(i)；
  2. 在侧流上量化；
  3. `compute.wait_stream(stream)`：GEMM2(i+1) 等量化完成；
  4. 在侧流上执行 a2a 和 dequant。
- `finish` 中 `current_stream().wait_stream(self._stream)` 完成 join（L299-301）。
- fork 和 join 都在同一次捕获之内，侧流在加载时创建（L1169），不在捕获中创建。这符合 PyTorch 多流捕获规范。
- 侧流上的分配来自图池（推断）；`_in_use` 持有引用直到 join，eager 模式下也能防止分配器过早复用（事实）。
- 有 eager 和图回放测试（`test_column_combine_is_fp8_combine_on_two_ranks`、`test_dp2_moe_within_fp8_combine_error`）。生产 u16 全程使用 FULL 图，没有出错。

### 2.3 死锁 / 跨 rank 一致性（事实 + 推断）

各项判定的输入：

| 判定 | 输入 |
|---|---|
| 是否重排 | env、权重形状、AITER 签名（同一镜像） |
| 是否返回 combine | `a1q.shape[0]`（AG 之后的 `M_total`）、env、`dbo_enabled()`（DBO 由 DP 协调） |
| 是否重叠 | 专家 `output.shape[0]`（= `M_total`） |

这些输入在各 rank 上相同。所以各 rank 发出的 NCCL 序列一致：

- 重叠路径：块 0..K−1 依次各一次 a2a，都在侧流上；
- 分组路径：一个 group 内含 K 次 a2a。

**同一个 communicator 在两条流上使用**：docstring 已说明（L236-238）。从第一次 `add` 到 `finish` 之间，计算流只跑 GEMM2，不发集合通信；后续集合通信（下一层 AG）都在 join 之后。因此该 comm 上的操作按流依赖严格有序（推断：依赖 NCCL/RCCL 对"同 comm、跨流有序使用"的语义，目前已由测试和 u16 验证）。

upstream 的先例：DBO 用 `pynccl_comm.bind_stream(comm_stream)`（`ubatch_utils.py` L367；`pynccl.py` L291-300），给并发流单独建 comm。见问题 8。

### 2.4 0-token rank（事实）

- `sizes[rank]=0` 时，本 rank 的 `output` 为 0 行；`_quantize` 跳过 0 行，即量化全部 peer 行；a2a 接收 0 行；`dequant_sum` 遇到 `num_rows==0` 直接返回。
- 所有 rank 都为 0 行时，`a1q.shape[0] > 0` 不成立，不建 combine。
- 测试 `[0,300]`、`[0,1100]` 覆盖了这两种情况。依赖 #72385 后续修复里 pynccl 的 `row_numel` 修改（已包含在分支里）。

### 2.5 显存（事实）

- 权重就地重排，加载时只需一行（B 字节）的 scratch（L530）。
- 运行时每块的 `packed` / `received` 一直存活到 `finish`，总量与整块 `fp8_combine` 相同。
- `moe_out [M,H]` 与原路径相同。
- `allocate_combine_input` 的 symm-mem 缓冲照常保留（未开 `VLLM_USE_NCCL_SYMM_MEM` 时不分配）。
- 没有新增常驻缓冲。

### 2.6 重排后 w2 的使用方

| 使用方 | 是否会读到重排后的 w2 | 依据 |
|---|---|---|
| EPLB | 否，EPLB 需要 EP，`use_ep` 时拒绝 | 事实，L1116-1119 |
| LoRA | 否，拒绝 | 事实，L1118 |
| mono decode | 否，排除 DP>1 / EP / EPLB | 事实，`mono_decode.py` L376 |
| `akr_experts`（EP8 MegaMoE） | 否，只用于 EP | 事实 |
| DSV4 AMD 异构路径（`deepseek_v4/amd/model.py` L459-632，直接用 `w2_weight` 调 `rocm_aiter_fused_experts`） | 否，由 `is_fused_shared_expert_requested` 排除 | 事实，L1119；`config.py` L1462 |
| 模型共享 / 预处理权重（#73272 `weights_already_processed`） | 否，AITER mxfp4 在该路径直接报错 | 事实，`mxfp4.py` L889-895 |
| `Mxfp4MoEMethod.dequantize_weight`（`mxfp4.py` L873-884）/ 在线重量化 `iter_weights_for_quantization`（`online/moe_base.py` L136-175） | 在线重量化的 source 是在 PWAL 之前对 checkpoint 布局做反量化，读不到重排后的 w2。若将来有人在 PWAL 之后调用，会**静默读到错乱的权重** | 推断 |
| 权重重载（layerwise reload） | 重新加载原始权重后再跑一次 PWAL，与重排一致 | 推断，未测试 |
| draft 模型（E128） | 在镜像中（含 #72389）是 a8w4，被 `use_mxfp4_w4a4_dsv4` 条件拒绝；**在 upstream main 上不会被拒绝** | 事实，见问题 2 |
| #72394 split AG/RS（P 侧） | 直接调 `kernel._fused_experts`，拿不到 combine，只走块 GEMM2 + 拷贝，结果正确但多出开销 | 事实，`split_ag_rs.py` `expert()` |

这与 AITER 现有的 `shuffle_weight` 属于同一类问题：同样是就地、非幂等、只改字节布局而不改形状的变换，会打上 `is_shuffled` 标记。

---

## 3. 问题清单

### 问题 1 — 必须修：AITER RS 优先级与 #72385 相反；中间区间的行为

- **位置**：
  - `all2all.py` L196-219：`fp8_column_combine` 不查 `_can_use_aiter_ag_rs` / `should_custom_rs`；
  - `envs.py` L1448-1453："Uses the FP8 combine also where the ROCm AITER custom reduce-scatter would run"；
  - 对比 #72385 `cuda_communicator.py` L685-700：AITER 优先。
- **事实**：
  - 同一个 env 组合下，同一个 decode 步在"开/不开 overlap"时 combine 的语义不同；
  - 判定条件分散在两处（`fp8_combine_supported` 与 `fp8_column_combine`），容易漂移。
  - 当前 MRV2 下 AITER 分支不会打开，所以**目前没有可观测影响**。
- **推断**：#71125 合入后，开 overlap 会让 `M ≥ FP8_MIN` 的 decode 步全部从无损的 AITER RS 变成有损的 FP8。PR 默认值下，`[FP8_MIN, OV_MIN)` 这一段得不到重叠收益，还要付出 K 倍 launch。
- **建议**：
  1. 在 `AgRsAll2AllManager` 或 `CudaCommunicator` 里提供唯一的判定函数，例如 `fp8_combine_applies(num_tokens, sizes) -> bool`，供 `moe_combine` 和 `fp8_column_combine` 共用；
  2. 优先级用数据决定（#72385 审阅 §2.5）：若保留 AITER 优先，`fp8_column_combine` 在 AITER RS 会接受时返回 None；若改为 FP8 优先，就改 #72385，两边一致；
  3. `M < OV_MIN` 时 `fp8_column_combine` 返回 None（或者把 OV_MIN 的默认值与 FP8_MIN 绑定），见问题 5。

### 问题 2 — 建议改：draft 排除依赖 #72389；提交信息与 env 文档的说法在 main 上不成立

- **位置**：提交信息写的是 "applies only to DeepSeek-V4.1 a4w4 experts (not the draft model)"；判定在 L1111-1114，只看 `use_mxfp4_w4a4_dsv4`。
- **事实**：
  - #72389（`config.py`）用 `backends.model_tag in {"eagle_head","dspark_head","dflash_head","draft_model"}` 让 draft 不开 dsv4 a4w4；
  - 没有 #72389 时，draft（E=128、H=5120）满足全部条件：`128·2560 % 256 == 0`、DP2、无 EP。它会被重排，并在 MTP/DSpark 步走 overlap。
- **推断**：功能上没有问题，combine 本来就是 FP8；但这部分没有测过，接受率可能有轻微变化。
- **建议**：二选一：
  - 显式依赖 #72389，在 PR 描述中写明；
  - 在 `_gemm2_column_blocks_unsupported` 里直接复用 `_building_speculative_draft_model()` 的判定。

  同时修正提交信息和 env 文档。

### 问题 3 — 建议改：modular kernel 交接方式（upstream 可接受性）

- **位置**：`modular_kernel.py` L996-999（类属性）、L1769-1801；`naive_dp_ep.py` L289-305。
- **事实**：
  1. 通过 `self.fused_experts.column_combine = ...` 这个**可变属性**交接，置位和清除之间没有 `try/finally`。`_fused_experts` 抛异常时属性会残留，下一次调用可能拿到持有旧 `output` 的 combine。实际上异常通常会终止引擎（推断）。
  2. DBO 用 ubatch 线程交错执行同一层，共享可变属性在那时会有竞争。目前之所以安全，只是因为 `column_combine` 在 DBO 下返回 None。
  3. 有 combine 时提前 `return output`，跳过 `_finalize`。对同步 PF（naive DP，`supports_async=False`）没问题：同步路径的 `_finalize` 不处理 shared experts（L1645-1658 只调 `finalize`；shared experts 只在 L1660 起的 async 分支里执行）。但这依赖一个隐式约定：只有同步 PF 才能返回 combine。docstring 写了 "in place of `finalize` (not `finalize_async`)"，代码里没有断言。
  4. 基类类型注解直接引用了具体类 `Fp8ColumnCombine`（L51、L999），把一个 ROCm/DSV4 专用功能写进了通用基类。
- **建议**：
  - 通过 `_fused_experts(..., column_combine=...)` → `experts.apply(..., column_combine=...)` 显式传参（或放进现有的 `expert_tokens_meta` 一类的 per-call 上下文），去掉可变属性；
  - 如果保留属性，至少用 `try/finally`；
  - 加 `assert not self.prepare_finalize.supports_async()`；
  - 在 `modular_kernel.py` 里定义 `class ColumnCombine(Protocol): add(...); finish()`，基类只依赖这个协议；
  - 在 PR 描述中说明为什么不复用 `supports_deferred_moe_finalize` / `UnfinalizedMoEOutput`：那套机制把 top-k 归约交给下游，而这里是把跨 rank combine 拆开流水化，语义不同。

### 问题 4 — 建议改：依赖 AITER 私有 API；权重重排后无法回退

- **位置**：`_aiter_ops.py` L479-535、L3461-3471；`rocm_aiter_moe.py` L588-600。
- **事实**：
  - 调用的是 `aiter.fused_moe._fused_moe_impl`（私有）和 `_stage2_override`（私有参数）。
  - `_gemm2_in_column_blocks` 按位置解包 8 元组 `stage2_args`（`a2, w1, w2, sorted_ids, sorted_expert_ids, num_valid_ids, moe_out, topk`），并靠 `keywords` 或签名推断是否要覆盖 `model_dim`。
  - AITER 的 `metadata.run_1stage` 为真时会直接 `raise RuntimeError("_stage2_override requires a two-stage MoE config")`（AITER `fused_moe.py` L2185-2187）。
  - 能力探测只看签名（L3471），不看 AITER 版本或 config。
  - 当前 D 使用的 tuned CSV（`w-up/tune/dmoe/a4map4096to2048s/tuned_fmoe.csv`）中，目标形状（model_dim 5120 / inter 1152 / E 384）的所有行都是 `run_1stage=0`。
- **推断**：
  - 换一个 AITER 版本或 CSV、遇到未调优形状，或 AITER 调整了 `stage2_args` 的顺序，都会在**运行时**失败（RuntimeError 或解包错误）。
  - 由于 w2 已经重排，这时没有安全的回退路径，只能崩溃。
- **建议**：
  - 长期：请 AITER 提供公开 API，例如 `fused_moe(..., w2_column_blocks=K)`，或者给 stage2 加 expert-stride 参数，直接读未重排 w2 的列切片。这样连重排都不需要（见 §4.2）。
  - 短期：
    - 在 `_gemm2_column_blocks_unsupported` 里加 AITER 最低版本检查；
    - 解包 `stage2_args` 时检查长度，失败时给出明确的报错；
    - env 文档注明"需要 2-stage config"。
  - 在 PR 描述中写明这个依赖，方便 AITER 维护者知道 `_stage2_override` 已有外部用户。

### 问题 5 — 建议改：重排是永久的，没有 combine 时也有额外开销

- **位置**：`rocm_aiter_moe.py` L603-619；`_stage2_override`（L1176-1186）只要 `gemm2_column_blocks` 非 0 就一定返回 override。
- **事实**：`M < FP8_MIN`、DBO 开启、P 侧 split AG/RS 这几种情况都拿不到 combine，但仍然要：
  - 跑 K 次 stage2 launch，每次用的是为 `model_dim=H` 调出的 config；
  - 额外做一次 `[M,H]` bf16 的跨步拷贝（L619）。
- **推断**：
  - 低并发 D（例如 `M_total=128..512`）每层多出几 µs：拷贝 5 MB 读写约 2 µs，加上 (K−1) 次 stage2 的尾部开销。PLAN 只测了 360 请求（M≥1024），低并发是否回退未知。
  - P 侧如果误开 PARTS，只会有开销。
- **建议**：
  - env 文档写明"只用于 decode；prefill 与 `M<FP8_MIN` 时只有开销"；
  - 测量中加低并发 D 点（§7）；
  - 中间区间按问题 1 处理。
  - 根本解法见问题 4 的长期建议：用 expert-stride 读列切片，不做重排；`M` 小时就能走原始的单次 GEMM2。

### 问题 6 — 建议改：w2 布局变化没有标记、没有防重入

- **位置**：`process_weights_after_loading`（L1148-1174）。
- **事实**：
  - 重排之后 `layer.w2_weight` 和 `w2_weight_scale` 的形状不变、字节布局变了，只有 `self.gemm2_column_blocks` 记录了这件事，张量本身没有任何标记。
  - `rearrange_column_blocks_` 不是幂等的：调用两次会得到错误布局，而且不会报错。
- **推断**：
  - 将来如果有路径对同一组张量再跑一次 PWAL（例如预处理权重路径放开 AITER：`mxfp4.py` L889-895 目前只允许 FLASHINFER_TRTLLM；放开后会对已处理的权重调用 `_build_moe_kernel` → 专家 PWAL，见 L859-871），会静默出错；
  - 任何在 PWAL 之后读 `w2_weight` 的工具（反量化、导出、调试 dump）都会读到错乱的数据。
- **建议**：
  - 仿照 `is_shuffled`，重排后设 `w2.gemm2_column_blocks = K`、`w2_scale.gemm2_column_blocks = K`；
  - PWAL 开头若已有这个标记，就断言 K 一致并跳过；
  - `Mxfp4MoEMethod.dequantize_weight` 遇到这个标记就报错（或者先逆置换再反量化）。

### 问题 7 — 可选：`_takes_model_dim` 在异常时返回 True

- **位置**：L563-569。
- **事实/推断**：签名拿不到时假定函数接受 `model_dim`，于是传入 `model_dim=width`。如果函数并不接受，会得到 TypeError，失败是显式的。反过来若假定不接受，stage2 会按完整 H 的步长写 `[M,w]`，造成越界或静默错误。所以返回 True 是更安全的选择。
- **建议**：加一行注释说明为什么异常时返回 True。

### 问题 8 — 可选：两条流共用同一个 NCCL comm

- **位置**：`fp8_combine.py` L236-238 的 docstring，`exchange_rows(..., stream)`。
- **事实**：代码依赖 §2.3 的有序性。main 已有 `bind_stream` 机制，DBO 用它避免同一 comm 被并发流共享。
- **建议**：
  - 保持现状并在 PR 描述中解释为什么有序；
  - 或者对 `column_combine_stream` 调一次 `bind_stream`，代价是多一个 RCCL comm 的显存（推断：数百 MB 量级，需要实测）和初始化时间。

### 问题 9 — 可选：侧流优先级

- **位置**：L218-222 使用 `priority_range()` 中的最高优先级。
- **推断**：镜像栈中 #72381 的 aux 流（shared experts）也是高优先级，两者会争抢 CU 调度；RCCL 内核占用 CU 也会拖慢同时运行的 GEMM2(i+1)。
- **建议**：在 profile 中看 GEMM2(i+1) 在重叠时比单独运行慢多少；必要时让优先级可配置，或复用已有的通信流。

### 问题 10 — 可选：加载时的 Python 循环

- **位置**：L531-541。
- **事实**：每个张量执行 `E·K` 次单行 `copy_`。E=384、K=2 时，每层 w2 加 scale 约 1,536 次小拷贝。
- **推断**：全模型增加 < 1–2 s 的加载时间，可以接受。
- **建议**：可以按环批量拷贝，或者在显存允许时用一个临时张量整层转置（每层约等于 w2 的大小）。可选。

### 问题 11 — 可选：测试与文档的细节

- `test_dp2_moe_within_fp8_combine_error` 的 docstring（L600-605）声称覆盖了 "where the stock combine would use AITER's custom reduce-scatter"，但测试没有建立 FULL / uniform 的 forward context，AITER RS 从未运行（事实）。应删除这句话，或补上对应的测试（§6）。
- env 名用 "PARTS"，代码里叫 "column blocks"，建议统一。
- draft 层每次启动都会打印 `warning_once`（L1158-1163）。镜像中 draft 必然被拒绝，建议降为 `info_once`。
- `Fp8ColumnCombine.add` 允许不同块用不同的流，但只记录最后一个（L288），可以断言所有块用同一条流。
- `_rocm_aiter_fused_moe_stage2_override` 之所以不注册成 custom op，依赖 `moe_forward` 是不透明的自定义算子（`moe_runner.py` L207 注释 "load-bearing assumption for the MoE-LoRA dual-stream path"）。建议在那条注释里把本功能也列为依赖方。
- CI 新增了一个顶层 MI355 步骤（`kernels.yaml` L892-910）。upstream 可能希望并入现有的 AITER MoE 步骤，以节省 mi355_2 资源。

---

## 4. 性能分析

### 4.1 热路径（K=2，`M ≥ OV_MIN`）

- **时间线**：
  - 计算流：`GEMM2(0)` → 等 `quant(0)` → `GEMM2(1)` → 等 `quant(1)` → … → `finish` 时等侧流；
  - 侧流：`quant(0)` → `a2a(0)` → `dequant(0)` → `quant(1)` → `a2a(1)` → `dequant(1)`。
- **暴露在关键路径上的部分**（事实，由代码推得）：
  - 每个块的 `quant(i)`，因为计算流要等它；
  - 最后一块的 `a2a + dequant`；
  - `combine(0)` 中超出 `GEMM2(1)` 的那部分。
- **理论节省**：K=2 时最多约等于 `min(GEMM2(1), a2a(0)+dequant(0))`。K=4 时最多可隐藏约 3/4 的 combine，但每块 GEMM 更小、效率更低，launch 也更多（推断）。
- **launch 数**（每层，图内）：原路径为 stage2 ×1、quant ×1、a2a ×1、dequant ×1；K=2 时各 ×2，另加约 4 条 event 依赖边。图回放下这部分开销很小。
- **没有 host 同步和 `.item()`**（事实）。每块的 `packed` / `received` 在侧流上分配，总字节与原路径相同。
- **拷贝**：有 combine 时没有额外拷贝，dequant 直接跨步写入 `output` 的列切片。没有 combine 时多一次 `[M,H]` 拷贝（问题 5）。
- **资源争用**（推断）：`a2a(i)` 的 RCCL 内核和 `dequant(i)` 会与 `GEMM2(i+1)` 抢 CU 和 HBM。实际节省 = 隐藏的通信时间 − GEMM2 变慢的部分，需要 profile 确认。

### 4.2 改进点

1. **不等分的块**：例如 H=5120 拆成 3840+1280，块宽须为 128 的倍数且 `E·w % 256 == 0`，让最后一块（其 combine 完全暴露）更小（推断：可再隐藏 10–20% 的 combine 时间）。需要 `column_blocks` 支持不等宽，重排也要相应调整。
2. **为 `model_dim=H/K` 调 stage2 config**：当前 stage2 内核和 tile 是为 `model_dim=5120` 调的（tuned CSV 中有 atomic / reduce / persist 等变体），直接用在 2560 / 1280 上未必最优。可以用 AITER tuner 为 `model_dim=H/K` 加行。
3. **expert-stride stage2**（同问题 4 的长期建议）：免去重排，小 M 时可以退回单次 GEMM2，消除问题 5、6。
4. **把量化融合进 GEMM2 epilogue**：`quant(i)` 就能从关键路径上消失。这是收益最大的单项（推断），但需要改 AITER 内核。
5. **DP2 IPC 直写**：GEMM2 epilogue 直接把 FP8 行写进 peer 的 IPC 缓冲，省掉 RCCL launch 和一次 HBM 往返。长期方向。
6. **门限**：问题 1 / 问题 5。`M < OV_MIN` 时 `fp8_column_combine` 返回 None，或令 OV_MIN = FP8_MIN。#71125 合入后要重新比较 AITER RS 与重叠 FP8 在 decode 尺寸下的耗时。

### 4.3 已有数据（用户提供）

- u16：吞吐 +2.6% / +2.8%（对比 k50），360 请求时 D step 66.9 ms，对比 68.5–69.1 ms，每步约省 2 ms。
- 旧栈 overlap 补丁的估计是 0.7–0.9 ms/step，每层在 M=2048 / 2560 时省 29 / 48 µs（PLAN §6.2）。
- 推断：新数字是旧估计的两倍多，可能包含噪声、M 分布差异或其他效应，需要按 §7 用配对重复和每层 profile 核实。

---

## 5. 与最新 main 的冲突 / 行为变化

- **冲突**（事实）：
  - `git merge-tree --write-tree origin/main 374c13fd60` 干净（`origin/main` = `bded28aa06`，比基线 `5a571ad7` 新 33 个提交）。
  - 与 #72388、#72394、#72389、#72381 分别合并也都干净。
- **栈依赖**（事实）：分支里包含 #72385 两个提交的 cherry-pick，SHA 与 PR 上的不同。开 PR 时需要：
  - 写明 "depends on #72385（含后续修复）"；在 #72385 合入前，diff 里会一并显示它的改动；
  - #72385 squash 合入后再 rebase。
  - 另外按问题 2，它在逻辑上还依赖 #72389。
- **默认关闭（PARTS=0）时**（事实）：
  - `gemm2_column_blocks=0` → `column_combine=None` → `output_alias=output`，与原来相同；
  - `_stage2_override` 返回 None → `rocm_aiter_ops.fused_moe` 走原路径；
  - `_write_moe_output` 遇到 `result is output` 直接返回，是恒等改动；
  - `_rocm_aiter_fused_moe_extra_kwargs` 是纯重构。
  - 测试 `test_off_by_default` 覆盖了"未开启时不重排、不设属性"。
- **开启时**（事实）：
  - 被放行的层，其 w2 和 scale 永久重排；
  - 有 combine 时 `_finalize` 不再执行；
  - 数值与 `fp8_combine` 整块逐字节相同（`test_column_combine_is_fp8_combine_on_two_ranks`）；
  - stage2 用原子累加 top-k，块间的非确定性与原路径相同（测试容差 5e-3）。
- **与镜像栈其他 PR 的交互**：
  - #72388（FP4 dispatch）：`a1q.shape[0]` 仍为 M，u16 已与它一起运行（事实）；
  - #72394（P 侧 split）：不会拿到 combine，只要 P 不开 PARTS 就没有影响（事实）；
  - #72381（aux 流高优先级）：见问题 9（推断）。

---

## 6. 测试缺口与建议补充的测试

1. **AITER RS 路径**：
   - #71125 之前：monkeypatch `CudaCommunicator._can_use_aiter_ag_rs → True` 和一个假的 `should_custom_rs`，断言 `fp8_column_combine` 的决策与 `moe_combine` 一致（依问题 1 的结论而定）；
   - #71125 之后：在真实的 FULL / uniform forward context 下重跑 `test_dp2_moe_within_fp8_combine_error`。
2. **生产 stage2 内核**：`test_gemm2_by_column_blocks_matches_aiter` 使用 AITER 默认 config。应该用 D 的 tuned CSV（`AITER_CONFIG_FMOE`）重跑，覆盖 atomic / reduce / persist / nt 等变体，以及 M ∈ {1, 2, 8, 64, 1024, 2048, 4096}。
3. **K=1 等价 / 未放行回退**：
   - 构造 `fused_moe_supports_stage2_override()` 为 False 的情况，断言不重排并打印原因；
   - 对 EP、LoRA、w2 bias、`E·(H/K) % 256 != 0` 逐项断言拒绝原因（目前只测了"无 DP"）。
4. **DBO**：`dbo_enabled()` 为真时 `column_combine` 返回 None，且结果正确（走块 GEMM2 + 拷贝 + `finalize`）。
5. **防重入与重载**：
   - 对同一层调两次 PWAL，按问题 6 断言跳过或报错；
   - layerwise reload 后输出不变。
6. **draft**：在没有 #72389 的树上，构造 draft 模型标签，断言按问题 2 的结论放行或拒绝。
7. **异常安全**：让 `_fused_experts` 抛异常，断言 `fused_experts.column_combine` 被清除（如果改为显式传参，就不需要这一项）。
8. **端到端精度**：DSV4.1-Flash 1P1D，开/关 PARTS 时比较 GSM8K 和 MTP/DSpark 平均接受长度。可以作为夜间任务，不必放进 CI。
9. **性能回归保护**（可选）：把每层计时脚本作为 benchmark 提交到 `benchmarks/`，PR 正文附 M ∈ {256, 1024, 2048, 4096} 时原路径与 K=2/4 的每层耗时。

---

## 7. main vs main+PR 测量建议

基线腿应为 **main + #72385（含后续修复）**，env 与 PR 腿完全相同（FP8 开，`FP8_MIN=1024`），只差本 PR 加 `PARTS=2`（或 4）。这样两条腿 combine 的数值逐字节相同，差异全部来自重叠本身。直接与"纯 main"比较会把 FP8 combine 的效果混进来。

### 7.1 性能

- **配对**：沿用 q76 的严格配对方式，按 ABBA 交错，每点至少 3 对。报配对差的中位数和置信区间，并先做 A/A。
- **D step**：
  - 固定并发点：64 / 128 / 256 / 360 / 512 请求，覆盖 `M_total` 跨过 1024 的两侧；
  - 期望：`M_total < 1024` 时无收益或略有回退（问题 5），`≥1024` 时有收益；
  - 用 `step_ms ~ a + b·num_reqs` 拟合，比较 a 和 b。
- **每层 profile**（rocprof 或 torch profiler，D 侧 FULL 图）：
  - 原路径：`stage2 + quant + a2a + dequant` 的串行总时长；
  - 重叠路径：从 GEMM2(0) 开始到 join 的时长；
  - GEMM2(i+1) 在重叠时比单独运行慢多少；
  - 在 trace 中确认没有 AITER RS 内核（当前 main 上它本来就不会出现）。
  - 每层节省 × MoE 层数应 ≈ D step 的节省（用来核对 §4.3 的约 2 ms）。
- **K=2 vs K=4**；条件允许时加不等分块的原型。
- **#71125 敏感性**：如果能拿到 #71125，分别在 main+#72385+#71125 和其上加 PARTS 时重测 D step 和精度，确认收益在 AITER RS 打开后是否还在、低并发是否回退。

### 7.2 精度

- 理论上对 main+#72385（同样 env）逐字节等价，GSM8K 应在噪声内。当前 0.970，需要多 seed、全量 1319 题并报标准误。
- **投机解码接受长度**：draft 侧在镜像中不受影响（#72389），target 的数值与基线逐字节相同，所以接受长度应一致。若出现显著差异，说明等价性被破坏（例如某个 stage2 变体在 `model_dim=w` 下行为不同），是很好的哨兵指标。
- **temperature 0 逐 token 一致率**：与基线腿比较前 N 个 token，期望接近 100%（stage2 原子累加会带来少量非确定性）。
- 加一个长生成任务（MATH-500 或长输出），确认没有累积漂移。
