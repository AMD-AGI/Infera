# 稠密 MXFP8 GEMM 调优（k39 候选 #4，MI355X，2026-12-05，只读分析 + 微基准脚本，尚未上 GPU）

对应 k39-step-breakdown 第 4 节候选 #4：P 满步（32k token）稠密 GEMM 约 84 ms / 449 ms，D 约 6.8 ms / 步，只有 MXFP8 峰值的 40–57%。
原设想：这些 GEMM "在 gfx950 上未调表、走启发式"，换成更快的现成 tile 再用环境变量覆盖即可。

数据：
- trace：G/030 k95（`w/logs/cr-G-030-k95-prof-diag-1204T2058/trace-{p,d}`），解析结果 `/tmp/k39/trace-{p,d}-dp0.pkl`（rank0；P 11 个满步，D 45 步）。
- 代码：镜像 `infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2`。vLLM 源码在 `src/img/vllm`。
  - `src/img/aiter` 是空的，aiter 的 .py / .csv 是从镜像 tar 的 zstd 层里解出来的，放在 `/tmp/k39dg/img/usr/local/lib/python3.12/dist-packages/aiter`（登录节点 /tmp，会被清掉）。
- 脚本：`w/scripts/dense_gemm_bench.py` + `.sh`。只做过 `py_compile` / `bash -n`，**还没在 GPU 上跑过**。

## 0. 结论

1. **"未调表、走启发式"不成立。** 所有稠密 MXFP8 GEMM 都命中了 aiter 自带的 gfx950 / 256 CU 调优行，trace 里的 kernel 就是调表选的那个。
   - 2-D 线性层（fused_wqa_wkv、wq_b、wo_b、共享专家 gate_up / down、engram wkv、indexer wq_b）：
     - 调表是 `model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv`；
     - 每个 (N, K) 有 68 个 M 点（1…2048 较密，之后是 4096、6144、8192…16384、32768）；
     - w_scale_block 都是 32x32。
   - wo_a（8 组 bmm）：调表是 `model_configs/dsv4_batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv` 里 gfx950、b=8、32x32 的行。
   - 日志里的 "`mxscale bpreshuffle M:1 … w_scale 1x32 is untuned on gfx950; the flydsl batched GEMM heuristic picks`" 是误导：
     - 它来自 vLLM 给**另一个** kernel 类 `AiterFlyDSLMxfp8LinearKernel.can_implement` 做的探测（`is_mxfp8_bpreshuffle_gemm_tuned` 用 1x32、M=1 查表）；
     - 实际在用的 32x32 路径从未打出 "32x32 is untuned"。
2. **trace 耗时与调表时测的 `us` 相差不超过 ±3%。** 只有两个例外：
   - P 的 gate_up 慢 12%；
   - D 的 gate_up 慢 40%。
   - 两者都跑在 aux 流上，和主流 kernel 并发，属于抢 CU，不是 tile 选错（见第 1 节表）。
3. **40–57% 峰值就是这些现成 kernel 在这些形状上的上限。** 调表器已经把 mxpsh、8-wave、flydsl bmm、opus 都扫过一遍。
   - 例：wq_b（M=N=32768，K=1280）每次要写 2 GiB 的 bf16 输出，K 又短，2.0 PF 已是最优行。
4. **预期收益大幅下调**（原估计 P −8…−15 ms、D −0.5…−1 ms、端到端 +1.0…+1.3%）：
   - 重选现成配置最多：P −0…−2 ms / 步（≤0.4%），D −0…−0.2 ms / 步（≤0.3%），端到端约 +0.1…+0.3%，低于同节点 0.5% 的噪声；
   - **#4 降级为"搭车"项**：微基准跑一次（4 卡 burst 约 1 小时）确认没有遗漏即可；只有出现 ≥3% 的 WIN 才做 CSV 覆盖，跟别的项一起上线。
   - 真正的空间在 kernel 和融合层面（第 5 节），不在选 tile。

## 1. 算子 / 形状 / 耗时表

P：k95 rank0 的 11 个 32k 满步。DeepSeek-V4.1 prefill 时，上面 20 层只算少量 token，所以 M=32768 的调用每步只有 20 次；小 M 的那 20 层每步合计 < 0.3 ms，不列。
D：45 步，trace 时每步约 963 token。graph 的 M 落在调表的 992 行（35 步）和 1024 行（9 步）。生产中位约 1176（p10 903，p90 1236），对应调表的 1152 / 1216 行。

TF 是 trace 的达成吞吐（2·M·N·K·B / t），P 按 M=32768 算，D 按 992 算。

| 算子（层） | N×K（B） | 选择路径 | P kernel（trace） | P 次/步 | P µs/次 | P ms/步 | P TF | 调表行 µs @32768 | D kernel（trace，992 / 1024 行） | D 次/步 | D µs/次 | D ms/步 | 调表 µs @992 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wq_b | 32768×1280 | 2-D 表 | `flydsl_mxpsh_128x256x128_w2_x4_sk1` | 20 | 1378 | 27.6 | 1995 | 1408（同名） | `mxfp8_8w 3x8` / `4x0`（k1280） | 40 | 50.8 / 48.9 | 1.97 | 54.2 |
| wo_a | 8×1024×4096 | bmm 表 | opus kid 1034（`wavetm1 128x256x128`，`_opus_gemm_a8w8_mxscale_bmm_launch_raw`） | 20 | 1020 | 20.4 | 2156 | 999（opus 1034） | `bmm t128x256x128 nb3 [nt_]xcd b8` | 40 | 34.4 / 35.3 | 1.38 | 40.0 |
| wo_b | 5120×8192 | 2-D 表 | `mxfp8_8w 3x4`（k8192） | 20 | 1018 | 20.4 | 2700 | 1014（同名） | `bmm t96x256x128 nb4 xcd b1` | 40 | 55.4 | 2.17 | 62.6 |
| fused_wqa_wkv | 1792×5120 | 2-D 表 | `mxfp8_8w 3x4`（k5120） | 20 | 257 | 5.4 | 2341 | 256（同名） | `bmm t64x128x256 nb4 b1` | 40 | 20.4 | 0.80 | 19.0 |
| 共享专家 gate_up | 4608×5120 | 2-D 表 | `mxfp8_8w 1x8`（k5120），aux 流 | 20 | 686 | 13.7（多被藏住） | 2254 | 612（同名） | `bmm t128x192x128 nb3 [xcd] b1`，aux 流 | 40 | 52.2 / 53.8 | 2.05（关键路径约 0.9） | 36.8 |
| 共享专家 down | 5120×2304 | 2-D 表 | `mxfp8_8w 4x4`（k2304），aux 流 | 20 | 335 | 6.7（多被藏住） | 2308 | 335（同名） | `mxpsh_96x128x128_w0` | 40 | 19.8 | 0.77 | 20.9 |
| engram wkv | 25600×6144 | 2-D 表 | `mxfp8_8w 3x8`（k6144） | 2 | 3978 | 8.0 | 2591 | 3889（同名） | `mxfp8_8w 2x4` / `1x4` | 2 | 139 | 0.27 | 150.7 |
| indexer wq_b | 4096×1280 | 2-D 表 | `mxpsh_128x256x128_w0_x4` | 4 | 约 170 | 0.7 | 约 2000 | 192 | `mxpsh_128x128x128_w4` / `w2` | 8 | 约 12–21 | 0.17 | 11.8 |
| MoE 路由 gate（bf16→fp32） | 384×5120 | hipBLASLt（torch.mm） | `Cijk_…BSS…MT192x256x64` | 20 | 159 | 3.2 | 810（bf16） | — | `Cijk_…MT64x64x256` / `MT96x32x256` | 40 | 37.7 / 41.6 | 1.7 | — |

- P 主流上的稠密 MXFP8 合计约 82 ms / 步；aux 流上还有共享专家 20 ms。D 的注意力四个 GEMM 合计 6.3 ms，加上 indexer / engram 共 6.8 ms。
- 用作峰值参照的是 MI355X 的 MXFP8 稠密峰值约 5 PF。P 的大 GEMM 达到 2.0–2.7 PF，即 40–54%。
  - 调表器在同一 M 下测到的最优值也是 1.95–2.71 PF。
  - 也就是说，在现有 kernel 集合里，这已经是最快的选择。

## 2. kernel 是怎么选出来的（镜像内代码）

1. **2-D 线性层。**
   - 调用链：
     - `RocmDotScaledMxfp8LinearKernel`（`vllm/model_executor/kernels/linear/mxfp8/rocm_native.py`）在加载时检查 `rocm_aiter_ops.is_mxfp8_block32_bpreshuffle_gemm_tuned(N, K)`，即 32x32 在 M=1 和 M=8192 两处都有行；
     - 通过后把权重 (16,16) preshuffle，日志打 "MXFP8 32x32 block-scaled linear [N, K]: AITER FlyDSL GEMM"；
     - 运行时 `rocm_mxfp8_block32_gemm[_quant]` → `_aiter_gemm`（`rocm_block32_gemm.py`；FLYDSL_MAX_BYTES 2^31 只在 M·max(K, 2N) 超限时才分块，这里的形状都不用分）；
     - → `aiter.gemm_a8w8_blockscale_bpreshuffle`（x_scale [M, K/32]，w_scale [N/32, K/32]，都是 e8m0）；
     - → `_gemm_mxscale_bpreshuffle`（`aiter/ops/gemm_op_a8w8.py`）。
   - 查表：`get_mxscale_bpreshuffle_config(M, N, K, "32x32")`，键是 (gfx, cu_num, M, N, K, w_scale_block)。
     - 先查 M 本身，再查 `get_padded_m(M, N, K, gl=0/1)`（C++ 实现）。
   - 行里的 `kernelId` 决定后端：
     - `mxfp8` → `run_gemm_a8w8_mxfp8_gfx950`，即 `flydsl_mxpsh_*`（tile / waves_per_eu / xcd / split-K / pf / nt 可调）或 `flydsl_mxfp8_8w_256x256x128_*`（只有 waves_per_eu × xcd 共 12 种）；
     - `bmm` → `run_bmm_a8w8_mxfp8`，B=1 的 `flydsl_bmm_mxfp8_mfma_*`。
   - 没有命中的行才会落到 flydsl bmm 启发式（`pick_bmm_kernel_name`），那时日志会出现 "32x32 is untuned"。本次日志里**没有**。
   - 2-D 表只接受 libtype=flydsl。opus 不能用于 2-D，除非改代码走 batched 入口并令 B=1。
2. **wo_a。**
   - 调用链：`rocm_mxfp8_wo_a_bmm`（`v1/attention/ops/rocm_aiter_mla_sparse.py`）→ `_aiter_wo_a_bmm` → `aiter.batched_gemm_a8w8_mxscale_bpreshuffle`，输入 x [T,8,4096]、w [8,1024,4096]、w_scale [8,32,128]，scale 是 uint8。
   - 查表：`lookup_mxscale_bmm_config`（`aiter/ops/opus/policy.py`），键是 (gfx, cu_num, b, m, n, k, w_scale_block)，同样会做 padded-M。
   - 行里的 `libtype` 决定后端：
     - opus：kernelId 是 kid，kernelName 必须与注册表里的实例名一致，否则加载时丢弃这一行；
     - flydsl：kernelName 是 `flydsl_bmm_mxfp8_mfma_*`。
   - 没有行时走 flydsl 启发式；只有 1x32 才走 opus 启发式。
3. **表文件与环境变量（`aiter/jit/core.py`）。**
   - 不设环境变量时，aiter 把 `configs/<name>.csv` 和 `configs/model_configs/*<name>*.csv` 合并，写到 `/tmp/aiter_configs/<name>.csv`。
   - 设了 `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE` 或 `AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE` 时，只读环境变量里列出的文件（可以用 `:` 分隔多个），并且**跳过 model_configs 扫描**。
   - 合并时若发现重复的形状键，aiter 会**改写源文件**，只保留每个键最快的一行，然后抛异常。所以覆盖表必须无重复。
   - 设 `AITER_LOG_TUNED_CONFIG=1` 时，每个 M 都会打 "tuned at padded_M … : <kernelName>"，可以拿它核对。
4. **MoE 路由 gate。**
   - 调用：`GateLinear` → `fp32_router_gemm_dispatch`。M 大于专用 kernel 上限时，走 `torch.mm(x, w.T, out_dtype=fp32)`，即 hipBLASLt 的 `Cijk_*`。
   - 没有可以从外部指定解的 CSV 或环境变量，要换解只能打补丁，例如改用 `aiter.hipb_mm(sol)`。
   - k31 / k32 已经证明，D 上的 gate 慢主要是和共享专家 gate_up 同时起跑造成的。

## 3. 微基准 `w/scripts/dense_gemm_bench.py`

- **形状。**
  - 共 8 个：wqa_wkv、wq_b、wo_a、wo_b、shexp_gate_up、shexp_down、engram_wkv、idx_wq_b；加 `--router` 再测路由 gate。
  - M 的取值：P 是 16384 和 32768；D 是 960、992、1024、1088、1152、1216，都是调表的格点，覆盖 D 生产 p10–p90 区间。
  - 算子都是随机 fp8 + e8m0 的输入，不加载模型。
- **默认候选 = 引擎的原样调用。**
  - 2-D：`gemm_a8w8_blockscale_bpreshuffle(..., out=)`，与 vLLM 的 `_aiter_gemm` 相同；
  - wo_a：`batched_gemm_a8w8_mxscale_bpreshuffle`；
  - 同时打印命中的调表行。
- **备选候选。**
  - 合并表里同一 (N, K) 在所有 M 下出现过的 kernelName，以及其它 (N, K) 在 M/2…2M 内出现过的；
  - 这些 mxpsh tile 的邻域（waves_per_eu / xcd / split-K / pf / nt）；
  - 所有放得下的 8-wave 变体；
  - aiter 自己的 `bmm_candidate_names`（种子 + 启发式 + 对 split 取半到加倍）；
  - 能跑这个形状的 OPUS kid：
    - wo_a 的 opus 行可以直接写进 CSV；
    - 2-D 形状只能用 B=1 走 opus，标记为 `[instr]`，需要补丁；
  - `--space full` 时再加上所有放得下的 mxpsh 实例。
  - 每个 (shape, M) 最多 `--max-cands`（默认 64）个，调表来源的候选优先。
- **计时。**
  - 每个候选捕获成一个 HIP graph，内含 inner 次调用，每次回放约 3 ms，不含 host 发射开销；D 在引擎里也是整图执行。
  - 在 M ≤ 4096 时，权重和激活在多份副本之间轮换，总量大于 `--rotate-mb`（512 MB），这样权重不会常驻 MALL，与引擎一致。
  - 筛选：每个候选按 A X A 夹测一次，保留最好的 `--top`（8）个，再加对照组。
  - 正式：做 `--rounds`（10）轮配对。每轮打乱顺序，每个 X 夹在两次默认回放之间，ratio = X / 相邻两次 A 的均值。
  - 对照组是同一个默认调用单独再捕获一次。它的 p10 / p90 给出噪声带：WIN 的门槛是 speedup ≥ 1 + max(`--min-gain` 3%, 2 × 对照偏差)，并且 p90 的 ratio < 1。
- **正确性。**
  - 每个候选与默认输出比较，max|X−A| / max|A| ≤ `--tol`（2e-2，split-K / atomic 会改变累加顺序）；
  - 默认输出本身还要与 fp32 反量化参考（前 128 行）比较；
  - 用 profiler 取每个候选实际启动的 GPU kernel。与默认完全相同的标为 SAMEK，不参加评选，可以识别 opus 不兼容时静默回退之类的情况。
- **输出。**
  - 每个候选一行 `RESULT`；每个 (shape, M) 一行 `SUMMARY`；每侧一行 `EST`：节省的 ms / 步 = Σ(默认 − 最优) × 每步调用次数，并把只改 CSV 的部分和需要 `[instr]` 的部分分开；
  - `winners-<gpu>.csv` 按 aiter 调表的列格式写。
- **容错。** GPU fault 时，wrapper 把最后一行 `TRY <shape> <M> <label>` 记入 `DGB_SKIP` 后重启，最多 3 次；已完成的 (shape, M) 记在 `done-<gpu>.txt`，重启时跳过。

**命令**（GPU 必须空闲，不要和引擎同跑；4 卡约 1 小时）：

```bash
# 在已有作业的节点上（或作为队列条目，GPUS 默认取 ROCR_VISIBLE_DEVICES）
srun --jobid=<job> --overlap -w <node> -N1 env GPUS=0,1,2,3 \
    bash /shared_nfs/liyingli/vllm-pd-dpsk/w/scripts/dense_gemm_bench.sh dg1 --side both
# 只看候选列表、不计时：... dense_gemm_bench.sh dg1-list --list
# 加上路由 gate 的 hipBLASLt 解（只作参考）：... --router
```

wrapper 跑完以后会依次做三件事：

1. 用 `--emit-override` 生成覆盖表，放在 `w/tune/dense/<tag>/`：
   - `a8w8_blockscale_mxscale_bpreshuffle_override.csv`
   - `batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_override.csv`
   - 内容是镜像的合并表，只把 WIN 行换掉；只收录能写进 CSV 的 WIN，不含 `[instr]`；无重复键。
2. 设好这两个环境变量，跑 `--verify-override`，用 aiter 自己的查表逐行核对是否返回 winner，最后打印 `VERIFY RESULT PASS/FAIL`。
3. 打印可以直接放进 arm 的 `ENV` 行。

## 4. 在引擎里应用

**首选：环境变量指向覆盖 CSV，不打 Python 补丁。** 做法与 k33 的 `AITER_CONFIG_FMOE` 一样：

```bash
# arms/kNN-k39-densecsv.sh
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k39-k38-k27p.sh
_dg=/shared_nfs/liyingli/vllm-pd-dpsk/w/tune/dense/${DENSE_TAG:?}
grep -q "^VERIFY RESULT PASS" "$_dg/verify.log" || { echo "dense CSV $_dg not verified" >&2; exit 1; }
[[ " ${EXTRA_MOUNTS:-} " == *" $_dg:"* ]] || EXTRA_MOUNTS="${EXTRA_MOUNTS:-} $_dg:$_dg:ro"
_e=()
[[ -r $_dg/a8w8_blockscale_mxscale_bpreshuffle_override.csv ]] && \
    _e+=("AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE=$_dg/a8w8_blockscale_mxscale_bpreshuffle_override.csv")
[[ -r $_dg/batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_override.csv ]] && \
    _e+=("AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE=$_dg/batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_override.csv")
P_ENV_X+=("${_e[@]}"); D_ENV_X+=("${_e[@]}")
P_ENV_X+=(AITER_LOG_TUNED_CONFIG=1); D_ENV_X+=(AITER_LOG_TUNED_CONFIG=1)   # 只在第一次核对时打开
```

最终要设的就是两个变量：
- `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE=…/a8w8_blockscale_mxscale_bpreshuffle_override.csv`
- `AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE=…/batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_override.csv`

bench 打印的 `ENV` 行就是这两项，可以直接抄。

- P 和 D 两侧可以独立设置。只改 D 时，只加到 `D_ENV_X`。
- D 的 M 是 graph 的捕获大小，查表时会 padded 到调表格点。因此 winner 写在格点 M 上（992、1024…）就会覆盖所有落到该格点的 M。
- 第一次上线时打开 `AITER_LOG_TUNED_CONFIG=1`，在 decode.log / prefill.log 里核对 "tuned at padded_M … : <新 kernelName>"。

**次选：小 instr 模块**，只在出现 `[instr]` WIN 时需要：
- 2-D 形状换用 opus kid：给 `rocm_block32_gemm._aiter_gemm` 打补丁，对指定的 (N, K, M 区间) 改走 `bmm_a8w8_mxscale_opus_bpreshuffle`，用 B=1 view，传固定的 kid / splitK；
- 路由 gate 换 hipBLASLt 解：给 `fp32_router_gemm_dispatch_impl` 打补丁，改用 `aiter.hipb_mm(x, w.t(), sol, out_dtype=fp32)`；
- 用环境变量门控，例如 `VPD_DENSE_GEMM_OVERRIDE=<json>`。

**估算。** 依据：调表最优行与 trace 一致；bench 只比调表器多了 graph、权重轮换、opus B=1 和邻域这几项。

| 侧 | 可能的 WIN | 每步节省 | 端到端（k39 闭环模型灵敏度） |
|---|---|---|---|
| P | wo_a（opus 与 flydsl 在 32k 上差不到 5%）、wq_b 邻域，各 ≤2–3% | 0…−2 ms / 449 ms（≤0.4%；共享专家在 aux 流，省下的大部分被藏住） | 单独只降 TTFT，峰值 +0…0.1% |
| D | 992 / 1024 / 1152 / 1216 行的同行变体，各 ≤3% | 0…−0.2 ms / 约 69 ms（≤0.3%） | +0…0.1% |

## 5. 真正的空间（不在本候选范围内）

1. **wq_b 的输出。**
   - P 每层写出 32768×32768 的 bf16（2 GiB），下游的 q RMSNorm / RoPE / 量化再读一遍。按 5 TB/s 估算，光写就约 0.42 ms，占 1.38 ms 的 30%。
   - 改法：GEMM epilogue 直接融合 q-norm 并输出 fp8（或按头分块，让下游 sparse MLA 直接消费）。
   - 粗估 P −8…−12 ms / 步，需要开发 kernel。
2. **D 的 gate_up 在 aux 流上慢 40%（37 → 52 µs）。**
   - 原因：它和路由 gate、主流 kernel 抢 CU。
   - 可以试一个 CU 占用更小的 tile，换取主流不被拖慢。这是并发调度问题，单 kernel 微基准测不出来，要在引擎里用 A/B 看 D 步长。
3. **wo_a + wo_b。**
   - wo_a 输出 [T, 8192] 的 bf16，wo_b 再读回来。
   - 改法：wo_a 的 epilogue 直接输出 MXFP8，省掉 wo_b 前的量化和一次读写。

## 6. 风险

- **覆盖表与镜像绑定。** 覆盖表是镜像合并表的整份拷贝，而且设了环境变量后不再扫描 model_configs。换镜像或升级 aiter 之后必须重新 `--emit-override` 和 `--verify-override`，否则新镜像的调表更新会被旧表盖住。
- **重复键。** 有重复时 aiter 会改写源文件并抛异常。覆盖表以 ro 挂载，改写会失败，引擎直接起不来。`--emit-override` 已检查重复，`--verify-override` 用 aiter 自己的加载路径再验一遍。
- **数值。** 换 kernel 会改变累加顺序（split-K、atomic、fused split-K），结果不再逐位一致。误差门槛 2e-2；如果 winner 带 split-K，按 GATE 跑 gsm8k。
- **单测与引擎有差距。**
  - 单独测出的加速在引擎里会被压缩：P 的 GEMM 与 RCCL（AG / RS）、aux 流的共享专家抢 CU；D 的 gate_up 与路由 gate 并发。
  - 因此判断依据是同节点 P 满步截距、D 步长拟合，不看 bench 的 speedup。
- **新 kernel 首次使用要 JIT 编译。**
  - D 的 graph 捕获在 warmup 里完成；
  - P 是 eager 执行（`cudagraph_mode NONE`），新的 M 第一次出现会触发编译。日志里会出现 "FlyDSL JIT compilation during inference"。
  - 必要时扩大 warmup 覆盖的 M。
- **opus 行校验。** opus 行的 kernelName 必须与注册表实例名完全一致，不一致的行加载时被丢弃，引擎会静默回到 flydsl 启发式。verify 会抓到这种情况。
- **脚本未在 GPU 上跑过。** aiter 的私有接口（`opus.policy`、`flydsl_gemm_mxscale_preshuffle_common` 的 kernels_list / pipeline、`bmm_candidate_names`）是照着镜像源码写的。如果候选枚举失败，bench 会打印 "(… unavailable/failed)"，然后只测剩下的候选。第一次运行可以先用 `--list` 检查。

## 7. 复现

```bash
python3 -I /tmp/k39dg/kl.py ...                                  # 临时（各 kernel 每步次数 / µs，见本文第 1 节）
A=/tmp/k39dg/img/usr/local/lib/python3.12/dist-packages/aiter    # 从镜像 tar 解出（/tmp/k39dg/xl.sh）
awk -F, '$1=="gfx950" && $4=="32768" && $5=="1280"' $A/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv
awk -F, '$1=="gfx950" && $3==8 && $7=="32x32"' $A/configs/model_configs/dsv4_batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv
grep -h "untuned on gfx950" w/logs/cr-G-030-k95-prof-diag-1204T2058/{prefill,decode}.log | sort -u   # 只有 1x32 / M:1 的探测
```
