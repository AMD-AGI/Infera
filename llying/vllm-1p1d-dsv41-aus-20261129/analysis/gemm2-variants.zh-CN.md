# DSV4.1-Flash prefill MoE stage-2（gemm2）FlyDSL 变体搜索（MI355X，2026-11-30）

## 结论

- **现用变体**：`flydsl_moe2_layout_afp4_wfp4_bf16_t128x128x128_atomic_sbm128`
  （GPU kernel `gemm2_a4w4_port_hmax8192_imax1152_bm128_bn128_bk128_atomic_bhoist_apf_spart4x2_bf16lds_v2_biasabi7`）。
  来源是 aiter 自带调优表 `aiter/configs/model_configs/dsv41_fp4_tuned_fmoe.csv`，没有走启发式。
- **最佳现成变体**：`t64x256x128_atomic_sbm128_sp201`
  （GPU kernel `gemm2_a4w4_port_hmax8192_imax1152_bm64_bn256_bk128_atomic_sbm128_bhoist_apf_spart2x1_bf16lds_v2_biasabi7`）。
  stage-2 单独计时，相对现用变体的加速：

  | tokens（两个 DP rank all-gather 后） | 偏斜路由（lognormal σ=0.6） | 均匀路由 |
  |---|---|---|
  | 32768 | 1729 → 1658 us，x1.043 | 1743 → 1667 us，x1.045 |
  | 20000 | 1099 → 1031 us，x1.067 | 1078 → 1026 us，x1.051 |
  | 16384 | 924 → 859 us，x1.076 | 915 → 855 us，x1.070 |
  | 12000 | 707 → 651 us，x1.086 | 729 → 652 us，x1.118 |

  端到端 `aiter.fused_moe`（排序、量化、gemm1、gemm2）总时间：32k 3387→3318 us，20k 2204→2137，16k 1903→1824，12k 1548→1492 us。
- **数值**：epilog 仍是 bf16 atomic。和现用变体相比，max |diff| / max |ref| 为 0.7–1.2e-2（约为输出最大值处 1 个 bf16 ulp），
  ‖diff‖/‖ref‖ = 3.4e-3。这个量级来自 atomic 累加顺序：只改 spart（比如 `sp0`）也会有 3.7e-3，只改 tile 大概 5e-4–9e-4。
  没有出现 NaN。
- **收益量级**：没找到能把 gemm2 拉到 gemm1 效率的现成变体，最好的一个只快 4–8%。按 a07 profile 算
  （gemm2 每次 1714 us，占 prefill GPU 时间约 12%），省下来的大约是 prefill GPU 时间的 0.5%（32k）到 1%（较小的 step）。
- **启用**：`instr/p_gemm2_variant.py` + `instr/p_gemm2_variant.pth`，用 `VPD_P_GEMM2_VARIANT=1` 开启（只给 P leg 开）。
  怎么接进 pipeline 见文末。

## 为什么选中现用变体

vLLM 走 `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`（`rocm_aiter_moe.py`：`gate_mode=separated`、`q_dtype_a=fp4x2`），
最终调用 `aiter.fused_moe.fused_moe`，调用链是 `get_2stage_cfgs` → `_lookup_cfg` → `_make_mxfp4_metadata`。

- 查表 key 是 (gfx950, cu 256, token=get_padded_M(M), 5120, 1152, 384, 6, Silu, bf16, fp4x2, fp4x2, per_1x32, ...)。
  `get_padded_M` 的分桶规则：M < 32768 取下一个 2 的幂，32768–131071 归到 32768 桶。所以 32k 和 20k 都落在 32768 桶，
  9k–16k 落在 16384 桶。
- `aiter/configs/` 和 `model_configs/*tuned_fmoe*.csv` 会合并到 `/tmp/aiter_configs/tuned_fmoe.csv`。
  其中 `dsv41_fp4_tuned_fmoe.csv` 对这两个桶给出的配置：

  | 桶 | block_m | gemm1 | gemm2 |
  |---|---|---|---|
  | 32768 | 128 | `flydsl_mxmoe_g1_a4w4_128x256x256_xcd2` | `flydsl_moe2_layout_afp4_wfp4_bf16_t128x128x128_atomic_sbm128` |
  | 16384 | 128 | `..._128x256x256_xcd4` | 同上 |
  | 8192 | 64 | — | `t64x256x128_atomic_sbm64` |
  | 2048 | — | — | `t64x256x128_atomic_nt_sbm64`（profile 里那个 bm64/bn256/nt 小 kernel 就是这类 bucket） |

  表里记的 us 来自 aiter 自己的调优，我们这个容器里 tuner 不可用（crusoe 上计时全是 0）。
- `flydsl_moe2_layout_*` 这个名字由 `_flydsl_v2_stage2_wrapper` 解析，再交给
  `kernels/mxmoe_dispatcher.py::mxfp4_moe_gemm2` → `compile_gemm2_a4w4_port`。
  - 名字里能直接表达的维度：BM ∈ {16,32,64,128}，BN ∈ {128,256,512}，BK ∈ {128,256}，epilog ∈ {atomic, reduce, scatter}，
    以及 `_persist`、`_nt`、`_sbm`、`_bf16lds`、`_spNNN`。spart 编码为 GroupNum×100+M01，默认值 402，也就是 kernel 名里的 spart4x2。
  - 只能用环境变量控制的开关：`MXFP4_G2_BHOIST`、`MXFP4_G2_ASCALE_PF`、`MXFP4_G2_BF16_LDS`、`MXFP4_G2_SPART`，默认都开。
- 另一族 `flydsl_mxmoe_g2_a4w4_*`（`mxfp4_gemm2_kernels.py` 的 `_SUPPORTED`，包括 nonatomic 和 nonatomic_cshuffle）
  调用时写死了 BN=256、BK=256。D_INTER=1152 不能被 256 整除，会被 `_assert_supported` 拒绝，所以这一族对本 shape 不可用。
  v2 族也只能取 BK=128。
- 调优表的覆盖方式：`AITER_CONFIG_FMOE=<文件>`。只给一个文件时会完全替换合并结果，不再合并 model_configs；
  给多个文件（用 `:` 分隔）时会合并，遇到重复 shape 会报错。没有专门针对 gemm2 变体的单独环境变量。

## 为什么 gemm2 比 gemm1 慢（FLOPs 只有 gemm1 的一半）

隔离测量（随机 MXFP4 数据）：32k 时 gemm1 约 1300 us、gemm2 约 1730 us，和线上 profile（1191 / 1714 us）一致。
所以 gemm2 慢不是因为和通信重叠，而是 kernel 本身效率低。原因：

- K = inter = 1152，BK=128 时只有 9 个 K 迭代。每个 128×128 输出块都要重新加载 72 KB 的 A 和 72 KB 的 B，
  算完立刻做 32 KB 的 bf16 atomic 写回，epilog 和加载占比很高。
- 输出共 32k×6×5120 个 bf16 atomic，约 1e9 次，走 L2 的读-改-写，大约 2 GB。
- gemm1 的 K = 5120，输出是 fp4，计算/访存比高得多。

## 测量方法

脚本 `w/scripts/gemm2_variant_bench.py`，用 `w/scripts/gemm2_variant_bench.sh <gpu> <tag> ...` 启动：
跑在 smci355-ccs-aus-n10-29 的 GPU 6 上，容器名 `lyl-g2t-*`，镜像 infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2。日志在 `w/logs/gemm2-variants/`。

1. **输入**：随机 MXFP4 权重（w13 [384, 2304, 2560]，w2 [384, 5120, 576]，e8m0 scale 119–121）。
   用 vLLM a4w4 separated 路径同样的 `shuffle_weight` / `shuffle_scale`（`is_guinterleave=False`）做 shuffle。
   激活为 bf16 randn。top-6 不放回采样，专家热度取 lognormal σ=0.6（32k 时每个专家 108–3218 行，均值 512）或均匀分布。
   调用 `aiter.fused_moe(..., quant_dtype_a=fp4x2, gate_mode="separated", swiglu_limit=10)`。
   profile 里看到的 gemm1/gemm2 kernel 名和线上 trace 完全一致。
2. **stage2 模式（主要结果）**：
   - 先按调优表跑一次 baseline，在 `_flydsl_v2_stage2_wrapper` 处截下真实的 stage-2 输入（排序结果、fp4 中间激活、scale）。
   - 之后每个变体只把 kernelName 换掉，单独调用 stage-2。
   - 各变体轮流执行 30–48 轮，每次先 `zero_` 输出，再用 CUDA event 计时，取中位数。
   - 每个变体轮换 4 块独立分配的输出 buffer，各 buffer 的中位数彼此相差 <1%。
   - 输出和 baseline 对比，给出 maxrel 和 l2rel。
3. **e2e 模式**：整个 fused_moe 计时，再用 torch.profiler 拆出各 kernel 的时间。这个模式下 profiler 拆出来的 gemm2 时间
   在 1415–1770 us 之间跳（双峰，原因未查）。因此只把 e2e 总时间当佐证，结论以 stage2 模式为准。
4. `w/scripts/gemm2_variant_patch_test.py`：在新解释器里验证 import hook 生效；在同一进程里对比 patch 前后的
   kernel 名、fused_moe 总时间和输出差。

## 全部变体（stage-2 中位数，32768 / 20000 tokens，偏斜路由，相对现用变体的加速）

| 变体（kernelName2 后缀） | 32768 | 20000 | 备注 |
|---|---|---|---|
| t128x128x128_atomic_sbm128（现用） | 1730 us | 1084–1103 us | |
| **t64x256x128_atomic_sbm128_sp201** | **x1.04–1.06** | **x1.06–1.08** | 最佳 |
| t64x256x128_atomic_sbm128_sp202 / sp102 / sp0 | x1.03–1.04 | x1.04–1.07 | |
| t64x256x128_atomic_sbm128（默认 spart 402） | x1.03 | x1.04–1.05 | |
| t64x256x128 sp101 / sp104 / sp204 / sp208 / sp301 | x0.99–1.03 | x0.98–1.04 | |
| t128x128x128 sp201 / sp101 / sp0 / sp404 / sp802 / sp1602 | x0.99–1.02 | x0.99–1.04 | spart 单独改作用很小 |
| t64x128x128_atomic | x0.95–0.97 | x0.94–0.97 | |
| t32x512 / t32x256 atomic | x0.89–0.99 | x0.86–0.98 | |
| t128x256 / t128x512 / t64x512 atomic | x0.86–0.94 | x0.84–0.98 | BN 加大反而变慢 |
| `_nt` | x0.97 | x0.98 | |
| `_persist`、`_persist_nt` | x0.87 | x0.89–0.92 | |
| MXFP4_G2_BHOIST=0 / ASCALE_PF=0 / BF16_LDS=0 | x0.97–1.00 | x0.96–0.98 | 默认的 ON 已经是最好的 |
| reduce（bf16 中间结果再求和）t128x128 / t128x256 / t64x256 | x0.90–0.95 | x0.89–0.94 | 多一份 2 GB 中间结果 |
| scatter bf16 t128x256 / t128x128 | x0.99 / x0.75 | x0.95 / x0.72 | |
| scatter + `AITER_MXFP4_INTERMEDIATE=1`（求和前把中间结果量化成 fp4） | x1.17（t128x256） | x1.08 | **有损**，l2rel 0.12，aiter 注释说会拉低评测，不采用 |
| `AITER_FLYDSL_STAGE2_FP8=1` + reduce | x0.90–0.95 | x0.89–0.94 | 结果和 bf16 reduce 完全一样，fp8 路径大概没生效（捕获到的调用可能没带 topk_weights），没有定论 |
| 整行替换：block_m 64 + `g1_64x256x256_xcd2` + `t64x256x128_atomic_sbm64` | e2e 慢约 4% | — | gemm1 慢了 240 us |

## 启用方式

`instr/p_gemm2_variant.py` 包装 `aiter.fused_moe._make_mxfp4_metadata`。这个函数把调优表里的一行变成 stage1/stage2 的 partial，
结果被 `get_2stage_cfgs` 的 lru_cache 缓存。包装后把 stage-2 kernel 名
`t128x128x128_atomic_sbm128` 换成 `t64x256x128_atomic_sbm128_sp201`，gemm1、block_m 和其它行都不动。
因此只影响 16384 和 32768 两个桶，也就是 8193–131071 个 token 的 step。

日志输出：

- `[p_gemm2_variant] patched aiter.fused_moe._make_mxfp4_metadata in pid N: t128x128x128_atomic_sbm128 -> t64x256x128_atomic_sbm128_sp201`
- 第一次替换时：`[p_gemm2_variant] pid N: stage2 ... -> ... (stage1 ..., block_m 128)`

接入 pipeline 的做法：

- `pipeline_aus.sh`（以及 pipeline16 之后的版本）：`EXTRA_INSTR="p_gemm2_variant"`。它会把 .py 和 .pth 挂进
  `/usr/local/lib/python3.12/dist-packages`。
- arm 文件：`P_ENV_X+=(VPD_P_GEMM2_VARIANT=1)`。只开 P leg，decode 不受影响。
- 自定义映射：`VPD_P_GEMM2_VARIANT="t128x128x128_atomic_sbm128=t64x256x128_atomic_sbm128_sp202"`，可以写多组，用逗号分隔。

另一种办法是不用 patch：先复制容器里合并后的 `/tmp/aiter_configs/tuned_fmoe.csv`，把上面两行的 kernelName2 改掉，
再设 `AITER_CONFIG_FMOE=<该文件>`。这个文件会替换掉 aiter 的整套调优表，aiter 版本一变就可能过时，所以不推荐。

## 注意

- 加速是在隔离环境下测的。线上 gemm2 可能和 RCCL 重叠，实际收益要看下一轮 profile 里
  `gemm2_..._bm64_bn256_bk128_atomic_sbm128_..._spart2x1_...` 的耗时。
- 随机权重和激活的功耗可能比真实数据高：我们测到 gemm1 是 1300 us，线上是 1191 us。各变体之间的相对排名应该不受影响。
- 要让 gemm2 有实质性提速，需要新的 kernel 设计，比如 A 留在 LDS、沿 N 方向持久化，或者 BK=128 下做更深的流水。
  这超出了“挑选现成变体”的范围。
