# Prefill MoE dispatch：MXFP4 直通 a4w4 experts（去掉 dequant→requant 往返）

日期 2026-11-30，AUS（smci355-ccs-aus-n06-25，HIP GPU 2,3），镜像 infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2，
aiter/vLLM 源码 9c1d45c2。

## 结论

- **可行，已实现**：`w/instr/p_fp4_passthrough.py` + `.pth`（`VPD_P_FP4_PASSTHROUGH=1`），arm `w/arms/c15-pfp4pass.sh`。
- **发现一个现有 bug**：`w/instr/mxfp4_dequant.py` 把 E2M1 码 3（1.5）解成 2.0（`tl.where(mag < 4, mag - 1, ...)`，
  mag=3 得 2）。c8..c14（以及更早的 p_fp4_dispatch）prefill experts 拿到的激活里约 12.6% 的元素被放大 1/3。
  之前"dequant→requant 保值、相对误差 0.159 vs 0.174"的验证用的正是这个解码器做参考，所以没发现。
- 直通后 experts 拿到的是 Triton quant 的**正确**值。与"Triton quant → AG → 正确 dequant → aiter requant"相比：
  GEMM1 的 A 字节完全相同，scale 只在全零 block 上不同（不影响结果），MoE 输出差异落在 kernel 自身的
  run-to-run 噪声里（GEMM2 用 atomics 累加，同一输入跑两次相对差 ~1e-3）。**相对 c14 数值会变**（修掉 bug），
  MoE 输出与 c14 相对差 ~0.14，必须 GATE=1 跑。
- 收益：16k tokens/rank 的整个 MoE 层（quant + AG + experts + FP8 combine，2 rank）
  K=1：6.27 → 6.01 ms（−0.26 ms，−4.2%）；K=3（c14 用的 chunk 流水）：5.65 → 5.40 ms（−0.26 ms，−4.5%）。
  按 43 个 MoE 层算一个满 prefill step 约 −11 ms（b03 满 step ~271 ms，约 −4%）。峰值显存每层 −260~−316 MiB。
- EXTRA_INSTR：`p_fp4_passthrough mxfp4_quant_rt p_fp8_combine fp8_combine_g d_fp8_dispatch p_moe_chunk2`
  （去掉 `p_fp4_dispatch2` 和 `mxfp4_dequant`；c15 已把 `VPD_P_FP4_DISPATCH2=1` 从 P_ENV_X 中删掉）。

## 1. aiter 的预量化输入路径（任务 1）

DSV4.1 prefill：AiterMxfp4Experts，`use_mxfp4_w4a16` + `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1` →
`mxfp4_w4a16_extra_kwargs` 给出 `gate_mode=SEPARATED, q_dtype_a=fp4x2` → aiter `fused_moe`（tuned 表
`aiter/configs/model_configs/dsv41_fp4_tuned_fmoe.csv`，h5120/i1152/e384/top6）。

- tuned 行：padded M ≤ 512 是 BM16 `..._f16in_hpf_nt`（inline quant，GEMM1 直接读 bf16）；
  M ≥ 1024 是 `flydsl_mxmoe_g1_a4w4_{32,64,128}x...`（**非** inline quant）。profile 里的
  `gemm1_a4w4_port_fp4_h5120_i1152_ne384_bm128_cached_sep_xcd4_es2` 的 `cached` 标签就说明它不是 inline
  （inline 是 `iq`）。所以任务里说的"experts 的 inline quant"其实是 GEMM1 之前单独的
  `per_1x32_mx_quant_hip`（`dynamic_per_group_scaled_quant_kernel<bf16, fp4>`）+ `mxfp4_moe_sort_hip`。
- `_make_mxfp4_metadata` 设 `output_aux=AUX_SORT_OPUS`；`fused_moe_2stages` 对 block_m≠16、a_dtype fp4 的
  MXMOE GEMM1 把 `metadata.prequant` 置 True。之后 per_1x32 分支：
  - 输入 bf16：`fused_dynamic_mxfp4_quant_moe_sort` = 大 M 时 `per_1x32_mx_quant_hip`（逐 token E8M0，不 shuffle）
    + `mxfp4_moe_sort_hip`（按 expert 排序 + shuffle 成 GEMM1 的 [M/32, K/256, 4,16,4] 布局）。
  - 输入已是 `fp4x2` 且带 `a1_scale`：注释写明 "Input is already quantized to fp4x2 (e.g., from FP4 dispatch),
    skip re-quantization, only sort the scale"——只调 `mxfp4_moe_sort_fwd(a1_scale)`，即同一个
    `mxfp4_moe_sort_hip`。`_mxfp4_a4w4_stage1_fw` 看到 fp4x2 + a1_scale + 非 inline → `prequantized=True`，
    直接把 A 和排序后的 scale 交给 GEMM1。
- 所以 experts 要的就是 AG 搬运的东西：`(M, H/2)` fp4x2 + 逐 token `(M, H/32)` E8M0、行主序；排序/shuffle 由 aiter
  做。p_fp4_dispatch2 文档里"预量化路径需要 expert-sorted shuffled scale，不安全"的说法不对（sort 是 aiter 自己做的）。
- vLLM 侧：`rocm_aiter_fused_experts` 已支持 fp4x2 输入（MoRI 用，hidden_size×2），`a1q_scale` 原样作为 `a1_scale`。
  唯一要补的：modular kernel 用 `a1q.size(-1)` 当 K（packed FP4 是 H/2），据此分配 experts 输出和 combine buffer。
  直通模块把 `AiterMxfp4Experts.moe_problem_size` 包一层，fp4x2 输入时报 2K（MoRI 自己在 workspace_shapes 里翻倍，不动）。
- 注意：≤ 512 tokens（BM16 inline 行）送 fp4 会让 tuned 行被拒、回落默认启发式，所以直通下限硬编码为 513。

## 2. 量化是否逐位一致（任务 2）

32768×5120 类激活数据（逐 token log-normal 幅度、16 个热通道、前 64 列为 0），`scripts/p_fp4_passthrough_test.py`：

| 项目 | 结果 |
|---|---|
| Triton（mxfp4_quant_rt）vs hip（per_1x32_mx_quant_hip）scale 字节相同 | 77.5%（非零 block 中 21% Triton 小 1，其余相同）|
| 码字节相同 / 解码值相同 | 80.1% / 94.4% |
| 相对 bf16 输入误差（正确解码）| Triton 0.147，hip 0.153（两者互差 0.066）|
| mxfp4_dequant.py 解码 vs 正确解码 | 值相同 87.4%；码 3→2.0（应为 1.5），误差 0.155 |
| hip_quant(正确dequant(Triton)) | 码完全相同，非零 block scale 完全相同，值完全相同 |

即两种 quant **不是**逐位一致（scale 取整规则不同），但"Triton quant → 正确 dequant → hip requant"是逐码保值的，
所以只要解码正确，原路径的 experts 本应看到 Triton 的值——直通正好给出这些值，而现网（错误解码）给的是被放大的值。

## 3. experts 级对比（单 GPU，真实 a4w4 kernels，随机 MXFP4 权重按 vLLM separated 布局 shuffle）

M = 513 … 32768（含 777、2051、10923、21846 等非对齐值），每个 M 比较 old（mxfp4_dequant.py）、fixed（正确解码
后让 aiter requant）、pass（直通）、stock（bf16 直接进 aiter，aiter 自己 quant）：

- GEMM1 的 A：pass 与 fixed **0 字节不同**；排序顺序相同时 GEMM1 输出行完全相同（moe_sorting 在 expert 内的
  顺序本身会变，fixed 自己重跑也会变）。
- aiter 调用：fixed 走 quant+sort 1 次，pass 只走 sort 1 次（直通分支确实生效），kernel 名不变。
- 输出：pass vs fixed 相对差 3e-4~1.3e-3，与 stock 自身重跑（4e-4~1.3e-3）相同量级 → 在噪声内一致。
- 相对 stock：pass 0.16~0.17，old 0.196~0.200；old vs pass 0.143~0.151（这就是修 bug 带来的数值变化；随机权重
  会放大激活差异，真实模型上的影响需看 GATE）。

单 GPU 时间（M=32768，quant +［dequant］+ experts）：3.586 → 3.301 ms（−0.285 ms）。profile：去掉
`_mxfp4_to_bf16_kernel` 204 µs 和 `dynamic_per_group_scaled_quant<fp4>` 114 µs；`_dynamic_mxfp4_quant_kernel_rt`
（~140 µs）与 `mxfp4_moe_sort_kernel`（~41 µs）两边都有。峰值显存 1430 → 1030 MiB（少一个 bf16 gathered 激活）。

## 4. 2 rank 端到端（真实 vLLM DP2 + AgRsAll2AllManager + NaiveDPEP + FusedMoEKernelModularImpl + AiterMxfp4Experts，
p_fp8_combine、p_moe_chunk2 同时加载）

- 切分 (16384,16384)、(6000,5000)、(4100,1)、(2,4200)、(4500,0)、(0,4500)、(300,200)、(700,0)、(5003,4097)、
  (257,256)，K=1 与 K=3：pass vs fixed 全部在噪声内（两 rank 一致）；chunk 模式下每个 chunk 都走直通（pass-calls 3），
  0 token 的 rank/chunk 正常；(300,200) 总数 < 513 走 stock 路径（和 old 一样逐位）。
- 16384 tokens/rank 整层时间（中位数 7×5 次）：K=1 6.273 → 6.008 ms（−0.265）；K=3 5.654 → 5.397 ms（−0.257）。
  峰值显存：K=1 1507 → 1191 MiB，K=3 1169 → 908 MiB。

## 5. 实现要点（instr/p_fp4_passthrough.py）

- 只 patch naive_dp_ep（自带 import hook，带重入保护，可与同模块的其它 hook 共存）：`_quantize_and_setup_dispatch`
  用 mxfp4_quant_rt 量化本地行（0 行时不调 kernel），AG 后 `prepare()` 返回 fp4x2 a1q + e8m0 a1q_scale。
- 判定只依赖 dp_metadata 的各 rank 大小（chunk 模式下是 chunk 大小）和静态配置，两 rank 必然一致。
- experts 通过 `FusedMoEKernelModularImpl.__init__` 给 prepare_finalize 打标（p_moe_chunk2 直接调 `pf.prepare`，
  不经过 `mk._prepare`）；只对 AiterMxfp4Experts + use_mxfp4_w4a4_dsv4 + SiLU + 非 MoRI + 无静态 a1 scale 生效；
  2 rank AgRs；不在 graph capture 中；总 token 数 ≥ max(513, VPD_P_FP4_PASS_MIN_TOKENS)。其它情况走 stock bf16。
- p_fp4_dispatch / p_fp4_dispatch2 开着时本模块不生效（二选一）。日志：`[p_fp4_passthrough] patched ...`、
  `patched ...AiterMxfp4Experts.moe_problem_size`、前 3 次调用的 `mode pass sizes ... -> a1q (N, 2560) float4_e2m1fn_x2`。

## 6. 建议

- 跑 c15（GATE=1）。c15 同时修掉了 c8..c14 的解码 bug，GATE 的准确率若变好也属预期。
- 若要保留旧路径做对照，mxfp4_dequant.py 应改为码 3 → 1.5（本次按要求未修改现有文件）。
- 测试脚本：`w/scripts/p_fp4_passthrough_test.py` / `.sh`（`<name> 1` 单 GPU，`<name> 2` 两 rank），日志在
  `w/logs/p-fp4-pass/`（s2：量化与单 GPU 计时，s5：experts 对比，d2：2 rank）。
