# D（decode）MoE GEMM1 / GEMM2 现成变体微基准（MI355X，2026-12-04，脚本已就绪，尚未运行）

对应 d-step-breakdown 第 4 节候选 #3。目标：在 decode 的 M 上搜索 aiter 自带的 a8w4 FlyDSL GEMM1 / GEMM2 变体，看有没有哪个变体读权重更接近 8 TB/s 峰值。
现状：GEMM1 约 458 µs/次、GEMM2 约 250 µs/次（每层），合计约 29 ms / 76 ms 步；每层每 rank 读 3.61 GB 专家权重，实测约 5.1 TB/s。

## 形状与默认行

- 每 rank：hidden **5120**（不是 4096），inter 1152（`moe_intermediate_size` 2304 的一半，TP2 跨两个 DP rank），384 个专家，top-6（`num_experts_per_tok`），swiglu_limit 10。
- a8w4：激活 MXFP8（fp8 e4m3fn + 每 1×32 一个 e8m0，与 `d_fp8_dispatch` 交给专家的完全一致，aiter 走 "MXFP8 dispatch passthrough" 分支），权重 MXFP4，gate/up interleave shuffle（vLLM oracle 的 `is_guinterleave=True`）。
- 每次调用读的权重：GEMM1 2.41 GB，GEMM2 1.20 GB（384 个专家全部激活时）。
- aiter 按 `get_padded_M(M)` 选行（下一个 2 的幂），decode.log 里的行：

  | gathered M | 桶 | block_m | GEMM1 | GEMM2 |
  |---|---|---|---|---|
  | 513–1024 | 1024 | 32 | `t32x128x256_w3_gui_fp8` | layout `t32x256x128_atomic_nt_sbm32` |
  | 1025–2048（≤341 请求/rank） | 2048 | 64 | `t64x128x256_w3_bnt0_gui`（bf16 中间结果） | 非 layout `t64x128x128_atomic` |
  | 2049–4096（trace 的约 2,070） | 4096 | 64 | `t64x128x256_w4_gui_fp8` = GPU `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x128x256…` | layout `t64x256x128_atomic_nt_sbm64` = GPU `gemm2_a4w4_port_hmax8192_imax1152_bm64_bn256_bk128…` |
  | 4097–8192 | 8192 | 128 | `t128x128x256_bnt0_gui_fp8` | layout `t64x128x128_atomic_sbm128` |

  GEMM1 前缀 `flydsl_moe1_afp8_wfp4_bf16_`，GEMM2 前缀 `flydsl_moe2_layout_afp8_wfp4_bf16_` / `flydsl_moe2_afp8_wfp4_bf16_`。
  注意：DSpark 草稿 MoE（128 专家、top-3）的行里也出现同名 kernel（例如 `t64x256x128_atomic_nt_sbm64`），所以引擎里的替换必须按形状过滤，见文末。

## 脚本

- `w/scripts/d_moe_variant_bench.py`：单 GPU，随机权重（不加载模型），调用方式与引擎完全一致：
  vLLM `rocm_aiter_fused_experts` → `rocm_aiter_ops.fused_moe` → `aiter.fused_moe`（gate_mode interleave、per_1x32、`AITER_BF16_FP8_MOE_BOUND=0`）。所以默认行就是线上的行。
  脚本会打印默认行和 GPU kernel 名，可以直接和 trace 对照。
- `w/scripts/d_moe_variant_bench.sh`：在镜像容器里运行；按 GPUS 给每张卡起一个容器，M 列表轮流分配给各卡，同一个 M 的所有变体都在同一张卡上跑。
  如果某个变体让进程崩了（比如 GPU memory fault），脚本会把日志里最后一行 `TRY <M> <id>` 对应的变体加进 `DMV_SKIP`，去掉已经完成的 M，然后重启，最多重启 3 次。

### 怎么强制变体（镜像里的 aiter 源码不在共享盘上，全部在运行时自省）

1. 用按变体记忆的版本替换 `aiter.fused_moe.get_2stage_cfgs`（它带 lru_cache，返回 MOEMetadata，`.stage1` / `.stage2` 是带 `kernelName` 的 `functools.partial`）。
   每个变体第一次调用时，先清掉 lru cache，再在包装后的 `_make_mxfp4_metadata` 里替换该行的 kernelName1 / kernelName2 / block_m（和 `p_gemm2_variant.py` 是同一个挂点）。
   如果这条路径不经过 `_make_mxfp4_metadata`，就退回到直接改 partial 的 `kernelName`；这种情况下 block_m 改不了。
2. `md.stage1` / `md.stage2` 外面包一层记录器：每个变体第一次调用时，保存它自己的 stage 输入（张量复制一份，权重共享），之后可以单独重放 GEMM1 或 GEMM2。
   GEMM1 变体如果改变了中间结果格式（比如没有 `_fp8`），GEMM2 的输入也随之改变，这些都会自动跟着各自的变体保存。
3. 每个 M、每个变体依次做下面几件事：
   - **正确性**：整个 MoE 输出与默认行对比，计算 max|diff|/max|ref| 和 l2rel，检查 NaN；默认行自己重跑一次作为噪声基准。
   - **profiler**：用 torch.profiler 记录 GPU kernel 名和每个 kernel 的耗时。改了名字但 GPU kernel 和默认行一样的变体，标为 `SAMEK`。
   - **计时**：所有变体轮流计时（round-robin），每轮内容如下：
     - 单独跑 stage1 和 stage2。每次计时前先清零 512 MB 缓冲区（冲掉 L2 / MALL），再让 GPU sleep 0.3 ms（把 host 发射延迟藏起来），最后用 CUDA event 计时；atomic 输出每次重新清零。
     - 整个 fused_moe 在 eager 下跑一次，只作为佐证：引擎里是 graph 重放，这个时间里包含 sort 和发射间隙。
     - 取 `--reps` 次（默认 20）的中位数。
4. 输出内容：
   - 每个变体的 µs/次、有效权重带宽（激活专家的 MXFP4 权重 + e8m0 字节数 ÷ 时间）、相对默认行的加速。
   - 每个 M 一行 `SUMMARY`：最佳 GEMM1、最佳 GEMM2、最佳整行。只有 maxrel ≤ `--tol`（默认 3e-2）且没有 NaN 的变体才参与评选。

### 变体集合（以 4096 桶为例，block_m=64；其它桶按各自的 block_m 生成）

- **g1（只换 GEMM1，block_m 和 GEMM2 不动）**，共 39 个：
  - `t64x{64,128,256}x256{,_w2,_w3,_w4}{,_bnt0}_gui{,_kw2(仅 BN64)}_fp8`；
  - 不带 `_fp8`（bf16 中间结果）的 `t64x{128,256}x256_{w3,w4}{,_bnt0}_gui`；
  - 再加上 aiter CSV 和 python 源码里出现过、tile_m 等于 block_m 的所有 `afp8_wfp4` 名字。
- **g2（只换 GEMM2）**，共 58 个：
  - layout 族 `t{32,64}x{128,256,512}x128_{atomic,atomic_nt,atomic_persist,atomic_persist_nt,reduce,reduce_nt}_sbm64`；
  - 默认 tile 上的 spart 扫描 `_sp{0,101,102,201,202,204,401,404,801,802}`，以及 `scatter`；
  - 非 layout 族 `t{32,64}x{128,256}x128_{atomic,atomic_persist,atomic_bnt2}`；
  - 再加上 CSV 和源码里出现过、BM ≤ block_m 且 sbm 匹配的名字。
- **row（整行）**：aiter 调优表里这个形状的每个桶的行（1024 / 2048 / 4096 / 8192 / …），各自带 block_m。
- `--variants g1:<名>,g2:<名>,row:<bm>|<kn1>|<kn2>` 可以只跑指定的几个；`--kinds g2` 只跑 GEMM2；`--skew 0` 用均匀路由。
- aiter 编不出来的名字会报 FAILED。名字语法是按 decode.log 和 P 侧 gemm2 搜索推出来的，不保证覆盖全部。
  用 `--introspect` 可以打印 aiter 的签名、调优表行、源码里的名字字面量和解析名字的代码行，用来补充或修正语法。

### 运行

在已有作业的节点上运行（每张卡一个容器，5 个 M 分到 4 张卡上）：

```
srun --jobid=<job> --overlap -w <node> -N1 env GPUS=0,1,2,3 \
    bash /shared_nfs/liyingli/vllm-pd-dpsk/w/scripts/d_moe_variant_bench.sh dmv1
```

单独起一个 burst 作业（crusoe；RDMA 用不到，但按惯例申请 4 张卡）：

```
sbatch -A amd-agentx -q amd-burst-qos -p amd-spur-v2 -N1 --gres gpu:4 -c 118 --mem 1200G -t 01:30:00 -D /tmp \
    -J lyl-dsv41-dmv -o /shared_nfs/liyingli/vllm-pd-dpsk/w/logs/job-%j.out \
    -x "$(paste -sd, /shared_nfs/liyingli/vllm-pd-dpsk/w/exclude_nodes.txt)" \
    --wrap "bash /shared_nfs/liyingli/vllm-pd-dpsk/w/scripts/d_moe_variant_bench.sh dmv1"
```

- 日志在 `w/logs/d-moe-variants/<tag>/gpu<N>.log`，最后会汇总打印所有 `SUMMARY` 行。
- 首次编译：每个变体在每个容器里要 JIT 一次，大约 100 个变体 × 10–20 s。所以一张卡跑 1–2 个 M 大约 30–50 分钟；单个容器的超时是 `DOCKER_TIMEOUT=3600`。
- 建议加跑 `TOKENS=2070` 和 `--skew 0` 各一次：2070 就是 trace 里的实际 M。

### 判读

- 先确认 M=2560 / 3072（4096 桶）的默认行 GPU kernel 名与 trace 一致：`mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x128x256…`、`gemm2_…_bm64_bn256_bk128…`。
  同时确认单独计时得到的 GEMM1 约 450 µs、GEMM2 约 250 µs。随机权重的功耗可能偏高，P 侧曾高约 9%。
- 判据（沿用 d-step-breakdown）：在约 2,070 token 时 GEMM1+GEMM2 ≤ 650 µs/层（现在约 706 µs，即 −8%），才值得上机做 A/B。
- 如果最好的变体只出现在 2048 桶或 4096 桶之一，替换也只对那个桶生效。
- maxrel 量级：atomic 累加顺序导致的差异约 1e-2（P 侧的经验值）。如果变体换成 bf16 中间结果，或者 GEMM2 改成 reduce 而不是 atomic，差异会大一些，需要额外过 gsm8k。

## 找到更快变体后：只给 D 用的引擎替换（尚未实现，设计如下）

照 `instr/p_gemm2_variant.py` 写一个 `instr/d_moe_variant.py` + `.pth`，用 `VPD_D_MOE_VARIANT` 开关：

- **挂点**：
  - 包装 `aiter.fused_moe.get_2stage_cfgs`：在线程局部变量里记下这次调用的形状 key（token 桶、model_dim、inter_dim、expert、topk、q_dtype_a），然后清 lru_cache。
  - 包装 `_make_mxfp4_metadata`：只有当 key 满足 `expert == 384 and topk == 6 and model_dim == 5120 and inter_dim == 1152` 且 q_dtype_a 是 fp8 时，才按映射替换 kernelName1 / kernelName2（以及 block_m）。
  - 必须按形状过滤，原因是 DSpark 草稿 MoE（128 专家，top-3）有同名 kernel，P 的 a4w4 行（afp4）也不能碰。
  - key 的实际参数顺序看脚本日志里的 `get_2stage_cfgs key:` 一行（`--introspect` 会打印签名）。
- **映射格式**：`VPD_D_MOE_VARIANT="<桶>:<kn1 后缀|->:<kn2 后缀|->[:block_m]"`，多组用逗号分隔，比如 `4096:-:t64x256x128_atomic_nt_sbm64_sp201`。设为 `1` 时取脚本选出的默认映射。
- **加载时机**：D 是 FULL graph，metadata 在图捕获时就选定了。`.pth` 在解释器启动时装上 import hook（和 p_gemm2_variant 相同），这样替换能赶在捕获之前生效。
  日志里第一次替换时会打印一行：`[d_moe_variant] pid N: bucket 4096 stage1 … -> …, stage2 … -> …`。
- **pipeline 接入**：
  - 在 arm 文件里加：
    ```
    [[ " ${EXTRA_INSTR:-} " == *" d_moe_variant "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} d_moe_variant"
    D_ENV_X+=(VPD_D_MOE_VARIANT=1)
    ```
  - 只开 D leg，不设 `P_ENV_X`。P 的 a4w4 行本来就靠形状过滤排除，这里再多一道保险。
- **判据**：
  - D 的 trace 或 profile 里，GEMM1 / GEMM2 的 kernel 名换成新的；
  - steplog-d 的截距下降（这部分是固定成本），斜率不变；
  - 同节点 A/B，并过 gsm8k（atomic 顺序级的数值差异）。
