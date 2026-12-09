# D DEP（EP2 + MoRI EPv1 + aiter a4w4）：MXFP4 dispatch 与零拷贝 P2P combine（12-08，crusoe）

模块：`w/instr/d_mori_fp4.py`（`d_mori_fp4.pth` 加载），测试：`w/scripts/d_mori_fp4_test.py`（torchrun，2 卡）。
只写了文件，没有提交作业，也没有在 GPU 上跑过。以下 `file:line` 均指镜像 8a13616 的源码
（`/shared_nfs/liyingli/vllm-pd-dpsk/src/img-8a13616/{vllm,aiter,mori}`；MoRI 的 JIT C++ 源码在 `mori/_jit-sources/`，
也随镜像提供，本文引用了其中的部分文件）。

## 0. 结论

| 开关 | 改什么 | 数值 | 预期 |
|---|---|---|---|
| `VPD_D_MORI_FP4_DISPATCH=1` | DSV4 a4w4 层的 MoRI handle 改为 FP4 dispatch（packed fp4x2 + e8m0，每 token 2560+160 B，原来是 bf16 10240 B）；量化挪到 dispatch 之前；experts 直接吃 fp4 输入 | **应当逐位相同**（同一个量化函数作用在同样的 bf16 行上，aiter 选到的 kernel 也相同，见 §2.3） | dispatch 搬运的字节减为约 1/3.8；`EpDispatchIntraNodeKernel_bf16` 6.8 ms/步 → `_fp4`，估计 2–3 ms（剩余部分是延迟和元数据，带宽之外的开销没测过） |
| `VPD_D_MORI_P2P=1` | combine 从 PUSH（`_nop2p`）换成零拷贝 PULL（`_p2p`）：experts 直接写进 handle 的注册 combine 输入缓冲区，combine 按调用传入 `use_external_inp_buf=0` | 应当逐位相同（top-k 按同样的顺序累加；以测试结果为准） | gfx950 上没有实测数据。MoRI 作者在 gfx1250 上测得 PULL 比 PUSH 快 24%（dispatch_combine.py:747-760）。另外 p2p 层把 experts 结果的回写从"全部 8192 行"改成"只写收到的行"（§3.3） |

| `VPD_D_MORI_COMBINE_QUANT=fp8`（12-09 新增，见 §8） | MoRI handle 的 `quant_type` 设为 `fp8_blockwise`（也可选 `fp8_direct_cast`、`fp4`=`fp4_blockwise`），combine 在 MoRI kernel 内部量化后再发送 | **有损**：相对 bf16 combine 的 rel L2 约 2.7%（fp8，输出幅度在 e4m3 正规数范围内时）；输出很小时更差（rms 0.01 时约 5.6%）；fp4 约 11% | combine 每行 10240 B → 5280 B（fp8_blockwise，block 128）/ 5120 B（direct cast）/ 2720 B（fp4）。与 p2p 互斥：开了它，p2p 在这些层上被拒绝 |

三个开关互相独立，可以任意组合（`COMBINE_QUANT` 与 `P2P` 同时设时，量化优先，p2p 被拒并打日志）。都不设时模块不做任何事（不安装 import hook）。

## 1. 为什么慢（来自 k61 profile 的分析）

k61 = k60 DEP2（DP2 + EP2，`--enable-expert-parallel --all2all-backend mori`）+ `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`。
每步 MoRI 耗时 14.9 ms，其中 `EpDispatchIntraNodeKernel_bf16` 6.8 ms，`EpCombineIntraNodeKernel_bf16_nop2p` 8.1 ms。

1. **dispatch 用的是 BF16。** `vllm/model_executor/layers/fused_moe/all2all_utils.py:359-416`（MoRI EPv1 分支）中，
   `use_fp4_dispatch = quant_config.use_mxfp4_w4a4`（:364）。A4W4_DSV4 层的 quant config 是 **w4a16**
   （`mxfp4_w4a16_moe_quant_config`，fused_moe/config.py:745-763，a1 dtype 为 None）；激活的 MXFP4 量化发生在 aiter 内部，
   因为 experts 传入了 `q_dtype_a=fp4x2`（`experts/rocm_aiter_moe.py:332-356`，`FusedMoEConfig.use_mxfp4_w4a4_dsv4`
   在 config.py:1417/1449-1470 设置）。这种情况下 fp8 dispatch 的条件也不成立，所以走到 `else` 分支：dispatch 原始 BF16（:390-395）。
2. **combine 用的是 PUSH。** `mori/ops/dispatch_combine.py:294` 中 `use_external_inp_buf: bool = True`；vLLM 的
   `MoriAll2AllManager._make_all2all_kwargs`（`distributed/device_communicators/all2all.py:1004-1074`）没有设置这个字段。
   IntraNode 下 `combine()` 在 `actual_use_ext` 为真时启动 `EpCombineIntraNodeKernel_{sfx}_nop2p`，为假时启动 `_p2p`
   （dispatch_combine.py:1503-1507、1715-1741；C++ 侧见 launch.cpp:594-600）。

## 2. 特性 1：`VPD_D_MORI_FP4_DISPATCH=1`

### 2.1 现状（stock）的数据流

- MoRI 下 `AiterExperts.expects_unquantized_inputs` 为 False（rocm_aiter_moe.py:501-507），所以
  `MoriPrepareAndFinalize.prepare` 的 `defer_input_quant=False`；但 `use_fp4_dispatch` 也是 False，于是 bf16 原样 dispatch
  （prepare_finalize/mori.py:80-119）。
- experts 收到 `(cap, 5120)` bf16 和 `a1q_scale=None`。`cap` = MoRI 接收容量 = world × `max_num_tokens`，后者等于
  `max_num_batched_tokens`（layer.py:392），k61 是 2×4096=8192。dispatch 的输出视图总是容量大小（dispatch_combine.py:1361-1364），
  所以 aiter 的 M、调优 bucket 和 kernel 选择在任何 batch 下都是 8192。
- aiter `fused_moe_2stages`（aiter/fused_moe.py:5603-5628）在 per_1x32 分支中，对 bf16 输入调用
  `fused_dynamic_mxfp4_quant_moe_sort`。stage1 的 M=8192 大于 `8*256/topk`=341，因此走 split 路径：
  `per_1x32_mx_quant_hip(x, num_rows=num_local_tokens)` 加 `mxfp4_moe_sort_hip`（aiter/ops/quant.py:1212-1250）。
- 量化 kernel 的选择：EP 下 MXMOE 行一律被拒（"the MXMOE output_aux sort drops expert_mask"，fused_moe.py:4488）。
  E=192/top6 在 tuned_fmoe 中没有对应行，所以走 heuristic FlyDSL fallback（fused_moe.py:5153-5232，
  token=8192 时为 `flydsl_moe1_afp4_wfp4_bf16_t128x128x256_w2_bnt0` + atomic stage2），`ksplit=-1`。

### 2.2 改动

`all2all_utils.maybe_make_prepare_finalize` 被包了一层（模块加载时通过 meta-path finder 打补丁；oracle/base.py:296 在 import 时
绑定这个名字，所以必须赶在 all2all_utils 首次 import 时完成替换，`.pth` 能保证这一点）。

- 判定条件（`fp4_reject`，只看静态配置，各 rank 结论一致）：`moe.use_mori_epv1_kernels`，`moe.use_mxfp4_w4a4_dsv4`，
  quant 为 w4a16 而不是 w4a4，没有静态 a1_scale，非 monolithic，bf16 输入，SiLU，hidden % 64 == 0，专家能均分。
- 满足条件时自己构造 handle，参数与 vLLM 原生 fp4 分支（all2all_utils.py:372-378）完全一致：`quant_dtype=float4_e2m1fn_x2`、
  `scale_dim=hidden/32`、`scale_type_size=1`、`token_hidden_size=hidden`（不打包；MoRI 的缓冲区按 bf16 输入大小分配，
  combine 也要用到）、`input_dtype=bf16`。然后创建 `MoriPrepareAndFinalize(use_fp4_dispatch=True)` 的子类。
  对于这些层，这个 handle 替代了原来的 bf16 handle（只是 handle cache 的 key 不同），不额外占内存；dispatch 输出缓冲区仍按
  `max_token_type_size=2` 分配，只多出 8192×160 B 的 scale 区域。
- prepare：`get_hip_quant(QuantType.per_1x32)(a1, shuffle=False)`，与 vLLM 原生 fp4 dispatch 的代码相同（mori.py:98-105），
  也就是 aiter 的 `per_1x32_mx_quant_hip`（aiter/ops/quant.py:368-380、512）。量化后 dispatch fp4x2 `(n, 2560)` 和 e8m0
  `(n, 160)`。MoRI 用运行时的 `input.size(1)` 作为 hidden（dispatch_combine.py:1228；launch.cpp:530 把它写进 args），
  kernel 为 `EpDispatchIntraNodeKernel_fp4`（ep_intranode.hip:4，`MORI_FP4` 由 `MORI_HAS_OCP_FP` 控制，见 ep_common.hip:60-64）。
  子类额外处理了 n==0 的情况（构造空的 fp4/e8m0 张量，不启动量化 kernel）。
- experts：`rocm_aiter_fused_experts` 已经支持 fp4x2 的 hidden_states（rocm_aiter_moe.py:401-405，hidden pad 按 2×K 计算），
  aiter 对"fp4x2 + a1_scale"输入只做 scale sort（fused_moe.py:5605-5616，"already quantized ... from FP4 dispatch"）。
  唯一需要补的是 `AiterExperts.workspace_shapes`：modular kernel 用 `a1q.size(-1)` 当 K，fp4 下 K=hidden/2
  （modular_kernel.py:958、1478），而 stock 只在 `use_mxfp4_w4a4` 时把输出宽度乘 2（rocm_aiter_moe.py:572-576）。
  补丁的做法是：本模块切换过的层在其 `FusedMoEConfig` 对象上打标记 `_vpd_mori_fp4`（prepare/finalize 和 experts 共用同一个对象，
  见 oracle/base.py:296-330），有这个标记的层输出宽度取 2K。

### 2.3 数值为什么应当逐位相同

- 两条路径的量化函数相同：stock 走 split 路径的 `per_1x32_mx_quant_hip`，patch 走 dispatch 前的 `per_1x32_mx_quant_hip`。
  量化逐行独立，MoRI dispatch 只是复制字节，所以 GEMM 看到的 fp4 字节和 e8m0 字节完全相同。scale sort 用的都是
  `mxfp4_moe_sort_hip`。
- aiter 选到的 kernel 相同：查表 key 中没有输入 dtype；对输入 dtype 敏感的只有 inline-quant MXMOE 行（`_f16in`）和
  `impl__flydsl_` full-impl 行，这两类在 EP 下本来就被拒（fused_moe.py:4486-4488、4560-4563），而 heuristic FlyDSL fallback
  不区分输入 dtype。
- 前提：cap > 341，也就是 `max_num_batched_tokens` ≥ 171。如果 cap 很小，stock 会改走融合的
  `fused_dynamic_mx_quant_moe_sort_hip`（quant.py:1212-1232），它与 `per_1x32_mx_quant_hip` 是否逐位一致我没法验证
  （HIP 源码不在镜像中）。k61 的 cap 是 8192，不受影响。
- 如果有人用 `AITER_CONFIG_FMOE` 给 E=192/top6 加了 inline-quant 行，fp4 输入会把这一行拒掉、退回 heuristic，结果就不再逐位相同。
  k61 没有用这种表；测试会把两边选到的 aiter kernel 都打印出来。

## 3. 特性 2：`VPD_D_MORI_P2P=1`

### 3.1 MoRI 对调用方的要求（看源码得出）

- C++ 侧 `useExternalInpBuffer`（dispatch_combine.hpp:144-146）的语义：true 表示调用方给外部缓冲区，kernel 自己拷贝；
  false 表示 kernel 认为输入已经在注册缓冲区 `combineInp` 里。
- portable 实现（gfx950 走这一套，intranode_entry.hpp）：`_p2p` 且 `useExternalInpBuffer=true` 时，先把输入 WarpCopy 到自己的
  `combineInp` 再做 barrier（intranode.hpp:326-345、498-503）；`useExternalInpBuffer=false` 时不拷贝，跨卡 barrier 之后直接读
  peer 的 `combineInp + destLocalTokId*hiddenDim`（intranode.hpp:540-552）。也就是说，**第 i 个收到的 token 的 expert 结果必须放在
  注册缓冲区的第 i 行（bf16，行宽 hidden）**。
- 注册缓冲区就是 IntraNode 的 `combineInp`，大小为 `MaxNumTokensToRecv × MaxXferBytesPerToken`，不小于 cap×hidden×2 B
  （dispatch_combine.cpp:315-336，`hipDeviceMallocUncached`）。Python 侧通过 `get_registered_combine_input_buffer(dtype, hidden_dim)`
  获取（dispatch_combine.py:1092-1097）。这个函数的 pybind 源码不在镜像中，返回的 shape 我没法确认，所以模块按字节数重新 view 成
  `(rows, hidden)`，并检查 rows ≥ cap、连续存储；不满足时这一层放弃 p2p，打日志后继续用 PUSH。
- `combine(..., use_external_inp_buf=0)` 可以按调用覆盖配置（dispatch_combine.py:1503-1507，launch.cpp:533-535），
  只影响这一次 launch。

### 3.2 改动

vLLM 的 `MoriPrepareAndFinalize.finalize` 把 `fused_expert_output` 传给 combine（mori.py:147-152），这个缓冲区来自
modular kernel 的 workspace。要让 experts 直接写进注册缓冲区，可以用 modular kernel 现成的
`allocate_fused_expert_output` 钩子（modular_kernel.py:258-270、1297-1330）。MORI EPv2 用的就是这个钩子
（mori_epv2.py:78-96，`combine_in_view()`）。

- 所有 IntraNode、无 combine 量化的 `MoriPrepareAndFinalize`（不论 fp4 还是 bf16 dispatch）都换成同一个子类（只改 `__class__`，
  不改状态），并设置 `_vpd_p2p`。
- `allocate_fused_expert_output`：要求 `weight_and_reduce` 是 NoOP（aiter 满足这一点）、二维、dtype/设备匹配、行数不超过缓冲区，
  满足时返回 `buf[:M]`。这里一定要返回切片视图：`_write_moe_output` 在 `output._base is None` 时会做 `output.set_(result)`
  （rocm_aiter_moe.py:304-317），那样会把输出重新指向 aiter 自己的内存；切片视图保证走 copy。
- `finalize`：如果 `fused_expert_output` 确实是注册缓冲区（data_ptr 相同），就调用 `combine(..., use_external_inp_buf=0)`，
  走 `_p2p` 零拷贝 PULL；否则调用原版（PUSH）。之所以按调用覆盖而不改 config 字段，是因为任何一层万一没能把输出放进注册缓冲区，
  都能安全回退。效果等同于在 config 里设 `use_external_inp_buf=False`。

### 3.3 发现：stock 每层把 cap 行全部回写一遍

modular kernel 给 experts 的 `fused_out` 是 `(M_full=cap, hidden)` 的 workspace 视图（modular_kernel.py:1318-1325），
aiter 返回的结果也是 `(cap, hidden)`。由于 `_base` 非空，`_write_moe_output` 做的是 `output.copy_(result)`，
**每层拷贝 8192×10 KiB = 84 MB**，按 ~4 TB/s 算约 20 µs/层，40+ 层合计约 0.9 ms/步，但其中只有收到的那些行是有效的。
p2p 层上，这次拷贝的目标变成注册缓冲区（uncached），所以模块把它换成一个 Triton kernel，只拷前 `expert_num_tokens` 行
（行数从设备内存读取，可以被图捕获）。`VPD_D_MORI_P2P_COPY=full` 可以恢复 stock 的全量拷贝。**stock/PUSH 路径同样可以只拷有效行**
（`_nop2p` 也只读 `totalRecvTokenNum` 行），这是一个单独的候选优化，这次没有做（遵守一次只改一个变量的规则）。

### 3.4 缓冲区复用安全

某个 rank 的注册缓冲区，只有在同一 handle 的下一次 experts 计算时才会被覆盖。这次计算发生在本 rank 下一次 dispatch（同一 handle）
之后，而 dispatch kernel 要等到每个 peer 的 dispatch 信号到齐才会结束（intranode.hpp:233-256）。peer 在发出下一次 dispatch 之前，
它这一次读我方缓冲区的 combine 必然已经完成（同一 stream 顺序执行）。所以只要各 rank 按同样的顺序调用同一个 handle 的
dispatch/combine，就不会有竞争；vLLM 的 DP EP 本来就保证这一点（dummy batch 也会参与）。目标 MoE 和 DSpark draft MoE 使用不同的
handle，各自满足这个条件。

## 4. 风险

1. **FP4 dispatch kernel 是否编译进来了**：`EpDispatchIntraNodeKernel_fp4` 依赖 `MORI_HAS_OCP_FP`（gfx950 应该有）。
   vLLM 原生 w4a4 + MoRI 路径也依赖它，但我们之前没跑过这条路径。如果没有，第一次 dispatch 会因为找不到符号而报错，测试的 §0/§1 会暴露出来。
2. **运行时 hidden 与 config hidden 不一致**：fp4 dispatch 时运行时 hidden=2560，config 中 hidden=5120。launch.cpp:530 会用运行时值
   覆盖 `args.config.hiddenDim`，这与 vLLM 原生路径的用法相同，但没有在 GPU 上验证过。
3. **p2p 在 gfx950 上不一定更快**：PULL 需要跨卡读取 uncached 内存，PUSH 是跨卡写。MoRI 只给出了 gfx1250 的测量数据。
   测试会分别给出 comm-only 和整层两种计时。
4. **注册缓冲区的 shape 契约**：pybind 源码不可见，模块做了防御性处理，不满足条件时这一层回退 PUSH 并打日志
   `p2p: experts output not aliased (...)`。
5. **draft MoE**：DSpark 的 MoE（E128 top3）同样带 dsv4 标记，会一起切换（两个特性都是）。在 aiter 中 E128/2=64 个本地专家，
   heuristic 的逻辑相同。
6. **计数器只在 Python 执行时更新**：FULL 图重放不经过 Python，所以计数器只反映捕获和 eager 阶段。要确认路径是否生效，
   看各层的切换日志。
7. 每个 rank 在 dispatch 前多出一次量化 kernel（n 行），stock 是在 aiter 里对收到的行做量化，总工作量相当。

## 5. arm 需要设置的内容

在 k61（`arms/k61-k60-a4w4ep.sh`）的基础上新建 arm（不要修改现有 arm）：

```bash
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k61-k60-a4w4ep.sh
[[ " ${EXTRA_INSTR:-} " == *" d_mori_fp4 "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} d_mori_fp4"; export EXTRA_INSTR
D_ENV_X+=(VPD_D_MORI_FP4_DISPATCH=1)      # 特性 1（k61 已设置 VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1，这是前提）
# D_ENV_X+=(VPD_D_MORI_P2P=1)             # 特性 2，单独的 arm（一次只改一个变量）
```

- 必需：`EXTRA_INSTR` 包含 `d_mori_fp4`，同时 D 侧 env 设置 `VPD_D_MORI_FP4_DISPATCH=1` 和/或 `VPD_D_MORI_P2P=1`。
  特性 1 还要求 `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`（k61 已经设置）。
- 可选：`VPD_D_MORI_P2P_COPY=full`（p2p 层恢复 stock 的全量回写）；`VPD_D_MORI_FP4_LOG_N`（每类日志的条数，默认 4）。
- P 侧不设这些 env，模块在 P 侧什么也不做。
- 在 decode.log 中检查：`[d_mori_fp4] pid N: patched ...all2all_utils.maybe_make_prepare_finalize` 每个进程出现一次；
  `fp4 dispatch on (E 384 top6 H 5120 max_tokens 4096)`（以及 E128 的一行）；`patched ...AiterExperts.workspace_shapes`；
  第一次调用时出现 `fp4 dispatch: a1 (...) -> (n, 2560) torch.float4_e2m1fn_x2 ...`。p2p 对应的是
  `p2p (zero-copy) combine on ...` 和 `p2p combine buffer: registered combine input ... capacity 8192`。
  如果出现 `no fp4 dispatch (...)` 或 `no p2p combine: ...`，后面会写明原因。在 profile 中应该看到
  `EpDispatchIntraNodeKernel_fp4` 和 `EpCombineIntraNodeKernel_bf16_p2p`。

## 6. 测试 `scripts/d_mori_fp4_test.py`

```bash
cd /shared_nfs/liyingli/vllm-pd-dpsk/w
sbatch -x "$(paste -sd, exclude_nodes.txt)" --export=ALL,SCRIPT=scripts/d_mori_fp4_test.py,NPROC=2 \
    /shared_nfs/liyingli/vllm-pd-dpsk/w/scripts/run_gpu_script.sbatch
# 超时（docker 900 s）时：--export=ALL,SCRIPT=...,NPROC=2,SCRIPT_ENV="REF=0 UNEVEN=0"
```

- 测试环境是真实的 vLLM 状态：DP2 + EP + all2all `mori`（`MoriAll2AllManager`，mori shmem），使用真实的
  `maybe_make_prepare_finalize`（被模块 patch 过）、`AiterMxfp4Experts` 和 `FusedMoEKernel`。形状为 H 5120、E 384（每卡 192，
  线性放置，expert_mask 的构造方式与 FusedMoE 相同）、top-6、INTER 2304（EP 下专家保持全宽；1152 是 TP2 切分后的宽度），
  swiglu_limit 10，随机 MXFP4 权重按 SEPARATED 方式 shuffle。`MAXTOK=4096`，与 k61 相同，因此 cap、aiter 的 M bucket 和 kernel 选择都与引擎一致。
- 构建 4 个 kernel：stock / fp4 / p2p / fp4+p2p。
  §0 检查每个 kernel 拿到的 prepare/finalize 是否符合预期，experts 输出宽度是否为 5120。
  §1 检查 fp4 handle 收到的 fp4+scale 字节，是否等于对 stock handle 收到的 bf16 行做 `per_1x32_mx_quant_hip` 的结果。
  MoRI 的接收顺序取决于原子操作，所以按多重集合比较。
  §2 比较整层输出与 stock：期望逐位相同。stock 自己先跑两次，如果 stock 本身就不能逐位复现（atomic stage2），阈值放宽为
  `rel ≤ max(TOL=1e-3, 3×stock 噪声)`。同时检查路径计数器（fp4 prepare、p2p combine、bounded copy 的次数是否符合预期），
  并用全部 384 专家在单卡上跑一次 dense aiter 作为 sanity 参考（rel ≤ 0.05）。
  §3 计时：每 rank 256/512/1024 token，图模式下每个图包含 INNER=10 次调用，取两卡平均。分别给出 comm（prepare+finalize，
  跳过 experts）和 layer（完整 apply）的耗时，并输出相对 stock 的差值表。
- 最后一行打印 `RESULT PASS` 或 `RESULT FAIL`。

## 7. 没能在 GPU 上验证的内容

- fp4 MoRI dispatch kernel 是否存在、能否正确运行，以及 fp4 下运行时 hidden 覆盖是否正确（§4.1–4.2）。
- 逐位一致的结论依赖两点：aiter split 路径确实被选中（cap=8192），以及 aiter 的 kernel 选择不受输入 dtype 影响。我是读源码推出来的。
- `get_registered_combine_input_buffer` 返回的 shape；`_p2p` kernel 在 gfx950 portable body 下的性能；uncached 缓冲区的写入带宽。
- Triton bounded copy kernel（动态行数循环）的编译，以及它在图捕获下的行为。
- vLLM 的测试脚手架（`FusedMoEConfig(use_mxfp4_w4a4_dsv4=True)` 直接构造、`ParallelConfig(all2all_backend="mori")`
  加 external_launcher）是第一次这样组合使用。

更新（12-08 之后）：2 卡测试已通过；k62c 生产实测 MoRI 通信仍约 12 ms/步，其中 combine 仍是 BF16
（`EpCombineIntraNodeKernel_bf16_*`）。§8 针对的就是这一部分。

## 8. 特性 3：`VPD_D_MORI_COMBINE_QUANT`（12-09，量化 combine）

同样只写了代码，没有提交作业，也没有在 GPU 上跑过。

### 8.1 MoRI 怎么做量化 combine（看源码得出）

- **开关在 handle 配置上**：`EpDispatchCombineConfig.quant_type`（dispatch_combine.py:299，默认 `"none"`），取值见
  `_QUANT_TYPE_MAP`（:148-155）：`none`、`fp8_direct_cast`、`fp8_blockwise`、`fp4_blockwise`。构造时传给 C++
  （:453）。vLLM 的 `MoriAll2AllManager._make_all2all_kwargs`（all2all.py:1060-1076）不设这个字段，所以 vLLM 从来不量化 combine。
  （aiter 自带的 `dist/device_communicators/all2all.py:80-131` 有 `quant_type` 参数，但 vLLM 走的是自己的 manager。）
- **调用方式不变**：`combine(input_bf16, weights, indices)`，调用方**不传 scale**。量化完全在 combine kernel 内部：
  发送方把自己收到的那些行（expert 输出，bf16）量化后写进对端的 staging 槽位（PUSH），scale 跟在同一个槽位里
  （`destStagingPtr + hiddenBytes`，intranode.hpp:375-395）；接收方读 staging，按 fp32 反量化、累加，再转成 bf16
  （intranode.hpp:580-620，`WarpAccumFp8DequantFull`）。scale 的块数由环境变量 `MORI_FP8_COMBINE_SCALE_DIM` 决定
  （默认 56，dispatch_combine.cpp:46-49、127-130，**在 handle 构造时读一次**），块大小 = ceil(hidden/scale_dim)。
- **三种编码的实际行为**：
  - `fp8_direct_cast`：kernel `EpCombineIntraNodeKernel_bf16_nop2p_fp8cast`，每个元素直接 bf16→e4m3（gfx950 上是 OCP
    e4m3fn，最大 448，按 HIP 默认饱和），没有 scale。
  - `fp8_blockwise`：kernel `..._bf16_nop2p_fp8_blockwise`（top6/EP2 不满足 vec8 特化条件：要求 top8/9 且 EP>4，
    dispatch_combine.py:1662-1666）。**只有块内 amax > 448 时才缩放**（scale = amax/448），否则 scale=1，等同于直接 cast
    （device_primitives.hpp:1262-1268；fp4 注释里也写明 "FP8 only scales blocks whose max-abs exceeds the FP8 range"）。
    用 `dstScales[0]` 取负作为"该 token 有缩放"的标记。所以它和 direct cast 精度相同，差别只在不会饱和，代价是每行多
    scale_dim×4 B 和一次 amax 计算。
  - `fp4_blockwise`：每块都缩放（scale = amax/6，fp32），E2M1 打包，每行 hidden/2 B + scale。只在 gfx950 上可用
    （dispatch_combine.py:480-492 构造时检查架构），只支持 IntraNode。
- **与 p2p（零拷贝 PULL）不兼容**：blockwise 在 `use_external_inp_buf=0` 时直接抛异常（dispatch_combine.py:1595-1599，
  launch.cpp:560-564："P2P read path not yet implemented"）。direct cast 没有 `_p2p` 版本的 symbol（ep_intranode.hip:16-19
  只有 `bf16_nop2p_fp8cast`），`combine()` 在 `use_external_inp_buf=0` 时会启动普通的 `bf16_p2p`，**静默地不量化**。
  dispatch_combine.py:899-905 的注释说"量化的实例一律走 portable body"，这是针对 gfx125x 的 TDM body 而言；gfx950
  本来就只有 portable body，所以对我们没有影响，但量化 combine 只能走 PUSH。
- **与 FP4 dispatch 兼容**：dispatch 的 scale（e8m0，`scale_dim=hidden/32`）在 dispatch 缓冲区里，combine 的 scale 在
  combine staging 槽位里，两者互不相干。combine 的 hidden 用运行时 `input.size(1)`=5120（bf16 expert 输出），与 fp4
  dispatch 时运行时 hidden=2560 的覆盖互不影响（launch.cpp:530 每次调用都会重设）。handle 的 `quant_type` 对 dispatch 没有作用。

### 8.2 改动（`instr/d_mori_fp4.py`）

- `VPD_D_MORI_COMBINE_QUANT`：`fp8`（= `fp8_blockwise`）、`fp8_blockwise`、`fp8_direct_cast`（别名 `fp8_cast`）、
  `fp4`（= `fp4_blockwise`）；不设、`none`、`0` 表示关闭；无法识别的值打日志并关闭。只设这个变量时也会安装 import hook；
  不设时，前两个特性的行为与之前完全一样（`_make_fp4` 在 cq 为 None 时仍调用 `mgr.get_handle(args)`）。
- 判定条件（`cq_reject`）：MoRI EPv1；manager 不是 internode（IntraNode kernel）；`in_dtype` 为 bf16；mori 的配置里有
  `quant_type` 字段，且 `_QUANT_TYPE_MAP` 里有这个取值；fp4 还要求 gfx950（否则 MoRI 构造时会抛异常）。
- 建 handle：`_get_handle` = manager 自己的 `_make_all2all_kwargs(**args)`，加上 `quant_type`，再走 manager 的
  `handle_cache.get_or_create`。`quant_type` 是 cache key 的一部分，所以不会与 stock handle 混用。
  - fp4 dispatch 层：`_make_fp4` 直接用它。
  - bf16 dispatch 层：把一个代理 manager（`_MgrProxy`，只覆盖 `get_handle`）作为 `all2all_manager` 传给原版
    `maybe_make_prepare_finalize`，这样 `MoriPrepareAndFinalize` 仍由 stock 代码构造，只是 handle 换了。
  - 之后检查 `pf.mori_op.config.quant_type` 确实等于目标值，把对象换成本模块的子类（只为计数），并打日志
    `combine quant fp8_blockwise on (...)`；否则打 `no combine quant (...)`。
- blockwise 的块大小：如果用户没设 `MORI_FP8_COMBINE_SCALE_DIM`，构造这类 handle 前把它设为 hidden/128（hidden 5120 → 40，
  块 128）。MoRI 默认 56 是为 hidden 7168 定的；5120/56 → 块 92，最后一块只有 60 个元素，fp8 和 fp4 的量化都会落到慢路径
  （fp8 的 exact-fit 预取路径要求块 = 16×8=128，device_primitives.hpp:1236；fp4 的向量路径要求块 128 或 256，:2474-2490）。
  这个变量是进程级的，但只有 blockwise handle 会读它。
- p2p：量化层上 `_p2p_reject` 返回 "combine quant_type ... (MoRI's quantized combine is PUSH only; VPD_D_MORI_COMBINE_QUANT
  wins over VPD_D_MORI_P2P)"，这些层继续走 PUSH，也就没有 §3.3 的 bounded copy（stock 的全量回写会回来，约 20 µs/层）。
  选择"量化优先"的理由：量化把线上的字节数减半，而 p2p 只是省掉一次 staging 拷贝。两者哪个更好要靠 A/B 实测。
- experts 侧不需要任何改动：aiter 仍然输出 bf16，combine 拿到的仍是 bf16。

### 8.3 字节数

每个"收到的 token 行"（一个 rank 上该 token 的所有本地专家的加权和）在 combine 里搬一次：

| 编码 | 每行字节（hidden 5120） | 相对 bf16 |
|---|---|---|
| bf16（现在） | 10240 | — |
| fp8_direct_cast | 5120 | −50% |
| fp8_blockwise（scale_dim 40） | 5120 + 40×4 = 5280 | −48% |
| fp8_blockwise（MoRI 默认 56） | 5344 | −48% |
| fp4_blockwise（scale_dim 40） | 2560 + 160 = 2720 | −73% |

EP2、top-6、384 个专家随机路由时，一个 token 的 6 个专家全在同一个 rank 上的概率约 3%，所以平均每个 token 约有 0.97 行
要跨 XGMI。按 token 计，跨卡字节约从 9.9 KB 降到 5.1 KB（fp8）或 2.6 KB（fp4）；接收方从 staging 读取的字节也同比例减少。

预期耗时：k61 的 combine（PUSH bf16）是 8.1 ms/步。如果 combine 受带宽限制，fp8 最多能省约一半，也就是 3–4 ms/步，但还要
扣掉量化开销（amax + 转换，portable body）。MoRI 只有 gfx1250 的数据，且那里的 bf16 走 TDM body，fp8 走 portable body，
所以不能拿来比较（"blockwise 367.6 µs，bf16 169.2 µs"，intranode_entry.hpp:72-76）；MoRI 自己在 EP4 hidden 7168 下测到
量化 pass 本身就有几百 µs（device_primitives.hpp:1240-1250）。gfx950 上 fp8 combine 是否比 bf16 快，只能靠测试 §3 的 comm
计时回答；建议 `CQ=fp8` 和 `CQ=fp8_direct_cast` 各跑一次（direct cast 没有 amax 计算）。

### 8.4 数值

combine 的输入是每个 rank 的部分和（aiter stage2 已经乘了 topk 权重，并在本 rank 内求和），EP2 下每个 token 最多 2 个部分和，
接收方用 fp32 累加后转 bf16。量化误差来自每个部分和量化一次。用纯 Python 精确模拟 e4m3/E2M1 的 RNE 舍入
（高斯数据，两个部分和，hidden 5120，相对 bf16 combine 的 rel L2）：

| 数据 rms σ | direct cast | MoRI fp8_blockwise | MXFP8 1×32（MegaMoE 的 `fp8_blockwise_1x32`） | MoRI fp4_blockwise（块 128） |
|---|---|---|---|---|
| 1 | 2.7% | 2.7% | 2.7% | 10.8% |
| 0.1 | 2.7% | 2.7% | 2.6% | 10.9% |
| 0.03 | 2.9% | 2.9% | 2.7% | 10.9% |
| 0.01 | 5.6% | 5.6% | 2.7% | 10.9% |
| 0.003 | 18.8% | 18.8% | 2.7% | 10.9% |
| 有 > 448 的离群通道 | 离群通道被饱和到 448（相对误差 44–94%） | 非离群通道 2.7%，离群通道正确 | 2.6% | 含离群值的块 ~33% |

结论：

- e4m3 只有 3 位尾数，正规数范围内的误差是 2.7%，与 bf16（8 位尾数，约 0.17%）相差约 16 倍。这在 fp8 量化里属于常规水平，
  但它会作用在**每一层** MoE 输出上，然后加到残差里。
- MoRI 的两种 fp8 都**不会往上放大**，所以 |x| < 2^-6 ≈ 0.0156 的值落在 e4m3 的次正规区，精度迅速下降。MoE 输出的实际幅度
  决定了这一点：rms ≥ 0.03 基本没问题，rms 0.01 时误差翻倍。真实幅度需要在模型上测（测试 §2 会打印 stock 输出的 rms 和
  |x|<2^-6 的比例，但那是随机权重，只能作参考）。
- direct cast 会把 > 448 的值饱和。LLM 里"massive activation"恰恰出自少数层的 MLP/MoE 输出，所以 `fp8` 默认映射到
  `fp8_blockwise`（多 160 B/行，换来不饱和）。
- fp4 约 11%，有离群值的块会被整块压扁。它的误差量级和 dispatch 时 MXFP4 激活量化相当，但 dispatch 的量化本来就存在
  （stock 也是在 aiter 里做的），combine 的 fp4 则是新增的误差。在没有精度评测（gsm8k 等）之前，fp4 只能算实验选项。
- **AMD 自己的做法**：aiter MegaMoE 的 small-M（decode，MTPR ≤ 512）配置固定用 `p2p_quant="none"`，也就是 **bf16 combine**
  （mega_moe_fused_gemm.py:212-220）；只有 large-M（MTPR 8192）配置用 `fp8_blockwise_1x32`（:209）。后者是真正的 MXFP8：
  每 32 个元素一个 e8m0 scale = 2^ceil(log2(amax/448))（mega_moe_stage2.py:36-49），而且是从 GEMM2 的 fp32 CShuffle 结果
  量化（不是从 bf16），所以没有次正规的问题。#5383 的 D 侧是 DEP8 MegaMoE，MNBT 1024，属于 small-M，即 **bf16 combine**。
  aiter FlyDSL dispatch/combine 只支持 `none` 和 `fp8_direct_cast`（flydsl_dispatch_combine_intranode_op.py:39）。
  所以：在 decode 上量化 combine，AMD 的配方里没有先例；我们做的是一个需要靠精度评测来证明的实验。

### 8.5 测试（`scripts/d_mori_fp4_test.py` 扩展）

- 新增环境变量 `CQ`（默认 `fp8`；`fp8_direct_cast`、`fp4`；`none` 表示不加新模式）。新增模式：`cq`（bf16 dispatch + 量化
  combine）、`fp4+cq`、`fp4+p2p+cq`。§0 检查每个 kernel 的 handle `quant_type`、`_vpd_cq`，并检查 `fp4+p2p+cq` 的 p2p
  **被拒绝**。
- **§1b（新增，所有模式）只测 combine，并与精确模型比较**：每个收到的行填入一个由 (topk ids, weights, 接收 rank) 决定的合成
  部分和（bf16，rms = SIGMA，取 1、0.1、0.01；另有一个 case 把 8 个通道加 1000，让块 amax 超过 448）。源 rank 上按
  "该 token 的专家分布在哪些 rank"算出期望输出 = bf16(Σ Q(部分和))，其中 Q 是对 MoRI 量化器的精确模拟（direct cast：
  clamp 448 + e4m3fn RNE；blockwise：按块，仅 amax>448 时缩放；fp4：x·6/amax 的 E2M1 RNE 再乘 amax/6）。
  - 与模型比较（检查布局和 scale，不能放宽）：bf16/fp8 要求 rel ≤ 1e-3（只允许 fma/除法差 1 ulp 带来的差异），fp4 要求
    ≤ `EMU_TOL_FP4`=2e-2（E2M1 ties）。stock/p2p/fp4 的 bf16 combine 应当逐位一致。
  - **有损阈值**（与精确 bf16 combine 比较）：SIGMA ≥ 0.1 且无离群值时，fp8 要求 rel ≤ `CQ_BAR`=0.035（模型预测 0.027），
    fp4 要求 ≤ 0.13（预测 0.109）。SIGMA 0.01（次正规区，fp8 预测约 0.056）和离群值 case（direct cast 会饱和）只打印，
    不判失败；打印内容同时给出模型预测值，便于对照。
- §2 整层：cq 模式与 stock 比较，要求 rel ≤ `CQ_LAYER_BAR`（fp8 0.05，fp4 0.15）且有限；路径计数器要求 cq combine 次数 = 2、
  p2p 次数 = 0。同时打印 stock 输出的 rms 和 |x|<2^-6 的比例。随机权重下的幅度未必像真实模型，如果这里因为幅度太小而
  失败，要结合 §1b 的 SIGMA 0.01 结果判断，而不是直接放宽阈值。
- §3 计时包含全部 7 个模式（comm-only 中非 p2p 模式的 fused 缓冲区填 0.1×randn，不再是全 0，以免全 0 让量化走捷径）。

```bash
sbatch -x "$(paste -sd, exclude_nodes.txt)" --export=ALL,SCRIPT=scripts/d_mori_fp4_test.py,NPROC=2 \
    /shared_nfs/liyingli/vllm-pd-dpsk/w/scripts/run_gpu_script.sbatch                      # CQ=fp8
# 另两次：SCRIPT_ENV="CQ=fp8_direct_cast"、SCRIPT_ENV="CQ=fp4"；超时时加 "REF=0 UNEVEN=0 SIGMAS=0.1"
```

### 8.6 arm

在 k62c 的基础上新建 arm（不要修改现有 arm）：`D_ENV_X+=(VPD_D_MORI_COMBINE_QUANT=fp8)`，`EXTRA_INSTR` 里要有 `d_mori_fp4`。
如果 k62c 设了 `VPD_D_MORI_P2P=1`，这些层上的 p2p 会被拒绝。严格按"一次只改一个变量"的话，应该和"去掉 p2p 的 k62c"比较，
或者明确接受"量化替代 p2p"作为这一个变量。decode.log 中应出现：
`combine quant fp8_blockwise on (E 384 top6 H 5120 ...)`、`MORI_FP8_COMBINE_SCALE_DIM=40 (hidden 5120 / 128)`；开了 p2p 时还有
`no p2p combine: combine quant_type fp8_blockwise (...)`。profile 中应看到 `EpCombineIntraNodeKernel_bf16_nop2p_fp8_blockwise`
（direct cast 时是 `..._nop2p_fp8cast`）。**上线前必须跑精度评测**（至少 gsm8k，与 k62c 对比），不能只看吞吐。

### 8.7 风险与需要 GPU 验证的内容

1. 精度（§8.4）：真实 MoE 输出幅度未知；fp8 是否影响 DSV4.1 的任务精度，只能靠评测回答。
2. 速度：gfx950 portable body 上 fp8 combine 是否更快没有数据（量化 pass 可能吃掉带宽收益）；而且会失去 p2p 和 bounded copy。
3. `MORI_FP8_COMBINE_SCALE_DIM=40` 下 hidden 5120 是否真的走 exact-fit 路径，以及 scale_dim≠56 时整条路径的正确性
   （MoRI 的测试主要覆盖 7168/56）；§1b 与模型的比较会暴露布局错误。
4. direct cast 对 > 448 的值是饱和还是产生 NaN/Inf，取决于 HIP 的 `__default_saturation`；§1b 的离群值 case 会给出答案
   （NaN 会导致"与模型比较"失败）。
5. fp4 combine 的 kernel 是否编译进了镜像（`MORI_FP8_ANY` 包着，ep_intranode.hip:42-56），E2M1 硬件舍入是否为 RNE。
6. `quant_type` 改变了 handle cache key，所以每种 (dispatch, combine) 组合各自分配一套对称内存；draft MoE 也一样
   （它同样是 MoRI EPv1 层，会一起切换）。`MORI_SHMEM_HEAP_SIZE` 需要容纳这些 handle。
7. 代理 manager（`_MgrProxy`）依赖 `maybe_make_prepare_finalize` 只通过 `rank`/`world_size`/`get_handle` 使用 manager；
   如果镜像换了 vLLM 版本，需要重新确认（日志里 `quant_type` 与预期不符时模块会打 `no combine quant ... built ... with
   quant_type ...`）。
