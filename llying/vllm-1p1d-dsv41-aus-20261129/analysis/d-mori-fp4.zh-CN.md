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

两个开关互相独立，可以只开其中一个，也可以都开。都不设时模块不做任何事（不安装 import hook）。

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
