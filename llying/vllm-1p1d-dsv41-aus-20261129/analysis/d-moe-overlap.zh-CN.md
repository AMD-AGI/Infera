# D 端 MoE 通信与 expert 计算重叠（CUDA graph 内）可行性与实测（DeepSeek-V4.1-Flash 1P1D，MI355X，2026-11-30）

## 0. 结论

- **没有实现 `instr/d_moe_overlap.py`，也没有写 arm c12。** 按要求先做了微基准，没有哪个方案在整个 1,500–2,000 token/rank
  区间都达到 43 层 step 净省 ≥ 3 ms：
  - 基于 RCCL 的方案最好只省 1.3–2.9 ms：GEMM2 按输出列切 2 段，配合 "kick" 发射顺序。
  - 最好的方案是改用 copy engine（SDMA）传输，再加 GEMM2 列切分。它在 1,500 token 只省 2.0–2.5 ms，1,728 token 省 3.0–3.8 ms，2,000 token 省 3.3–4.3 ms。
    这是在微基准里，暴露通信 15–19 ms/step。引擎里 decode RCCL 只有约 9.4 ms，实际收益大概率更小。
    另外它需要一套新的跨进程 IPC + SDMA + 设备端 flag 传输，风险不小（见第 5 节）。
- 朴素按 token 切段（K=2）每 step **慢 26 ms**。按 expert 切半（expert_mask）**慢 21 ms**。原因和预判一致：
  每段都要把全部 expert 权重重读一遍，而 decode MoE 受权重带宽限制。experts 单独计时：K=2 token 切段 63.3 ms，不切 32.2 ms。
- 按"输出列"切 GEMM2（w2 按 hidden 维切成 K 份，每份只读 1/K 的 w2）是唯一不增加权重流量的切法：E_col2 31.5 ms，E_col4 32.5 ms，
  不切 32.2 ms。但 RCCL 的 send/recv kernel 要占 CU。它和 GEMM2 同时就绪时抢不到 CU，要等 GEMM2 排空才开始跑，
  所以默认顺序下没有收益（+0.2 ms）。只有让 RCCL kernel 先发射（kick）才能省 1.5–2.5 ms。
  每段 RCCL 还有约 30 µs 固定开销，这部分吃掉了切段带来的重叠收益。
- copy engine 能真正与 GEMM 并行：每层 7.9 MB 的 peer copy 跑到 54 GB/s（RCCL 约 44 GB/s），95% 被 experts 掩盖
  （43 层只让 experts 慢 0.33 ms）。改成 blit kernel（`HSA_ENABLE_SDMA=0`）后反而慢 17 ms。
  如果以后要做 D 端 MoE 通信重叠，路线是"SDMA 传输 + GEMM2 列切分 K=2"（第 5 节）。
- 附带观察（d）：微基准里 shared expert（bf16 替身，aux 高优先级流）**没有被藏住**。有通信时多 5.9 ms/step，
  无通信时多 3.25 ms，说明它和 RCCL AG 互相拖慢。真实的 shared expert 是 FP8 FlyDSL GEMM，需要在引擎 profile 里确认。

## 1. 每层时间分解（n=1500/rank，真实 a8w4 kernel，rank 0 eager trace）

| 阶段 | 时间 |
|---|---|
| MXFP8 量化 + RCCL AG（d_fp8_dispatch，7.9 MB） | 7 + 168 µs |
| moe sorting + scale sort | ~25 µs |
| GEMM1 `mfma_moe1_..._t64x128x256`（读 w13，2/3 的权重） | 511 µs |
| GEMM2 `gemm2_a4w4_port_..._bn256_bk128_atomic`（读 w2，1/3） | 263–274 µs |
| FP8 combine：quant + RCCL send/recv（7.9 MB）+ dequant_add | 8 + 179 + 7 µs |

两次 RCCL 都受单条 xGMI 链路带宽限制（每个方向 ~45–55 GB/s）。依赖关系是：AG → GEMM1 → GEMM2 → combine → 下一层
attention。GEMM1 需要全部 token（任何 token 都可能路由到任何 expert），所以 AG 只能和不依赖 gathered 激活的工作重叠，
也就是 router 和 shared expert（已经在 aux 流）。combine 只能和不被它依赖、也不依赖它的工作重叠，同层里只有
shared expert，以及"还没算完的那部分 GEMM2"。

## 2. 各选项分析

- **(a) 跨层重叠下一层的 dispatch AG**：不可能。下一层 AG 的输入是本层 combine 之后的 residual，再经过 attention 和 norm。
  这条依赖链上没有可以提前的部分。
- **(b) 按 expert 切半**：每个 expert 的权重仍只读一次，但每一半的部分和都覆盖全部 token 行，每次 combine 都要搬完整的 n 行。
  combine_A 可以藏在 E_B 下面，但 combine_B 照样完全暴露，总通信字节还翻倍。dispatch 端完全不受益（两半都需要全部 token）。
  实测还更糟：aiter 的 EP 路径（`expert_mask`，192 个本地 expert）kernel 更慢。E_half 52.2 ms，不切 32.2 ms；整层 +21 ms。
- **(c) 本层 combine 与下一层 shared expert / attention 重叠**：下一层的输入 h = residual + moe_out + shared_out，
  RMSNorm 需要完整的行，所以 attention 和 shared expert 都依赖 combine。顺序重排也没有可用的空隙。
- **(d) 只靠 shared expert 重叠（现状）**：微基准里暴露通信（base − nocomm）为 1,500 token 15.4 ms、1,728 token 16.0 ms、
  2,000 token 19.1 ms。shared expert 不仅没把 AG 藏住，反而多出 5.9 ms（无通信时 3.25 ms）。
- **token 切段（p_moe_chunk2 的 decode 版）**：K=2 时 GEMM 权重流量翻倍，整层 +26 ms。见第 3 节。
- **GEMM2 输出列切分（新）**：把 w2 `[E, H, I/2]` 按 H 切成 K 份。GEMM2 第 k 份算完后，立即在 comm 流上对这份列块做
  FP8 combine（quant → 交换 → dequant_add 写入 out 的对应列），同时主流计算第 k+1 份。暴露的只有最后一份的 combine
  （约 1/K，再加固定开销）。数值上：FP8 combine 按每行 128 列一组，切分点 2560/1280 和组边界对齐。GEMM2 每列的 K 维规约与切分无关，
  只有 top-k 的 atomic 累加顺序会变（和原本的 run-to-run 噪声同一来源）。

## 3. 微基准（graph，43 层，ms/step，两 rank 取较慢者，两轮取最小）

脚本：`w/scripts/d_moe_overlap_bench.py`（`d_moe_overlap.sh` 启动，GPU 6/7，镜像 9c1d45c2，日志 `w/logs/dmo/`）。
它用真实 vLLM DP2 状态（AgRsAll2AllManager + PyNccl），加载 d_fp8_dispatch 与 fp8_combine_g 补丁，
experts 是真实的 aiter FlyDSL a8w4 kernel：384×5120×1152、topk 6、随机 MXFP4 权重，按 vLLM 的方式 shuffle。
shared expert 用 bf16 替身，放在高优先级 aux 流。每层之后有一个 residual/norm 替身。

**experts 单独计时（无通信，2n 个 gathered token，n=1500）**：E_full 32.22，E_tok2（两次 n）63.33，E_half（expert_mask 两半）52.16，
E_col2 31.47，E_col4 32.54。列切分不增加权重流量；K=4 时多 4 次 launch 和 4 次 B 矩阵 tile 启动开销，慢约 1%。

**所有方案（n=1500，`full-1500.log`）**：

| base | nocomm | tok2 | exph | col2 | col4 | col2k | col4k |
|---|---|---|---|---|---|---|---|
| 58.47 | 43.20 | 84.44 (+25.98) | 79.59 (+21.13) | 58.66 (+0.20) | 59.17 (+0.70) | 56.29 (−2.17) | 56.37 (−2.09) |

- colK：combine 第 k 份放在高优先级 comm 流上，事件依赖 GEMM2 第 k 份。
- colKk（kick）：主流在第 k 份的 quant 之后（即 RCCL kernel 已经排在 comm 队列最前）才发射 GEMM2 第 k+1 份。
  不加 kick 时，trace 里 combine 第 1 份的 RCCL kernel 用了 261 µs，比整段 179 µs 还长，而且结束于 GEMM2 第 2 份完成之后
  123 µs：它与 GEMM2 同时就绪，抢不到 CU，等 GEMM2 排空才跑。加 kick 后 K=4 的问题是：第 k 份的 quant 排在
  comm 流上第 k−1 份 RCCL 后面，主流也被拖住，所以 K=4 不比 K=2 好。
- RCCL 固定开销：半段（3.96 MB）combine 105 µs，整段 179 µs；K=4 时四段分别为 131/71/74/65 µs，合计 341 µs。
- `PACK=1`（fp8 与 scale 合成一个 buffer，send/recv 各 1 次）：不切分时 1,500 token −0.4 ms，2,000 token +0.55 ms，结论不确定，没有采用。

**最终对比（`fin-*.log`；sdmaD2 = SDMA dispatch + SDMA combine + 列切分 K=2）**：

| 执行器 / shexp | n | base | nocomm（暴露通信） | col2k | sdma2 | sdmaD2 |
|---|---|---|---|---|---|---|
| 默认，shexp 1 | 1500 | 56.94 | 41.55 (15.39) | −1.51 | −2.03 | −2.45 |
| 默认，shexp 1 | 1728 | 61.44 | 45.49 (15.96) | −2.01 | −2.98 | −3.31 |
| 默认，shexp 1 | 2000 | 71.70 | 52.57 (19.13) | −2.47 | −3.34 | −4.19 |
| CLASSIC，shexp 1 | 1500 | 55.26 | 42.93 (12.33) | −1.36 | −2.28 | −2.01 |
| CLASSIC，shexp 1 | 1728 | 58.27 | 45.68 (12.59) | −1.27 | −2.91 | −3.80 |
| CLASSIC，shexp 1 | 2000 | 68.72 | 52.48 (16.25) | −3.37 | −4.30 | −3.25 |
| 默认，shexp 0 | 1500 | 51.06 | 38.30 (12.76) | −1.66 | −2.34 | −2.52 |
| 默认，shexp 0 | 2000 | 66.46 | 49.50 (16.96) | −3.08 | −3.76 | −4.31 |

（CLASSIC 即 `DEBUG_HIP_GRAPH_CLASSIC_PATH=1`。同一配置两次运行之间 base 相差约 0.3–1.5 ms，例如 n=2000 时为 70.3 / 71.9。
其它运行 `sd-*.log`、`sdD.log` 结果一致：sdma2 在 1,500 token −1.8~−2.4，2,000 token −3.1~−4.5。）
sdma4 不比 sdma2 好（多两次 GEMM2 launch，多两次 SDMA/flag 往返）。

**copy engine 与 experts 的重叠（`w/scripts/d_moe_sdma_test.py`，`sdma-*.log`）**：两 rank 各在一个 graph 里跑
43 层 experts，同时在侧流上用 hipMemcpyAsync 把每层 7.92 MB 拷进对端 IPC buffer。copy 单独 6.26 ms（54.4 GB/s），
与 experts 并行时总时间 32.55 ms，experts 单独 32.22 ms，95% 被掩盖。`HSA_ENABLE_SDMA=0`（blit kernel）时并行反而慢 17.45 ms，
和 RCCL kernel 被 GEMM 挤住是同一个现象。

## 4. 正确性（原型）

- 列切分 vs 不切：M=3000 时相对差 1.8e-3（K=2）/ 2.4e-3（K=4），不切的 run-to-run 噪声为 0.9e-3（GEMM2 atomic 累加）。
  一层 MoE 的 rel diff vs base 为 3.5e-3~4.8e-3，base 自身噪声约 2.3e-3。
- 从已 shuffle 的 w2 / w2_scale 按列切出的 tensor，与先切再 shuffle 的结果逐字节相等。scale 的 guinterleave 布局是
  `[E, N/32, ...]`，N 在 expert 内最外层，所以可以原地重排成 `[K, E, H/K, I/2]`，不增加显存。
- SDMA combine 与"同一份 GEMM2 输出走 RCCL 交换"逐 bit 相等：eager 通过，graph 重放 50–100 次全部相等，spin 超时为 0。
  SDMA all-gather 与 RCCL MXFP8 dispatch 的 fp8、e8m0、ids、weights 逐 bit 相等。（没有实现补丁，所以没做 ≥1000 次重放和显存增长测试。）

## 5. 为什么不实现，以及以后要做该怎么做

**不实现的理由**：
1. 1,500 token 时最好只省 2.0–2.5 ms，低于 3 ms 门槛；只有 ≥1,728 token 才稳定 ≥3 ms。FULL graph 最大 288×6=1,728 token/rank，
   大多数 graph step 落在门槛以下。
2. 微基准暴露通信 15–19 ms，引擎里 decode RCCL 只有约 9.4 ms/step。收益随通信量缩放，引擎里预计只有 1.5–2.5 ms。
3. 唯一接近门槛的方案需要一套新传输，而不是对现有 patch 做小改：
   - DP 引擎进程之间交换 IPC 句柄，并按 dp_metadata 管理静态 buffer；
   - 每层原地重排 w2 / w2_scale；
   - 依赖 aiter 私有钩子 `_stage2_override`；
   - 使用 sys-scope acquire 的 spin kernel 和 `.cv` load；
   - 小拷贝在 ROCm 上会变成 blit kernel。
   这些都要单独验证 eager 混合步和 graph 两条路径，风险和工作量都和收益不相称。

**如果以后要做（设计要点，原型代码在 `d_moe_overlap_bench.py` 的 `L_sdma` / `L_sdmaD` / `stage2_override`）**：
- 挂点：`FusedMoEKernelModularImpl.apply`（同 p_moe_chunk2），用 `afm.fused_moe_2stages` 包装注入 `_stage2_override`。
  override 里按列块逐份调用 `metadata.stage2`，并且**必须显式传 `model_dim=H/K`**：`metadata.stage2` 是
  `functools.partial(_flydsl_v2_stage2_wrapper, model_dim=5120, ...)`，不改会按 5120 列写进 2560 列的 buffer，
  导致 HSA_STATUS_ERROR_MEMORY_FAULT。FlyDSL v2 GEMM2 的 N 是运行时参数（编译桶 HIDDEN_MAX=8192），所以 2560/1280 列可用。
  aiter 里还有 `compile_gemm2_a4w4_port(_output_n_range=...)`，可以直接算 N 的子区间而不重排权重，但只开放给 comm_fused 内部的 `_composition` 使用。
- 传输：每 rank 一个静态 IPC 接收区 + flag 槽。第 k 份 GEMM2 之后，主流做 quant（5 µs，留在主流，避免 comm 流上的
  kernel 被饿住）→ 侧流 `hipMemcpyAsync` 数据到对端（SDMA）→ 再拷 epoch 到对端 flag。接收方用一个 workgroup spin
  （`tl.atomic_add(flag, 0, sem="acquire", scope="sys")`），再用 `.cv` load 做 dequant_add。两 rank 每层各自 +1 epoch，
  不需要 host 同步。graph capture 下 hipMemcpyAsync 会成为 memcpy 节点（已验证）。
- 已踩的坑：
  - 4 B 到 64 KB 的 flag 拷贝会走 `__amd_rocclr_copyBuffer` blit kernel，同样会被 GEMM 挤住；`ROC_P2P_SDMA_SIZE=0` 不能强制走 SDMA。
    应改为把 flag 和数据合并成一个足够大的 SDMA 拷贝，或直接用 SDMA 写 flag 的接口。
  - 普通 volatile load 读不到对端 SDMA 写入的 flag（spin 立即超时），必须用 sys-scope acquire。
- buffer 复用不需要双缓冲：对端写本 rank 的接收区，一定发生在对端等到本 rank 上一层的 flag 之后，而那时本 rank 已经消费完。

**其它未采用的方向**：
- aiter 自带 `comm_fused_moe`（gfx950 a8w4 的 GEMM2 + reduce-scatter 单 kernel 生产者/消费者，mode "rs" 正好对应我们的 combine 语义）。
  但镜像里的 tuned 表没有 5120×1152×384×6 的 `comm_fused_configs`（所有行都是 0），还需要 mori cco communicator 和 symmetric memory。
  这是长期最合适的路线（它在 kernel 内部按 N tile 完成度触发通信），需要先为本 shape 调参。
- 把 RCCL 通道限制在少量 CU 上（`NCCL_MAX_NCHANNELS`），或用 CU mask 给 comm 预留 CU：prefill 实验已经显示通信本身会变慢；
  镜像的队列拦截层也会丢弃 CU mask。

## 6. 文件

- `w/scripts/d_moe_overlap_bench.py`：全部方案的 graph 微基准，带正确性检查；可选 `EAGER=1`、`PROFILE=<dir>`、
  `PACK`、`KICK_DELAY`、`FLAG_BYTES`、`VERIFY_REPLAYS`。
- `w/scripts/d_moe_overlap.sh`：容器启动器（lyl-dmo-*，`GPUS`、`NPROC`、`SCRIPT`）。
- `w/scripts/d_moe_colsplit_dbg.py`：单卡 GEMM2 列切分正确性检查。
- `w/scripts/d_moe_sdma_test.py`：copy engine 与 experts 的重叠测试。
- 日志：`w/logs/dmo/`（`full-1500.log`、`fin-*.log`、`sd*.log`、`k-*.log`、`sdma-*.log`；trace 在 `trace*/`）。
