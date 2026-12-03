# k26：P MoE 分段流水 v3（`p_moe_chunk3`）——共享专家进空等窗口 + 不等长分段（2026-12-03）

动机见 `p-step-breakdown.zh-CN.md` 的 #1、#3：
- 每个满 token MoE 层，主队列头部空等约 1.0 ms，尾部约 0.65 ms；20 层合计约 34 ms/步。
- 头部里约 0.44 ms 是共享专家：它在 aux 流上，和 `p_moe_chunk2` 的 comm 流落在同一个硬件队列，排在 AG1 前面。

`p_moe_chunk2` 正在被作业使用，所以新写一个模块，不改它。

## 文件

| 文件 | 作用 |
|---|---|
| `w/instr/p_moe_chunk3.py` + `.pth` | 模块本身 |
| `w/scripts/moe_chunk3_test.py` + `.sh` | 2 卡 DP2 单测 |
| `w/arms/k26-k23-pmoechunk3.sh` | arm |

## 设计

整体 = `p_moe_chunk2` 的行为，加两个开关，每个开关都可以单独测：
- K 段 prepare 都在高优先级 comm 流上；
- 每段 experts 在主流上；
- finalize 的集合通信在 comm 流上；
- 每段输出用新 buffer，跨流张量都留到调用末尾的 join 之后再释放。

总开关 `VPD_P_MOE_CHUNK3=1`，不设就什么都不做（只给 P leg 设）。

和 `p_moe_chunk2` 共用这些 env：`VPD_P_MOE_CHUNKS`（这里默认 3）、`_MIN_TOKENS`、`_COMM_PRIO`、`_BIND_COMM`、`_LOG_EVERY`、`_LOG_FIRST`。

### 开关 1：`VPD_P_MOE_SHEXP_WINDOW=1`，共享专家放进头 / 尾空等窗口，跑在主流上

**登记。** 给 `SharedExperts.maybe_forward_async` 打补丁（快照 `shared_experts.py:142-161`，由 `moe_runner.py:979-983` 调用）。本次调用会走分段时，它只登记 `(layer, input)` 并返回 True。"会走分段"用 forward context 里的 DP 各 rank token 数判断，条件和 `_plan` 一样：
- 总 token ≥ MIN；
- 不在 graph capture 中；
- DBO 关闭；
- 层类可拆。

**分段 apply 在主流上分两步跑共享专家：**
- **阶段 1**：MLP 的 forward 跑到 down_proj 之前。对 DeepseekV4MLP 来说，就是 [mxfp8 quant +] gate_up GEMM + SiLU-and-mul [+ down 的 MXFP8 输入 quant]。时机是第 1 段 prepare（AG1）刚发到 comm 流之后，所以和 AG1 同时跑。
- **阶段 2**：down_proj。时机是最后一段 finalize 发出之后，所以和 RS3 同时跑。
- 最后把结果写进 `SharedExperts._output[idx]`，并在主流上 record `_output_ready_event[idx]`。runner 的 `wait()` / `.output` 不用改，共享输出仍在原来的位置相加。

**拆法不复制 MLP 的代码。**
- 阶段 1：临时把 `down_proj.forward` 换成捕获函数（实例属性），然后调用 layer 本身，拿到 down_proj 的参数。
- 阶段 2：用捕获到的参数调用 down_proj。
- kernel 相同、输入相同、MLP 内的流顺序相同，所以输出**逐位一致**。
- 只对白名单类启用：`DeepseekV4MLP`，或带 `_vpd_shexp_split=True` 的模块。如果捕获到的不是"恰好一次 down_proj 调用、并直接 return"，就抛错。

**兜底（不会卡住，也不会丢输出）：**
- 已登记，但 apply 判定不分段：按原样在 aux 流上启动共享专家，然后走不分段路径。计数器 `aux`。
- 遇到静态原因（prepare_finalize 类型、all2all、world、LoRA/SP），整个进程关掉延后机制。
- 已登记，但 apply 从没消费：`wait()` 里按原样启动并等待。计数器 `late`。

### 开关 2：`VPD_P_MOE_CHUNK_SPLIT=27,46,27`，不等长分段

- 按两个 rank 合计 token 的百分比切，K 项，和为 100，项数必须等于 `VPD_P_MOE_CHUNKS`，否则忽略并打日志。
- 首、尾段变小，头部的 AG1 和尾部的 RS3 就变短；中段的 AG/RS 藏在 experts 下面。

**分桶约束。** aiter 按 `get_padded_M(M)` 查调表行，M 是这一段 gather 后的行数（两个 rank 之和）：
- M < 32768 时取下一个 2 的幂；
- 32768–131071 归到 32768 档。

`dsv41_fp4_tuned_fmoe.csv` 中对应 5120 / 1152 / 384 / top6 的行：

| 桶 | block_m | 说明 |
|---|---|---|
| 8192 | 64 | 每 token 约贵 10% |
| 16384 | 128 | xcd4 |
| 32768 | 128 | xcd2 |

核对依据：`gemm2-variants.zh-CN.md`，以及 aiter 0.1.28.post1 源码（`bench_agentx/vllm-trackA-20261118/src/aiter`）。镜像里是 0.1.29，单测会在镜像内直接读它的 csv 和 `get_padded_M` 再核对一遍。

**每次调用的处理：**
1. 把目标段长夹到"等分时该段所在桶"的范围内，两端各留 R 行余量（R = rank 数，用来吸收逐 rank 向下取整）。
2. 夹出来的差额平均摊给还有余量的段。
3. 由累计段长推出每个 rank 的边界：rank r 的边界为 n_r·C_k // total。
4. 最后用 aiter 自己的 `get_padded_M` 再验一遍（aiter 导入失败时用本地副本）。任何一段换了桶，就退回等分，并计数。

所有 rank 用同一份 dp_metadata 推边界，所以集合通信一定匹配。

**结果（CPU 上验证过，20 万组随机尺寸，不变量都成立）：**

| 每 rank token | 结果 |
|---|---|
| 16384 + 16384 | 8846 / 15074 / 8848，全在 16384 桶（等分是约 10923），用的是原样 split |
| 16384 + 12000 | 夹成 8194 / 11994 / 8196 |
| 5000 + 5000 | 夹成 2952 / 4094 / 2954（4096 桶） |

16k 满步下合法区间：首、尾段 ≥ 25.01%，中段 ≤ 49.99%。27/46/27 留了约 2% 余量，**默认值不用改**。

**日志：**
- 每个进程一行 `[p_moe_chunk3] patched ...FusedMoEKernelModularImpl.apply in pid N (K=3, split 27,46,27, shexp window SharedExperts.maybe_forward_async/wait, ...)`。
- 前 3 次分段调用各打一行：段大小、各段 padded_M、split 方式、shexp window。
- 每 `VPD_P_MOE_CHUNK_LOG_EVERY` 次打一行计数：
  - 分段次数，按 split / clamped / equal:* 分开；
  - 不分段次数及原因；
  - shexp 的 window / aux-fallback / late 次数；
  - 显存。

**拒绝共存。** 进程里已有 `p_moe_chunk2`（或 v1）处于启用状态时，导入时和打补丁时都会检查，打一行日志后保持关闭，由 `p_moe_chunk2` 照常工作。

## 单测检查什么

`scripts/moe_chunk3_test.py`，2 卡 torchrun，DP2。

用的是 vLLM 的真实组件：
- AgRs 通信路径；
- `MoEPrepareAndFinalizeNaiveDPEPModular` + `FusedMoEKernelModularImpl`；
- runner 的 `SharedExperts` 对象（aux 流由 `aux_prio` 设为高优先级，阈值 65536，和 P 一致）；
- `p_fp4_dispatch`（MXFP4 AG）+ `p_fp8_combine`。

每次"层"调用按 runner 的顺序走：`maybe_forward_async` → router GEMM 替身 → `NO_OVERLAP` 钩子 → `apply(shared_experts=...)` → `wait()` → `.output`。

共享 MLP 用 vLLM 真实的 `DeepseekV4MLP`（bf16 权重；引擎里是 FP8）。构造失败时退到结构相同的替身。

routed experts 是替身：
- 逐位检查用 `row` / `rowslow`。`rowslow` 能抓到 combine 读到被复用的 buffer。
- 计时用 `aiter`：随机 MXFP4 权重、vLLM separated 布局、真实 dsv41 调表行，所以分桶行为是真的。备选 `gemm`。

`p_moe_chunk2` 和 `p_moe_chunk3` 同时加载（仅测试用的 `VPD_P_MOE_CHUNK3_TEST_COEXIST=1`），每个模式改两者的 `_K` / `_WIN` / `_SPLIT`。

以下全部成立才输出 PASS：
1. **bucket**：在镜像内读 aiter 的 csv 和 `get_padded_M`。16384/rank 时，split 每段对应的调表行（block_m、kernel 名）必须和等分完全相同，而且 split 要原样使用（不能被夹）。另外打印 16000 / 15000 / 12000 / 8192 / 5000 / 2048 的对照表。
2. **refusal**：起新解释器，验证三种情况：
   - 先导入 chunk2 再导入 chunk3：chunk3 关闭；
   - 先 chunk3 再 chunk2：chunk3 打补丁时拒绝，apply 仍是 chunk2 的；
   - 只有 chunk3：恰好一行 patched。
3. **exact**：
   - 模式：chunk3、+window、+split、两者都开。
   - 对照：每个模式的 routed 输出和 shared 输出，都要和不分段的结果 `torch.equal`，也要和 `p_moe_chunk2` 的结果 `torch.equal`。
   - 尺寸（每 rank token）：(16384,16384)、(5000,5000)、(5120,4880)、(16384,12000)、(1500,1200)。
   - kind：row、rowslow。
   - 还要核对确实走了预期路径：是否分段、是否用了共享窗口、split 方式（split / clamped / equal）。
4. **fallback**（都要求逐位一致）：
   - 已登记但 plan 不分段：走 aux，计数 `aux` +1；
   - 已登记但没被 apply 消费：`wait()` 补跑，计数 `late` +1。

**计时（不影响 PASS）。** 计一层 MoE：router 替身 + 共享 + routed + 残差加。每次先在 GPU 上 sleep 让 CPU 跑在前面（模拟 prefill），6 个模式交错跑 ITERS 次，取每个 rank 的中位数。打印：
- 每个模式相对 chunk2 的差，单位 ms/层；
- 按 20 个满层折成的 ms/步。

模式：unchunked、chunk2、chunk3、chunk3+win、chunk3+split、chunk3+win+split，在 16384 和 5000 token/rank 下各测一次。

## 怎么跑

在有空闲 GPU 的节点上运行（登录节点不行）：

```
cd /shared_nfs/liyingli/vllm-pd-dpsk/w
GPUS=6,7 bash scripts/moe_chunk3_test.sh k26a
# 模拟引擎里 aux 和 comm 共用一个高优先级硬件队列（k92 trace 的情况）：
GPUS=6,7 bash scripts/moe_chunk3_test.sh k26a-q1 GPU_MAX_HW_QUEUES=1
# 作业节点上：
srun --jobid=<job> --overlap -w <node> -N1 env GPUS=6,7 bash scripts/moe_chunk3_test.sh k26a
```

- 最后一行是 `RESULT PASS` 或 `RESULT FAIL`，日志在 `w/logs/moe-chunk3-test/<name>.log`。
- 可选变量：`TEST=exact|bench`、`BENCH_N`、`ITERS`、`BENCH_EXPERTS=gemm`、`SHEXP=standin`、`SPLIT=...`。
- 容器只挂 `w/`（只读），不挂 /perf_apps。

## arm

`arms/k26-k23-pmoechunk3.sh` 做三件事：
1. `source` k23。
2. 把 `EXTRA_INSTR` 里的 `p_moe_chunk2` 换成 `p_moe_chunk3`。`p_moe_chunk2` 是由队列的 `_c30.inc` 加进去的；替换是幂等的，arm 被 pipeline 和 leg 各 source 一次也没问题。
3. 在 P_ENV_X 里加 `VPD_P_MOE_CHUNK3=1 VPD_P_MOE_SHEXP_WINDOW=1 VPD_P_MOE_CHUNK_SPLIT=27,46,27`。`VPD_P_MOE_CHUNKS=3` 来自 c9，保留，作为 K。

**预期**：P 满步 −8…−13 ms。判据是 steplog-p 满步（toks=16384）的拟合截距，和 k23 做同节点对比。

**要看的日志**：
- 两个 P rank 上各有一行 `[p_moe_chunk3] patched`；
- 没有 `[p_moe_chunk2]`；
- 计数行里 shexp window ≈ chunked，aux / late 为 0。

## 风险

- **收益依赖"aux 和 comm 共用硬件队列"。** 这在 trace 里见到了，但生产（无 rocprofiler）没有直接证据。如果生产里本来就不共队列，开关 1 只剩尾部那块收益，约 −2…−4 ms。单测可以用 `GPU_MAX_HW_QUEUES=1` 对照两种情况。
- **gate_up 和 AG1 同时跑会抢 CU。** RCCL 可能慢 35–45%（dbo-feasibility 微基准），头部能省多少要看实测。
- **down_proj 放进 RS3 的窗口。** split 之后 RS3 变短（约 0.46 ms），down 约 0.17 ms，仍然放得下；但两者叠在一起时，主流在 RS3 末尾仍要等 join。
- **中段变大后的路由偏斜。** 中段 15074 行时每个专家平均 235 行，均匀路由下仍是每专家 2 个 bm128 tile；偏斜路由下超过 256 行的专家变多，会多出 tile。单测的 aiter 计时（`SKEW=0.6`）能看出这一点。真实路由的偏斜程度未知。
- **显存。** 共享 MLP 的中间激活（16k×2304，MXFP8 或 bf16，38–75 MB）要活过 routed experts。每层一份、用完即还，影响很小。
- **单测的共享 MLP 是 bf16 权重，引擎里是 FP8（blockscale preshuffle）。**
  - 拆分走的是同一个 `DeepseekV4MLP.forward`，所以拆分机制本身测到了。
  - 但 FP8 路径在引擎里的逐位一致性只能靠"kernel 和输入相同"来推论。
  - 计时上，bf16 的共享 MLP 约 0.9 ms，比引擎的约 0.67 ms 长。
- **镜像 aiter 的 `get_padded_M` / csv 与 0.1.28 副本不同的可能。** 由单测核对；模块运行时也用 aiter 自己的函数复核，不一致就退回等分，不会落进更慢的桶。
- **单测替身。** routed experts 用替身，不验证 `p_fp4_passthrough` 的 a4w4 直通路径。这条路径在 chunk3 里的调用方式和 chunk2 完全相同（每段一次 `pf.prepare`），风险低。引擎首跑请看 prefill.log 里 passthrough 的 mode 行。
