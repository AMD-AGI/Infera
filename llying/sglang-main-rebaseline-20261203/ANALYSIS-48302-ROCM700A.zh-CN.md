# "+ g" 一步（#48302）+3.9% 的归因：`SGLANG_USE_ROCM700A` 与直接注册（12-17）

## 结论

1. `OPTIMIZATIONS.zh-CN.md` 里 "+ g" 这一步的 +3.9%（B0bestixp 49,980 → B0bestixpgg 51,951），before 和 after 之间变了两样东西：
   加上 #48302，同时把 decode 的 `SGLANG_USE_ROCM700A` 从 1 改成 0。表里写的"全部来自 #48302"不成立，这组数据分不开两者各自的贡献。
2. 能分开两者的只有 `kit/README.md` 旧 recipe 的分步（v0.5.22，每步一次运行）：补丁 +1.3%，再加 `ROCM700A=0`（同时 `DRAFT_MOE_FP8=0`）+2.6%。
   sglang#48302 自己的 P4D4 测试全在 `ROCM700A=1`（SUM_LEN）下，测到直接注册约 1%，不能说明 `ROCM700A=0`（MAX_LEN）下 #48302 的增量。
   **所以"大头来自 `ROCM700A=0`"（MoE 前后的 DP gather / 合并从 SUM_LEN 的 RCCL + all-reduce 改成 MAX_LEN 的 aiter all-gather + aiter reduce-scatter）是推断，没有实测。**
   **12-17 已实测（第五节）**：crusoe 上用 kit 三臂同节点对比，`ROCM700A=0` 单独 +6.1% / +8.1% / +6.1%（三台节点），
   #48302 在 MAX_LEN 下吞吐 −1.6% / −0.9%（噪声内），decode 单步只快 0.4–2.0 ms。大头来自 `ROCM700A=0`，确认。
   MAX_LEN 下 gather 和合并两处都走 aiter，copy-in 在两处都多一次拷贝，#48302 在 MAX_LEN 下的增量可能大于 SUM_LEN 下的约 1%。
3. 本目录 B0 的 MoE gather 走 RCCL（RUNLOG 12-05 06:50 记为"被某个条件挡掉、没定位到"），挡掉它的就是镜像默认的 `SGLANG_USE_ROCM700A=1`。

## 一、before / after 的环境变量

| | before（B0bestixp） | after（B0bestixpg / B0bestixpgg） |
|---|---|---|
| #48302 | 无 | 有（`patches-ix3/`，手工移植到 22b626be16） |
| decode `SGLANG_USE_ROCM700A` | 没设，取镜像默认 **1** | `config/B0bestixpg.env` 显式设 **0**（注释 "as R"） |

- `kit/engine/worker.sh`：`RECIPE=main` 时 decode 不设 `SGLANG_USE_ROCM700A=0`，注释认为"main 开投机解码时默认就是 MAX_LEN gather + aiter reduce-scatter"；
  只有旧 recipe（R）才设 0。`config/B0.env` 设 `RECIPE=main`，B0best → B0bestix → B0bestixp 逐层 source，都没加这个变量。
- 镜像：`image/Dockerfile.main` 基于 `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261203`，没有覆盖；
  sglang 的 `docker/rocm.Dockerfile`（22b626be16 和 12-17 的 main 都一样）第 1438 行是 `ENV SGLANG_USE_ROCM700A=1`。
- 代码：`python/sglang/srt/layers/dp_attention.py` 的 `get_default_mode_in_cuda_graph`，`_USE_ROCM700A_WA`（HIP 且该变量为真）时
  CUDA graph 里的 DP padding 固定为 SUM_LEN；否则开投机解码时为 MAX_LEN。所以 README 2.2 和 worker.sh 注释里
  "main 默认 MAX_LEN"的前提是变量未设置，在官方镜像里不成立。

## 二、两种模式的通信开销（本目录 RUNLOG 12-05 06:50 的 decode trace）

| 模式 | MoE 前 gather | MoE 后合并 | 每步合计 |
|---|---|---|---|
| SUM_LEN（B0，`ROCM700A=1`） | 89 次 RCCL `ncclDevKernel_Generic_1`，3.57 ms | 79 次 aiter `lamportAllReduce`，0.63 ms | 约 4.2 ms |
| MAX_LEN（R，`ROCM700A=0`） | 77 次 aiter `allgather_vec`，1.52 ms | 77 次 aiter `reduce_scatter_split_first_dim`，0.56 ms | 约 2.1 ms |

每步约省 2 ms；按 RUNLOG D31 的估算（decode 每省 1 ms 约 +3.4%）正好是 +3.9% 的量级。

## 三、能把两者分开的数据

**`kit/README.md` 的旧 recipe 分步结果**（v0.5.22，C104，每步一次运行）：

| 步骤 | tok/s/GPU | 相对上一步 |
|---|---|---|
| 无 graph 补丁，`ROCM700A=1` | 50,797 | — |
| + `patches/dsa-graph-variant`（相当于 #48302） | 51,477 | +1.3% |
| + `ROCM700A=0`（同时 `DRAFT_MOE_FP8=0`） | 52,830 | +2.6% |

当时还没有 sglang #36088（copy-in），不加补丁直接设 `ROCM700A=0` 会乱码（kit README 记 53 例），所以那时补丁是 `ROCM700A=0` 的前提。

**sglang#48302 自己的测试**：单节点 P4D4（prefill TP1×PP4 + HiCache，decode TP4 / attn-DP4），GLM-5.2-MXFP4，EAGLE 3/1/4，
模拟接受 2.99，原生 sglang PD + sglang-router，AgentX C104，30 分钟窗口；`ROCM700A` 未设（镜像默认 1，即 SUM_LEN）。

同一窗口的 AIPerf 指标：

| 运行 | 版本 | 请求数 | 输出 tok/s | ITL 均值 / p50 / p90 (ms) |
|---|---|---|---|---|
| 12-01 A | main 6f449a9（copy-in） | 5,130 | 2,614 | 17.02 / 18.46 / 20.31 |
| 12-01 B | PR，保留 copy-in（只有 variant 统一） | 5,188 | 2,626 | 16.86 / 18.12 / 20.26 |
| 12-01 C | PR，直接注册 | 5,082 | 2,585 | 16.52 / 17.68 / 19.89 |
| 12-14 off | main 68aa558e6 + PR，`SGLANG_OPT_DSA_DP_DIRECT_REGISTER=0`（行为同 main） | 5,240 | 2,660 | 17.47 / 18.85 / 20.72 |
| 12-14 on | 同上，开关默认开（直接注册） | 5,333 | 2,735 | 17.90 / 19.16 / 20.84 |

ITL 受负载影响（输出 tok/s 高的一臂 ITL 也高），所以再按每 rank 运行请求数分桶看 decode 单步耗时
（decode 日志 "Decode batch" 行：运行请求数 × 接受长度 ÷ 生成吞吐；A 只取同一个 30 分钟窗口）：

| 每 rank 运行请求数 | 1–4 | 5–8 | 9–12 | 13–16 | 17–24 |
|---|---|---|---|---|---|
| 12-01 A（ms） | 30.69 | 38.16 | 50.62 | 57.03 | 61.56 |
| 12-01 B | 30.42 | 38.29 | 50.51 | 55.72 | 60.96 |
| 12-01 C | 30.20 | 38.52 | 49.62 | 55.15 | 60.50 |
| A → C（整个 PR） | -1.6% | +0.9% | -2.0% | -3.3% | -1.7% |
| 12-14 off | 30.27 | 38.58 | 52.06 | 56.86 | 61.77 |
| 12-14 on | 30.05 | 38.00 | 52.95 | 57.45 | 61.26 |
| off → on（直接注册） | -0.7% | -1.5% | +1.7% | +1.0% | -0.8% |

- variant 统一本身（A → B）没有可测的速度收益：开 MTP 时 target 只跑 verify graph，dense / sparse 两个 verify graph 执行的代码相同。
  它的作用是让直接注册下各 rank 回放同一个 graph，保证正确性。
- 直接注册相对 copy-in 只省每次集合通信前的一次显存拷贝（`all_reduce_unreg` 先把输入拷进预注册缓冲区）。
  推断：SUM_LEN 下 gather 走 RCCL，直接注册管不到，只省合并那次 all-reduce 的拷贝，所以只有约 1%。
- 12-14 两臂的吞吐：on 36,419、off 36,148 tok/s/GPU；正确性（真实接受，GSM8K 400 混合 greedy / temperature 1 + 16k 长上下文）
  两臂都是 393/400、0 乱码；decode 日志 copy-in 提示 on 0 次、off 4 次，开关生效。每臂都只跑了一次。

原始数据（AUS 集群）：`/perf_apps/liyingli/sgl48302-pd-20261201/runs/`（`A-agentx`、`B-agentx`、`C-agentx`、`r1214-{on,off}-{ax,corr}`），
分桶脚本 `analysis/step_time2.py`，窗口脚本 `window.py`。

## 四、未验证的部分

- 当前 main 已有 #36088 的 copy-in，从代码看不加 #48302 也能用 `ROCM700A=0`：copy-in 下 MAX_LEN 的 aiter all-gather 走 `all_gather_unreg`、
  reduce-scatter 走 `registered=False`，仍在 aiter 上。所以这约 2 ms 很可能单靠 `ROCM700A=0` 就能拿到，**但没有实测**，
  也没做正确性门禁（RUNLOG 记过 decode 侧改动后冷长前缀乱码、原因未定）。
- `ROCM700A=0`（MAX_LEN）下 #48302 开 / 关的增量没有测过。
- aiter 的 `should_custom_ar` / `should_custom_ag` 与是否直接注册无关，看的是 ROCm/aiter 上游最新源码，没核对镜像里的 aiter 版本。
- 要分开两者，需要同节点、同代码交替跑三臂：`ROCM700A=1` 无 #48302；`ROCM700A=0` 无 #48302；`ROCM700A=0` + #48302。
- 以上前两项已由第五节的 crusoe 三臂补测回答：不加 #48302、只设 `ROCM700A=0` 正确性通过（GSM8K 390/400、0 乱码、needle 16/16），
  吞吐 +6%~+8%；MAX_LEN 下 #48302 的增量在吞吐上测不出。

## 五、crusoe 三臂实测（12-17，RUNLOG D71）

kit：llying-001/upstream-prs `sglang-48302-handoff` 的 `sglang-48302/rocm700a-3arm/`（1b7b6f0），
结果和 crusoe 适配在同目录 `RESULTS-crusoe-1217.zh-CN.md`、`results-crusoe-1217-crusoe4-{A,A2,B}/`、`crusoe-changes/`（323ec51）。

部署和条件：
- 部署：P4D4，AgentX C104，SIM 2.99，30 分钟。
- 代码和镜像：PR head 088ef9da3 + ring8，镜像 `v1.0.0-rocm720-mi35x-20261213`（sha256:382bc595）。
- 三臂只差 decode 的两个环境变量：
  - 臂 1：off + `ROCM700A=1`（copy-in，SUM_LEN）
  - 臂 2：off + `=0`（copy-in，MAX_LEN）
  - 臂 3：on + `=0`（直接注册，MAX_LEN）
- 跑法：v3-155 三臂正确性 + 1→2（臂 3 那次节点宕机）；v3-182 1→2→3；v3-177 3→2→1。
- 每个 run 的 mode、copy-in 日志都与臂一致，0 错误，0 traceback。

正确性（真实接受）：

| 臂 | GSM8K 400 | 乱码 | needle | 长前缀 GSM8K |
|---|---|---|---|---|
| 1 | 393 | 0 | 16/16 | 16/16 |
| 2 | 390 | 0 | 16/16 | 15/16 |
| 3 | 394 | 0 | 16/16 | 16/16 |

吞吐（tok/s/GPU）：

| 节点 | 臂 1 | 臂 2 | 臂 3 | 2 vs 1 | 3 vs 2 |
|---|---|---|---|---|---|
| v3-155 | 38,242 | 40,571 | — | +6.1% | — |
| v3-182 | 37,806 | 40,855 | 40,221 | +8.1% | −1.6% |
| v3-177 | 37,536 | 39,833 | 39,463 | +6.1% | −0.9% |

同一臂跨节点相差 1.9–2.6%。

decode 单步同节点差值（ms，按每 rank 运行请求数分桶）：

| 比较 | 节点 | 1–4 | 5–8 | 9–12 | 13–16 | 17–24 |
|---|---|---|---|---|---|---|
| 臂 2 − 臂 1 | v3-155 | −1.24 | −2.06 | −3.40 | −4.02 | −5.02 |
| | v3-182 | −1.33 | −2.67 | −4.09 | −3.66 | −3.42 |
| | v3-177 | −2.15 | −2.34 | −6.50 | −5.29 | −5.04 |
| 臂 3 − 臂 2 | v3-182 | −0.96 | +0.74 | −2.04 | −1.02 | −1.39 |
| | v3-177 | +1.18 | −0.53 | −0.80 | −0.43 | −0.77 |

读法：
- **`ROCM700A=0`**：单步每 rank 9–24 个请求时省 3.4–6.5 ms（6–12%），比第二节 trace 估的约 2 ms 大，而且负载越高省得越多。
- **#48302（直接注册）**：同样的分桶里两台节点都快 0.4–2.0 ms（1–4%），量级和同一臂跨节点的差（0.7–2.0 ms）相当；1–8 个请求时方向不一致；吞吐看不出。
- **幅度只适用于 kit 部署。** kit 部署（stock sglang PD，prefill 受限）比本目录的 B0bestixp 链少很多优化，上面的幅度不能直接套到 "+ g" 那一步的 +3.9% 上；结论（主要来自 `ROCM700A=0`）不变。
- **PR 状态**：12-17 已把结果回帖到 sglang#48302。12-18 用户 review 后决定关闭，已留评论关闭（D72）。
