# P 改 PP2（DP1 × PP2）可行性（DSV4.1-Flash 1P1D，MI355X，2026-12-05，只读分析）

背景：k43 之后 c1152 由 P 卡住（P 等待 64 → 77，D 在跑 378 → 365，k43 正式 828,836 对 k39 828,090，D 每步快 6–8%）。
问题：把 P 从 DP2（MoE 跨两卡 TP2，每层 AG / RS）改成 PP2（每级 TP1、无 MoE 集合通信）值不值得做。

数据：
- k95 P trace（`w/logs/cr-G-030-k95-prof-diag-1204T2058/trace-p`，k39 @ c1024，32k 满步，两 rank 共 22 步），按层切分；
- b3-ppp2d（11-28，同一镜像 `0.34.0rc1.dev897+g9c1d45c21`，P PP2 14|26 实际起栈，`/shared_nfs/liyingli/home-offload/bench_agentx/vllm-dsv41-crusoe-20261123/logs/pd1p1d-c768-b3-ppp2d-1128T0402`）里的显存账和失败点；
- 镜像源码 `/shared_nfs/liyingli/vllm-pd-dpsk/src/img/vllm`（下文的 `file:line` 都相对这个目录）。

## 0. 结论：现在 no-go

1. **P 收益取决于切点，而这个镜像只允许三个切点，三个都不赚。**
   - bounded replay 让 P 满步的 94% 落在第 0–19 层：第 0–19 层 421 ms，第 20–39 层 29 ms，合计 449 ms。
   - AMD 模型只能在 KV 源层切（8 / 14 / 20）。按每层时间模型：
     - 8|32 约 **−2%**（区间 −4…+1%）；
     - 14|26 约 −8%；
     - 20|20 约 −34%。
   - 能平衡两级的切点是 10|30 或 11|29：+16…+18%（区间 +13…+21%）。但它们切在第 8–13 层共享 KV 组的中间，需要跨级 KV 源中继：
     - AMD 版没有这个中继；
     - 上游 NVIDIA 版有，但明确拒绝和 spec decode、KV transfer 同时使用。
     - 结论：要自己写，多周工作，风险高。
2. **即使切点平衡，还有三笔扣减：**
   - **级间传输**：每 32k 步 1.34 GB（hc 4 × 5120 bf16）。走默认 NCCL 时，传输时间串行加在慢的那一级上，约 +25 ms，10|30 的 +18% 只剩约 +4%。必须用 SDMA copy engine（ROCm 上是可选项，和 GEM 分配器能否共存还没验证）。
   - **P GPU 前缀缓存缩小 70–85%**：KV 容量取两级里较小的那级。stage1 放 30 层完整专家，约 219 GiB 权重，KV 只剩约 15–25 GiB；DP2 是 2 × 33.4M token。少掉的部分要靠 UMBP 补，而 UMBP 加载是同步的。
   - **UMBP 不支持 PP**：要先叠 vllm#68559。
3. **端到端（按闭环模型推）**：
   - P 产能 +15% 时，端到端大约 +5–8%，上限是 k43 之后的 D KV 墙；
   - 不做中继、只用镜像能用的切点：≈ 0 或负。
4. **建议**：暂不立项。P 侧继续走便宜的项（k44 / k45 / mHC / 稠密 GEMM / sort 前移），这几项合计 −10…−15%，与 PP 的净收益相当。
5. **重新评估的条件（满足其一）**：
   - 实测 TP1 每层成本 ≤ DP2 主队列忙时的 0.9 倍：那样 8|32 单独就有 +7%，10|30 有 +27%；
   - 上游出现 ROCm 版、并兼容 KV transfer / spec decode 的 KV 源中继。
6. **最小的第一步**（只是测量，不是候选）：一个 burst 作业跑 k46 探针（8|32，STOP_AFTER_SMOKE + PROFILE_SMOKE，UMBP=0），见第 3 节。
   - 用 stage trace 校准 TP1 每层成本，验证上面的判断；
   - 同时跑通 PP 管线：DSpark 辅助隐状态、Engram、replay、Mooncake PP2 → DP2 拉取（#69577 覆盖）、stage1 显存。

## 1. P 收益估计

### 1.1 每层时间（k95，32k token/rank，两 rank 22 步均值，`/tmp/ppfeas/perlayer.py`、`busy.py`，登录节点 /tmp）

层边界取"路由 kernel 之后的第一个 mega_mhc"，即下一层 attention 前的 mHC。

| 层 | 墙钟 ms | 主队列忙 | 主队列空等 | 说明 |
|---|---|---|---|---|
| 0 | 36.4 | 31.2 | 5.3 | 含步首：embedding、Engram hash、hc_prenorm 2 ms、mhc_pre_big 1.1 ms、DP 偏斜 |
| 1 | 17.2 | 13.5 | 3.7 | 纯 SWA、Engram 层 |
| 2 / 8 / 14 | 28.5 / 28.3 / 28.1 | 23.1 / 22.9 / 22.6 | 5.4 | indexer 源层：logits + top-k 约 7.4 ms |
| 13 | 23.6 | 20.1 | 3.5 | 多 0.5 ms mHC，外加约 4.5 ms 其它 |
| 其余满层（3–7、9–12、15–19） | 18.5 | 15.0 | **3.5** | 空等 = 共享专家挡在 AG1 前 + AG1 + RS3 + 段间缝 |
| 20 | 3.5 | 3.5 | 0 | 只为全部 token 写 KV，其余走 replay |
| 21–38 | 1.2（24 / 28 / 32 / 36 为 1.5） | ≈ 墙钟 | 0 | replay 批（每请求最后 128 token） |
| 39 | 2.1 | | | 含 hc 收拢、norm、尾部 |
| **合计** | **449.4** | | | 0–7：174.6；8–19：246.2；20–39：28.6 |

### 1.2 PP 下每层怎么估

**满层（0–19）：PP 时间 = DP2 主队列忙时 − 0.15 ms。**
- 主队列空等（AG1 / RS3 / 共享专家等待，约 3.5 ms/层）全部消失。
- 分段补零省 0.65 ms：k39 的 21.8k 段落在 32768 桶；不分段时每专家 512 行。
- 共享专家与路由专家抢 CU，加回约 0.5 ms。
- 乐观口径再减 0.5 ms：RCCL 不再在 GEMM 下面抢 CU。悲观口径加 0.5 ms。
- TP1 每 token 的 FLOPs 不变：DP2 是 64k 行 × 一半专家，TP1 是 32k 行 × 全部专家。

**replay 层（20–39）：约 30 ms（DP2 是 28.6 ms）。** 原因是 TP1 下要读整份专家权重：
- 末层 GEMM1 0.41 + GEMM2 0.32 ms，读的是一半权重；
- 换成整份权重约 1.4 ms，但 AG / RS 的约 0.4 ms 没有了。

**结果：一张卡跑完 40 层、32k token 约 370 ms；DP2 是 449 ms/卡。** 理想均分 +21%，但只能按层粒度切。

| 切点 | stage0 / stage1 ms（基准） | P 产能 vs DP2：基准 / 乐观 / 悲观 | 本镜像可用？ |
|---|---|---|---|
| 8\|32 | 141.6 / 228.6 | **−1.7% / +0.9% / −4.2%** | 可用（另需 #69577，stage1 显存紧，见 1.4） |
| 9\|31 | 164.4 / 205.8 | +9.2 / +12.2 / +6.3% | 不可用（组内切） |
| **10\|30** | 179.2 / 190.9 | **+17.7 / +20.8 / +14.7%** | 不可用（组内切） |
| 11\|29 | 194.1 / 176.1 | +15.8 / +19.1 / +12.6% | 不可用（组内切） |
| 14\|26 | 243.6 / 126.5 | −7.8 / −5.0 / −10.3% | 要 #64642（Engram 在 stage 起点，否则数值错） |
| 20\|20 | 340.2 / 30.0 | −34% | 要 #64051（stage 从 replay 切点开始时崩溃） |

### 1.3 microbatching、气泡、传输

- **没有跨步流水**（一次只有一个 batch 在飞）：每 batch 要 T0 + T1 = 370 ms，两卡 32k / 370 ms，对比 DP2 的 64k / 449 ms，**−39%**。
- **有跨步流水**（vLLM 实际行为）：
  - `config/vllm.py:648-654`：在飞 batch 数 = pp_size（开 async 时 +1）；
  - `v1/worker/gpu/pp_utils.py:77-87`：非末级按 world_size 深度的环形队列接收采样结果；
  - 未完成的 prefill 块可以在下一个 batch 立刻排进来。
  - 吞吐 = B / max(T0, T1)。c1152 时 P 等待 64–77 个请求，两个槽总是满的，气泡约 0。GLM PP4 的"流水线等待 6–10%"主要发生在负载不满时。
  - 步内 microbatch（DBO）不可用：开 ubatch 会关掉 replay（`amd/model.py:1128-1137`），Engram staging 也是两个 ubatch 共用的（dbo-feasibility）。
- **传输**：
  - 非末级每 token 发 `{hidden_states (4, 5120) bf16, pre_mix (4) fp32}` = 40,976 B（`amd/model.py:976-979`），32k 步共 1.34 GB。按 xGMI 单链约 53 GB/s 算约 25 ms。
  - NCCL：`gpu_worker.py:1517-1521` 在下一步开头等上一步的 send；接收方在 execute 开头才 post irecv，所以传输时间串行加到 stage1 上。10|30 会降到约 +4%，8|32 降到约 −11%。
  - SDMA copy engine（`VLLM_PP_TRANSPORT=copy_engine`，`distributed/pp_transport/__init__.py:83-89` 在 ROCm 上是可选项）不占 CU，靠 flag 同步，可以藏在计算下面。但它用 HIP IPC 共享接收缓冲，与 GEM 分配器（LD_PRELOAD）能否共存需要实测。
- **额外收益：DP 锁步不均消失。** c1152 时 8.1% 的时间是一个 rank 满步、另一个不满。PP 只有一个调度队列，高负载下约等于 P 有效产能 +2…3%。
- **TTFT**：单块延迟约 T0 + T1 + 传输 ≈ 0.4 s，DP2 是 0.45–0.48 s，基本持平。

### 1.4 显存（TP1：每级放自己那些层的全部专家）

- b3-ppp2d 实测：14 层 98.77 GiB；26 层加 lm_head、草稿、给草稿用的 embedding 共 191.44 GiB。折合每层 6.97 GiB，末级额外 10.2 GiB。stage1 的非 torch 占用约 30 GiB（DP2 k43 是 16 GiB）。
- 两种切法下 stage1 的权重：
  - 8|32：233 GiB 权重，再加非 torch 约 30 和 32k 激活约 10–12，在 GMU 0.95（273.6 GiB）下 KV ≈ 0；
  - 10|30：219 GiB 权重，KV 约 15–25 GiB。
- vLLM 两级用同一个块数，取较小的那级。stage0 只有 57–77 GiB 权重，剩下的显存大量空着。
- 后果：P GPU 前缀缓存从 DP2 的 2 × 33.4M token 降到约 8–15M token。P 本地命中 70%+；a03 说明多出来的 GPU 缓存只是替代了 UMBP 命中，但反方向缩小这么多从没测过，而且 UMBP 加载是同步的。
- 主机内存：两级各自载入 94 GiB 的 Engram 表（ppp2d 日志），和 DP2 一样。

## 2. 本镜像里的阻碍

| # | 阻碍 | 证据 | 能否运行时补丁 |
|---|---|---|---|
| 1 | **只能在 KV 源层切（8 / 14 / 20）**，组内切直接报错 | `models/deepseek_v41/attention.py:687-698`（压缩 KV 源不在本 rank 就 NotImplementedError）；indexer K 同理 `:555-563` | 要把 NVIDIA 的 `models/deepseek_v41/nvidia/pipeline.py`（283 行：PipelineCache 副本 + 每步行中继 + topk / candidate 中继）移植到 AMD，并给 ROCm fp8_e4m3 / mxfp4 indexer 布局写行拷贝。上游拒绝与 spec decode、KV transfer 合用（`nvidia/model.py:833-845`），所以 Mooncake 必须跳过副本层，UMBP 恢复前缀时也要恢复副本。**多周，属于新功能**，不是回移植 |
| 2 | replay 只能放在"含第 20 层且到最后一层"的那级；stage 恰好从 20 开始时崩溃 | `amd/model.py:716-756`、`:1128`；#64051（2/3 hunk 打不上） | 8\|32 和 10\|30 不受影响（stage1 从 8 或 10 开始，replay 在 stage1） |
| 3 | stage 从 Engram 层（1 / 14）开始时漏掉 Engram 注入（eager 下数值错，图模式下起栈失败） | `amd/model.py:461-463`（residual 为空的 3D 分支没有调用 `self.engram`，对比 `:497`）；#64642 | 只影响 14\|26。补丁约 115 行，叠在 #64051 上，要手工改 |
| 4 | Mooncake PP2 → DP2：`shared-group set mismatch` | ppp2d decode.log:977（`layers.12.attn.swa_cache producer=(0,1) consumer=(0,1,2,3)`）；`mooncake_connector.py:487-497` | **已做覆盖文件**：#69577，23 个 hunk 里 22 个直接打上，`_build_pull_metadata` 那个手工加；`w/instr/ovl69577/`，py_compile 通过。P、D 同一容器，挂一次两边都生效。PP 感知的拉取路径镜像里已有（`:2042-2049`、`:2947-2988`） |
| 5 | UMBP 拒绝 PP | `distributed/kv_transfer/kv_connector/v1/umbp/connector.py:131-134` | #68559（+356 行，5 个文件，`patch --dry-run` 全部打上），覆盖可行；还要验证 standalone 服务端的 (pp_rank, tp_rank) 握手。在那之前只能 UMBP=0 或 OffloadingConnector（ppp2d 用过），都不是生产配置 |
| 6 | DSpark：PP 下 runner 要求 `supports_aux_hidden_states_over_pp`；末级需要 embedding | aux 层是 (37, 38, 39)，都在末级（ppp2d 日志 `eagle3_utils.py:30`） | 已有 `w/instr/dsv41_pp_aux2.py`（ppp2d 实际起栈），运行时补丁 |
| 7 | 级间传输串行（NCCL） | `v1/worker/gpu_worker.py:1517-1521`、`:1569` | 环境变量 `VLLM_PP_TRANSPORT=copy_engine`，与 GEM 能否共存未知 |
| 8 | stage1 显存：8\|32 在 32k 步时 KV ≈ 0 | 1.4 节 | 配置：P GMU 0.96、步长 16k（每 token 成本 +15%，k27）。根本办法只有换切点（同样要靠 #1） |
| 9 | 依赖 DP2 AG / RS 的 P 补丁 | `p_moe_chunk2`/`p_moe_chunk3`（`FusedMoEKernelModularImpl.apply` 分段，只为藏 AG / RS）、`p_fp4_passthrough`（patch `naive_dp_ep` + `moe_problem_size`）、`p_fp8_combine`（`AgRsAll2AllManager`）；DP1 下引擎改用 `MoEPrepareAndFinalizeNoDPEPModular`（ppp2d 日志） | 关掉即可（k46 已处理）。`p_spf` 的 UMBP lookahead 随 UMBP 一起关；`p_smla_rope`、a4w4 专家（aiter 内联量化）、Engram 卸载、aux 优先级保留 |
| 10 | kit 的 smoke 写死"prefill runs DP2" | `kit/examples/vllm_1p1d_dsv41_flash/engine/smoke.sh:79-83` | GATE=1 和正式跑之前要改 kit：PP2 的 prefill 接受 dp=1 加 `pipeline_parallel_size=2`。STOP_AFTER_SMOKE 不受影响 |
| 11 | 分析脚本按 DP rank 写 | steplog-p、`sl.py` / `ppair.py` 的满步拟合 | 要改成按 stage 统计（小改） |

不是阻碍的项：
- V2 runner 的 PP 路径完整：`v1/worker/gpu/model_runner.py:251-263`、`:2256-2330`、`pp_utils.py`；
- 镜像里已有 #63615 的修复：ppp2d 的 stage0 不含任何 ratio-1 层也正常分配了 KV，#63617 现在只剩测试；
- Engram 不在 stage 起点时正常（#64642 在 MI355X 上验证过 8/32，GSM8K 0.900）；
- 只有一个调度器，所以 router 看到的是单 rank，kv-aware 路由照常工作。

## 3. 分阶段计划（只在"重新评估条件"满足后才进入 c）

### (a) 探针 = 最小第一步（1 个 burst 作业，约 45 分钟）

- 队列条目：

  ```
  ARM=arms/k46-k43-ppp2.sh UMBP=0 STOP_AFTER_SMOKE=1 PROFILE_SMOKE=1 PROFILE_AT=1 GATE=1 \
  DMOE_A4_TAG=<同 k43> EXTRA_INSTR="<k43 的列表>"
  ```

  - 默认参数：PP_PART=8,32，PPT=nccl，P_PP_MNBT=16384，P_PP_GMU=0.96。
  - 第二个条目可以换成 PPT=copy_engine，看 SDMA 能否在 GEM 下起来。
- k46 做的事：
  - 加 `--data-parallel-size 1 --pipeline-parallel-size 2`；
  - 设 `VLLM_PP_LAYER_PARTITION`、`VPD_DSV41_PP_AUX2=1`；
  - 挂上 `ovl69577`；
  - 去掉 `VPD_P_FP8_COMBINE*`、`VPD_P_MOE_CHUNK*`、`VPD_P_FP4_*`、`VPD_P_MOE_SHEXP_WINDOW*`、`VPD_P_SPF_LOOKAHEAD*`，以及对应的 instr 模块；
  - 拒绝 UMBP=1、不安全的切点、以及非探针运行。
- 判据：
  1. 起栈（看 prefill.log / decode.log）：
     - `[dsv41_pp_aux2] patched` 出现 3 次，并有 "input embedding on the last PP rank"；
     - Worker_PP1 打出 "Decoder SWA bounded replay"；
     - 两级各有一条 "Model loading took"，"Actual usage is" 显示 stage1 的非 torch 占用和峰值激活；
     - 有 "GPU KV cache size"；
     - decode.log 里**没有** mismatch。
  2. smoke：RDMA > 10 MB，两个 Paris 回答；"prefill runs DP2" 那一项预期 FAIL。
  3. **trace**：用 perlayer / busy 脚本按层算 stage1 第 8–19 层的 TP1 时间，求 f = TP1 / DP2 主队列忙时（16k 步时用 k92 的 16k trace 作对照）。
- 决策：
  - f ≤ 0.90 → 进入 b，并立项中继（#1）；
  - f ≥ 0.95 → 关闭 PP2，在 LESSONS 记一条。

### (b) 正确性门禁（只在 a 通过、kit smoke 改好之后）

- `STOP_AFTER_GATE=1 GATE=1`：gsm8k 不低于 k43（0.97 左右），needle 全对（100k+），kv-aware 两轮检查通过。
- 再用 smoke-profiled 的固定 prompt，比较 PP 与 DP2 的首 token logprob：允许规约顺序级的差异。
- 有了中继以后，要在 10|30 上重做这一步。

### (c) 筛选 @ c1152（只在中继 + #68559 都就绪之后）

- 同节点做 k43（DP2）→ k46'（PP2 10|30，UMBP 走 #68559 覆盖，PPT=copy_engine，P GMU 0.95，32k 步）→ 尾基线。
- 看这些量：
  - P 每 stage 满步时间与 max(T0, T1) 拟合；
  - 两级忙闲比（目标都 ≥ 90%）；
  - P 等待和 TTFT；
  - prompt_tokens_by_source 里 GPU / UMBP / 现算的变化（前缀缓存缩小的代价）；
  - D 在跑和 D KV p90；
  - 吞吐。
- 预期：P 产能 +12…+18%，端到端 +3…+8%（受 D KV 墙）。现算比例上升超过 1 个百分点，或 TTFT p90 变差，就判失败。

## 附：文件

- 臂草稿：`w/arms/k46-k43-ppp2.sh`（bash -n 通过，未入队）。
- Mooncake 覆盖：`w/instr/ovl69577/`（`vllm/.../mooncake/mooncake_connector.py`、`backport.diff` 为相对镜像的差异、`upstream-pr69577.diff`）。
- 上游 PR 现状（gh，12-05）：
  - #64051 +82 / −8 OPEN；#64642 +115 / −10 OPEN；#69577 +391 / −21 OPEN；#68559 +356 / −13 OPEN，都还没合并；
  - #63617 OPEN，只剩测试。
- 层时间脚本：`/tmp/ppfeas/perlayer.py`、`/tmp/ppfeas/busy.py`（读 `/tmp/k39/trace-p-dp{0,1}.pkl`），PR diff 在 `/tmp/ppfeas/diffs/`。都在登录节点 /tmp 下，会被清理，需要时重跑。
