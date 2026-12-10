# DSV4.1-Flash 1P1D k45 上游化：过程记录（AUS，2026-12-07 起）

任务定义：`dsv41-opt-20261129/HANDOFF-upstream-k45.zh-CN.md`（本分支 aus-20261129 目录的交接同源）。改动清单在 vLLM / aiter main 上的核实结果与 InferenceX 规则核对：`STATUS.zh-CN.md`。

## 12-07 用户确认的方案
- 镜像：`vllm/vllm-openai-rocm:nightly-c0e35334`（12-06，ROCm 10.1、Python 3.14、aiter v0.1.30.post2、MORI 1.2.4、amd-kernels 20261201、Mooncake 在）→ 换成 vLLM main（`/opt/vllm` git checkout，editable，gfx950 扩展，amd-kernels 按 main 的 Dockerfile.rocm 钉 `v20261203.00+f439e0c`）→ 按 `vllm-prs.txt` cherry-pick 上游 PR commit → Infera 层。Infera 工作分支 `llying/dsv41-upstream-wip`（完成后合到 `llying/example/vllm_1p1d_dsv41_flash`）。
- 基线 v0 = vLLM main `89994346` + 三个 Mooncake 修复 PR（#63998 / #72215 / #71195，替代 kit 原来的锚点补丁；PD 跑通的前提，不算优化项）。
- PR 分组：#1+#11 MXFP4 直通 → 叠在 #71277 上的新 draft PR（草稿 MoE 不走 a4w4）；#3+#4 FP8 combine → 新 draft PR，但 recipe 主线用 bf16 combine（InferenceX Kimi 精度表要求 combine / AG / RS 为 BF16），FP8 作对照臂待 InferenceX 书面确认；#6 → cherry-pick #70331 + 我们叠的 PR；#7 SPF → 新 draft PR；#14 → cherry-pick #69230 验证；#17 uva_vmm → vLLM draft PR（HIP VMM 各项之前已验证，不重测必要性）；#8、#13 最后做、A/B 有收益才上；decode LB 改用 router #213（`--decode-request-weight`）。
- 已在 vllm#66705、aiter#7997 留言询问关闭 / 停滞原因（12-07）。
- 节点：37673（n10-29）09:10 UTC 到期；已排 37733（1 天，预计 09:48 开始；空闲节点被 MAINT 预约占用）。

## 12-07 nightly 探测（n10-29，amdgpu 6.16.13）
torch 2.14.0+rocm10.1.0、gfx950、bf16 GEMM 正常；vllm 0.35.0rc1.dev342、aiter v0.1.30.post2、mori 1.2.4、amd_kernels 20261201、flydsl 0.5.3、mooncake.engine 可 import。启动时出现 `[queue-intercept] ... priority and CU-mask ... are not preserved` → `ROCPROFILER_REGISTER_ENABLED=0` 仍需要。日志：`dsv41-upstream-20261207/logs/probe-nightly-c0e3-n10-29.log`。

## 12-07 v0 镜像与冒烟 / 门禁（n10-29，job 37673）
- 镜像 `infera-vllm-dsv41:9ce3c7f1602e-nc0e35334-m89994346-pf913e0e9`（Infera 工作分支 `llying/dsv41-upstream-wip` @ 9ce3c7f16）：nightly c0e35334 + vLLM main 89994346（editable /opt/vllm，gfx950 扩展编译约 1 min）+ #63998 / #72215 / #71195；amd-kernels v20261203.00+f439e0c；自检 VERIFY OK。tar：`/perf_apps/liyingli/images/infera-vllm-dsv41_9ce3c7f1602e-nc0e35334-m89994346-pf913e0e9.tar`。
- 用户 12-07 决定：各优化项不再逐项叠加 A/B（调优期间都测过）；所有 PR 写完后一次性打进镜像，跑 k45 等价配置；各 PR 的性能数据提上去后按 vLLM 要求另行设计测试。
- arm `u00-v0-main`（k45 的启动形状，无任何 instr / VPD_*；保留 vLLM 自带开关、ROCPROFILER_REGISTER_ENABLED=0、D a4w4 调优表）：
  - 冒烟 rc=0（起栈 732 s；P KV 31,818,097 / D KV 68,054,705 token/rank；router backlog 4096 仍由 LD_PRELOAD shim 提供）。
  - 门禁：gsm8k 0.985（197/200，1 个 runaway 16,383）、needle 16k / 64k / 128k 全 32/32 → ACCURACY PASS。
  - 发现：kit 用 `VLLM_USE_RUST_FRONTEND=1`，v0 镜像沿用 nightly 的 vllm-rs（日志 stale 警告）→ 下一版镜像从 VLLM_COMMIT 编译 Rust 前端。
- Infera 侧已提交（工作分支）：router `--listen-backlog`（默认 4096，替代 listen shim）、`INFERA_VLLM_THP_DISABLE`、decode DP 选 rank 改为 router `--decode-input-demand on --decode-request-weight`（#213，替代已关闭的 #250）、两腿 `ROCPROFILER_REGISTER_ENABLED=0`。
- vLLM PR 分支（llying-001/vllm，待开 draft）：`llying/aux-stream-priority-main`、`llying/rocm-uva-hip-vmm-main`、`llying/dsv41-mxfp4-dispatch-main`（#71277 + DSV4.1 窗口 + 草稿 MoE 不走 a4w4）、`llying/moe-split-ag-rs-main`（#70331 + 任意 DP size + 可配分块数；阈值与共享专家窗口补做中）；FP8 combine、SPF 编写中；#69230 直接 cherry-pick。
- 节点：37734（9.5 h，预计 11:20 起）、37733（1 天，预计 15:56 起）；09:10–11:20 无节点。

## 12-07 上午：PR 全部开成 draft，v1 / v2 镜像
- vllm-project/vllm draft PR（各自过了 vLLM `/pr-checklist`，GPU 单测在 n10-29 的 GPU 2,3,6,7 上通过）：#72381 aux 流高优先级；#72384 UvaBuffer HIP VMM；#72385 FP8 MoE combine（AG/RS 后端，可进图，任意 rank 数）；#72388 DSV4.1 a4w4 的 MXFP4 naive DP 直通（叠在 #71277 上，窗口 (512, 131071] 且只在 aiter 已调优形状上）；#72389 a4w4 只作用于目标模型（DSpark 草稿 MoE 保持出厂精度）；#72394 #70331 + 任意 DP size / 分块数 / token 阈值 + 共享专家进 AG/RS 窗口；#72396 shortest-prefill-first（基于 #66705）；#72397 UMBP 前瞻（叠在 #72396 上）。第三方直接 cherry-pick：#63998、#72215、#71195、#69230（用其 merge commit `-m 2`）、#70331。
- FP8 combine 合规性：逐条核对 InferenceX 原文后结论为 DSV4.1 不受禁止（见 STATUS.zh-CN.md 3.1），条件为 Check 2 精度评测通过。
- v1 镜像（当时的 PR 集合）+ `u10-full`：冒烟 rc=0（起栈 752 s，D KV 68.0M token/rank），门禁 gsm8k 0.970 / needle 32/32 ×3 → PASS；AgentX c1152 预热跑了 55 min 直到 job 37673 时限，P / D 无 OOM、无报错（去掉 cushion 后靠 #69230，预热第 45–47 min 未复现 OOM）。
- v2 镜像 `infera-vllm-dsv41:e2863375631b-nc0e35334-m89994346-p97866157`（最终 PR 集合，Rust 前端从 main 编译），VERIFY OK。
- 自动链 `w/scripts/chain_up1.sh`（等 37734 / 37733）：① v2 + `u12-full` FP8 combine c1152 GATE=1 PROFILE_AT=3000；② v0 无 patch baseline；③ v2 bf16 combine 对照。

## 待重点 review（自主决策记录，12-07 起；用户 12-07 授权：先按推荐方案执行，记录在此）
1. **FP8 MoE combine 作为 recipe 主线**（`u12-full` 默认 `FP8_COMBINE=1`），bf16 combine 作对照臂。依据：InferenceX 原文核对（STATUS 3.1），DSV4.1 不受 Kimi BF16 表约束，按 Check 2 评测通过即可。
2. **DSpark 草稿 MoE 不走 a4w4**（#72389 默认行为）：为满足 CONTRIBUTING.md:112 草稿精度规则，与 k45（草稿 a4w4）数值不同，可能影响对齐。
3. **decode 选 rank 用 router #213**（`--decode-request-weight 125000`，沿用 GLM P4D4 饱和时的值），替代已关闭的 Infera#250；DSV4.1 上未单独 A/B。
4. **UMBP 前瞻 `lookup_prefetch_limit=8`**（子任务按 k45 每步约 8 次 lookup 推算），未实测调优。
5. **#72397 同步 lookup 模式**下准入等待已提交的预取（不跳过请求），等待不超过现有同步 lookup。
6. **#69230 替代 D cushion**（不再预留 6 GiB）；v1 在 c1152 预热 55 min 未 OOM。
7. **v0 baseline 的基础设施对齐**：v0 镜像的 Infera 较旧，baseline 用 router listen shim + thp_off（非 vLLM 补丁）。
8. **#69230 以其 merge commit `-m 2` cherry-pick**（PR 自身 commit 与 main 冲突）。
9. **37766 在 12:12:50 被抢占**（sacct: PREEMPTED，n02-29 被 yixingx 的 gc-reserve-dccs 拿走；hold 作业的 EXIT trap 清了容器），v0 baseline 第一次作废；作业自动 requeue 到 n01-29（12:20 起），12:38 在 n01-29 重跑 baseline。
10. **我们在 vLLM 有 13 个 open PR（8 draft）**，超过文档写的 6 个上限；转 ready 前需合并 / 关闭一部分或申请豁免。

## 12-07 下午：v2 对齐轮结果——未对齐，P 成为瓶颈
| 轮 | 节点 | tok/s/GPU | TTFT p50/p90 | 交互 p50/p90 | P 排队均值 | P 每请求 prefill 均值 | D KV p90 |
|---|---|---|---|---|---|---|---|
| v2 u12 FP8（对齐轮） | n04-25（6.19, GEM） | 572,687 | 42.76 / 64.80 s | 51.0 / 44.8 | 41.1 s | 1.465 s | 0.52 |
| v2 u12 FP8（复测） | n05-29（6.16, peermem） | 698,430 | 21.53 / 38.56 s | 41.6 / 37.0 | 21.8 s | 1.227 s | 0.74 |
| 参考：k39-AUS f05（旧镜像 + instr） | n04-33 | 820,846 | — | 32.0 / 30.3 | 4.6 s | 0.984 s | 0.97 |
| 参考：k45 crusoe | — | 841,193 | 4.70 / 11.26 s | 33.3 | — | — | — |
- 门禁全过（gsm8k 0.985 / 0.970）。P 每请求计算慢 25–49%，P 排队暴涨 → TTFT 与吞吐崩；D 欠载。两节点之间差 18%（node_bench 正常：RCCL AG/RS 56/54 GB/s、bf16 GEMM ~1,460 TFLOP/s）。
- 所有 PR 开关已确认进入 P 命令行；`ROCPROFILER_REGISTER_ENABLED=0` 下 torch trace 无 GPU kernel，无法直接定位。
- 定位步骤：① n01-29 的 v0 baseline（新 main、无 PR）；② n04-25 上 v2 镜像全部开关关闭（`u00` arm）——同节点对比 v2 开 / 关，区分"新栈本身慢"与"某个 PR 拖慢 P"。
- 待重点 review 11：**停掉了 n04-25 上的 bf16 combine 对照轮**，改跑 v2 开关全关的定位轮（P 回退未解决前 bf16 对照没有意义）。
- 嫌疑（待验证）：#70331 的 CU-mask 通信流在 K=3 + 32k 步时挤占 GEMM 的 CU；SPF + 前瞻改变 P 批构成；amd_kernels 路由默认开启（官方 recipe 只在 DEP8 点开）；新 nightly / aiter 0.1.30 的 P kernel 回退。
- **v0 baseline（新 main，无任何 PR；n01-29 重跑）：588,658 tok/s/GPU**，TTFT p50/p90 36.32/49.99 s，交互 39.2/33.8，P 排队均值 32.7 s，P 每请求 prefill 1.447 s，D KV p90 0.68；门禁 gsm8k 0.960 PASS。→ 新基础栈本身 P 每请求就比 k39-AUS（0.984 s）慢约 47%；v2 在 n04-25 为 1.465 s（≈ v0），n05-29 为 1.227 s。初步判断：主要回退在新基础栈 / 或 PR 在引擎里未起作用，需要同节点证据。
- 待重点 review 12：在 n01-29（baseline 跑完后空闲）上做 **P kernel 诊断**：v2 PR 全开 vs 全关，各一次 smoke + prefill torch profile（P 腿临时打开 rocprofiler 注册以得到 GPU kernel；不计分）。
- **P kernel 诊断（n01-29，v2 镜像，smoke 上 8 个 ~27.8k token 的新请求，P 腿开 rocprofiler）**：PR 全开时 P 每个 ~27.8k token 步约 141–166 ms，全关约 224 ms（−37%）。FP8 combine（`_dequant_sum_kernel` / `_quant_kernel`）、MXFP4 dispatch quant（`dynamic_per_group_scaled_quant`）的 kernel 都在跑；fused_moe 调用数 1094 vs moe_forward 854（全关 685 / 685），说明 split 在生效。→ **PR 在 P 上有效**；AgentX 下 P 每请求慢的原因不在这些 PR 覆盖的路径，而在长上下文（前缀命中后的注意力 / indexer / Engram / UMBP 加载）或调度。
- 待重点 review 13：在 n01-29 跑 **AgentX 诊断轮**（v2 全开 + P rocprofiler + STEPLOG=1 instr 观测 + PROFILE_AT=1200），拿真实 AgentX 负载下的 P 步分解，与 k39-step-breakdown 对比。该轮因开了 rocprofiler / steplog 不计分。
- **同节点 n04-25：v2 全关 551,106 vs v2 全开 572,687（+3.9%）**；P 每请求 prefill 1.541 → 1.465 s（−5%），TTFT p50 42.5 / 42.8 s。→ PR 在 AgentX 端到端只带来 ~4%（微基准里 MoE 路径 −37%），P 的大头不在这些 PR 覆盖的路径。
- AgentX 诊断轮（n01-29，预热阶段 steplog）：P 32k 满步 dt p50 528–532 ms（ctx_sum p50 79k），k39-AUS 节奏 442 ms（+20%，本轮开了 P rocprofiler，有额外开销）。待计分窗口 1200 s 的 GPU kernel profile 做逐项分解。
- 待重点 review 14：n04-25 空出后跑 **对照轮：旧镜像 k39（f05 原配置：054985cc1e03-nightly-9c1d45c2 + instr，旧 pipeline）**，同节点区分"新栈变慢"与"节点 / 集群当天变慢"（今天三台节点、两种镜像都在 550–700k，远低于 12-05 的 f05 820,846）。
- **16:30:33 两个 srun 步骤同时被 SIGTERM——更正：是抢占的宽限期信号**：jabowden 的 37788（QOS dcgpu-test，11 节点，1:15）16:35:58 开始，37734 / 37766 在 16:35:45 被 PREEMPTED 并自动 requeue（12:12:50 那次同理）。对照轮与诊断轮均中断、无结果。处理：对照轮重新启动；诊断轮的容器仍在跑，`scripts/manual_profile.sh` 手动在计分阶段 +1200 s 抓 profile；之后的 hold 作业改用 `scripts/hold_queue.sbatch`（队列 runner 在 batch step 内执行 `w/queue/run/*.sh`，不依赖登录节点进程），已用它替换 37733 → 37789。
- 之后：对照轮（q10）与诊断轮（q20）放进 `w/queue/run/`，由 37734 / 37766 的登录端 `queue_client.sh` 或 37789 的批内队列 runner 取用（谁先拿到节点谁跑）；每项先跑 `prep_node.sh`（节点检查、停外来容器、载入三个镜像、node_prime）。
- **steplog 对比（同等 32k 满步、按 ctx_sum 分桶）**：f05 k39 旧镜像 425 / 430 / 438 / 465 ms（ctx <50k / 50–100k / 100–200k / 200–500k）；v2 新镜像诊断轮（P 开 rocprofiler，有额外开销）531 / 526 / 537 / 587 ms → 约 +24%，且与上下文长度无关，说明是每步固定 / 按 token 的计算变慢，不是长上下文注意力。
- 节点：抢占后 37734 / 37766 / 37789 预计 12-08 01:10 起（jabowden 1 h × 8 节点链 + krhoward 21:00 / 22:25 / 23:55 的 8 节点作业）。队列顺序改为：q05 旧镜像 vs v2 的 P smoke GPU-kernel profile（同节点）→ q10 旧镜像 k39 对照（STEPLOG=1）→ q20 v2 全开（STEPLOG=1、无 rocprofiler，可与 q10 逐步对比）。
- **q05（n04-33，同节点）旧 k39 镜像 P smoke profile**：8 个 ~27.8k token 新请求，每步 ~150–180 ms（execute_context），kernel 合计与 v2 smoke（n01-29）同量级：GEMM2 243 vs 256 ms、GEMM1 203 vs 214 ms、sparse MLA 155 vs 140 ms。→ **新请求的 prefill 计算新旧镜像相当**；AgentX 下 P 满步 +24% 的来源在 smoke 测不到的部分（前缀命中的 UMBP 加载 / 保存、KV connector、多请求批、调度），待 q10 / q20 的同节点 steplog 对比。
- q05 同节点（n04-33）v2 smoke：GEMM2 264 ms（旧 243，+8%；split K=3 后调用 480 vs 300，小块效率略降）、GEMM1 231（旧 203，+14%）、sparse MLA 142（旧 155，−8%）、mHC 相同；NCCL kernel 合计 2.81 s vs 1.23 s（含等待；新增 FP8 a2a + 分块 AG/RS）。8 个请求端到端时延新旧相当。

## 12-08 03:20 对照轮结论：回退在新栈，不在节点
- **q10 旧镜像 k39（f05 原配置）@ n01-29：807,957 tok/s/GPU**（f05 820,846 的 −1.6%），TTFT p50/p90 4.76/10.55 s，交互 30.9/29.1，P 每请求 prefill 0.986 s，P 排队 4.2 s，P 节奏 442 ms、65.1k tok/s/rank、每步 6.7 个请求，D KV p90 0.99；门禁 gsm8k 0.980。
- 同一节点 n01-29 上 v0（新 main，无 PR）为 588,658、P 每请求 1.447 s。→ **节点正常；新栈（nightly c0e35334 + vLLM main）在 AgentX 下 P 每请求多花 ~47%**，PR 只补回 ~4%。
- 线索：新栈诊断轮的 P 满步 p50 是 1 个请求 / 步（旧 2 个，均值 6.7），推测每请求 P 现算的 token 变多（SWA 有界重放 / UMBP 命中未加载而重算 / 分块方式变化）。待 q20（v2 + steplog @ n04-33）算出每请求 P token 数与 q10 对比。
- 待重点 review 15：对照轮确认节点正常后，**撤掉重复实验**：q25（n01-29 上 v2 + steplog，与 q20 同配置）已开始 ~10 min 即停止，q15（n04-33 上旧镜像 k39 再跑一次）撤回。n01-29 改跑 **旧镜像 k45**（crusoe 的 arms / instr / tune，`w-k45run`），给真正的对齐目标一个 AUS 参照（k45 从未在 AUS 跑过；此前用 k39 只是因为它有 AUS 历史值 820,846、instr 现成，足以区分节点与新栈）。

## 12-08 03:45 用户指示：不跑 k45 参照，改为设计定位实验
- 已停 n01-29 上的旧镜像 k45（开始 ~5 min）。
- **服务端计数对比（AgentX 计分窗口，P rank0，`server_metrics_export.csv`）**：
  | | 旧 k39（n01-29） | 新 v0（n01-29） | 新 v2（n05-29） |
  |---|---|---|---|
  | P 每请求现算 token（kv_computed sum / n） | 4,874 | 5,419（+11%） | 5,470（+12%） |
  | 本地前缀命中 / 提示 token | 3.63e9 / 5.83e9 = **62%** | 1.46e9 / 4.20e9 = **35%** | 2.30e9 / 5.02e9 = 46% |
  | 外部（UMBP）命中 / 提示 token | 34% | 61% | 50% |
  | 总缓存命中 | 96.1% | 95.9% | 96.1% |
  | router kv-aware 预测命中块比例 | 63.3% | 60.9% | — |
  | P KV 容量（token） | 33.37M | 31.82M（−4.7%） | 31.60M |
  → router 预测的本地命中相近，但 **P 引擎实际本地命中从 62% 掉到 35–46%**，缺口由 UMBP 外部命中补上（需加载），且每请求现算 token +11–12%。主嫌疑：新 main 的混合 / SWA 前缀缓存保留与逐出逻辑变化（9c1d45c2 → main 1,188 个提交），本地块保留不住。
- **X1（n01-29，进行中）**：v2 u12 + P `--prefix-cache-retention-interval None`（SWA 检查点稠密保留）。看 P 本地命中率是否回升、每请求现算 token 与 P 每请求时间。
- **q20（v2 + steplog，n04-33）：703,909 tok/s/GPU**；P 节奏 p50 568 ms（旧 k39 442 ms，+28%），每步 32.3k token、7.4 个请求（旧 29k、6.7）→ P 55.8k tok/s/rank（旧 65.1k，−14%）；P 每请求现算 token 4,947（旧 4,874，+1.5%）；本地命中 47%、UMBP 外部命中 49%（旧 62% / 34%）；外部命中 token 2.49e9（旧 1.97e9，+27%）。→ 在 n04-33 上每请求现算量与旧栈相当，**慢在同等 token 的 P 步本身（+28%）**，与 smoke（无前缀命中）不慢对照，最可能是 UMBP 外部命中的加载在 P 步内（加载量 +27%）。
- **X2（n04-33，进行中）**：v2 u12 + P GMU 0.93 → 0.947，把 P KV 拉回 ~33.4M（旧栈容量），检验"本地缓存在 LRU 悬崖边、−5% 容量导致本地命中大跌"。与 X1（SWA 稠密保留，n01-29）并行。
- **吞吐波动的来源：P 本地前缀命中率**（同一 v2 配置 551k–704k）：n04-25（GEM）本地 23–27% → 551–573k；n01-29 v0 34% → 589k；n05-29 / n04-33 46–47% → 698–704k；旧 k39 62% → 808k。推断为正反馈：本地命中低 → P 步内 UMBP 加载多 → P 慢、排队长 → 会话轮间隔长、逐出多 → 本地命中更低；新栈 P KV 容量 −4.7%（同 GMU 0.93 下非 KV 多占 ~4 GiB）把系统推到临界点附近。GEM 节点（n04-25）本地命中尤其低；更正：用户指出 crusoe 全程 GEM 模式仍能跑到 ~840k（旧镜像），GEM 本身不是原因，n04-25 的低命中更可能是正反馈下的单次落点（需同节点重复验证）。之后关键对比同节点至少重复 2 次。
- X1 门禁：gsm8k 0.985、needle 32/32 ×3，PASS。
- **找到 KV 容量少的原因：amd_kernels 默认开启**（日志对比，无需新实验）：新 main 在 gfx950 上默认启用 amd_kernels 路由（P / D 日志：`amd_kernels routes (deepseek_v41): rope_insert, norm_dual, compressor, kv_score, dense_gemm, wq_b, indexer, sparse_mla, wo_a, wo_b, ...`，`shared expert on 40` 层），额外持有权重布局：Model loading P 150.65 → 155.08 GiB、D 149.41 → 153.85 GiB（各 +4.4 GiB），同 GMU 下 P KV 33.37M → 31.6–31.8M、D KV 70.8M → 68.0M（旧栈 D KV p90 0.99，是 c1152 的上限之一）。官方 MI355X recipe 只在 DEP8 点开 amd_kernels，其他点都关。
- 待重点 review 16：**停掉 X1**（SWA 保留策略；旧栈同为默认 0，嫌疑下降），n01-29 改跑 **X3：两腿关 amd_kernels（`--kernel-config '{"amd_kernels":{"enabled":false}}'`）+ P `--kv-cache-metrics`（块寿命 / 逐出前空闲 / 复用间隔直方图，采样 5%）**。注意：关 amd_kernels 也会关掉 D 的 FlyDSL sparse MLA 路由（第 10 项），需在结果里一并评估。
- 调试手段（回应用户）：除换配置外，改用可观测指标定位——vLLM 自带 `--kv-cache-metrics`（新旧镜像都有）、P / D 启动内存行（Model loading / non-torch / peak activation）、服务端 prefix 计数（本地 / 外部命中、每请求现算 token）、steplog、P /metrics 10 min 采样。
- **05:46 X2 / X3 同时以 pipeline rc=1 结束：/perf_apps 写满（79T 已用，剩 4.6 GB）**，输出文件末尾出现 NUL 字节。我今天新增约 93 GB 镜像 tar + ~10 GB 日志；已删除被 v2 取代的 v1 tar（31.8 GB，`infera-vllm-dsv41_1d3e10b43284-…tar`），现剩 ~35 GB。待重点 review 17：/perf_apps/liyingli/images 下 11 月的两个 sglang tar（各 65 GB）是否可删，由用户决定；v0 / v2 / 旧镜像 tar 仍在用。
- X2 部分数据（计分阶段前 ~20 min，10 min 采样）：P 本地命中 50–51%、外部 45–46%（q20 全窗口 47%）→ P KV 补回 33.4M 只小幅改善，不是回到 62% 的主杠杆。
- 37766（n01-29，剩 1.6 h，不够一轮）已提前释放；n04-33 重跑 X3（`x3b`：两腿关 amd_kernels + P kv-cache-metrics）。

### 12-08 07:00–07:40 定位：本地前缀命中是"平衡点"问题，不是 vLLM 前缀缓存代码改动
- tar：已删 v1 及两个 sglang tar（/perf_apps 现余 ~150 GB），磁盘告警阈值 40 GB。
- 代码比对（9c1d45c2 vs main 899943466f，子代理逐文件）：本地查找 / 哈希 / BlockPool 驱逐顺序 / KV 事件 / 加载后缓存 / UMBP 事件在 DSV4.1 配置下功能一致；main 的变化（EAGLE drop → lookahead hash、Mooncake backoff、defer_block_free、新驱逐钩子）每请求至多差 1 块或在本配置下不生效。**排除"代码改动直接降低本地命中"**。
- 也排除：router / DP rank（两栈 P 均按 ranks=2 注册、发 rank 头；旧栈 P 同为 Rust 前端；Rust 前端按头选引擎）；router KV 事件丢失（告警计数相同）；SPF（旧 k39 也开 `p_spf`，v0 无 SPF 仍 34%）；节点（旧 k39 与 v0 同在 n01-29：62% vs 34%）；P 占用块（kv_cache_usage 均 7–8%）。
- 计分窗口逐 10 min 本地 / 外部命中（`logs/hit-series-1208.txt`，aiperf 每秒切片）：旧 k39 57–64% 平稳；v0 27–45%（均 34%）；v2 n04-25 12–40%（23%）；n05-29 / n04-33 40–52%（46%）。**每轮在开跑时落在一个平台并保持整窗口**。x3b（amd_kernels 关，P KV 32.49M）计分段 43–49%，与 v2 相当。
- x3b 驻留指标（P 5% 抽样）：被逐出前平均空闲 40 s，复用间隔均值 31 s；工作集 ~71M token/rank（576 会话 × ~124k）≫ 本地 31–33M。推断：本地 LRU 处在悬崖边（未命中率 ≲45% 时一轮周转能装下），未命中 → 整段前缀重新分配 → 更多驱逐 → 正反馈；P 排队旧 58 / 新 240 每 rank（排队 4.2 s → 21 s）。容量补齐（X2 51%、x3b ~46%）不能回到 62% → 触发点更可能是 P 在 AgentX 下每步更慢（+28%，与 KFD eviction ×7、pgmigrate ×3 一致），**尚未证实**。
- 待重点 review 18：37813（n01-29，6 h）排 **q30 同节点对照**：旧 k39 → 新 v2 u12，均加 P `--kv-cache-metrics`（arms `k39-kvm.sh` / `u12-kvm.sh`）；37789 开跑后自动放 **q31 反序**（新 → 旧），同时回答"首轮偏慢是否与镜像无关"。两轮约 5.2 h，37813 到期 13:00，第二轮偏紧（接受风险，失败则在 37789 补）。
- **x3b 结果（n04-33，两腿关 amd_kernels，P KV 32.49M）：698,935 tok/s/GPU**，TTFT p50/p90 21.6/39.7 s；P 本地命中 48%（各 10 min 40–52%）、外部 48%；P 节奏 p50 566 ms。与 amd_kernels 开的 v2（698–704k、46%）无差别 → **amd_kernels / 4.4 GiB 权重不是回退原因**。驻留：lifetime 均值 39.8 s、逐出前空闲 26.1 s、复用间隔 11.0 s（5% 抽样 n=4.61M 次逐出）。
- **否定"host 内存压力是触发点"**：各轮 compact_stall / pgmigrate 与吞吐不相关——v2 n04-25（最慢 573k、本地 23%）压力最低（compact_stall 21、pgmigrate 3.86M、KFD 8 次 18.8 s）；n05-29（698k）pgmigrate 29.4M；x3b（699k）compact_stall 4,034。前面"KFD ×7 / pgmigrate ×3 与 P 变慢一致"的推断撤回。
- 剩余线索：同为 ~33.4M KV，新栈本地 51%（X2）vs 旧栈 62% → 新栈"有效前缀容量"更小或每 token 周转的块更多（推断：混合模型非 full-attention 组的块以已缓存空闲态占 LRU）。q30 两轮均开 `--kv-cache-metrics`，对比每计算/加载 prompt token 的逐出块数与空闲分布。
- router 预测 vs P 实际（aiperf 导出，计分窗口）：router 预测命中块占比各轮 60.3–63.3%（旧 k39 63.3%、v0 60.9%、v2 60.3–62.0%、x3b 61.8%），旧栈 P 本地 61.8% ≈ 预测，新栈 23–48%，缺口全部变成 UMBP 外部命中。KV cache 组布局新旧相同（`(32, 32, 32, 32, 128, 8)`）。
- **P-only 前缀缓存微实验（n04-33，`scripts/cache_eq_test.sh` + `cache_eq_client.py`）**：单引擎 DP2（GPU 2,3，同卡串行）、无 KV connector、无 spec、`--kv-cache-memory-bytes 1.1e9`（两版均报 150,474 token/rank）、48 会话 × 10 轮 × 每轮 +6,144 token、会话按 `X-data-parallel-rank` 固定。**新旧逐轮完全相同**：第 1 轮 50.0%、第 2 轮 35.4%（理想 66.7%）、第 3–9 轮 0%（LRU 抖动），总 3.8%（`logs/cacheeq-{new,old}-1g1-nospec.txt`）。4.37e9 时新版 10 轮全理想（81.8%）。→ **vLLM 前缀缓存本身（查找 / 驱逐 / 容量）新旧无差别**；回退在 P 与 connector（UMBP / Mooncake）的交互或真实负载时序。注：单卡 DP1 放不下（模型加载 281 GiB），两个镜像的 GPU 编号映射不同，须同卡串行。
- 接着：新版开 dspark spec（lookahead 哈希）同序列，对比无 spec。
- 新版开 dspark spec（lookahead 哈希）同序列：t2 34.9%（无 spec 35.4%），总 3.7%（3.8%）→ **lookahead 哈希排除**。
- **接 UMBP（embedded，60 GB）后新旧出现差别**（同序列、同 1.1e9 KV、同卡串行；`logs/cacheeq-{new,old}-1g1-umbp.txt`），本地 / 外部：
  旧 t2 62.7/4.0、t3 31.1/43.9、t4 0/80.0、t5+ 0/理想，总 7.5/74.3；新 t2 47.6/19.1、t3 15.2/59.8、t4 4.2/75.8、t5+ 0/理想，总 5.9/75.9。本地+外部均 = 理想；耗时相当（62 s / 59 s）。
  → 差别**只在 vLLM ↔ UMBP connector 交互**（无 connector 时逐轮相同），且只在工作集刚越过本地容量的几轮出现——AgentX 的 P 恰长期处于此状态，推断经正反馈放大为 62% vs 23–48% 的平台差（待回退实验证实）。已派子代理比对 umbp/ 与 scheduler 的 connector 路径（加载后缓存、store 后释放时机 / LRU 位置、计数归属）。
- **q30 旧栈轮（n01-29）：801,788 tok/s/GPU**（复现 807,957），本地 61.6% / 外部 34.4%，router 预测 63.3%；驱逐（5% 抽样）n=4.68M、lifetime 39.8 s、逐出前空闲 24.7 s、复用间隔 9.1 s（复用 1.58M 次）——与新栈 x3b（n=4.61M、39.8 s、26.1 s、11.0 s、1.36M）几乎相同：**两栈驱逐量 / 寿命一样，新栈只是本地复用更少**。P 节奏 443 vs 566 ms。
- **10:00 37813 被抢占**（q30 新栈轮过 gate 后中断）；37813 自动重排（预计 13:30）。q30 归档为 `preempted-after-old`；**q31（同节点 新→旧）直接放入队列**，37813 / 37789 谁先跑谁取（待重点 review 19）。
- UMBP 微实验后续（n04-33）：新版重复跑与首跑**逐轮逐位相同**（确定性）；新版关 `supports_transfer_polling`：t2 51.6/15.1、t3 0/75、总 4.6/77.2——变了但不趋向旧版 → polling 不是（唯一）原因；新版挂旧 `umbp/worker.py`：与新版完全相同 → worker 排除；旧 umbp 整包 / 旧 `umbp/scheduler.py` 挂入新版均因 API 删改无法启动（`is_mamba_align_group`、`is_eagle_group`、`get_kv_cache_coordinator` 新签名）。
- 下一步：子代理把旧版 UMBP scheduler（及必要的核心路径）的行为差异逐项移植回新版文件（`w/tmp/umbp-bisect/`，每个候选只改一处），下一台节点上逐个跑确定性微实验（每个 ~7 min），先于 q31 的 AgentX 轮执行（不与生产轮并跑，避免 card1 GTT 叠加）。

### 12-08 13:30–15:30 UMBP 微实验二分：差别来自传输完成时机（时序），不是缓存 / 调度逻辑
同序列（DP2、KV 1.1e9 B、UMBP embedded 60 GB、48 会话 × 10 轮），t2 / t3 本地 / 外部 %，挂载候选文件到新镜像（`tmp/umbp-bisect/`，README 有逐项说明）：
| 配置 | t2 | t3 | 总 |
|---|---|---|---|
| 旧镜像 | 62.7 / 4.0 | 31.1 / 43.9 | 7.5 / 74.3 |
| 新镜像（重复两次逐位相同） | 47.6 / 19.1 | 15.2 / 59.8 | 5.9 / 75.9 |
| 新 + store/load 当步同步完成（p01） | 46.6 / 20.1 | 6.4 / 68.6 | 4.8 / 77.0 |
| **旧 + 同上（p01）** | **46.6 / 20.1** | 12.1 / 62.9 | 5.2 / 76.6 |
| 新 + 旧 UMBP scheduler 全部行为（c01–c06） | = 新 | = 新 | 5.9 / 75.9 |
| 新 + 关 polling | 51.6 / 15.1 | 0 / 75 | 4.6 / 77.2 |
| 新 + 关 polling + 旧 scheduler | = 关 polling | | 4.6 / 77.2 |
| 新 + 不合并加载拷贝（embedded c01） | 47.6 / 19.1 | 17.3 / 57.7 | 6.2 / 75.6 |
| 新 + 关 polling + embedded c01 | 57.1 / 9.5 | 15.8 / 59.2 | 6.1 / 75.7 |
| **新 + 关 polling + embedded c01+c02（MORI 默认水位 0.9/0.7）** | **62.7 / 4.0** | 33.7 / 41.3 | 7.7 / 74.1 |
- 结论（微实验）：两版在 store/load **同步完成**时完全一致；差别由新栈 3 处改变传输完成时机的改动叠加造成——vLLM main 的 KV transfer polling（`supports_transfer_polling`，更早报告完成）、UMBP embedded 合并相邻加载拷贝（加载更快）、embedded DRAM 水位默认 0.99/0.97（旧 MORI 0.9/0.7）。三者全回退 = 旧版。机制（推断）：完成时机决定被 store 钉住的块何时、以何顺序回到空闲队列；本负载为"工作集超容量的循环复用"，严格 LRU 最差，旧时序恰好偏离严格 LRU、保住更多前缀。**新栈代码没有"坏"的地方，是时序把 P 推向更接近严格 LRU 的逐出顺序。**
- 生产映射：生产 UMBP 为 standalone（不走 embedded.py），故只有 polling 一项直接对应（MultiConnector 在任一子 connector 不支持时整体关 polling）。
- 待重点 review 20：37789（n02-25，14:59 起空转 27 min 才发现，已用上）同节点 A/B：q32 u12 + 关 polling → q33 u12 原样 → q34 u12 + 关 polling 复测（各 ~2.3 h）。37825 到期前被抢先取走 q32，已 scancel 37825 并把 q32 交回 37789；q33/q34 加了"剩余 < 3 h 放回"保护。
- **q31 同节点新旧（n01-33，新先旧后）**：新 u12 **715,425** tok/s/GPU（TTFT 19.8/36.3 s，P 本地 47.7% / 外部 48.4%，router 预测 60.6%，P 节奏 p50 552 ms，56.7k tok/s/rank）；旧 k39 **819,807**（TTFT 4.85/11.3 s，本地 61.9% / 34.2%，预测 63.7%，节奏 435 ms，65.9k tok/s/rank）→ **同节点 −12.7%，旧栈为后跑轮，排除"首轮偏慢"与节点因素**。驱逐（5% 抽样）新 4.72M / lifetime 37.9 s / 空闲 25.0 s / 复用 1.40M；旧 4.77M / 39.3 s / 24.2 s / 1.62M——同驱逐量，旧栈本地复用多 16%。host 压力新轮更高（compact_stall 1549、KFD 28 次 74.9 s；旧轮 265、8 次 4.9 s），但前面已证明压力与吞吐不相关。
- q32（n02-25，u12 关 polling）gsm8k 0.980 但 needle@64k 31/32（1 条 runaway 到 8191）→ 门禁失败、无 AgentX 数据；判为偶发（polling 只改完成上报时机，不改计算），补排 q35 重复。37789 队列：q33 u12 原样（对照，18:15）→ q34 / q35 关 polling。磁盘回升到 158 GB。

### 12-08 18:00–20:30 根因转向：新栈 P 满额步本身慢 ~100 ms（与缓存无关）
- q33（n02-25，u12 原样）**711,989**，本地 48.1% / 外部 48.1%（与 n01-33 新栈 715,425 / 47.7% 一致，跨节点可复现）。
- q34（u12 关 polling）20:05 被抢占（AgentX 82 min 时）；已跑部分 P rank0 满额步均值 576 ms vs q33 568 ms → **关 polling 不改善生产 P**（与微实验只关 polling 小幅变化一致）。q35 暂缓（移回 stage）。
- UMBP standalone 运行时新旧几乎相同（diff 17 行，仅阻塞计数缓存）→ 生产侧时序差异不在 vLLM UMBP 代码。
- **同节点 n01-33 steplog（rank0，满额 32,768 token 步，按 ctx_sum 分桶）**：旧 427 / 447 / 453 / 505 / 606 ms，新 523 / 540 / 556 / 614 / 700 ms（ctx 0–200k / 200–400k / 600–800k / 1.2–1.4M / 2.0–2.2M）——**各上下文档新栈恒定 +90–110 ms（+22% @ ctx<200k，几乎无复用）**。→ P 计算本身回退，是起点；本地命中下降是时序放大环节（推断）。微实验（每步数千 token）新栈不慢（56 vs 61 s），smoke profile（每 rank ≤16k token/步）也看不出 → 回退与满额 32k 步 / DP2 MoE 通信规模相关（推断，嫌疑：新基础镜像 ROCm 10.1 的 RCCL / aiter / attention 后端）。
- 对等性更正：旧 k39 含 k02 `p_smla_rope`（第 8 项，未进 u12）与 vendored aiter#7997；k02 当时实测 P 满步 272→262 ms（16k 量级），按 32k 估 −10–20 ms，解释不了 ~100 ms。第 13 项为 D 侧。
- 待重点 review 21：新增 pipeline `STEP_BENCH` 模式（新旧两条 pipeline，写新文件 + mv）：smoke 后直接向 P 两 rank 各发 2 路不复用 32k prompt × 240 s，steplog 量满额步；q22 同节点 旧→新→旧（生产 arm 原样，GATE=0）。37789 重排后预计 12-09 04:25 才起，另提交 2 h hold 37860；37813 已在剩 1.1 h 时 scancel（q34 被保护放回）。

### 12-08 20:00 – 12-09 03:30 满额步基准：新栈在纯满额步上不慢；夜间两次抢占
- STEP_BENCH（生产 arm 原样，smoke 后直接向 P 两 rank 各 2 路不复用 32k prompt × 240 s，以客户端吞吐为准）：
  旧-a（n06-25）68.6k tok/s/rank；新-b（n01-33）**62.9k**；旧-c（n01-33，新-b 之后）**57.2k**。同节点新 ≥ 旧 → **AgentX 中"同 token / 同 ctx 新栈每步 +~100 ms"在纯满额步上不复现**；跨节点 / 先后顺序波动大（旧 57–69k）。
  → 推断修正：每步变慢只出现在 AgentX 场景（同时有 UMBP 加载 DMA、Mooncake 发送、长上下文），与本地命中低 → 外部加载多（50% vs 34%）相互放大；不是新基础镜像的纯计算回退。待确认：按步统计外部加载量与步长的关系。
  注：steplog `dt_ms` 列在此负载下（异步调度）不是 GPU 步长（32k 步 100–190 ms 与吞吐不符），AgentX 分桶分析里同列数值需复核（相对比较仍成立，同口径）。
- 抢占：37860 20:48（n06-25，旧-a 后）、37789 20:05（n02-25，q34 AgentX 82 min）与 01:53（n03-33，q34 gate 后）——12-08 起共 4 次。q34 已第 3 次放回队列；37860 于 01:20 到期（q22b 完成，q34 被保护放回）。
- 待重点 review 22（12-09 04:20，用户指示短 hold 跑"能快速 root cause 并解决"的 debug 实验）：提交 5 h hold **37906**，04:27 在 n10-29 起跑。q10：同节点 新 u12 → 旧 k39，生产 arm + P 开 GPU kernel 记录（pdiag），GATE=0，计分窗口第 900 s 抓 P 5 s / D 3 s torch profile，每 5 min 采本地 / 外部命中，steplog；抓完即停（不跑满 3600 s，每轮 ~75–80 min）。目的：直接看 AgentX 中新栈 P 每步多出的 ~100 ms 落在 GPU kernel、kernel 间空隙、DMA 还是 CPU 侧（调度 / connector）。剩余 ~2 h 视 profile 结果当场排修复验证轮。q34（关 polling AgentX）移回 stage。
- 12-09 06:00 debug 轮 1（新 u12-pdiag，n10-29）：计分窗口本地 42–57%（05:45–05:55，同前平台）；P / D profile 已触发，但 **P trace 未落盘**（D 两份 0.65 MB 已写；P 日志 "Profiler stopped successfully"，无错误）——推断 AgentX 负载下带 GPU kernel 的 P trace 导出在 stop 返回后还要数分钟，我的脚本在 D stop 后 2 min 即停栈把它打断（smoke 时 8 MB trace 在 stop 前已写完，所以此前没暴露）。处理：结束 q10 外层脚本（旧栈 pipeline 自成进程组继续跑），后台等旧栈 P trace 落盘（≤20 min）后再停；q11 = 新栈重跑并加"等 trace-p ≥2 份"后再停，旧栈收尾后放入队列（37906 到 09:27）。

### 12-09 06:00–09:40 AgentX 计分窗口内 P profile 对比：~100 ms/步 全部落在 kernel 实现差异上
- 更正：debug 轮 1 的新栈 P trace **并未丢失**（2 × ~8 MB，05:56 写完；`gzip -t` 通过）——我用 `ls … | head` 截断了输出误判为空目录，"浪费一轮"的说法错误。旧栈轮 07:11 抓到 trace（人工确认 4 份完整），该轮未被停止、跑满 AgentX：**807,779 tok/s/GPU**（n10-29，TTFT 6.6/14.9 s，本地 58–63%）。37906 08:58 被抢占（第 5 次）。
- 新栈 P GPU 忙碌 98.3%（无 >20 ms 空隙）→ 多出时间是 GPU 工作，不是 CPU / 等待。
- rank0 profiler 表按步折算（旧 12 步 / 新 10 步，依 moe_forward_shared 40 层/步），ms/步：FP8 combine quant + dequant 求和 旧 10.0 → 新 39.7（**+30**，PR #72385 的 `_quant_kernel` / `_dequant_sum_kernel` 比旧 instr `quant_kernel` / `dequant_add_kernel` 慢 3–5×）；RCCL 130.9 → 154.5（**+24**，次数相当，单次 0.78 → 0.97 ms，新栈 kernel 变体 `ncclDevKernelArgsStorage<512>` vs 旧 `<4096>`）；MoE sorting 21.2 → 43.8（**+23**，单次 ~2×）；FP4 dispatch 量化 旧 `_dynamic_mxfp4_quant_kernel_rt` 5.4 → 新 `aiter::dynamic_per_group_scaled_quant` 21.6（**+16**，#72388）；q-norm/RoPE 融合 2.3 → 15.6（**+13**，第 8 项 smla rope 未上）；其余 −6 → 合计 **≈ +100 ms/步**，与 AgentX 同 token / 同 ctx 步长差一致。
- 结论：回退来自我们为 upstream 重写的实现比旧 instr 慢 + 第 8 项未上，不是基础镜像；P 变慢后经"本地命中下降 → 外部加载增多"反馈放大为同节点 −12.7%。STEP_BENCH（同旧镜像 68.6k vs 57.2k）噪声大于差异，结论作废。
- 下一步（不需节点先做）：把旧 instr 的 FP8 combine / mxfp4 量化 kernel 移植进 #72385 / #72388；查 MoE sorting 单次翻倍（#72394 3 段 split 与旧 p_moe_chunk2 的 sorting / 通信粒度）；查 RCCL kernel 变体（ROCm 10.1 vs 消息切分）；第 8 项 smla rope 开 PR。节点到手后逐项同节点 profile + AgentX 验证。

### 12-09 10:00–12:20 修自己的 PR（不需节点的部分）
- **#72385（FP8 combine）根因**：移植时泛化成"量化全部行 + all_to_all 含发给自己 + dequant 运行时 world_size 循环"，instr 原版只量化对端行、send/recv 一对、dequant 只加一个 peer。修复（工作区 `upstream/vllm-up-fp8comb`，未提交）：只量化发往其他 rank 的行（kernel 内跳过自己那段）、all_to_all 自身切分 0、dequant `WORLD_SIZE` 编译期常量展开；通用于任意 rank 数 / 不均 token；单测补"跳过量化 == 前后两段分别量化拼接"逐字节断言。
  q05（37906 在 n02-29 短暂运行 10:54–11:30，随后第 6 次被抢占）kernel 对比，hidden 5120，每次 combine quant+dequant：16k token/rank 旧 instr **139.9 µs**、原 PR **244.7**、修复 **152.2**（−38%，仍比 instr 慢 9%，差在 dequant 91.7 vs 79.4）；1k / 4k 修复 37.5 / 37.9 vs instr 24.2 / 33.7。修复与原 PR 字节 / 求和逐位相同。生产 profile 中每次 dequant ~330 µs ≫ 微基准 ~97 µs → kernel 差只解释一部分，其余推断与生产中和通信 / 计算并发争用有关，待查。单卡 4 个 test_dequant_sum 通过；多卡 test_fp8_combine 1500 s 超时（我加了 `--network host`，原脚本无）——q07 在原 PR 提交与修复上各跑一次区分环境 vs 改动。ruff check / format 通过。
- **#72388（FP4 dispatch 量化）**：原用 AITER HIP `per_1x32`（为与 AITER 内部量化逐字节一致），比 instr 用的 Triton 运行时 M 变体慢 ~4×。AITER main 的公开 `aiter.ops.triton.quant.dynamic_mxfp4_quant` 中 M 为运行时参数（只 `EVEN_M_N` 为 constexpr），无需改 AITER。修复（`upstream/vllm-up-a4w4`，未提交）：预分配行主序 uint8 输出调用它，再 view 成 HIP 版同 dtype（fp4x2 / e8m0）。q06 验证：镜像 aiter 是否有该接口、多种 M 下与 HIP 字节是否相同（不同则须改 docstring 并补精度）、耗时、PR 测试、ruff。
- 待重点 review 23：该量化函数属 #71277，按用户 12-07 "不动 #71277/#71278"，修复作为 #72388 分支上的新提交；是否并回 #71277 由用户定。
- 待做：第 8 项 smla rope（rebase aiter#7997 + vLLM PR）；MoE sorting 单次 2×、RCCL 单次 +23% 需节点微基准（两镜像同输入）。
- 用户 12-09 决定（替代待重点 review 23）：**#71277 / #71278 不动**；MXFP4 dispatch 量化改 Triton 的修复等用户把 #71277 合入后，再在 #72388 上改（当前仅为 `upstream/vllm-up-a4w4` 未提交改动，不推送）。q06 照跑，只收集数据（Triton vs HIP 字节是否相同、耗时）。注意：#71277 有 `test_pre_quantized_values_match_aiter_quant`（预量化字节 == AITER 内部量化），若字节不同，届时 #72388 侧需要改说明并补精度。
- 第 8 项 smla rope 代码就绪（未推送、未开 PR、未上 GPU）：aiter `upstream/aiter-7997-rebase` 分支 `llying/sparse-mla-fused-q-rope`（b8f515608bb2，#7997 rebase 到 main eff012836，内核与 PR 逐字节，另加 qpos 对齐 / stride 检查 / q_norm_eps 测试）；vLLM `upstream/vllm-up-smla` 分支 `llying/dsv41-smla-fused-q-rope`（782af20641，复活 #67800：aiter 有 q_rope_positions 时 ≥ `VLLM_ROCM_AITER_SPARSE_MLA_FUSED_Q_ROPE_MIN_TOKENS`（2048）步只做 KV 插入、bf16 q 交给 sparse MLA；默认 pin 的 aiter v0.1.30.post2 无此参数 → 默认路径不变；amd_kernels decode 路由限 fp8 q，防混合步 bf16 decode 行算错）。我已审 diff（两处调用都传 positions）。q09 排队：aiter 新测 + 全文件、内核计时、vLLM 单测（有 / 无 overlay）。
- 待重点 review 24：smla rope 默认"aiter 支持即开启"（非 opt-in），env 名与 #67800 不同；aiter#9239 未合入，与本改动三处机械冲突（AITER_REBASE.md 有解法）。
- 待重点 review 25（12-09 15:20）：/perf_apps 余 16 GB。把旧任务目录（dsv41-opt-20261129/w/logs）中 44 个已分析轮次的 aiperf `server_metrics_export.json`（>100 MB，合计 ~33 GB）**gzip 压缩（可还原，不删除）**，保留当前定位用的 ctrl-k39 / rc-old / dbg-old / pstep 原样；nice/ionice 最低优先级单线程。另提交 2 h hold 37952 跑 q06–q09（37906 预计 20:55、37789 明 02:10）。

### 12-09 18:05–23:30 q06–q09 结果（37952 在 n02-21 18:05–20:05；我的等待只盯了 37906/37789，**漏看了 37952，节点空转 ~95 min**）
- q06 #72388 量化：Triton `dynamic_mxfp4_quant` 与 HIP `per_1x32` **字节不同**（~21% 码字），且 **Triton 更慢**（16k 行 52.4 vs 30.5 µs）；改 Triton 后 PR 测试 `test_dsv41_a4w4_experts_take_prequantized_rows` 失败 → **我"HIP 量化慢"的判断错误**，本地改动已撤回（从未提交 / 推送）。生产中该量化每次 grid 27308 行、p50 166 µs、最后一段 574 µs（见下）。
- q07 #72385：原 PR 多卡测试通过；**我的修复在 `pynccl.all_to_all_single` 抛 IndexError（某 rank 0 行时 `input_tensor[0]`）并让对端挂住** → q05 的超时是我的改动导致。修：pynccl `row_numel = input_tensor.shape[1:].numel()`（main 2026-10-30 引入的写法在空输入上越界）。q13 重测。
- q08 trace 每次调用：MoE sorting 新旧 **grid 相同、单次慢 2–6×**（aiter 版本差异推断）；RCCL 单次 887 → 1083 µs（`ArgsStorage<4096>` → `<5120>`）；**新栈 dequant 双峰：grid 10923 的 400 次 p50 105 µs，grid 10922（split AG/RS 最后一段）200 次 p50 1005 µs**；quant 同样最后一段慢 2–4×。推断：#72394 `SHARED_EXPERTS=1` 让 shared experts down-proj 与最后一段 RS 并行（旧 instr p_moe_chunk2 无此重叠，且 comm stream 高优先级），抢 CU → 每步仅 dequant 就 ~18 ms。q12（同节点 STEP_BENCH + 3 s profile）测 A 原样 / B `SHARED_EXPERTS=0` / C `SPLIT_AG_RS=0`。
- q09 第 8 项：内核计时 **32k token 每层省 309–391 µs（×40 层 ≈ 12–16 ms/步，与 profile 的 13 ms 一致）**，16k 省 108–173 µs；aiter 测试收集报错（被 tail 截断）、vLLM 测试缺 tblib（我的脚本漏装）；无 overlay 时 fuses_q_rope=False 正确。q13 重跑。
- 12-10 00:20 q12（n02-25，STEP_BENCH + 3 s P profile）：A 原样 59.5k、B `SHARED_EXPERTS=0` 59.9k、C `SPLIT_AG_RS=0` 58.8k tok/s/rank（同量级）。**B 最后一段 dequant 仍 975 µs → shared experts 重叠假设否定**。C（不拆分）dequant 32k 行一次 178 µs、零重叠；拆分时三段合计 ~1.2 ms/层。MoE sorting：拆分时 50 µs（重叠 85%），不拆分 9.6 µs（零重叠，≈ 旧栈 8.4 µs）→ sorting / dequant / quant 变慢来自与通信 stream 并发，而非 aiter 版本。新 RCCL kernel grid 4096–8192 block（旧镜像无 grid 记录）。新嫌疑（推断）：ROCm 10.1 RCCL 占满 CU，挤压并发计算；旧 instr 同样 3 段 + 并发却无此现象。q14：P `NCCL_MAX_NCHANNELS=32 / 16`。
- q13：**#72385 修复版多卡测试 8/8 通过**（pynccl 空输入修复有效）。第 8 项：aiter 测试收集失败于 overlay 缺 `op_tests.triton_tests.utils`（已从 v0.1.30.post2 补入 utils + attention 支持文件）；**vLLM `test_plain_fp8_fused_q_rope_matches_separate_q_pass` 在 overlay 下 2 项 FAILED**（无 overlay 时正确 SKIP）——q15 取完整 traceback + aiter 测试。37906 00:17 再次被抢占（第 7 次），q14 / q15 待下一节点。

### 12-10 03:30–04:30 用户追问后的纠偏：不打 patch 基线 + instr↔PR 全量审计
- 用户追问：两边都不打 patch 的基线没跑过；PR 与 instr 的等价性 / 速度对比只做了 #72385（及 #72388 的量化子步）。已补：q13b 同节点 STEP_BENCH + profile，新 = v2 镜像 PR 开关全关（u00-v0-main-pdiag），旧 = 旧镜像零 instr、同启动形态（新 arm `np-old-pdiag`，THP_OFF=1、UVA_VMM/DP_NEVER_PAUSE/AUX_PRIO 关）；旧 pipeline 也加了 STEP_BENCH 中途 profile（新文件 + mv，确认无运行中 pipeline）。
- 三个子代理并行审计（只读）：P 侧 MoE、D 侧 instr、非实现差异。**P 侧结论（审计 1）**：P MoE 路径与 instr 几乎逐一对应，唯一实质差异 = **#72394 的 comm stream 用 `hipExtStreamCreateWithCUMask` 复制计算 CU mask、无优先级参数 → 普通优先级**；旧 `p_moe_chunk2` 用 `torch.cuda.Stream(priority=最高)`。量化 / AG / dequant / RS 放在 comm stream 上的分配、事件顺序、最后一段 RS 在关键路径上，两边一致；MXFP4 all-gather 载荷与 AITER 分支一致（AITER 无额外量化 / sorting）；FP8 combine 打包行 5280 B 非 128 B 对齐（解释单卡 ~9%）；aux stream 优先级 #72381 与 instr 一致（新栈里 aux 高、comm 普通，旧栈两者都高）。另：按 `n*k//K` 切分，grid 10922 的是**第 0 段**而非最后一段（需按调用顺序复核）。推断：普通优先级 comm 上的 quant/dequant 与下一段专家 GEMM 交错被拉长 → dequant ~10×、quant 2–4×；sorting 变慢优先级解释不了（更可能是镜像库）。
- q14 改为：D P RCCL 通道上限 32；**F comm stream = 普通 torch 高优先级流（同旧 instr）**；G = 普通优先级流（无 CU-mask 队列）——实验副本 `w/tmp/commstream/split_ag_rs.{hi,normal}.py` 挂载覆盖镜像文件，不改 PR 分支。队列：q13b → q14 → q15。
- **D 侧审计（审计 2）**：同 batch（steplog-d rank0 FULL 图、无新请求步）新栈 D 步不慢，高负载反而快 ~5%（320–383 reqs/rank 69.5 vs 64.7 ms）→ 回退主因在 P。待 P 对齐后处理的 D 差异：① D KV −4%（加载 +4.44 GiB，推断 main 默认 amd_kernels；graph 实占 9.12 vs 预估 4.41 GiB）；② decode 图回放走 AITER bf16 自定义 RS，FP8 combine 实际只在 eager 步生效（旧 fp8_combine_g 无条件 FP8）→ 测 `AITER_CUSTOM_RS_MAX_SIZE=0`；③ DP rank 选择：旧 `INFERA_VLLM_DP_ENGINE_LB=1`（vLLM 负载均衡，rank 差 2.3），新由 router 指定（差 11.5 ≈ 4.7%）；④ sparse MLA decode >768 行回退 Triton（旧 FlyDSL 至 2048 行，~1.16×）；⑤ 草稿 MoE a8w4 + bf16 AG（#72389），3 层，小。cushion → #69230 等价但无运行期余量。
- **非实现差异审计（审计 3）**：基础栈 ROCm SDK 10.0.0→10.1.0、HIP/HSA 运行时 25e14349→4baa0670、torch 2.13→2.14、py3.12→3.14、aiter v0.1.29→v0.1.30.post2、MORI 1.2.3.post1→1.2.4、新增 FlyDSL 0.5.3 / amd-kernels；triton 同 commit。RCCL 版本两边日志都未打印（ArgsStorage 4096→5120 说明是不同构建）；两镜像及 kit 均**无任何 NCCL_* / RCCL_* 设置** → 通道 / grid 变化来自新 RCCL 默认调优。**新镜像额外 `ENV DEBUG_CLR_DEVICE_ORDERING_EDGE=2`**（vLLM Dockerfile.rocm_base:321，与 ROCPROFILER_QUEUE_INTERPOSITION=0 同处、无说明）。启动参数 / envs.py 默认值除 PR 开关外一致；vLLM main 相对 nightly 在 prefill 路径无 stream / 同步改动。aiter 新版日志：FlyDSL MoE tile_n 256→强制 128、9 个 bf16 GEMM 形状无调优表。
- **重要更正**：两边 P profile 都在 rocprofiler 队列拦截下抓取，日志明示"priority and CU-mask ... not preserved"——**profile 中旧栈高优先级 comm 流与新栈 CU-mask 流都被降为普通队列**，而新栈仍慢 ~10× → profile 里的差距不来自 stream 优先级，更指向 RCCL 构建 / CLR 设置 / HIP 运行时；优先级的作用只能在**不开 rocprofiler** 的运行中判断。另：steplog 的 wall 时间在异步调度下是 CPU 下发时间（STEP_BENCH 中 32k 步"间隔"仅 ~120 ms，而吞吐折合 ~550 ms），不能当步长。
- 新增 **q12b 双卡并发微基准**（`scripts/conc_bench.py`，新旧镜像各跑，约 20 min）：生产尺寸的 AG / RS / FP8 p2p 在高 / 普通优先级进程组上与 GEMM / 逐元素 kernel 并发，测各自单跑与并发耗时；变体 RCCL 通道默认 / 32 / 16、新镜像 `env -u DEBUG_CLR_DEVICE_ORDERING_EDGE`；首轮 NCCL_DEBUG=INFO 取 RCCL 版本 / 通道 / 协议。q14 改为**不开 rocprofiler** 的 A F G A（A 原样、F comm 流 = 普通 torch 高优先级流、G = 普通优先级流），以客户端吞吐判定。队列：q12b → q13b → q14 → q15。
