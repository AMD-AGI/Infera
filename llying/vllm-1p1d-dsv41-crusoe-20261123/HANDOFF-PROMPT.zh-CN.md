# 交接 prompt（换集群 / 换会话时直接使用）

你接手 DeepSeek-V4.1-Flash 1P1D（P DP2 2 卡 + D DP2 2 卡，MI355X）Infera + vLLM 在 AgentX 上的吞吐优化。用中文汇报；先稳定性后吞吐；自主决策推进。

## 必读
- 仓库 `Infera-vllm-dsv41`，分支 `dev/pd_opt/vllm_dsv41_agentx`，目录 `llying/vllm-1p1d-dsv41-crusoe-20261123/`：
  - `HANDOFF.zh-CN.md`：逐轮记录与判定（第 12–13 节为最近进展；末尾是最新状态与事先预判）。
  - `ANALYSIS.zh-CN.md`：b3 瓶颈分析与方案清单；`EXPERIMENT.zh-CN.md`：早期实验与稳定性（4.11 节 KFD 撤队列）。
  - `arms/`（配置）、`instr/`（运行时补丁，env 开关 + .pth 注入）、`scripts/`（流水线、分析、构建）、`router_bin/`（router 包装脚本与参数）。
- router 改动在 `rust/router`（会话负载上限、KV 事件 medium 跟踪），提交 d17af2e54、418ffd51d。

## 当前最好结果（c768，同节点 A/B 证实的才算）
- b5 = b4 + `SESSION_AFFINITY=off`：≈547k tok/s/GPU（相对 AUS c640 基线 471,698 约 +16%）。等价路线：b4 + OffloadingConnector@VMM（严格会话绑定）≈547k。
- 逐项增益（同节点）：a4w4 +5.0%，shared expert 重叠 +2.1%，P FP4 dispatch +2.0%，P FP8 combine +3.0%，关会话绑定 +1.3%，OffloadingConnector（替代 UMBP，绑定开）+1.1%。
- 峰值并发 c768（c800 / c832 均更低）。节点间同配置差约 1%（P 满步可差 6%），只认同节点对照。

## 正在验证 / 下一步
- R40：b6m = 私有 CPU 层（OffloadingConnector@VMM）+ router 负载上限 + 媒介感知 router（看得到 CPU 层），对照 b4 + offload 严格绑定。目标：把 +1.1% 与 +1.3% 叠加。
  已知"私有 CPU 层 + 关绑定 / 负载上限"在 router 看不到 CPU 层时会崩塌（R33/R34/R39，现算 8.7–10.8%）。
- 其后：负载上限参数（router_extra_args_r110 / r150）；decode DP2 死锁残留（经典 HIP 图执行器下约 1/17，需 rocgdb 现场）；PP2（受 Mooncake 共享组不匹配与切分约束，暂停）。

## 方法与约束（用户要求）
- 先从实测数据找瓶颈，候选先做原理分析并写下预判，再跑；一次只改一个变量；同节点 A/B；组件指标优先、端到端确认；结论标"已证实 / 无效 / 证据不足"并给依据。
- 等 benchmark 时并行开发并静态检查下一项（代码审查、单测、构建、镜像内试跑）。
- 每个作业挂后台 waiter（结果 / 崩溃 / 退出）；不改正在被作业使用的脚本（复制新文件）；`git commit -s`，不绕过 hook；推送前确认。
- 只用计算节点做编译与验证。

## 换集群需要准备的东西（不在 git 里）
- 引擎镜像 `infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2`（crusoe 上的 tar：/shared_nfs/liyingli/images/）；或按 kit 054985cc1 + vLLM nightly-9c1d45c2 重建。rust:1-bookworm（构建 router）。
- 模型权重 DeepSeek-V4.1-Flash（含 config），InferenceX `bd334b4f` + agentx-harness 1.0.14 + trace `cc-traces-weka-062126`，gsm8k parquet。
- kit `Infera-dsv41-kit/examples/vllm_1p1d_dsv41_flash`（054985cc1）与集群包装 `cluster/cluster.<集群>.sh`（NIC、MR 模式、GID）；`scripts/env.sh` 的路径；sbatch 头（分区 / QOS / 账户）；`node_check.sh`（docker 组、spur 命令）。
- 二进制可重建：`instr/*.so`（`.c` 在仓库，umbp_vmm_pool 用 `build_umbp.sbatch`），router（`build_router.sbatch`）。
- 原始日志（crusoe 工作目录 logs/ 约 74 GB）未入库，关键数字在 HANDOFF；需要 trace 时去原集群取。
- vLLM 源码快照 `src-snapshots/vllm-9c1d45c2`（读代码用）。

## 常见坑
- `env.sh` 会重定义 REPO / KIT；构建脚本用 ROUTER_REPO。
- 同节点两作业会互杀容器（`wrap down`），串行提交并 `-x` 自己在用的节点；node_check 已拒绝"有自己作业的节点"。
- UMBP=0 时冒烟检查只有 7 项，用 pipeline17/18 并设 SMOKE_MIN_OK=7。
- 大块主机锁页内存必须走 HIP VMM 且 NUMA 交替（userptr / 单 NUMA 会引发 KFD 撤队列）。
- Errno 98（30090 端口）无害。
