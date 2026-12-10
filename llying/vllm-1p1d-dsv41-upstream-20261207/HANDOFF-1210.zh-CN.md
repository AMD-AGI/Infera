# DSV4.1-Flash 1P1D upstream 对齐：交接（资产清单，12-10）

**给接手者：** 前一个会话的分析反复出错（多次把推断当结论，又被自己推翻）。本文件只交接**可用资产、原始数据、测量工具的已知缺陷、约束**，刻意不含任何原因分析或排查方案。同目录 `LOG.zh-CN.md` / `STATUS.zh-CN.md` 与 `dsv41-opt-20261129/UPSTREAM-STATUS-1207.zh-CN.md` 中的分析和结论**不可作为依据**（含大量被否定的假设），只在需要查某次运行的配置细节时参考。请独立设计排查方案。

## 1. 目标与差距（原始数字）
用 vllm-project/vllm main + upstream PR（不用运行时 instr 补丁）在 AUS MI355X 1P1D（P DP2 GPU 0,1；D DP2 GPU 4,5；UMBP 800 GB；DSpark k=2）复现旧栈（vLLM nightly 9c1d45c2 + instr 补丁，"k39"）的 AgentX c1152 吞吐，之后推 recipe（Infera `llying/example/vllm_1p1d_dsv41_flash`）。crusoe 上旧栈 k45 为 841,193。

## 2. 原始 AgentX c1152 结果（`summary.log`；tok/s/GPU，TTFT p50/p90 s）
| 时间 (UTC) | run | 栈 / arm | 节点 | tok/s/GPU | TTFT |
|---|---|---|---|---|---|
| 12-07 13:46 | u12-v2-fp8-rep | 新 v2 镜像，u12（全部 PR 开关） | n05-29 | 698,430 | 21.5/38.6 |
| 12-07 13:58 | u12-v2-fp8 | 同上 | n04-25（GEM MR 模式） | 572,687 | 42.8/64.8 |
| 12-07 15:20 | u00-v0-base | 新 v0 镜像（main + Mooncake PR，无我们的 PR），u00 | n01-29 | 588,658 | 36.3/50.0 |
| 12-07 16:23 | u00-v2-off | v2 镜像，PR 开关全关 | n04-25 | 551,106 | 42.5/58.7 |
| 12-08 03:20 | ctrl-k39-oldimg | 旧镜像 + instr（k39） | n01-29 | 807,957 | 4.8/10.6 |
| 12-08 04:06 | u12-v2-steplog | 新 u12 | n04-33 | 703,909 | 21.1/37.9 |
| 12-08 08:08 | x3b-noakr | 新 u12 + 两腿关 amd_kernels | n04-33 | 698,935 | 21.6/39.7 |
| 12-08 09:43 | rc-old-k39kvm-1st | 旧 k39 + P `--kv-cache-metrics` | n01-29 | 801,788 | 4.8/11.0 |
| 12-08 16:06 | rc-new-u12kvm-1st | 新 u12 + P `--kv-cache-metrics`（该节点首轮） | n01-33 | 715,425 | 19.8/36.3 |
| 12-08 18:05 | rc-old-k39kvm-2nd | 旧 k39 + kv-cache-metrics（同节点第二轮） | n01-33 | 819,807 | 4.9/11.3 |
| 12-08 18:22 | rc-new-u12-poll | 新 u12（q33） | n02-25 | 711,989 | 19.2/36.7 |
| 12-09 07:58 | dbg-old | 旧 k39，**P 整轮开 rocprofiler**（pdiag） | n10-29 | 807,779 | 6.6/14.9 |
gate（gsm8k / needle）各轮均通过，除 12-08 q32（needle@64k 31/32，未出 AgentX 数）。每轮目录：`<work>/logs/<run>-<node>/`，内含 prefill/decode.cmd、日志、`agentx-c1152/result/**/server_metrics_export.json`（aiperf 原始指标，含按秒切片）、steplog、（部分）trace。新栈 work = `/perf_apps/liyingli/bench_agentx/dsv41-upstream-20261207/w`，旧栈 work = `/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w`。

其他原始测量（未解读，自行判断是否有用）：
- AgentX 计分窗口内 P torch profile（P 开 rocprofiler，3–5 s）：新 `w/logs/dbg-new-smci355-ccs-aus-n10-29/trace-p/`（该轮抓完即停，未出 AgentX 数）、旧 `dsv41-opt-20261129/w/logs/dbg-old-smci355-ccs-aus-n10-29/trace-p/`；含 `*profiler_out.txt` 汇总表。
- STEP_BENCH（见 4）结果：`w/logs/pstep-*` 与 `dsv41-opt-20261129/w/logs/pstep-*`；客户端吞吐在 `summary.log` 的 `STEP_BENCH:` 行。
- P-only 前缀缓存确定性微实验结果：`w/logs/cacheeq-*.txt`（脚本 `w/scripts/cache_eq_test.sh` + `cache_eq_client.py`）。
- kernel 级对比：`dsv41-upstream-20261207/pr-work/moe-fp8-combine/kbench_vs_instr.py` 的结果在 `w/logs/q-q05-*-37906.log`；MXFP4 量化 HIP vs Triton 在 `w/logs/q-q06-*-37952.log`；第 8 项内核计时在 `w/logs/q-q09-*-37952.log`。

## 3. 可用资产
- **镜像**（`/perf_apps/liyingli/images/*.tar`，`docker load`）：旧 `infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2`；新 v2 `infera-vllm-dsv41:e2863375631b-nc0e35334-m89994346-p97866157`（基础 `vllm/vllm-openai-rocm:nightly-c0e35334`，vLLM main 899943466f + `kit/examples/vllm_1p1d_dsv41_flash/vllm-prs.txt` 中的 PR 提交）。v0 tar 已删（节点上可能仍有缓存）。构建：`dsv41-upstream-20261207/kit/examples/vllm_1p1d_dsv41_flash/build_image.sh` + `kit/deploy/docker/Dockerfile.vllm-main.dsv41`（基础镜像 + checkout 指定 vLLM commit + 编译 + cherry-pick 清单）；`w/../build_on_node.sh`。
- **kit**：Infera worktree `dsv41-upstream-20261207/kit`（WIP 分支 `llying/dsv41-upstream-wip`，含 router `--listen-backlog`、`INFERA_VLLM_THP_DISABLE`、decode LB 走 router #213），运行用独立 checkout `kit-run`（e28633756），不在被编辑的 worktree 上跑。
- **pipeline**：`<work>/scripts/run_aus.sh` → `pipeline_aus.sh`（起栈 → smoke → gate → golden 重启 → AgentX）；arm 文件在 `<work>/arms/`。新增 `STEP_BENCH=1`：smoke 后直接向 P 两 rank 各发 2 路不复用 32k prompt × 240 s，以客户端吞吐为准；`PROFILE_AT>0` 时第 60 s 抓 3 s P profile。旧栈零 instr arm：`dsv41-opt-20261129/w/arms/np-old-pdiag.sh`（带 rocprofiler）。
- **节点 / 队列**：hold 作业 `w/scripts/hold_queue.sbatch` 在节点上按名序执行 `w/queue/run/*.sh`（执行中移到 `running/`，结束到 `done/`，日志 `w/logs/q-<name>-<job>.log`、`w/logs/holdq-<job>.out`；抢占后需手动把 `running/` 条目移回 `run/`）。当前作业 37906（5 h）、37789（24 h）均 PENDING，估 12-10 06:48 起；**`run/` 故意为空**，节点到手由接手者决定用途（`stage/` 里是前会话的单点验证脚本，不必沿用）。`batch` QOS 频繁被抢占。llying-xmodel / precommit 等作业属用户其他会话，不碰。
- **分析工具**（`w/scripts/`）：`trace_kstats.py`（按 kernel 每次调用耗时 / grid / 与其他流重叠）、`hit_series.py`（P 本地 / 外部前缀命中按时间切片）、`router_pred.py`、`kvm_hist.py`、`conc_bench.py`（双卡通信 / 计算并发微基准，未运行过）。
- **PR 与代码**（均未推送；PR 列表与提交见 `vllm-prs.txt`；upstream draft PR 作者 llying-001）：
  - `upstream/vllm-up-fp8comb`（#72385）：修复已提交并推送到 fork 实验分支 `llying-001/vllm:llying/exp-moe-fp8-combine-fix`（bef7f914f1，基于 PR 提交 a2e9f8a155；**PR 分支本身未更新**）——只量化发往其他 rank 的行、dequant 编译期 world size、单测补断言、`pynccl.py` 中 `row_numel = input_tensor.shape[1:].numel()`（修复某 rank 0 行时 IndexError）。修改后多卡单测 8/8 通过；单卡 kernel 计时见 q05 日志。原 PR 代码另有工作树 `upstream/vllm-up-fp8comb-orig`。
  - `upstream/vllm-up-a4w4`（#72388，叠在 #71277 上）：干净。用户要求：**#71277 / #71278 不动**；#72388 的修改等用户合入 #71277 后再做。
  - `upstream/vllm-up-chunk`（#72394，叠在第三方 #70331 上）：干净。
  - 第 8 项（P sparse MLA 融合 Q RoPE）：vLLM 侧 `upstream/vllm-up-smla` 本地提交 782af20641；aiter 侧 `upstream/aiter-7997-rebase` 本地提交 b8f515608（aiter#7997 rebase 到 main）。vLLM 单测在 overlay 下 2 项 FAILED，未查。文档 `pr-work/smla-rope/`。**aiter 提交带了 Claude Co-Authored-By 尾注，推送前去掉（第三方仓库不加助手尾注，保留 Signed-off-by）。**
  - 其余 PR 分支见各 `upstream/vllm-up-*` worktree。PR 测试方案草稿 `pr-work/TEST-PLAN.md`，Pareto 方案草稿 `PARETO-PLAN.zh-CN.md`（未执行）。

## 4. 测量工具的已知缺陷（工具事实，非分析）
- P 腿 `ROCPROFILER_REGISTER_ENABLED=1`（profile 能看到 GPU kernel 的前提）**整轮生效**，rocprofiler 队列拦截时日志写明 stream 的 priority 与 CU mask 不被保留——此类运行的吞吐与并发行为不代表正常运行。正常运行设为 0（此时 torch profile 无 GPU kernel）。
- steplog（`VPD_STEPLOG_DIR`，`instr/vpd_steplog.py`）的 `wall` / `dt_ms` 在异步调度下记录的是 CPU 侧时间，不能直接当 GPU 步长（STEP_BENCH 中 32k 步 wall 间隔 ~120 ms，而吞吐折合 ~550 ms/步）。
- STEP_BENCH 客户端吞吐：同节点背靠背三组差 ≤2%；同一旧镜像跨节点 / 时间出现 68.6k 与 57.2k tok/s/rank。
- 新镜像起容器需同时设 `HIP_VISIBLE_DEVICES` 与 `CUDA_VISIBLE_DEVICES`（只设前者会落到别的卡）；两镜像 GPU 编号映射不同。单卡放不下完整模型（加载 281 GiB），单引擎实验需 DP2 两卡。容器内跑 vLLM 测试需 `pip install tblib`，并把 `/opt/vllm/vllm/*.so` 链接进挂载的工作树。
- aiper 的 `server_metrics_export.json` 只在 AgentX 正常结束时写出；中途停栈拿不到。容器写出的文件属 root，登录节点无法改动 / 压缩。

## 5. 约束（用户明确要求）
- 汇报区分实测与推断；推断不当结论、不驱动节点调度；用能同时排除一半可能性的实验，不逐个追猜想；不中途改方向。
- 每个脚本运行前完整审查；产物（如 trace）是否完整靠人工检查文件，不靠"等 N 分钟"。
- 登录节点不跑重任务，搜索只在项目目录；不原地改正在运行的脚本（写新文件 + mv）；不 force-push；不关闭 PR；#71277 / #71278 不动；改动先推 fork 实验分支，更新 PR 前给用户看数据；提交 `git commit -s`。
- 节点到手立即确认在执行；汇报简短、按事实。
- 环境细节：`/perf_apps/liyingli/bench_agentx/.claude/skills/dsv41-pd-aus-env/SKILL.md`（节点准备、已知故障）。
