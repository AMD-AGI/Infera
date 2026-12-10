# DSV4.1-Flash 1P1D upstream 对齐：交接（12-10 06:30 UTC）

前一个会话上下文过长、方向反复，本文件只写**实测事实 / 未知 / 已商定方案 / 当前状态 / 注意事项**。推断一律标"推断"。
详细过程在同目录 LOG.zh-CN.md（按时间，含多处后来被否定的假设，读时以后文为准）。

## 1. 目标
用 vllm-project/vllm main + 我们的 upstream PR（不用运行时 instr 补丁）在 AUS MI355X 上复现旧栈（nightly 9c1d45c2 + instr，"k39/k45"）的 AgentX c1152 吞吐（旧栈 AUS 同节点 ~808–820k tok/s/GPU，crusoe k45 841k），再推 recipe（Infera `llying/example/vllm_1p1d_dsv41_flash`）。记录目录：本目录；工作目录 `/perf_apps/liyingli/bench_agentx/dsv41-upstream-20261207/w`。

## 2. 实测事实（都有数据，路径见 LOG）
1. 同节点（n01-33）AgentX c1152：新栈 u12（v2 镜像 = nightly c0e35334 + main 899943466f + PR）**715,425**，旧栈 k39 **819,807**（−12.7%）；新栈在 n02-25 / n04-33 复现 698–712k，旧栈在 n01-29 / n10-29 复现 802–808k。P 本地前缀命中 新 ~48% vs 旧 ~62%。
2. AgentX 计分窗口内 P profile（n10-29，**两边都开 rocprofiler**）：新栈 P GPU 忙碌 98%，每步多 ~100 ms GPU 工作，分项（ms/步）FP8 combine quant+dequant +30、RCCL +24、MoE sorting +23、FP4 dispatch 量化 +16、q-norm/RoPE（第 8 项未上）+13。
3. #72385（FP8 combine，我写的）比 instr 慢：单卡 16k 行一次 combine 原 PR 245 µs / instr 140 µs；本地修复版 152 µs，字节与原 PR 一致；修复版多卡测试 8/8 通过（含 pynccl 空输入修复）。
4. 新栈中 sorting / dequant / quant 在与通信流并发时单次慢 2–10×，不并发时接近旧栈（如 sorting 9.6 µs vs 旧 8.4 µs）。**这些测量都在 rocprofiler 拦截下**（日志："priority and CU-mask ... not preserved"，即两边的 comm 流都被降为普通队列）。
5. 同 batch 下新栈 decode 每步不慢（高负载快 ~5%）。
6. 第 8 项 smla rope 内核：32k token 每层省 309–391 µs（≈ 12–16 ms/步）。
7. Triton `dynamic_mxfp4_quant` 与 AITER HIP `per_1x32` 字节不同（~21%）且更慢 → #72388 不应改 Triton（已撤回本地改动）。
8. 测量工具的已知缺陷：rocprofiler 注册（pdiag arm，`ROCPROFILER_REGISTER_ENABLED=1`）**整轮**降级 stream 优先级 / CU mask；steplog 的 wall 时间在异步调度下是 CPU 下发时间，不是步长；STEP_BENCH 吞吐同节点背靠背噪声 ~2%，跨节点 / 跨时间可达 ±10%。

## 3. 未知（核心问题）
第 2.4 条的并发变慢来自**代码**（vLLM main / 我们的 PR）还是**基础栈**（ROCm 10.0→10.1、HIP 运行时、RCCL 构建、torch 2.13→2.14、aiter 0.1.29→0.1.30.post2 等），各占多少。之前分别断言过两者，**都没有证据**。

## 4. 已商定方案（用户 12-10 认可的思路，可行性未验证）
三组分解，同节点、不开 rocprofiler、满额步基准（STEP_BENCH，见 5），各跑一次 + 一组重复测噪声：
- 组 1：旧代码（vLLM 9c1d45c2 + 旧 instr）+ 旧基础镜像 —— 已有镜像，跑过。
- 组 2：旧代码 + 新基础镜像（nightly c0e35334）—— **需新编镜像，可行性未调研**。
- 组 3：新代码（main + PR）+ 新基础镜像 —— 已有镜像 v2，跑过。
判读：组1→组2 = 基础栈贡献；组2→组3 = 代码贡献；两者可同时存在，相加应 ≈ 总差距（自洽检查）。
**组 2 的已知风险（未查）**：旧 vLLM csrc 能否在 torch 2.14 / ROCm 10.1 / py3.14 编译；旧 vLLM 调用的 aiter 0.1.29 接口在 0.1.30.post2 是否兼容；instr 的前置检查（如 `p_smla_rope` 校验 aiter 文件 blob、`d_smla_flydsl` 依赖特定 FlyDSL 文件）在新基础栈上会不会悄悄失效（失效则组 2 不再是"同一代码"）；旧 Mooncake / UMBP connector 与新镜像 Mooncake / MORI 1.2.4 是否兼容；旧 kit（054985cc）能否在 py3.14 运行。构建入口：`dsv41-upstream-20261207/kit/deploy/docker/Dockerfile.vllm-main.dsv41`（基础镜像 + checkout 指定 vLLM commit + 编译），需改为旧 commit 并处理上述问题。
**下一步应是先做组 2 可行性调研（不需节点）并给用户看，再决定是否编译。**

## 5. 环境与状态
- 作业：37906（5 h）、37789（24 h）均 PENDING，Slurm 估 06:48 起（jabowden 依赖链可能先占）。`batch` QOS 频繁被抢占（12-08 起 7 次）。37929/37930/37942/37945 等 llying-xmodel / precommit 是用户其他会话的，不碰。
- 队列机制：hold 作业（`w/scripts/hold_queue.sbatch`）在节点上轮询 `w/queue/run/*.sh`（按名序），运行中移到 `running/`，结束移到 `done/`；日志 `w/logs/q-<name>-<job>.log`、`w/logs/holdq-<job>.out`。被抢占后需手动把 `running/` 中的条目移回 `run/`。**当前 `run/` 为空（故意，等接手者决定）**；`stage/` 有 q12b（双卡并发微基准 `w/scripts/conc_bench.py`）、q13b（双不打 patch 基线）、q14（comm 流优先级 A/F/G/A）、q15（第 8 项测试），均为旧会话的单点验证，未必需要。
- pipeline：`w/scripts/run_aus.sh`（新栈）与 `dsv41-opt-20261129/w/scripts/run_aus.sh`（旧栈）；两者都新增 `STEP_BENCH=1`（smoke 后直接向 P 两 rank 各发 2 路不复用 32k prompt × 240 s，`PROFILE_AT>0` 时第 60 s 抓 3 s P profile）。arm 在各自 `arms/`；旧栈零 instr arm：`dsv41-opt-20261129/w/arms/np-old-pdiag.sh`（含 rocprofiler，判定吞吐时需去掉 `ROCPROFILER_REGISTER_ENABLED=1`）。
- 工具：`w/scripts/trace_kstats.py`（按 kernel 统计每次调用耗时 / grid / 与其他流重叠）、`hit_series.py`、`router_pred.py`、`kvm_hist.py`；微实验 `cache_eq_test.sh` + `cache_eq_client.py`（必须 DP2 两卡、同时设 HIP_ 与 CUDA_VISIBLE_DEVICES）。
- 代码（均**未推送**）：
  - `upstream/vllm-up-fp8comb`（#72385 分支 a2e9f8a155）：未提交修改 = fp8_combine 只量化发往其他 rank 的行 + 编译期 world size + 单测补断言 + `pynccl.py` `row_numel = input_tensor.shape[1:].numel()`。另有原 PR 工作树 `vllm-up-fp8comb-orig`。
  - `upstream/vllm-up-a4w4`（#72388）：干净，**按用户要求在用户合入 #71277 前不改**；#71277 / #71278 不动。
  - `upstream/vllm-up-smla`（第 8 项 vLLM 侧，本地提交 782af20641）与 `upstream/aiter-7997-rebase`（aiter 侧 b8f515608）：vLLM 单测在 overlay 下 2 项 FAILED，原因未查；文档 `dsv41-upstream-20261207/pr-work/smla-rope/`。
  - 注意：`aiter-7997-rebase` 的本地提交带了 `Co-Authored-By: Claude ...` 尾注；仓库约定第三方仓库（ROCm/aiter）不加助手共同作者尾注，推送前需去掉（保留 Signed-off-by）。
  - `upstream/vllm-up-chunk`（#72394）干净；comm 流优先级实验副本在 `w/tmp/commstream/`（未验证）。
- 镜像 tar：`/perf_apps/liyingli/images/` 保留旧（054985cc1e03-nightly-9c1d45c2）与新 v2（e2863375631b-...-p97866157），v0 已删。磁盘余量波动（16–430 GB，有他人写入）。

## 6. 规则（用户明确要求）
- 汇报区分"实测"与"推断"；推断不当结论、不驱动节点调度；用二分 / 互换实验划分可能性，不逐个追猜想；不中途改方向。
- 每个脚本运行前完整审查（路径 / 变量 / 等待与停止条件 / 产物完整性靠人工确认文件，不靠"等 N 分钟"）。
- 登录节点不跑重任务；搜索只在项目目录；不原地改正在运行的脚本（写新文件 + mv）；不 force-push；PR 不关闭；#71277 / #71278 不动；改动先推 fork 实验分支，PR 更新前给用户看数据。
- 节点一到手立即确认在执行；主动、简短、按事实汇报。
