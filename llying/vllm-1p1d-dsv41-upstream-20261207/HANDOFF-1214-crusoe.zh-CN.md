# DeepSeek-V4.1-Flash 1P1D 上游对齐：交接（12-14，供在 crusoe 上继续）

本文是入口。细节文档（Infera 仓库 `dev/pd_opt/vllm_dsv41_agentx` 分支，目录 `llying/vllm-1p1d-dsv41-upstream-20261207/`）：

| 文档 | 内容 |
|---|---|
| `CONCLUSION-1211.zh-CN.md` | 820k 差距的根因（PR #72394 用 CU 掩码 HIP 流）、修复、整轮数据 |
| `PLAN-1212-k50.zh-CN.md` | 860k 对齐：方案、全部配对数据（第 6、8 节）、decode 重叠代码（第 7、8 节）、决策 ★22–★28 |
| `TEST-PLAN-PR-1213.zh-CN.md` | PR 对比测试（main vs main + PR）的方法、脚本、执行记录（含 A/A 对照） |
| `PR-RESULT-DRAFTS-1213.md` | 英文 Result 草稿（#72394 / #72385 / #72388）、为更新 PR 准备的 fork 分支、尾注清单 |
| `crusoe-pack/` | 本次搬到 crusoe 的文件（路径已改成 crusoe 的） |
| `../vllm-1p1d-dsv41-crusoe-20261202/QUEUE-METHOD.zh-CN.md` | crusoe 原有的"长作业 + 队列"用法 |

## 1. 现状（12-14 03:40）

**实测：**
- 820k 对齐完成：修复镜像 `infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1`（Infera `llying/dsv41-upstream-wip`
  3e836a927 按官方路径构建，运行时不打补丁）AUS 整轮 824,140 vs 同节点旧配方 820,303。
- 860k（crusoe P2D2 最好配方 k50）对齐：AUS 上旧栈 k50 两节点 832,758–847,006。上游配方的演进（每项同节点比较）：
  - u13（修复镜像 + `--long-prefill-token-threshold 8192`）、u14（+ 融合 Q RoPE 覆盖文件）：u14 / k50old 四组顺序平衡配对平均 0.989，差距在 D。
  - 旧栈 k50 去掉 decode 重叠（k50n）：比 k50old 低 1.1–1.6%，与 u14 持平 → 剩余差距 = decode 重叠的价值。
  - **u16（u14 + FP8 combine 跟进修复 + decode 重叠，覆盖文件）：n06-25 上 854,302，比同节点旧栈 k50（832,758 / 831,081）高约 2.7%**，
    D 每步快约 2 ms，精度门通过。这是同节点同一天、非同时的比较。
- decode 重叠代码：分支 `llying/dsv41-decode-moe-overlap`（main 上）/ `-stack`（镜像 PR 栈上），镜像内单测 18/18。
- PR 对比数据（最新 nightly 5a571ad7 vs 挂上 PR 文件，两组同时跑）：#72394 预填充 +16–20%；#72388 预填充 +17–18%、大批 decode +5–8%；
  #72385 预填充 +6–9%，落在 A/A 波动内（A/A 两组相同代码预填充差 −2.0% / +7.5%，decode 晚启动组低 0.6–0.8%），需用加长负载重测。

**推断（未验证）：** u16 的 D 改善大于旧栈 decode 重叠的价值，可能是 FP8 combine 取代 AITER bf16 reduce-scatter 与重叠叠加的结果。

## 2. 剩余任务（按优先级）

1. **u16 与旧栈 k50 严格配对**（同节点、背靠背；AUS 两次被抢占没跑完）。判读：u16 / k50old ≥ 1.0 → 860k 对齐确认，进入第 4 项；
   < 0.99 → 看 D 拟合（steplog），确认 D 上重叠生效（decode 日志有 `AITER MoE computes GEMM2 in 2 blocks ...`）。
   crusoe 有 k50 历史（837,729–863,378），可作额外参照。
2. A/A 加长版（`aal`）与 #72385 重测（`pr72385l`）：用 `pr_ab4.sh`（预填充 2048 条）。
3. 其余 PR 的对比：#72381、#72389（看 DSpark 接受长度）、#72384、#72396（mixed 负载看 TTFT）、融合 Q RoPE（`prrope`）。
   #72397 需要 UMBP 连接器的 P/D 部署，`pr_ab` 测不了，需另写。
4. 对齐确认后：按官方路径构建最终镜像（`vllm-prs.txt` 加融合 Q RoPE 与 decode 重叠；aiter 侧的融合 Q RoPE 需要镜像构建支持 aiter 补丁或等 aiter 发版），
   整轮确认后把配方推到 Infera `llying/example/vllm_1p1d_dsv41_flash`。
5. PR 更新（需用户先看数据并同意）：见 `PR-RESULT-DRAFTS-1213.md` 第一节。

## 3. 规则（用户原话要点）

- 登录节点不跑重任务；搜索只在项目目录内；不原地修改正在运行的脚本（改 = 新文件或"写临时文件 + mv"）。
- 不 force-push、不关闭 PR；#71277 / #71278 不要动；代码改动先推 fork 的实验分支，更新 PR 前先把数据给用户看；`git commit -s`。
- 第三方仓库（vLLM、aiter）的提交不带助手尾注（本环境会自动追加 `Co-authored-by`；用 `git commit-tree` 可避开，见 PR-RESULT-DRAFTS）。
- 汇报分开写"实测"和"推断"；推断不当结论，不拿推断决定节点用法；实验没跑完不中途改方向。
- 每个脚本运行前完整审查；产物（trace、日志）是否完整要人工检查文件确认。
- 别人的作业 / 会话（如 llying-xmodel、precommit）不要碰；节点上他人遗留的容器按惯例 stop（不 rm）。

## 4. 在 crusoe 上的准备（建议做法：单独的上游工作目录 W-up）

原因：crusoe 的队列由所在工作目录的 `env.sh` 决定 kit（REPO）和默认镜像；上游镜像应配上游 kit（AUS 上游轮用的是 kit e28633756 / 3e836a927），
旧栈 k50 仍用 crusoe 原工作目录（旧 kit 054985cc1、旧镜像）。同一个队列作业里用 `entry_main()` 调旧目录的 pipeline，就能同节点背靠背跑两轮。

1. 取文档与文件包：在 crusoe 的 repo 副本里 `git pull`（分支 `dev/pd_opt/vllm_dsv41_agentx`）。
2. 上游 kit：`git clone -b llying/dsv41-upstream-wip https://github.com/AMD-AGI/Infera.git /shared_nfs/liyingli/vllm-pd-dpsk/kit-up`（3e836a927）。
3. W-up：`cp -r /shared_nfs/liyingli/vllm-pd-dpsk/w/{scripts,instr,tune,InferenceX,run_queue.sbatch} /shared_nfs/liyingli/vllm-pd-dpsk/w-up/`，然后：
   - `w-up/scripts/env.sh`：`W=` 改为 w-up，`REPO=` 改为 kit-up，`IMAGE=` 改为修复镜像（见上）。
   - `w-up/run_queue.sbatch`：`W=` 与 `-o` 日志路径改为 w-up。
   - 把 `crusoe-pack/` 里的文件放进 w-up：`arms/*`、`overlay/*`、`ab/*`、`scripts/pr_ab4.sh`、`scripts/pr_ab_analyze.py`、`pr-work/`。
     **注意：** 包里的路径已替换为 `/shared_nfs/liyingli/vllm-pd-dpsk/w/...`（crusoe 原目录）；放进 w-up 时把这些路径再替换为 w-up：
     `sed -i 's#/shared_nfs/liyingli/vllm-pd-dpsk/w/#/shared_nfs/liyingli/vllm-pd-dpsk/w-up/#g' arms/*.sh ab/*.spec scripts/pr_ab4.sh`
     （u12 arm 引用的 decode MoE 调优表 `tune/dmoe/a4map4096to2048s` 用 crusoe 自己的那份，已随 `tune/` 拷进 w-up。）
4. 构建修复镜像（在 crusoe 计算节点上，需能访问 GitHub / Docker Hub）：
   `cd kit-up && VLLM_SOURCE=main HIP_VISIBLE_DEVICES=0 bash examples/vllm_1p1d_dsv41_flash/build_image.sh`，
   打印的 tag 应为 `infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1`；`docker save` 到 `/shared_nfs/liyingli/images/<tag 中 :/ 换成 _>.tar`。
   AUS n06-33 上实测约 6 分钟。构建后核对：`docker run --rm --entrypoint cat <tag> /opt/vllm/VLLM_BUILD_INFO`
   应列 22 个提交，含 `Split AG/RS: plain stream for the collectives when compute has all CUs`。
5. 队列：`w-up/queue/<Q>/`：
   - `010-u16-c1152.sh` 取自 `crusoe-pack/queue-entries/`（已设好 IMAGE、SP=python3.14、关掉 crusoe pipeline 默认的运行时补丁：
     THP_OFF / UVA_VMM / DP_NEVER_PAUSE / HOSTALLOC_LOG = 0，与 AUS 上游轮一致）。
   - `020-k50old-c1152.sh`：包里的版本是给 crusoe 原目录队列用的；放进 w-up 队列时末尾加
     `entry_main() { ( cd /shared_nfs/liyingli/vllm-pd-dpsk/w && bash scripts/pipeline_cr.sh ); }`，让它用原目录的 env.sh / kit / 旧镜像 / instr。
   - 提交：`sbatch -A amd-agentx -q amd-agentx-qos -t 2-00:00:00 -J lyl-dsv41-q-<Q> --export=ALL,QUEUE=<Q> w-up/run_queue.sbatch`。
6. 覆盖文件的基准核对：AUS 上每轮前都核对镜像里被替换文件与 `overlay/u16/base/` 一致（10 个文件；`q76` 脚本里有做法）。crusoe 上请在第一轮前
   用 `docker run --rm --entrypoint cat <tag> <路径>` 对比一次（镜像按同一 kit 提交构建，预期一致）。
7. PR 对比测试（`pr_ab4.sh`）：crusoe 作业只有 4 张卡，`AB_GPUS` 设为作业的 4 张卡（如 `AB_GPUS=$ROCR_VISIBLE_DEVICES`）；
   可写成队列条目的 `entry_main() { bash $W/scripts/pr_ab4.sh $W/ab/<spec>.spec <run> 0; }`（第二轮 SWAP=1）。
   需要 nightly 镜像 `vllm/vllm-openai-rocm:nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409`（`pull_image`）。
   GSM8K 由 kit 的 `accuracy_probe.py` 从 Hugging Face 下载；crusoe 若不能联网，用 env.sh 里的 `GSM8K_PARQUET` 转成 jsonl 后用 `--gsm8k-file`。

## 5. 已知坑（AUS 上实际遇到）

- **两个 vLLM 容器同时启动、`--ipc=host` 共享 /dev/shm、容器内 PID 相同** → `ncclCommInitRank` 报 `hipIpcGetMemHandle failed: invalid argument`，
  或测量异常（#72394 首轮 −3.1%，重跑 +20.1%）。`pr_ab4.sh` 已用 `--pid=host` 且第二组晚 90 s 启动。
- **A/A 偏差**：晚启动的一组 decode 低 0.6–0.8%；512 条预填充负载组间可差 7.5%（已加长到 2048 条）。
- **抢占**：作业被抢占后队列条目会留在 `running/`（AUS 的 hold 队列）；crusoe 的队列锁 / 自动重提交见 QUEUE-METHOD。
- **他人遗留容器占 GPU**：节点检查报 GPU 只剩十几 GiB 时，先 stop 这些容器。
- **镜像 aiter 版本**：修复镜像（nightly c0e35334 底）是 aiter 0.1.30.post2，融合 Q RoPE 的 aiter 覆盖文件按它做（`overlay/rope/aiter`）；
  最新 nightly 5a571ad7 是 0.1.31.post1，对应 `pr-work/smla-rope/overlay-aiter-v0.1.31.post1`。
- crusoe 特有：docker authz 禁 `--privileged`；首轮慢与主机内存碎片有关（按 prime 后 buddyinfo 的 order-10 空闲量筛节点，见 crusoe LOG 12-09）。

## 6. 文件包清单（`crusoe-pack/`）

| 路径 | 用途 |
|---|---|
| `arms/u12-full.sh u13-lpt.sh u14-rope.sh u16-dmo.sh` | 上游配方 arm（u16 = 最新；u13 → u12 链式 source） |
| `overlay/u16/` | u16 的 10 个 vLLM 文件（`vllm/`）+ 镜像原文件（`base/`）+ `SOURCE` |
| `overlay/rope/` | 融合 Q RoPE（修复镜像用）：vLLM 4 文件 + aiter 2 文件 |
| `overlay/pr*-main/` | 各 PR 在 nightly 5a571ad7 上的覆盖文件（`pr/`、`base/`、`SOURCE`；#72384 的冲突解决见其 `buffer_utils.resolved.diff`） |
| `ab/*.spec` | `pr_ab4.sh` 的 spec（aa / aal 为 A/A 对照） |
| `scripts/pr_ab4.sh pr_ab_analyze.py` | 对比测试驱动与结果分析（`AB_GPUS` 可配） |
| `pr-work/smla-rope/overlay-aiter-v0.1.31.post1/` | 融合 Q RoPE 的 aiter 文件（nightly 5a571ad7 用） |
| `queue-entries/010-u16-c1152.sh 020-k50old-c1152.sh` | 严格配对的两个队列条目 |

代码分支（fork `llying-001/vllm`）：`llying/split-ag-rs-plain-stream`、`llying/moe-fp8-combine-own-rows`、`llying/dsv41-smla-fused-q-rope-main`、
`llying/dsv41-decode-moe-overlap(-stack)`；Infera：`llying/dsv41-upstream-wip`（3e836a927，镜像配方）。
