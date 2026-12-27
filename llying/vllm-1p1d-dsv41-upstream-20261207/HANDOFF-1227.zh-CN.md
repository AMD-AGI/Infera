# DeepSeek-V4.1-Flash 1P1D 上游对齐：交接（12-27）

本文是入口，只读这一份就能接手；细节按第 8 节的索引去查。
分支：Infera 仓库 `dev/pd_opt/vllm_dsv41_agentx`（公开仓库）。本分支已合并 example 分支 `llying/ex-dsv41-n1225`，代码、文档、实验脚本都在这里。

## 1. 现状

**目标：** 最新 vLLM main + 我们的上游 PR，在 AgentX c1152 上达到旧栈水平（u16 六轮均值 847,824 tok/s/GPU，范围 839,043–856,251），然后更新上游 PR、推 example 分支、开 Infera PR。

**结果（实测）：** 三个计分轮均值 **831,252，比 847,824 低 2.0%**，低于当时定的达标线 839,043（旧栈六轮的最低值）。

| 轮次 | 节点 | 吞吐 tok/s/GPU | TTFT p50 / p90 | prefill 满步 | decode 步时 | GSM8K |
|---|---|---|---|---|---|---|
| N25-020 | v3-261 | 825,708 | 4.78 / 23.67 s | 488 ms | 65.9 ms | 0.965 |
| N26-010 | v3-261 | 862,384 | 3.54 / 12.36 s | 471 ms | 65.8 ms | 0.980 |
| N27-010 | v3-265 | 805,664 | 4.99 / 30.02 s | 500 ms | 67.2 ms | 0.965 |

每轮 needle 96 / 96，计分阶段 0 个请求失败。原计划的第四轮（N28，v3-225，可抢占队列）在 12-26 05:50 预热时被终止，应是被抢占，没有查到记录；没有补跑。

**#72396 / #72397 新版的开关对比（实测，v3-265 同一作业，只有一对，先开后关）：**

| | 关（fcfs，不提前查询） | 开 |
|---|---|---|
| 吞吐 tok/s/GPU | 790,587 | 805,664（+1.9%） |
| TTFT p50 / p90 | 11.07 / 24.16 s | 4.99 / 30.02 s |

p50 降 55%，**p90 变差 24%**；上一版代码测的是 +3.6%、p50 / p90 各降 56%。吞吐差异在轮间波动之内。

**对外动作都没做：** 三个上游 PR 没更新，example 正式分支没推，Infera PR 没开，评审人没回复。用户的授权是"达标后自动做"，没达标，所以停在这里。

## 2. 要先定的事

★ **是否接受低 2.0% 的结果直接发布。** 上一位 agent 的建议是接受：文案已按实测写好，不用再测。
- 不接受时的选项：加回融合 Q RoPE（prefill 单独测快 1.9–2.3%；aiter#7997 未合入，用户之前决定不放进 example）。要重做镜像并重测，不保证补齐。
- 用户 12-26 明确说过不要反复加测。以后默认一轮预热加一轮计分，结果异常才补。

## 3. 发布步骤（决定发布后按顺序做）

写权限：第 1 步要能写 `llying-001/vllm`，改正文要 PR 作者或维护者身份；第 2、3 步要能写 `AMD-AGI/Infera`。
全部是快进推送，不 force-push。12-27 16:40 UTC 检查过：三个 PR 的更新和当天的 vLLM main（15ed2a49b5）无冲突，example 和 Infera main（9eed44468）无冲突。推之前再查一次。

1. **更新三个 vLLM PR**（正文在 `handoff-1227/pr-work/1225/`，`*.before.md` 是现在的正文，`*.after.md` 是新的）：

   | PR | 从 fork 分支 | 推到 fork 分支 | 新正文 |
   |---|---|---|---|
   | #72384 | `llying/handoff-1227-72384`（430f72d119） | `llying/rocm-uva-hip-vmm-main` | `72384.after.md` |
   | #72396 | `llying/handoff-1227-72396`（2ebb6e8684） | `llying/sched-spf-main` | `72396.after.md` |
   | #72397 | `llying/handoff-1227-72397`（c9c72ae91d） | `llying/sched-spf-umbp-lookahead-main` | `72397.after.md` |

   ```bash
   git fetch https://github.com/llying-001/vllm.git llying/handoff-1227-72396
   git push https://github.com/llying-001/vllm.git FETCH_HEAD:refs/heads/llying/sched-spf-main
   gh pr edit 72396 -R vllm-project/vllm --body-file 72396.after.md
   ```
   #72396 用的是 Yiranwu/vllm#6 的 2a79ec971d，叠在 #73258 上；推之前看这两个有没有新提交。其余 PR（#72385、#72388、#72389、#72394、#74895）不用动。
2. **推 example 分支：** `git push origin origin/llying/ex-dsv41-n1225:refs/heads/llying/example/vllm_1p1d_dsv41_flash`。
   要用 `llying/ex-dsv41-n1225`，不要用本分支（本分支带 `llying/` 下的内部文档）。
3. **开 Infera PR：** 从上面的分支到 `main`，形式参照 #256。标题和正文在 `handoff-1227/pr-work/1225/infera-example-1225.md`（第一行是标题，发布时去掉）。
4. **回复评审：** Yiranwu（#72396，12-24）：用户已同意告诉他换成了他的新版，**推送之后**再发。下面两条用户还没同意，先不发：
   - mawong-amd（#72396，12-24）：建议超时请求只保底占半个 step。拟回复：感谢，等 #72396 合入后另开 PR；他自己测的 AgentX 上综合指标低 0.5% 和 3%。
   - hello-peter-tang（#72385，12-23）：在 H20 上测过通信部分，建议路由和数值误差分开测。拟回复：感谢，可采纳。
5. aiter 的问题单草稿：`handoff-1227/pr-work/1225/aiter-unsorted-issue.draft.md`，用户还没同意发。

## 4. 已完成

- 12-18 的 example 比 u16 低 22% 的主因是节点 v3-017 慢：同镜像换到 v3-264，decode 步时和旧栈重合；回 v3-017 复测，两个镜像、两组卡、两次启动全部慢 13–17%。旧镜像没有在正常节点补跑计分轮，所以 22% 里节点占多少没有精确数字。
- recipe 移到 vLLM main `22b45754a` + 同提交的 nightly：15 个 PR 提交，fork 分支 `llying/exp-dsv41-recipe-22b45754a`，清单在 example 的 `vllm-prs.txt`。
- aiter 0.1.32 崩溃已绕过：a4w4 MoE 的 1 / 2 / 4 token 档换用 8 token 档的 kernel（`engine/dmoe_table.py`）。绕过办法在启动脚本里，不在镜像里；升级 aiter 时要重查。
- 验证：PR 栈单测 642 通过、144 失败，失败项和原版 nightly 完全相同；Infera lint 通过，pytest 3,401 通过，Rust 519 通过。
- prefill 差距来源：不带覆盖文件的旧镜像和最终镜像持平（0.994 / 0.993），差距来自融合 Q RoPE。

## 5. 没查清的问题

1. **prefill 轮间波动（影响最大）。** 三轮 decode 步时几乎一样，吞吐高低和 prefill 满步（471 / 488 / 500 ms）次序一致。原因未知；推断和 HIP 硬件队列分配或主机内存状态有关，没验证。
2. **新版 #72397 的 p90 为什么变差。** 只有一对数据。同镜像另外两轮"开"的 p90 是 23.67 和 12.36 s，可能只是波动。
3. prefill 慢启动：两卡单独测，默认设置 22 次启动出现 1 次（满步 491 对约 407 ms）。`DEBUG_HIP_DYNAMIC_QUEUES=0`、`GPU_MAX_HW_QUEUES=8`、#72381 的开关每次都慢，不要设。
4. v3-017 为什么慢；带宽和 GEMM 检查都正常。
5. aiter `_unsorted` kernel 为什么会让第二阶段越界，没有只用 aiter 的复现。
6. prefill 一个 rank 在压测结束后空转（N27-010，约 17 万个 0 token 步，都在计分窗口之后），不影响成绩，没查。

## 6. 环境（crusoe）

- 工作目录 W = `/shared_nfs/liyingli/vllm-pd-dpsk/w-up`，同一集群上可读；完整日志（每轮约 2 GB）只在这里：`W/logs/<轮次目录>`。`handoff-1227/` 是它的脚本副本，路径写死为 W，换目录要替换。
- 最终镜像 `infera-vllm-dsv41:2e2bf1c67776-n22b45754-m22b45754-pf6d0492a`，tar 在 `/shared_nfs/liyingli/images/`。**tar 目前只有 liyingli 能读**，要他放开权限，或用 example 的 `build_image.sh` 重建。镜像构建之后 kit 只改了文档和一个脚本的格式。
- 提交：`sbatch -A amd-agentx -q amd-agentx-qos -t 08:00:00 -J lyl-dsv41-q-<Q> -x "<排除节点>" --export=ALL,QUEUE=<Q> run_queue.sbatch`；队列条目放 `queue/<Q>/NNN-*.sh`，例子见 `queue/N27/done/`。agentx QOS 每人最多 2 个作业；burst QOS 会被抢占。
- 排除节点：`exclude_nodes.txt`，另加 v3-092、v3-202。v3-024 显示空闲但作业代理连不上，会让作业反复派发失败。
- 时间：一轮计分约 2 小时 5 分（含启动），预热约 1.5 小时。
- 用户另有一个看门狗：liyingli 名下 GPU 作业利用率连续 1 小时低于 25% 会被杀。

## 7. 规则（用户要求，继续有效）

- 每个作业在节点上的第一轮只当预热，不计分、不对比（`handoff-1227/experiment-first-round.mdc`）。
- 不 force-push，不关 PR；#71277 不要动；vLLM 提交带 `Co-authored-by: Claude` 和 Signed-off-by，Infera 提交带 Signed-off-by；不要请求加 CI 标签。
- 登录节点不跑重任务；不原地改正在运行的脚本；不碰别人的作业和容器；不空占 GPU。
- 汇报用中文，先结论，分开写实测和推断。
- 仓库是公开的：提交日志前去掉其他人的用户名、内网 IP 和密钥。
- 搁置中，等用户：#72388 和 #71277 合并评审、vllm-router 对比、#71125 用于 DSV4.1、aiter#7997 回复。

## 8. 索引

| 路径 | 内容 |
|---|---|
| `examples/vllm_1p1d_dsv41_flash/`（仓库根目录下） | example 本体：README（recipe、结果、注意事项）、`PATCHES.md`、`engine/leg.sh` |
| `REVIEW-1214-PRs.zh-CN.md` §12.21–12.22 | 12-18 到 12-27 的全部实验记录，含撤回的错误判断 |
| `RECIPE-PR-TABLE-1217.zh-CN.md` | 各 PR 的作用和单独收益（旧底座） |
| `handoff-1227/results/` | 各轮 JSON、精度日志、两卡测试结果、`summary.log`（已去掉同节点用户信息） |
| `handoff-1227/scripts/` | `round_table.py`（结果表）、`round_modes.py`（每轮步时）、`psweep*` / `dsweep*`（两卡 prefill / decode 测试）、`watch_up4.sh`（监视器）、`queue_loop.sh`、`pipeline_n25.sh` |
| `handoff-1227/arms/n25f.sh`、`n25f-fcfs.sh` | 最终配置；关掉 #72396 / #72397 的对照 |
| fork `llying-001/vllm` 的 `llying/handoff-1227-*` | 三个 PR 的待推更新，四个 12-14 的组合实验分支（`-mix-*`） |

**旧文档里已作废的结论：** "example 慢是底座或 kernel 包造成的"、"#72381 的开关是必要的"（它在新底座上让 prefill 变慢）、"两卡 decode 混合长度慢 10%"（测试工具的假象）。`HANDOFF-1210`、`HANDOFF-1214` 已被本文取代。
本分支 11-29 的两个 router 实验（d17af2e54 会话负载上限、418ffd51d KV 事件介质）没进 example，合并时以 example 的 router 为准，代码在这两个提交里。
