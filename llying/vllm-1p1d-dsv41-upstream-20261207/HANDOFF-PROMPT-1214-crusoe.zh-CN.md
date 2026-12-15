你接手 DeepSeek-V4.1-Flash 1P1D（Infera + vLLM，MI355X）的"上游对齐"任务，在 crusoe 集群上继续。

## 先读（按顺序，读完再动手）
Infera 仓库分支 `dev/pd_opt/vllm_dsv41_agentx`，目录 `llying/vllm-1p1d-dsv41-upstream-20261207/`：
1. `HANDOFF-1214-crusoe.zh-CN.md`：入口（现状、剩余任务、规则、crusoe 准备步骤、已知坑、文件清单）。
2. `PLAN-1212-k50.zh-CN.md`：860k 对齐的全部数据与决策（第 6、8 节最重要）。
3. `TEST-PLAN-PR-1213.zh-CN.md`、`PR-RESULT-DRAFTS-1213.md`：PR 对比测试的方法、结果与英文草稿。
4. `CONCLUSION-1211.zh-CN.md`：820k 对齐的根因与修复（背景）。
5. `../vllm-1p1d-dsv41-crusoe-20261202/QUEUE-METHOD.zh-CN.md`：crusoe 的"长作业 + 队列"用法。
文件包在 `crusoe-pack/`（路径已改成 crusoe 的 `/shared_nfs/liyingli/vllm-pd-dpsk/w/...`）。前会话的 LOG / STATUS 里的分析不作依据，只用原始数据。

## 目标
用 vllm-project/vllm main + 我们的上游 PR（运行时不打补丁）达到 crusoe P2D2 最好配方 k50 的 AgentX c1152 吞吐（crusoe 历史 837,729–863,378 tok/s/GPU），
并为每个上游 PR 准备"最新 main vs main + PR（只叠必要依赖）"的精度 / 性能数据（格式参照 vllm#71125、#71277）。

## 现状一句话
AUS 上 u16（修复镜像 + 融合 Q RoPE + FP8 combine 跟进修复 + decode MoE combine 重叠，覆盖文件）854,302，比同节点旧栈 k50 高约 2.7%，
但不是同时配对；严格配对两次被抢占未完成。

## 第一件事
在 crusoe 上按 HANDOFF 第 4 节准备 `w-up`（上游 kit `llying/dsv41-upstream-wip` 3e836a927、构建修复镜像并核对 VLLM_BUILD_INFO、放入 crusoe-pack），
然后同一队列作业里背靠背跑 `010-u16-c1152` 与 `020-k50old-c1152`（k50 条目加 `entry_main` 调原目录 pipeline）。
开跑前把方案（每一步做什么、判读标准、失败时下一步）写进文档给用户确认；先确认 crusoe 计算节点能否访问 GitHub / Docker Hub / Hugging Face。

## 必须遵守（用户原话要点）
- 登录节点不跑重任务；搜索只在项目目录内；不原地修改正在运行的脚本（新文件或"写临时文件 + mv"）。
- 不 force-push、不关闭 PR；#71277 / #71278 不要动；代码改动先推 fork 实验分支，更新 PR 前先把数据给用户看；`git commit -s`。
- 第三方仓库（vLLM、aiter）提交不带助手尾注（环境会自动追加 `Co-authored-by`，可用 `git commit-tree` 避开）。
- 别人的作业 / 会话不要碰；节点上他人遗留容器只 stop 不 rm。
- 每个脚本运行前完整审查一遍；产物（日志、trace、结果文件）是否完整要人工检查文件确认。
- 汇报用中文，分开写"实测"和"推断"；推断不当结论，也不拿推断决定节点怎么用；实验没跑完不中途改方向。
- 汇报简短、讲事实；长内容写进文档（提交到上面的目录，`git pull --rebase` 后推送），对话里给结论和文档路径。
- 需要用户选择时，先给出推荐方案并在文档里用 ★ 标注，便于用户 review。
- 挂上监控（作业状态、队列、失败关键词），节点不要空转；被抢占后检查队列条目并重新排队。
- 节点首轮计分不能用（12-15 16:32）：每个作业在节点上的第一轮（含抢占后重提的第一轮）偏慢，只当预热（可缩短），A/B、ABA 都排在预热之后；分析旧数据先查是否首轮。实测：v3-183 u16 首轮 794,702 对第三轮 842,331。规则文件 `/shared_nfs/liyingli/vllm-pd-dpsk/.cursor/rules/experiment-first-round.mdc`。
- vLLM 的提交按 vLLM 规定带 `Co-authored-by: Claude` + Signed-off-by（12-15 ★36 更正，取代上面"不带助手尾注"对 vLLM 的要求）；aiter 先查它的 PR 模板和近期做法。
