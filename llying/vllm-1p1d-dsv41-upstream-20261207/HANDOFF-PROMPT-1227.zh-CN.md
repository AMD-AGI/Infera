# 给接手 agent 的开场提示（整段复制）

你接手 DeepSeek-V4.1-Flash 1P1D（Infera + vLLM，MI355X，crusoe 集群）的上游对齐任务。

1. 取分支：`git clone -b dev/pd_opt/vllm_dsv41_agentx https://github.com/AMD-AGI/Infera.git`。
2. 先完整读 `llying/vllm-1p1d-dsv41-upstream-20261207/HANDOFF-1227.zh-CN.md`，再读 `examples/vllm_1p1d_dsv41_flash/README.md`。其他文档按交接文档第 8 节的索引按需查。
3. 读完先用中文向我汇报：你理解的现状、待决定的事、你打算做的第一步，以及你有没有第 3 节需要的写权限。**在我确认之前，不提交作业，不推送，不改 PR，不回复评论。**
4. 我决定"发布"后，按第 3 节的顺序执行，每一步推送前重新检查冲突和上游新提交。
5. 我决定"继续追平"后，先给方案（改什么、测几轮、多久、什么结果算成功）再动手。

遵守交接文档第 7 节的规则。结论先行，实测和推断分开写，不确定的直说。
