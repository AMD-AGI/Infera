# AUS ↔ crusoe 实验认领表（防止两边重复做同一项）

**规则（两边会话都遵守）**
- 下一项实验一般是根据最新数据实时决定的，所以**认领发生在决定开跑的那一刻**，不提前占坑：
  1. 一轮出分 → 分析 → 决定下一项；决定时 `git pull --rebase`，读本表和对方最新的 LOG（对方的结论可能改变你的判断）。
  2. 对方没有"进行中 / 完成"同一项 → 在表里加一行"进行中（集群, 节点, UTC 时间）"，commit + push 成功后**立即启动**；push 被拒就重新 pull 再看。
  3. 两边碰巧得出同一想法：先 push 成功的一方做，另一方换下一项，直接引用对方结论。
- 状态含义：**进行中** = 已认领（对方不做）；**计划** = 只是告知，不占位，对方可以先做（做了就把这一行改成对方的进行中）；**完成 / 放弃** 写结果或原因。
- "进行中"超过 6 小时没有更新（且对方 LOG 里也看不到该轮）视为放弃，对方可接手。
- 只改自己那一行；结论写各自的 LOG（AUS：LOG-AUS-1202.zh-CN.md；crusoe：共享 LOG.zh-CN.md 的 crusoe 章节）。推送前 rebase，不强推。

| 项 | 内容 | 认领 | 状态 | 结果 |
|---|---|---|---|---|
| c30 @ c896 基线 | 各节点自己的基线 | 两边各自 | — | — |
| c30 @ c928 | 推高并发 | crusoe | 完成（A/020） | 680,089（与基线跨轮，待 040 对照） |
| c31 | UMBP lazy offload @ c896 | crusoe | 放弃（A/030，v3-059） | 195,655（崩塌）：前缀命中 0.981→0.918，未写入即逐出导致重算，P 饱和、D 饿死 |
| k01 | c30 + SPF lookahead | crusoe | 完成（B/020）；筛选复测进行中（A/050，v3-059） | 661,359（待 B/040 对照）；SPF 生效：known 56 万 vs unknown 5 万，TTFT p90 5.03 s |
| k02 | c30 + P sparse MLA 融合 Q RoPE | crusoe | 完成（B/030）；筛选复测进行中（A/060，v3-059） | 670,834（P 满步 262 ms，待 B/040 对照） |
| k04 | P Engram 主机行预取 | crusoe | 搁置（单测：EARLY=1 更差） | |
| k05 | k01 + k02 | crusoe | 进行中（crusoe 队列 A/070 @ c896（v3-059）、D/030 @ c928、D/040 @ c960，已排队待节点，12-02 14:40 UTC） | |
| k06 | decode GMU 0.96 @ c928 | crusoe | 进行中（crusoe 队列 D/020，已排队待节点，12-02 14:50 UTC） | |
| c32 | D 单 kernel top-k（vllm#65742） | crusoe | 进行中（crusoe 队列 A/080（v3-059），与 c33 合测为 k07，12-02 15:55 UTC） | 单测 PASS（v3-199）：每步 −0.24~−0.26 ms |
| c33 | D FlyDSL sparse MLA（vllm#68996） | crusoe | 进行中（crusoe 队列 A/080（v3-059），与 c32 合测为 k07，12-02 15:55 UTC） | 单测 PASS（v3-199，FlyDSL 0.4.2 可编译）：每步 −0.49 ms @1300 行 ~ −0.81 ms @2048 行；比 Triton 更接近 fp64 |
| OffloadingConnector A/B | 主机层换成 vLLM OffloadingConnector + 会话绑定 | AUS | 计划（不占位） | |
| k03 | UMBP touch_gpu_hits（vllm#70776） | crusoe | 放弃 | 镜像 MoRI 1.2.3.post1 无 batch_touch，补丁自动关闭 |
| --max-model-len 收紧 | survey #2c | crusoe | 放弃 | 全量 trace in+out 最大 996,579，>512K 占 11% |
| NVFP4 KV | #57523 的 288 B 记录 | 无人 | 待用户确认规则 | |
| P PP2 | 结构性大项 | 无人 | 未开始 | |
