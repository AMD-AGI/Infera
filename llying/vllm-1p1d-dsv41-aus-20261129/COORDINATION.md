# AUS ↔ crusoe 实验认领表（防止两边重复做同一项）

**规则（两边会话都遵守）**
1. 开始一项实验（新的 arm / 新候选，而不是重跑基线）前：`git pull --rebase`，查本表。
2. 本表里没有、或状态为"空闲"的项：在表中加一行 / 改成"进行中（集群, 节点, UTC 时间）"，**commit 并 push 成功后才算认领**；push 被拒（对方先推了）就重新 pull 再看。
3. 已被对方认领的项不碰，换下一项；对方的结论直接引用。
4. 完成后把状态改成"完成"并写结果（tok/s/GPU、节点、run 名），失败 / 放弃也写原因。
5. 已写入 crusoe 队列表（共享 LOG.zh-CN.md）的条目视为 crusoe 已认领。
6. 只改本表中自己那一行，避免冲突；结论写各自的 LOG（AUS：LOG-AUS-1202.zh-CN.md；crusoe：LOG.zh-CN.md 的 crusoe 章节）。

| 项 | 内容 | 认领 | 状态 | 结果 |
|---|---|---|---|---|
| c30 @ c896 基线 | 各节点自己的基线 | 两边各自 | — | — |
| c30 @ c928 | 推高并发 | crusoe | 完成（A/020） | 680,089（与基线跨轮，待 040 对照） |
| c31 | UMBP lazy offload @ c896 | crusoe | 排队（A/030） | |
| k01 | c30 + SPF lookahead | crusoe | 完成（B/020） | 661,359（待 040 对照） |
| k02 | c30 + P sparse MLA 融合 Q RoPE | crusoe | 完成（B/030） | 670,834（P 满步 262 ms） |
| k04 | P Engram 主机行预取 | crusoe | 搁置（单测：EARLY=1 更差） | |
| k05 | k01 + k02 | crusoe | 排队（C/040） | |
| k06 | decode GMU 0.96 @ c928 | crusoe | 排队（D） | |
| c32 | D 单 kernel top-k（vllm#65742） | AUS | 等节点 | |
| c33 | D FlyDSL sparse MLA（vllm#68996） | AUS | 等节点（先单测，可能编译不过） | |
| OffloadingConnector A/B | 主机层换成 vLLM OffloadingConnector + 会话绑定 | AUS | 等节点 | |
| NVFP4 KV | #57523 的 288 B 记录 | 无人 | 待用户确认规则 | |
| P PP2 | 结构性大项 | 无人 | 未开始 | |
