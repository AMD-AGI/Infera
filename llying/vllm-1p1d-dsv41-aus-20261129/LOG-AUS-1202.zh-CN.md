# AUS 续记（2026-12-02 起）

共享的 `LOG.zh-CN.md` 从 12-02 起由 crusoe 会话追加；AUS 的新进展只写本文件，避免两边改同一个文件（12-02 14:50 两边同时推送时在 LOG.zh-CN.md 上冲突，已按仓库版本合并，未丢内容）。

## 与 crusoe 的分工（12-02 15:00）
- crusoe（见 LOG.zh-CN.md 的 crusoe 章节）：c30 @ c896 基线、c30 @ c928（680,089）、c31（UMBP lazy）、k01（SPF + lookahead）、k02（P sparse MLA 融合 Q RoPE）、k04（Engram 预取）等。
- AUS（37103 回来后）：节点准备 → c30 @ c896 节点基线 → **D kernel 回移植**（单测 → c32 单 kernel top-k → c33 FlyDSL sparse MLA）→ OffloadingConnector 同节点 A/B。开始每一项前先拉仓库，看 crusoe 是否已测过；已测则跳过。
- 提交：sync_repo.sh 推送前 `git pull --rebase`、失败重试、不强推；只更新 AUS 目录下 LOG-AUS-1202 / analysis / scripts / arms / instr / raw，不覆盖共享 LOG。

## 认领表（12-02 15:20）
- 仓库 `llying/vllm-1p1d-dsv41-aus-20261129/COORDINATION.md`：开始新实验前 pull → 查表 → 写"进行中"并 push 成功才算认领；被对方认领的跳过；crusoe 队列表里的条目视为 crusoe 已认领。
