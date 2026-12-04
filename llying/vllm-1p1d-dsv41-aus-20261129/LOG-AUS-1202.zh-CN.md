# AUS 续记（2026-12-02 起）

共享的 `LOG.zh-CN.md` 从 12-02 起由 crusoe 会话追加；AUS 的新进展只写本文件，避免两边改同一个文件（12-02 14:50 两边同时推送时在 LOG.zh-CN.md 上冲突，已按仓库版本合并，未丢内容）。

## 与 crusoe 的分工（12-02 15:00）
- crusoe（见 LOG.zh-CN.md 的 crusoe 章节）：c30 @ c896 基线、c30 @ c928（680,089）、c31（UMBP lazy）、k01（SPF + lookahead）、k02（P sparse MLA 融合 Q RoPE）、k04（Engram 预取）等。
- AUS（37103 回来后）：节点准备 → c30 @ c896 节点基线 → **D kernel 回移植**（单测 → c32 单 kernel top-k → c33 FlyDSL sparse MLA）→ OffloadingConnector 同节点 A/B。开始每一项前先拉仓库，看 crusoe 是否已测过；已测则跳过。
- 提交：sync_repo.sh 推送前 `git pull --rebase`、失败重试、不强推；只更新 AUS 目录下 LOG-AUS-1202 / analysis / scripts / arms / instr / raw，不覆盖共享 LOG。

## 认领表（12-02 15:20）
- 仓库 `llying/vllm-1p1d-dsv41-aus-20261129/COORDINATION.md`：开始新实验前 pull → 查表 → 写"进行中"并 push 成功才算认领；被对方认领的跳过；crusoe 队列表里的条目视为 crusoe 已认领。

## 12-03 03:05–03:35 37103 拿到 n06-33 → f01 k10 @ c896 门禁通过后被抢占
- 等节点约 12 h（Compute-DCPT 20 台中 15 台维护 / drain）。n06-33：amdgpu 6.16（peermem），开局页缓存 1,081 GB → node_prime 420 s 后 303 GB。
- node_bench：P 对 AG / RS 56.3 / 54.1 GB/s、D 对 56.4 / 50.9 GB/s（D RS 略低约 6%）；bf16 GEMM 1,466–1,483 TFLOP/s。
- 基线改为 **k10**（crusoe A/100 正式 c896 = 694,221，当前最好）：移植 crusoe 的 k01/k02/k05/k07/k08/k09/k10 arm、instr `p_smla_rope` + vendor aiter7997（路径改为 AUS）。COORDINATION 认领 `k10-AUS`。
- f01-k10-c896-n0633：起服务 748 s；D KV 62.28 M token/rank（图捕获 4.7–6.2 GiB）；门禁 **gsm8k 0.985、needle 16k/64k/128k 32/32 全对**（k02 非逐位一致，数值通过）；decode 确认 k=4、synthetic AL 3.26。
- 03:35:23 正式 AgentX 刚开始即被 shared-medium 作业 37404 抢占（batch QOS 可被 perf / shared-medium 抢占；我们能用的 QOS 都可被抢占，normal 优先级 0）。37103 已重排（Restarts=5）。无分。
- 风险：被抢占时 docker 容器不随 srun 结束，n06-33 上可能残留 lyl-dsv41-* 容器（我们已无权登录）；下次拿到节点 run_aus.sh 会先删同名容器。
- 修正：pipeline_aus.sh "decode on golden" 日志写死 3.51，改为打印 `${GOLDEN_AL}`（实际一直是 3.26）。

## 12-03 03:50 → 12-04 08:50 等节点期间
- 37103 被抢占后一直排不到（Compute-DCPT 20 台中 14 台 drain / 维护，余 6 台全被 shared-medium 占用，前面至少 9 个作业；n06-33 已因 RVS 诊断 drain）。
- AUS 复现目标随 crusoe 最好更新：k10 @ c896 → k11 @ c960（12-03 14:35）→ **k24 @ c960**（12-04 03:25，crusoe 737,652）。移植 k11 / k23 / k24 arm 与 instr `d_alloc_cushion`；`scripts/auto_resume.sh` 拿到节点自动：停遗留容器 → 加载镜像 → 页缓存 > 500 GB 时 node_prime → node_bench → f02-k24-c960（GATE=1）。
- 离线准备 **OffloadingConnector A/B**（未运行）：`arms/o01-k24-offload.sh` + `analysis/offloading-connector-ab.zh-CN.md`。要点：每个 P DP 引擎 cpu_bytes_to_use 400e9（2 × 400 GB = UMBP 800 GB）；必须加载 `offload_canonical`（否则 aiter sparse MLA 被关、fp8 KV 起不来）和 `offload_vmm3`；必须 SESSION_AFFINITY=prefill（crusoe 关亲和时崩到 ~250k）。
- 注意：A（k24，亲和关）与 B（offload，亲和开）不是单变量；另跑 A' = k24 + UMBP 800 GB + SESSION_AFFINITY=prefill 拆分。顺序：f02（A）→ A' → o01（B）。B 的 AgentX runtime.env 写 KV_OFFLOADING=none（kit agentx.sh:67-68），提交前需修 kit。
