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

## 12-05 05:28 37103 拿到 n04-33 → f02 **k24 @ c960 = 732,494 tok/s/GPU**（AUS 新最好）
- 节点：amdgpu 6.16（peermem）；开局页缓存 1,677 GB → node_prime 430 s 后 316 GB。node_bench：P 对 AG/RS 56.5/54.4、D 对 56.3/50.7 GB/s（第二台节点 D 对 RS 同样低 ~6–7%，像是 GPU 4,5 拓扑固有，不是单节点问题）；bf16 GEMM 1,456–1,491 TFLOP/s。
- 起服务 758 s；D KV 70.81 M token/rank（f01 k10 为 62.28 M，+13.7%，k23 的 max-num-seqs 512 + 6 GiB cushion 生效：两 rank reserved 269.04 → 275.04 GiB）；P KV 50.37 M/rank；k=2、synthetic AL 2.43；门禁 gsm8k 0.980、needle 全对。
- **AgentX c960（101 min，3600 s 计分窗）：732,494 tok/s/GPU**，输出 5,413；交互 p50/p90 32.6/30.7 tok/s/user；TTFT p50/p90 2.24/5.55 s；前缀命中 0.981（trace 理论 0.967）；83,500/94,125 请求完成。
- 分量：P 节奏均 244 ms、每步均 13.8k token（p50 16,384，满步）、两 rank 合计 ~112k tok/s；D 节奏均 68.3 ms、每步均 311.6 请求；D 纯解码拟合 dt = 21.2 ms + 0.149 ms × reqs（e06b c30 为 20.1 + 0.237；k=2 每请求 3 token 且 k07/k08 后斜率大降）；无 FULL 图的 D 步 49 / 52,740（0%）。
- 噪声项：KFD 驱逐 23 次 ≥ 500 ms、共 62.9 s；>5 s 停顿 2 次（P 两 rank 各 7 s）；UMBP 窗口内 0 不可用、6 次无响应告警。
- 对比：crusoe 同配置 737,652（−0.7%，跨集群在误差内）→ **k24 跨集群复现成立**；AUS 旧最好 685,292（e06b，n10-29，不同节点）。
- 接下来（同节点 OffloadingConnector A/B，已认领）：f03 = A'（k24 + UMBP 800 GB + SESSION_AFFINITY=prefill，GATE=0）→ f04 = B（o01：OffloadingConnector 2×400 GB + 亲和 prefill，GATE=1）。

## 12-05 09:28 f03 = A'（k24 + UMBP 800 GB + SESSION_AFFINITY=prefill）@ c960：731,479
| 轮 | 主机层 / 亲和 | tok/s/GPU | 交互 p50/p90 | TTFT p50/p90 | 命中 | D 拟合 | KFD 驱逐 |
|---|---|---|---|---|---|---|---|
| f02 A | UMBP / off | 732,494 | 32.6/30.7 | 2.24/5.55 | 0.981 | 21.2 + 0.149×r | 62.9 s |
| f03 A' | UMBP / prefill | 731,479（−0.14%） | 32.5/30.5 | 2.03/5.98 | 0.981 | 21.0 + 0.150×r | 12.8 s |
- 结论：k24 + UMBP 下会话亲和对吞吐无影响（噪声内）；TTFT p50 −9%、p90 +8%。D 拟合、P 节奏（248 vs 244 ms）、命中率都相同 → UMBP 共享池使 P 选择无关紧要，c960 仍受 D 限制。
- 因此 o01（OffloadingConnector + 亲和）与 f03 对比即为主机层单变量 A/B。f04-o01-c960 已接着启动（GATE=1）。

## 12-05 11:22 f04 = B（o01：OffloadingConnector 2 × 400 GB + 亲和 prefill）@ c960：695,858（−4.9% vs A'）→ 放弃，保留 UMBP
| 轮 | 主机层 / 亲和 | tok/s/GPU | 交互 p50/p90 | TTFT p50/p90 | P 节奏均 | D 在跑均 | D 拟合 |
|---|---|---|---|---|---|---|---|
| f02 A | UMBP / off | 732,494 | 32.6/30.7 | 2.24/5.55 | 244 ms | 304 | 21.2 + 0.149×r |
| f03 A' | UMBP / prefill | 731,479 | 32.5/30.5 | 2.03/5.98 | 248 ms | 303 | 21.0 + 0.150×r |
| f04 B | Offloading / prefill | **695,858** | 34.0/31.0 | **5.71/17.96** | 261 ms | 273 | 20.2 + 0.155×r |
- 门禁通过（gsm8k 0.975、needle 全对）；offload_canonical / offload_vmm3 两 P rank 均生效，每 rank 一个 368.5 GiB VMM CPU 张量（~2.12 M 块 ≈ 272 M token / rank，私有池）。
- 机理：B 的 P 节奏 +5%（261 vs 248 ms，每步 token 也更多 14.6k vs 14.0k）→ P 排队拉长 TTFT（p50 ×2.8、p90 ×3）→ 闭环里 D 在跑请求 303 → 273，D 吃不满，吞吐 −4.9%。命中率汇总相同（0.981），差别在 P 每步成本：OffloadingConnector 的 CPU→GPU 装载 / 写回占用 P 步（UMBP 走 MORI 独立进程与 GatherFragments kernel），且每 rank 私有池不能跨 rank 共享。
- 结论：**主机层保留 UMBP**；OffloadingConnector 作为后备路线的结论是"可用（通过门禁、无崩溃）但慢 ~5%"。需要的话下一步可用 rocprof 看 B 的 P 步内 offload 装载开销。
- 下一项（已认领 k39-AUS）：f05 = k39 @ c1152（GATE=1）。k39 = k38（D a4w4 MoE + MXFP4 AG 直通）+ k27 P 侧（P 32k 步 + P GMU 0.93）；crusoe 未推送 k39 arm，按其 LOG 在 AUS 重建 `arms/k39-k38-k27p.sh`；D a4w4 表 `tune/dmoe/a4map4096to2048s` 在 n04-33 GPU 2 上生成，校验 RESULT PASS。

## 12-05 12:25–12:50 a01（P wq_b + q RMSNorm + fp8 融合）可行性：放弃
- 来源：crusoe k39 步分解 #4 衍生项（"wq_b 输出 2 GiB bf16 / 层与 q RMSNorm + fp8 融合，P −8…−12 ms"）。AUS 认领后做离线可行性（`analysis/p-wqb-qnorm-fusion.zh-CN.md`）。
- **前提不成立**：V4.1 的 wq_b 之后没有 q RMSNorm（`vllm/models/deepseek_v41/attention.py:1230` `apply_q_norm=False`，q_norm 作用在 wq_b 输入 qr 上，rank 1280；只有 V4.0 才有 wq_b 后的逐头 norm）；k02（p_smla_rope）已让 sparse MLA 直接读 bf16 q，wq_b 后的 RoPE + fp8 遍已经不存在。原估计重复计入了下游读 2 GiB，并假设输出可完全不写。
- 剩余：(a) qr 的 RMSNorm 与 MXFP8 量化合并（attention / indexer 两路 wq_b 共用）−0.6…−0.9 ms / 步，噪声下；(b) wq_b FlyDSL epilogue 做 RoPE 直接出 fp8 q，−4…−8 ms / 32k 步，但 c1152 端到端仅 +0.1…+0.3%（D KV 封顶，P 加速只降 TTFT），需改 vendored FlyDSL kernel 4–6 天。→ 都不做；(b) 留作与 D 侧项配对时的备选（文档里有 1 GPU 探针与 2 卡单测方案）。

## 12-05 13:20 f05 **k39 @ c1152 = 820,846 tok/s/GPU**（AUS 新最好；crusoe 同配置 827,487 / 828,090，−0.8%）
- 门禁 gsm8k 0.970、needle 全对；d_a4w4_dispatch 4 个 D 进程均 patched，前 1 万次调用 fp4 直通 7,287 / <513 token 走 bf16 2,713；只有 FlyDSL a4w4 kernel，无 afp8。P KV 90.6 GiB/rank（GMU 0.93），D KV 70.81 M token/rank。
- AgentX c1152（105 min）：输出 6,141 tok/s/GPU；交互 p50/p90 32.0/30.3；TTFT p50/p90 4.84/11.32 s（crusoe H/030 4.84/11.79）；命中 0.980；95,475/108,223 请求。
- 分量：P 满步 32k（p50 32,768）、节奏均 446 ms（crusoe 步分解 449 ms）、两 rank 合计 ~131.6k tok/s；D 节奏 69.5 ms、每步 359.8 请求、拟合 22.6 + 0.129 × r（k24 f02 为 21.2 + 0.149 × r）、无 FULL 图步 1%。KFD 驱逐 12.2 s；>5 s 停顿 4 次（P 两 rank 各 ~17 s）。
- 结论：k39 跨集群复现成立（−0.8%，与 k24 的 −0.7% 一致，AUS 节点系统性略低 <1%）。相对 AUS f02 k24 @ c960 +12.1%。

## 12-05 15:21 f06 a02（k39 + D 图捕获上限 1536）@ c1152：817,913（−0.36% vs f05，同节点噪声内）→ 无效，前提不成立
- 捕获尺寸 240 → 192、最大 2304 → 1536 生效，但 CUDA 图池仍 4.48 GiB、D KV 仍 108.26 GiB / 70.81 M token：图共享同一内存池，池大小不随尺寸数 / 最大尺寸变化 → 不给 KV 腾内存。
- 作为 k39 同节点重复：f05 820,846 / f06 817,913，差 0.36%（AUS 同节点噪声量级）；TTFT 4.60/11.09、交互 31.7/29.9、P 节奏 442 ms、D 拟合 22.8 + 0.129 × r，与 f05 一致。
- crusoe 同期：k43（D combine / GEMM2 重叠）D 步 −4…−6 ms，但 c1152 正式只 +0.1% → c1152 已 P 受限。

## 12-05 15:30–16:05 a01 方案 (b) 探针（p_smla_rope_test probe32k，n04-33 GPU 2）：attention 侧判据通过
- 测的是 k02（attention 读 raw bf16 q）相对原生（读 fp8 q）在 attention kernel 内多花的时间 = (b)（wq_b epilogue 直接出 RoPE 后的 fp8 q、attention 改回读 fp8）在 attention 侧能拿回的部分：
  - N 16384：csa 1610.6 → 1740.9 µs（+130），swa 437.4 → 529.8 µs（+92）
  - N 32768：csa 3018.0 → 3280.9 µs（**+263**），swa 849.5 → 1074.0 µs（**+225**）
- 判据（attention 差 + GEMM epilogue 节省 / 2 ≥ 0.2 ms / 层）：32k 下仅 attention 侧已 0.22–0.26 ms / 层 ≥ 0.2 → 通过；按全部注意力层计约 −8…−11 ms / 32k 满步（P 满步 ~442–449 ms 的 ~2–2.5%），GEMM 侧（打包 fp8 存储）另计、未测。前提：epilogue 里做 RoPE + fp8 不比现在的 bf16 存储慢。
- c1152 已 P 受限（crusoe k43：D −4…−6 ms / 步只换来 +0.1%），P 每步 −2% 理论上可直接转成吞吐 ~+1%（加 k43 一起可能更多）。代价：改 vendored aiter FlyDSL mxpsh kernel 的 epilogue（4–6 天量级）、数值非逐位（GATE=1）。→ 是否立项交用户（列入待 review）。

## 12-05 16:30 f04（OffloadingConnector）慢 4.9% 的进一步分析（steplog-p，f03 vs f04 同节点）
| 指标 | f03 UMBP | f04 Offloading | 差 |
|---|---|---|---|
| P 实际计算 token（整轮） | 681.3 M | 682.3 M | 持平 |
| 完成请求 | 83,419 | 79,542 | −4.6% |
| 每请求 P 计算 token | 8,167 | 8,578 | **+5.0%（重算更多）** |
| 16k 满步 dt p50 / 均值 | 243.9 / 259.0 ms | 248.4 / 268.5 ms | **+1.8% / +3.7%**（ctx_sum p50 反而更小 180k vs 189k） |
| P 每 token | 16.94 µs | 17.61 µs | +4.0% |
| P 等待均值 / 排队时间均值 | 27 / 2.19 s | 73 / 6.60 s | ×2.7 / ×3 |
- 修正结论：两项叠加，每请求 P 成本 +7–9%：①重算 +5%（私有池每 rank ~272 M token 不能跨 rank 共享；UMBP 为 ~800 GB 共享池）；②同样满步 +2–4%（offload 装载 / 写回在 P 步内的开销）。c960 下 P 已近饱和 → 排队 ×3 → 闭环里 D 在跑 303 → 273 → 吞吐 −4.9%。
- 未闭合：两轮服务端汇总命中率都是 0.981，与"重算 +5%"不一致（推测该指标不分 GPU / 主机层命中或口径不同）；本轮未采 prompt_tokens_by_source，私有池命中更低未直接证实。UMBP 明显更优，不再为该路线投入节点时间。
- B300 Dynamo 用的是 SimpleCPUOffloadConnector（每 rank 70 GiB、lazy、NIXL），不是 OffloadingConnector；NVIDIA 上没有 UMBP（MORI），vLLM 自带 offload 是最直接的选择，且其主机层只是辅助、配会话亲和。GLM 实测 Simple 比写穿 Offloading 差 16–20%；UMBP lazy（c31）在 crusoe 崩塌 → 共享池 + 写穿仍是我们负载下的最优。

## 12-05 17:00 a04 主机层写 / 读策略专项：分析结论（analysis/umbp-write-policy.zh-CN.md）
- write-back / lazy **打不开 P 算力**：write-through 的 store 已在关键路径外（计算流只记 event，传输线程发 gRPC put，UMBP 服务进程拷贝），c1152 新数据 ~93 MB/s / rank。真正的问题是 **93.6% 的 put 是重复块**（f05：7,743 对象/s 写入，仅 ~498/s 新），占服务端独占写锁、与 load 共用 4 线程传输池。
- c31（UMBP lazy）丢命中的两个代码级原因：lazy 扫描窗口按"两步计算 token"估（scheduler.py:414-454），不含异步 load 的块 → c896 只覆盖每步逐出的 ~35%、c1152 ~23%，其余未写即逐出；且跳过 SWA bounded-replay 组；另一 DP rank 在块被逐出前看不到新块（c31 关亲和）。量级核对：P 命中 0.962 → 0.836，重算 ×4.4，预测吞吐 ×0.23、实测 ×0.285。（修正：b300-reanalysis 里"UMBP lazy 可与关亲和叠加"不成立。）write-back 需要把脏块钉在 GPU 直到写出 → 反而多占 P 显存。
- 并发维度（AUS 计数）：800 GB 池下 P 重算 c832–c960 3.67–3.73%、c1152 3.91%，几乎平坦（449 GB 池在 c832 已有容量悬崖）；随并发增长的是"GPU 命中 → 主机层 load"：主机命中占比 17–22% → 34%（c960 → c1152），load 延迟 0.14–0.18 s → 0.40 s（≈一个 32k P 步，主要因每步只查一次完成）；GPU 前缀缓存 ~53 s 一轮换。P 饱和 → 池写入速率封顶 → 池驻留 ~50–65 min，c1216–c1344 不会因容量崩命中（P 变快后会按比例缩短）。SWA replay 每请求 ~120–160 token = P 计划 token 的 2.4–3.1%，比写策略能拿回的都大。P 稳态利用 ~97%，丢失的 token 槽 ~90% 发生在等待队列非空时 → 准入 / load 流水问题。
- `batch_exists got no reply within 1s` 每 13.6–13.9 min（f05）出现，与按实测写入率填满 20% 池的时间吻合 → 服务端水位批量逐出（0.9 → 0.7）造成的停顿，期间新准入请求按未命中处理（scheduler.py:528）。
- 候选（按序）：① 写前去重（store 线程先 batch_exists，只 put 缺失）→ 独占写锁 put −93%、load 不再排在重复 store 后；c1152 0…+0.5%，高并发 load 延迟下降；风险：重复 put 若在刷新 LRU，热前缀可能老化。② load 独立传输线程 / num_workers 8。③ 服务端逐出水位（提高低水位缩短停顿）。高并发时再试 early load。
- 下一步（自主执行）：实现 `umbp_xfer_timing`（store/load 排队与服务时间、batch_exists 延迟、逐出计数）与 `umbp_store_dedup` 两个 instr；节点上先跑 k39 + 计时 @ c1216 / c1280 摸清高并发下的命中与 load 行为，再上去重 / 线程数 A/B。

## 12-05 18:18 f07 a03（k39 + D cushion 4 GiB + D GMU 0.952）@ c1152：820,269（f05 820,846 / f06 817,913，持平）
- D KV 108.26 → 110.28 GiB、70.81 → 72.13 M token / rank（+1.9%，与预测一致）；整轮无 OOM，D reserved 最大 275.06 GiB 平坦（k18 / k20 在第 45–47 分钟 OOM 的窗口安全通过）；门禁 gsm8k 0.975。
- 吞吐 820,269、TTFT p50/p90 4.58/10.94 s、交互 31.5/30.0，与 k39 两轮在噪声内 → c1152 受 P 限制，多 1.9% D KV 不转化为吞吐；配置安全，留作高并发（c1216+）的 D 侧余量。
- 事故：本轮 AgentX 出分后 pipeline 报 `scripts/pipeline_aus.sh: error reading input file: Stale file handle`、rc=2，赛后分析 / 收尾段丢失 —— 原因是运行中原地修改了 pipeline_aus.sh（UMBP_ENV_EXTRA 追加修正）；bash 逐段读脚本，NFS 上原地改写导致句柄失效。之后改脚本一律写新文件再 mv，且不在轮次运行时改。分数行已记录，可用。
- 接着：chain_u 已启动 f08（u01：k39 + umbp_xfer_timing @ c1216），4 个 P 进程 `[umbp_xfer_timing] patched` 均出现。

## 12-05 20:18 f08 u01（k39 + umbp_xfer_timing）@ c1216：805,621（vs c1152 ~820k，−1.8%；与 crusoe "峰值在 c1152" 一致）
- TTFT p50/p90 7.37/15.97 s（c1152 4.6–4.8/10.9–11.3）、交互 30.6/28.2、命中 0.980（不变）；P 节奏 456 ms、32k 满步；D 拟合 23.1 + 0.133 × r、在跑 ~360、无 FULL 图步 3%（c1152 1%）；KFD 17.9 s。
- **传输池计时（每 rank，60 s 窗口中位数，210 个窗口）**：
  | | 速率 | 排队 p50 / p90 | 服务 p50 / p90 |
  |---|---|---|---|
  | store | 70 GB/min（~1.17 GB/s）、37.7 万对象/min | 468 / 728 ms | 55 / 528 ms |
  | load | 54 GB/min、28.9 万对象/min | **174 / 523 ms** | **26 / 73 ms** |
  → load 的时间 85–90% 花在排队（排在 store 后面），服务本身只要 26 ms；p90 排队 523 ms ≈ 1.2 个 32k P 步。与 a04 分析一致（93% 的 store 是重复块、与 load 共用 4 线程池）。
- 调度侧（engine-core）：build_connector_meta 10–12 / 30–37 ms（p50 / p90），host lookup 1–2 / 13–14 ms，偶发 928 ms 的 batch_exists；P 开着 async scheduling → 与上一步 forward 重叠，基本不在关键路径。
- 下一轮 f09 = u02（+ 写前去重）@ c1216，同节点对照本轮：看 load 排队是否大降、store 对象数 −90%+、命中 / 每分钟重算不升（LRU 老化风险）。

## 12-05 22:19 f09 u02（k39 + 计时 + 写前去重）@ c1216：812,131（f08 805,621，+0.8%，略超同节点噪声 ~0.4%）
- 去重生效：稳态跳过 93.6–93.7%（与分析的 93.6% 重复率一致），batch_exists 2 / 5–8 ms，无回退 / 超时；命中 0.980 不变，TTFT 7.35/17.06 s，P 节奏 457 ms，D 拟合 21.5 + 0.134 × r。
- **整轮稳态窗口中位数（每 rank）对比**：
  | | store 排队 p50/p90 | store 服务 p50/p90 | load 排队 p50/p90 | load 服务 p50/p90 |
  |---|---|---|---|---|
  | f08 u01 | 505 / 777 | 46 / 511 | 174 / 523 | 26 / 73 |
  | f09 u02 去重 | 487 / 752 | 33 / 502 | 171 / 502 | 40 / 99 |
  → 去重几乎没改变排队：store 作业的时间主要不是 put，而是池线程在 `_store_sync` 里 `event.synchronize()` 等本步 GPU forward 结束（embedded.py:605-610 记录事件、:628-629 阻塞，最长 ~一个 450 ms 的 P 步），4 个池线程大多停在 GPU 事件上，load 排在它们后面。中途几个窗口 load 排队降到 5–8 ms 是瞬时现象。
- 修法（instr/umbp_load_pool，均未在真机跑过）：load 独立线程池（VPD_UMBP_LOAD_POOL）+ store 等 GPU 事件改由单个调度线程按序等待、就绪后才占池线程（VPD_UMBP_STORE_DEFER）+ flush 计时。arms u04（去重 + load 独立池）、u05（u04 + defer）。
- 队列（chain_u2）：f10 u05 @ c1216 → f11 u01 @ c1280 → f12 u05 @ c1280。

## 12-06 00:20 f10 u05（k39 + 计时 + 去重 + load 独立池 + store 延迟占池）@ c1216：806,811（f08 805,621 / f09 812,131，持平）
- 三个开关在真机上全部生效（5 个 P 进程 `[umbp_load_pool] patched … load_pool=True store_defer=True flush_timing=True`）。
- **稳态窗口中位数（每 rank，取 load 作业 > 20 的窗口）**：
  | | store 排队 p50/p90 | store 服务 p50/p90 | load 排队 p50/p90 | load 服务 p50/p90 | 每步在途 load p50/p90 |
  |---|---|---|---|---|---|
  | f08 u01 | 495 / 739 | 52 / 521 | 196 / 588 | 58 / 256 | 3 / 12 |
  | f09 u02 去重 | 448 / 700 | 52 / 565 | 180 / 587 | 55 / 273 | 3 / 11 |
  | **f10 u05** | **17 / 326** | **15 / 44** | **3 / 153** | 86 / 324 | 2 / 9 |
  - store 的 GPU 事件等待移到调度线程（p90 ~443 ms），池线程只做 put + flush（put 2–7 / 15 ms，flush 1–3 / 8–10 ms）。
  - load 排队 p50 196 → 3 ms（−98%）、p90 588 → 153 ms；但 load 服务时间上升（58 → 86 / 256 → 324 ms）—— 排队消失后，load 与 store 同时打到 UMBP 服务端，争用从客户端线程池转移到服务端 / MORI。load 端到端（排队 + 服务）p50 ~254 → ~89 ms、p90 ~844 → ~477 ms。
- **吞吐 / TTFT 不变**（TTFT 7.70/16.01 s vs f08 7.37/15.97、f09 7.35/17.06）：c1216 下 P 计算饱和（节奏 461 ms、32k 满步），load 延迟不是瓶颈；与"主机层是为更高并发打基础"的定位一致。
- **新副作用**：本轮出现 10 次 `UMBP standalone transfers are refused while N timed-out transfer(s) are still blocked in MORI`（23:08–23:09 集中，f08 / f09 为 0）→ 并发打到 MORI 的请求变多后有传输超时，期间新传输被拒（按未命中处理）。需要看是 load 独立池（并发 +4）还是 defer 后 store 突发引起；可试 load 池 2 线程或给 store 限流。
- 下一步（chain_u2）：f11 u01 @ c1280（高并发基线）→ f12 u05 @ c1280。

## 12-06 02:24 f11 u01（k39 + 计时）@ c1280：807,180（c1216 f08 805,621，持平；c1152 ~820k）
- **命中率仍 0.980**（c1152 / c1216 / c1280 都是 0.980）→ 与 a04 分析一致：P 饱和使池写入速率封顶，c1280 下主机层容量不是问题，命中不崩。
- 变化在 P 排队：TTFT p50/p90 10.77/22.59 s（c1216 7.37/15.97、c1152 4.6/11）；P 节奏 463 ms、满步；D 拟合 22.0 + 0.136 × r、在跑 ~352（与 c1216 相同 → D 没吃到更多请求，多出来的并发都堆在 P 队列）。
- 主机层：load 64.6 GB/min / rank（c1216 56.6，+14%），load 排队 p50/p90 212/686 ms（c1216 196/588）、服务 72/306 ms；store 排队 509/815 ms。无 refused。KFD 26.3 s。
- 结论：k39 在 c1152 之后是平台（c1216 / c1280 吞吐 ~806–807k，比 c1152 低 ~1.7%），瓶颈是 P 计算；主机层在 c1280 仍能保住命中，但 load 排队随并发增长（p90 已 ~0.7 s）→ 一旦 P 变快，load 延迟会成为下一个限制，u05 的修法正是为此准备。
- f12 = u05 @ c1280 正在启动（同并发 A/B）。

## 12-06 04:27 f12 u05 @ c1280：800,574（f11 u01 807,180，−0.8%）→ u05 不采纳为默认
| 稳态中位数（每 rank） | store 排队 p50/p90 | store 服务 p50/p90 | load 排队 p50/p90 | load 服务 p50/p90 | TTFT p50/p90 | 命中 | MORI refused |
|---|---|---|---|---|---|---|---|
| f11 u01 c1280 | 509 / 815 | 47 / 565 | 212 / 686 | 72 / 306 | 10.77 / 22.59 | 0.980 | 0 |
| f12 u05 c1280 | 21 / 609 | 15 / 48 | **3 / 302** | 102 / 375 | 11.48 / 24.27 | 0.979 | 9 |
- 与 c1216（f10）相同：客户端排队消失，但 load 服务时间上升（72 → 102 / 306 → 375 ms），争用转到 UMBP 服务端 / MORI；并出现 MORI 传输超时 → 新传输被拒（9 次；f10 10 次；不开 u05 的 f08 / f11 为 0）→ 被拒期间按未命中处理。端到端 load 延迟 p50 ~284 → ~105 ms，但吞吐 −0.8%、TTFT 略差。
- **a04 阶段结论**：
  1. 主机层在 c1152 / c1216 / c1280 下命中都稳定在 0.98（P 饱和使写入封顶），高并发下不是命中崩塌问题；
  2. 现在的闭环瓶颈是 P 计算，load 延迟不在关键路径上 → 主机层的客户端排队修复（u05）在当前 P 速度下没有吞吐收益；
  3. u05 把压力推到 MORI 服务端，引入超时拒绝 → 若以后 P 变快需要它，必须同时限流（load 池 2 线程 / store 限流）或提升服务端并发；先作为可选 instr 保留，不进默认。
  4. 写前去重（u02）安全、略正（+0.8% @ c1216，近噪声），可选。
- 后续 a05：SWA bounded replay 窗口重算（每请求 ~120–160 token，P 计划 token 的 2.4–3.1%）—— P 侧真正能减少计算量的主机层用法；可行性分析进行中。
- 37103 在 05:28 到期；下一节点 37673 排队中（Slurm 估计 12-07 09:10）。

## 12-06 05:00 a05 可行性（analysis/swa-replay-host-tier.zh-CN.md）
- replay 精确量：命中 > 128 token 的请求恰好重算 [H−128, H) 128 token（H 128 对齐，4 个 32-token SWA 块），过第 0–19 层全量 + 第 20 层写 KV；重算 token 成本与普通 token 相同（~12.9 µs）→ **占 P GPU 时间 ~2.2–2.9%**（更正 umbp-write-policy 里"减半到 1.2–1.6%"）。
- `--swa-bounded-replay false` **不可行**：同一开关也关掉第 21–39 层的"只算末尾窗口"，32k 步 +~400 ms（P 能力 −45%）；且 Mooncake 两腿须一致。
- 主机层方案 B 可行：核心调度器已有"KV load 含窗口则跳过 replay"（scheduler.py:3602-3609），UMBP worker 已覆盖 SWA 组，只差 UMBP 把 SWA 组报告为已加载 + 在请求 replay 边界存 5 个 SWA 块 + lookup 查窗口；约 300–450 行 + 测试，env 门控 instr。约束：新 token > 128 时才能用窗口（上一轮第 21–39 层只算了末尾 128 行）。仅覆盖"含主机层命中"的请求 → P 能力 +0.8…+1.5%（外部命中占比 0.35–0.5 时）；方案 C（GPU 上保留末尾窗口，覆盖本地命中）再 +1.2…+2.0%，改核心 KV 管理器，风险更高。
- 下一步：先写 `p_replay_count` 计数 instr + `a05-k39-replaycount` arm（下个节点先跑一轮量出外部命中占比，≥0.3 才实现 B），同时起草 B 的骨架与单测 T1–T6。
- 12-06 05:20：`p_replay_count`（计数 instr，7 个单测通过）+ `arms/a05-k39-replaycount.sh`（k39 + 计时 + 计数，GATE=0；k38 会强制 GATE=1）已就绪；方案 B 草稿 `umbp_swa_window`（需 VPD_UMBP_SWA_WINDOW=1 且 VPD_UMBP_SWA_WINDOW_DRAFT_OK=1 才安装，CPU 替身单测 18 项通过，T3-real / T6 未跑，暂无 arm）。umbp-write-policy 两处数字已更正。auto_resume 挂在 37673 上：拿到节点即准备节点并跑 g01 = a05 计数 @ c1152。

## 12-06 10:20 g01（a05 计数 @ c1152，n10-29）稳态测量：外部命中占比 ~97% → 方案 B 立项
- 每 rank 每分钟：命中请求 504–660，其中"含 UMBP 主机层 token"的 491–647（**~97%**），纯本地 GPU 命中仅 12–13；dropped_le128 = 0；新 token > 128 的命中 492–642。
- replay 占调度 token **2.1–2.8%**，其中可由方案 B 覆盖（外部命中且新 token > 128）的 2.0–2.6%。→ 远超 0.3 的立项门槛；几乎所有命中都带主机层部分（关会话亲和 + GPU 前缀缓存 ~53 s 一轮换，命中大多要从主机层补）。
- 下一步：umbp_swa_window 从草稿推进到可跑：在本节点空闲 GPU（2 / 3）上跑真机镜像检查（T3-real，可行则 T6 数值），然后出 arm a06（GATE=1），同节点 A/B（g01 为 A）。
- 12-06 11:10：方案 B（instr/umbp_swa_window）可跑：真机镜像 T3-real（真 Scheduler / KV 管理器 / UMBPStoreConnector，仅 MORI 替身，n10-29 GPU 2）PASS 20/0；A 存 16 个窗口对象、B 只调度 3008 token（= 8000 − 4992，replay_start 0）并加载正是 A 存的窗口；窗口缺失 / 新 token ≤128 / 加载失败均回退为 replay 128。CPU 单测 18 + 7 通过。窗口 lookup 改为随 p_spf 前瞻预取，准入最多等 5 ms，迟到即正常 replay。T6（整模型数值）写好未跑（需 300 GB 主机内存，排在无活跃轮次时）。arm a06（GATE=1）。
- 队列（chain_g）：g01 后 g02 = a06 @ c1152 → g03 = a05 基线重跑 @ c1152（夹心）→ T6 三臂（nocache / replay / restore）。

## 12-06 11:25 g01 a05（k39 + 计时 + replay 计数）@ c1152，n10-29：812,870
- TTFT 4.71/10.53 s、交互 31.2/29.5、命中 0.980；KFD 驱逐 65.9 s（偏高，开局页缓存 2 TB → node_prime 后 316 GB）。跨节点参照：n04-33 上 k39 820,846 / 817,913。
- **更正 10:20 的测量**：整轮稳态（142 个命中 > 100 的窗口）汇总：外部（含 UMBP）命中占比 **0.444**（不是 ~0.97 —— 10:20 那两个窗口正好是多轮阶段开头、GPU 前缀缓存尚空时，命中几乎都来自主机层）；replay 占调度 token 中位数 **2.29%**；方案 B 可覆盖（外部命中且新 token > 128）中位数 **0.89%**。
- → 方案 B 仍过立项门槛（0.44 ≥ 0.3），但预期 P 调度 token 只减 ~0.9%（端到端 ~+0.5–0.8%，接近同节点噪声 0.4%）；剩余 ~1.4% 的 replay 来自纯本地 GPU 命中，要靠方案 C（GPU 上保留末尾窗口）。g02 = a06 照常跑，以判定真实收益。

## 12-06 13:24 g02 a06（方案 B：主机层恢复 SWA 窗口）@ c1152：799,930（g01 812,870，−1.6%）—— 待 g03 夹心确认
- 机制生效：外部命中 42,962 中 36,871 加载了窗口（86%）；replay 占调度 token 2.21% → **1.27%**（整轮汇总，命中 > 100 的窗口）；late 每分钟个位数；门禁 gsm8k 0.975（1 条失控，与改动无关的偶发现象）。
- 但**吞吐 −1.6%、TTFT 变差**（p50/p90 4.71/10.53 → 5.79/13.45 s）；完成请求 94,694 → 93,231（−1.5%）。P 总计算 token 813.8 M → 824.5 M、P 忙时 12,633 → 12,597 s：每完成请求的 P token 8,594 → 8,844（+2.9%），与"replay 少 ~0.9%"相反。
- 可能原因（待查）：①窗口 load 让主机层 load 量 / 时长变大，请求在"等 KV 加载"上停更久（TTFT 上升）；②store 量 +18–23%（每请求多存 5 个窗口块），加重 UMBP 服务端；③节点漂移（g01 KFD 65.9 s，g02 40.5 s）。g03（基线重跑）夹心后再下结论；同时对比 g01 / g02 的 umbp_xfer_timing（load 量与排队）和 P 每请求计算 token 的来源。

## 12-06 15:22 g03 a05 基线重跑 @ c1152：818,490 → 方案 B 确认为负（−1.9%）
| 轮 | 配置 | tok/s/GPU | TTFT p50/p90 | 完成请求 | P 计算 token | 每请求 P token | replay 占比 | KFD |
|---|---|---|---|---|---|---|---|---|
| g01 | 基线 | 812,870 | 4.71 / 10.53 | 94,694 | 813.8 M | 8,594 | 2.21% | 65.9 s |
| g02 | 方案 B | **799,930** | 5.79 / 13.45 | 93,231 | 824.5 M | **8,844** | 1.27% | 40.5 s |
| g03 | 基线 | 818,490 | 4.43 / 9.80 | 95,293 | 814.3 M | 8,545 | 2.18% | 27.9 s |
- 夹心均值 815,680 → B **−1.9%**，TTFT p90 +32%，超出同节点噪声 ~0.4% 很多 → **方案 B 放弃（当前形态）**。
- 矛盾点：replay 确实从 2.2% 降到 1.27%（−0.9 pp），但每完成请求的 P 计算 token 反而 +3.2%（8,570 → 8,844）→ 有别处多算了 ~4% token，抵消并反超 replay 的节省。待查（离线）：窗口恢复是否改变了命中长度 / 对齐（例如命中端被截到更早的块边界）、SWA 窗口块分配是否挤占 GPU 前缀缓存（每请求窗口 ~2.6 MB，远大于 2.9 KB/token 的前缀状态）导致 GPU 命中下降、或恢复失败后的整段重算路径。T6（数值）按队列在 GPU 2 上跑，仅作记录。

## 12-06 16:00 方案 B 变负的根因（analysis/swa-replay-host-tier.zh-CN.md §7，证据排序）
- 服务端按来源计数（两 P rank）：每请求计算 token g01 4,854 / **g02 5,109（+5.3%）** / g03 4,853；本地 GPU 命中 62.2 / 60.8 / 62.0%，UMBP 命中 33.9 / 35.1 / 34.1%，计算 3.91 / 4.12 / 3.91%。多出的 ~255 token / 请求 远大于 B 省下的 ~45–50 replay token。
- 多算的几乎都在"完全没命中"的准入：数量不变，但每个携带 16.3k vs 14.1k token（+15%）→ 本该命中的老会话前缀被逐出、整段重算。
- 根因 1（主证据）：窗口对象是每轮全新、从不重复写的数据，给接近满的主机池额外加 ~0.1–0.3 TB（相当于真正新写入 +16–40%）；池逐出 186k vs 142k / 145k（+30%），逐出开始早 ~10 min → 老会话前缀被挤出。根因 2：单线程 lookup 通道更拥堵（lookup +23%，unavailable 237 vs 80–104），unavailable 按未命中处理。已排除：命中端对齐、窗口加载失败整段重算、抢占（0）、计数口径。
- **新认识**：c1152 时 800 GB 主机池已接近满（约 50–60 min 开始逐出），给池加任何新数据都会把老前缀挤出 → **主机池容量本身在 c1152 已是杠杆**（更正此前"容量不是问题"的判断：命中率汇总看不出，但"无命中整段重算"会随池压力上升）。基线计算占比 3.91% vs trace 理论 3.4%，差距部分来自池逐出。
- 结论：B 现形态放弃；方案 C 只能覆盖 ~3%，不做。下一项：加大 UMBP 池（800 → ~1,100 GB，仍在 InferenceX 1.5 TB 上限内；受 TTM ~1.5 TB 与 Engram 2×189 GiB 约束）看"无命中整段重算"与吞吐是否改善。

## 12-06 17:24 g04 u02（k39 + 计时 + 写前去重）@ c1152，n10-29：815,670 —— 与基线持平
- 同节点基线 g01 812,870 / g03 818,490（均值 815,680）→ 去重 **±0.0%**；TTFT 4.37/9.95 s、命中 0.980、KFD 26.0 s。c1216 时的 +0.8%（f09 vs 单个基线）属噪声。→ 去重安全但无收益，不进默认。

## 12-06 19:38 g05 a07（k39 + UMBP 池 1,100 GB）@ c1152：**711,900（−12.7% vs 基线均值 815,680）→ 放弃**
- 池按预期变大（1,049,041 MiB VMM，起服务正常），池逐出样本 99k vs 基线 142–145k（−31%），命中 0.981。
- 但 **P 满步变慢 27%**：32k 满步 p50 447 → 567 ms、p90 596 → 732 ms；完成请求 95,293 → 82,380；TTFT 16.44/29.27 s。主机内存压力症状：compact_stall 15,516（基线 207–1,185）、KFD 驱逐 84.7 s、pgmigrate 9.9 M。
- 解释：UMBP 1.05 TB + Engram 2×189 GiB + 其他 ≈ 1.4 TB 驱动管理内存，接近 GTT 1,511 GiB，系统可用内存与大页大幅减少 → 内核频繁内存整理 / 页迁移，Engram 主机表查表（P 每步都要）变慢 —— 与"新节点页缓存大导致首轮 P 慢"同一机制。→ 这台节点上主机池 800 GB 已接近可用上限；想要更大的池需先把 Engram 表移走 / 压缩，或换主机内存更大的节点。

## 12-06 20:10 a08 可行性：P / D 共享一份 Engram 主机表（analysis/engram-cross-leg-share.zh-CN.md）
- 两腿表逐字节相同（同模型、同配置、共享模式下整表，384,006,168 / 384,016,682 行），运行时只读（只有加载时 rank 0 写）。现在的共享范围是本引擎的 DP group（rank 0 hipMemCreate(HOST_NUMA) + unix socket SCM_RIGHTS 传 FD），P、D 各一份；两腿同容器 `--ipc=host`，跨腿传 FD 的前提都在。
- **GTT 记账规则**（由 telemetry 反推、与 g03 / g05 吻合）：每个 VMM 分配在创建时把 GTT 记到 ROCr 枚举的第一张卡 card1（P 的卡），连 D 的表也是；映射它的每张卡再各记一次。g03 card1 = 745 UMBP + 2×188.8 Engram + 12 UvaBuffer = 1,134 GiB；g05 = 1,414 GiB（上限 1,511）。→ 共享可省 188.8 GiB（物理内存 202.8 GB），保持 g03 压力时 UMBP 可到 ~1,000 GB。其他大块分配几乎没有可削的（Mooncake 注册的是 VRAM；UvaBuffer 12 GiB）。
- 风险：表只能放一个 NUMA 节点（P 在 socket 0、D 在 socket 1）→ 跨 socket 读，D 的 ITL 须实测；启动顺序（attach 方等创建方加载，启动慢 ~1 min）；驱动 VMM 泄漏（ROCm#13573）须单测验证全退出后 GTT 回基线。
- 已认领 a08；实现 `engram_xleg` instr + GPU 单测（本节点空闲时用 GPU 2 / 3），通过后 A/B：k39 基线 vs 共享 + UMBP 1,000 GB @ c1152（可选：共享 + UMBP 800，单量跨 socket 代价）。
- 12-06 20:45：`engram_xleg` 实现 + GPU 单测 20/20 PASS（n10-29 GPU 2 / 6，真实表尺寸 2 × 94.42 GiB）：attach 0.8 s 并通过 checkpoint 比对；CPU / GPU 读回一致；创建者被杀后 attach 方接管、重启的创建者挂回且 card1 不新增记账；全部退出 GTT 回基线（amdgpu 6.16.13 上未见 VMM 泄漏）；无 P 腿时 D 5 s 后回退自建。GTT：创建记 card1 +188.84 GiB，attach 不在 card1 新增。**NUMA 放置参数不生效**：12 次创建都落在 node 0，lookup 本地 / 跨 socket 差 <1%（D 规模 0.45 ms、P 规模 6.3 ms）→ 跨 socket 风险今天已存在、共享不加重；推测 UMBP 池的"交错"同样没生效，g05 慢可能是 node 0 上 ~1,414 GiB 不可移动页导致的整理与 KFD 驱逐（下轮记录各节点 MemFree）。
- 队列（chain_h）：h01 = a08（共享 + UMBP 1,000 GB）→ h02 = a08b（共享 + UMBP 800，单量共享代价）→ h03 = a05 基线，均 @ c1152。

## 12-06 22:18 h01 a08（P / D 共享 Engram 表 + UMBP 1,000 GB）@ c1152：**825,266（+1.2% vs 同节点基线均值 815,680；AUS 新最好）**
| 轮 | 配置 | tok/s/GPU | TTFT p50/p90 | 完成请求 | 每请求 P token | 32k 满步 p50 | 池逐出样本 | KFD 驱逐 | compact_stall |
|---|---|---|---|---|---|---|---|---|---|
| g01 / g03 | k39 基线（UMBP 800） | 812,870 / 818,490 | 4.71/10.53 · 4.43/9.80 | 94,694 / 95,293 | 8,594 / 8,545 | 447 ms | 142k / 145k | 65.9 / 27.9 s | 1,185 / 286 |
| g05 | UMBP 1,100（不共享） | 711,900 | 16.44/29.27 | 82,380 | — | 567 ms | 99k | 84.7 s | 15,516 |
| **h01** | **共享 + UMBP 1,000** | **825,266** | **4.22/10.69** | **95,923** | **8,429（−1.4%）** | **447 ms** | **108k（−25%）** | **0 s** | **54** |
- 共享在真机端到端生效：P 创建两张表、D 0.3 s attach 并通过 checkpoint 比对、无 FALLBACK；启动更快（D 黄金重启 152 s vs ~211 s）；门禁 gsm8k 0.980。
- 池 1,000 GB 下逐出 −25%、每请求 P 计算 token −1.4%，P 满步不变（447 ms）；**KFD 驱逐降为 0、compact_stall 54、pgmigrate 6.7k**（基线百万级）→ 主机内存压力问题整体消失，这也去掉了基线里 28–66 s 的 KFD 停顿噪声。
- h02（共享 + UMBP 800）将拆分"共享本身（去掉内存压力）"与"池变大"的贡献；h03 基线随后。

## 12-07 00:16 h02 a08b（共享 Engram + UMBP 800）@ c1152：820,621（+0.6% vs 基线均值 815,680）
- KFD 驱逐 0、compact_stall 0、pgmigrate 0；池逐出 143k（与基线 142–145k 相同，池大小未变）；P 满步 448 ms；每请求 P token 817.6 M / 95,446 = 8,566（≈ 基线）；TTFT 4.56/10.80。
- 拆分：共享本身（去掉主机内存压力 / KFD 停顿）≈ **+0.6%**；在此之上池 800 → 1,000 GB（逐出 −25%、每请求 P token −1.6%）再 ≈ **+0.6%**（h01 825,266）。h03 基线跑完后定稿。

## 12-07 02:13 h03 基线（a05）@ c1152：**829,392** —— a08 的增益没有被基线确认
| 轮（时间顺序） | 配置 | tok/s/GPU | KFD 驱逐 | compact_stall |
|---|---|---|---|---|
| g01 09:38 | 基线 | 812,870 | 65.9 s | 1,185 |
| g03 13:36 | 基线 | 818,490 | 27.9 s | 286 |
| g04 15:39 | 去重 | 815,670 | 26.0 s | 207 |
| h01 20:32 | 共享 + 1,000 | 825,266 | 0 | 54 |
| h02 22:30 | 共享 + 800 | 820,621 | 0 | 0 |
| **h03 00:27** | **基线** | **829,392** | **0** | **34** |
- 不共享的基线这次也没有内存压力（KFD 0），且比 h01 / h02 都高 → 之前"+1.2% / +0.6%"主要是**节点随时间漂移**：开局（页缓存 2 TB → node_prime）后的几个小时里内存状态逐渐稳定，KFD 停顿从 66 s 降到 0，基线跟着从 813k 涨到 829k。用 h03 作对照，h01 −0.5%、h02 −1.1%（都接近噪声）。
- 教训：这台节点前半段的轮次受"开局内存状态"影响很大，早期基线不能和晚期臂直接比；需要交替（ABAB）对照。
- 处理：h04（a08 复测，已在跑）→ h05 基线 → h06 a08 复测，形成 B A B A 交替，再下结论。原计划的 h05（共享 + 1,150 GB）取消。
- 结论更新：共享 Engram 的**确定收益**是去掉主机内存压力、让 UMBP 1,000 GB 不再拖慢 P（g05 −12.7% 的问题消失）；对吞吐是否有净增益待 h04–h06。

## 12-07 04:12 h04 a08 复测（共享 Engram + UMBP 1,000）@ c1152：831,215（h03 基线 829,392，+0.2%，噪声内）
- TTFT 4.06/9.97 s、命中 0.981、KFD 0、compact_stall 0。与相邻基线 h03 差 +0.2% → 节点稳定后 a08 对吞吐基本无净收益；h05 基线 / h06 a08 继续交替确认。
- crusoe 03:30 推送了 w/（arms k39–k49 / k95，instr d_a4w4 / d_moe_overlap / mhc_upstream / p_wqb_fuse + vendor，dmoe 表）→ k45（841,193）现可在 AUS 复现。

## 12-07 05:10 AUS 优化暂停（用户决定），转 upstream
- 按用户要求停掉 h05（基线，进行中）与 chain_h3，容器已 stop，定时巡检 cron 已删除；节点 37673 到 09:10 自然到期（未续申）。
- a08 结论（未完成最后一组交替）：h01 825,266 / h02 820,621 / h03 基线 829,392 / h04 831,215 → 节点稳定后共享 Engram + UMBP 1,000 GB 对吞吐无净增益，作为消除主机内存压力的保险项保留。
- 复盘：`RETRO-AUS-1129-1207.zh-CN.md`；upstream 交接（k45 改动清单、步骤、新窗口 prompt）：`HANDOFF-upstream-k45.zh-CN.md`；环境 skill：`skills/dsv41-pd-aus-env`。
