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
| k01 | c30 + SPF lookahead | crusoe | 完成（B/020、A/050） | 窗口吞吐 −0.4%（B）/ +1.0%（A），持平；TTFT p90 −33~−41%；保留进组合 k05 |
| k02 | c30 + P sparse MLA 融合 Q RoPE | crusoe | 完成（B/030、A/060） | 保留：A 安静节点 P 满步 −2.2%（−5.5 ms）、TTFT p90 −24%；窗口吞吐 +0.3%（A）/ +2.8%（B），c896 受 D 限制 |
| k04 | P Engram 主机行预取 | crusoe | 搁置（单测：EARLY=1 更差） | |
| k05 | k01 + k02 | crusoe | 筛选完成（A/070 @ c896、D/030 @ c928） | 窗口 +2.0%（v3-059 c896）/ +1.2%（v3-018 c928），TTFT p90 −40%+；新基础候选，正式确认待排 |
| k06 | decode GMU 0.96 @ c928 | crusoe | 放弃（D/020，v3-018） | 窗口 −0.3%：D KV +3% 但 c928 下 D 受每步计算限制（~350 请求 / rank） |
| c32 | D 单 kernel top-k（vllm#65742） | crusoe | 完成（与 c33 合为 k07：D/040 c928、A/080 c896） | 有效：窗口 +1.0%（v3-018 c928）/ +0.9%（v3-059 c896），D 步 −1.2 ms；纳入 k09 |
| c33 | D FlyDSL sparse MLA（vllm#68996） | crusoe | 完成（与 c32 合为 k07） | 有效（同上）；FlyDSL 0.4.2 可编译；纳入 k09 |
| OffloadingConnector A/B | 主机层换成 vLLM OffloadingConnector + 会话绑定；以 k24 为基础：A = f02（UMBP，亲和关）、A' = UMBP + 亲和 prefill、B = o01（OffloadingConnector 2×400 GB + 亲和 prefill）@ c960 | AUS | 完成（AUS n04-33，f02 / f03 / f04） | A 732,494；A' 731,479（亲和无影响）；**B 695,858（−4.9% vs A'）**：TTFT p50/p90 2.03/5.98 → 5.71/17.96 s，P 节奏 248 → 261 ms，D 在跑 303 → 273；保留 UMBP，OffloadingConnector 放弃 |
| k03 | UMBP touch_gpu_hits（vllm#70776） | crusoe | 放弃 | 镜像 MoRI 1.2.3.post1 无 batch_touch，补丁自动关闭 |
| --max-model-len 收紧 | survey #2c | crusoe | 放弃 | 全量 trace in+out 最大 996,579，>512K 占 11% |
| k08 | decode FULL 图捕获上限 1728 → 2304 token（k=4 覆盖 345 → 460 请求）@ c928 | crusoe | 筛选完成（D/045，v3-018 c928） | **有效**：无图 decode 步 75%→0%，D 均步 105.7→97.8 ms，窗口 +4.4%、交互 +9%；纳入 k10 |
| k09 | k05（k01 + k02，P 侧）+ k07（c32 + c33，D 侧）正式 3600 s 确认 | crusoe | 被 k10 取代（未单独正式跑） | |
| k10 | k09 + k08（P：k01 + k02；D：c32 + c33 + 图上限 2304） | crusoe | 正式完成 c896 / c928 / c960（A/100、A/110、A/130） | **718,880**（A/130 正式 c960，v3-059，crusoe 最好）；705,485（c928）；694,221（c896）；同节点 c30 @ c928 680,089 |
| k11 | k10 + DSpark k=3（黄金 AL 2.90；k08 后 D 成本结构变化，重新评估 k）；k10 / k11 @ c960 并发扫描 | crusoe | 正式完成 c928 / c960 / c992（A/140、A/150、A/190 复测、A/170） | **734,003**（A/190 正式 c960 复测，v3-059，crusoe 最好；A/150 730,276，重复性 ≤0.5%）；c928 723,640；c992 725,696 |
| k12 | k10 + decode prefill-schedule-interval 2 → 1 @ c928 | crusoe | 放弃（A/120，v3-059） | 窗口 +0.5%（噪声内），D 等待 / 在跑不变 |
| k10-AUS → k24-AUS | 改为 k24 @ c960（crusoe 当前最好 737,652）在 AUS 复现（跨集群确认；成为 AUS 基线，后续 OffloadingConnector A/B 的 A 侧）；k10 @ c896 门禁已过（gsm8k 0.985）后被抢占 | AUS | 完成（f02，AUS n04-33，12-05 07:39） | **732,494**（crusoe 737,652 的 −0.7%，跨集群复现）；门禁 gsm8k 0.980；交互 p50/p90 32.6/30.7；TTFT 2.24/5.55 s；命中 0.981；D KV 70.8M/rank |
| k13 | k10 + decode GMU 0.96（c960 下 D KV p90 0.97，已近饱和） | crusoe | 延后（被 k15 优先：同为 D KV，k15 +8% 且不压缩运行余量） | |
| k14 | k10 + prefill max-num-batched-tokens 16384 → 32768 | crusoe | 放弃（E/050，v3-030） | AgentX 第 70 分钟 prefill 显存耗尽（HSA_STATUS_ERROR_OUT_OF_RESOURCES） |
| k15 | k10 + decode --max-num-seqs 512（indexer decode logits 工作区按 S×(k+1) 行预留 18 GiB，−8 GiB 非 KV → D KV +8%） | crusoe | 暂停 | 起栈 KV +8.5%，但运行期 torch 预留 +4 GiB（k=3 时预热第 45–47 分钟 OOM）；诊断中 |
| k18 | k11 + k15（decode max-num-seqs 512）：推 c992 以上的基础配置 | crusoe | 放弃（A/160 @ c992 两次、E/060 @ c960 一次，均在预热第 45–47 分钟 decode OOM） | 工作区行数 2048 < 重算分块 4096 → 由 k20 取代 |
| k17 | k18 + DSpark k=2（黄金 AL 2.43） | crusoe | k24（k23 + k=2）筛选完成（E/090 c960） | 窗口 +0.6%、D 每 token −1.3%；小幅正，作最终叠加候选 |
| #69017 | D mHC FlyDSL（seam / aux / 步末尾段） | crusoe | 放弃（analysis/d-mhc-flydsl.zh-CN.md） | 规则只在 ≤1024 行（seam 129–256 行）启用，我们每 rank 1,150–1,600 行 → 每步仅省 ~0.005–0.025 ms；mHC 占 D 步 ~5% 但在 Mega-MHC，本 PR 不碰 |
| k20 | k11 + decode max-num-seqs 512 + max-num-batched-tokens 2048 + 图上限 2048（k15 修正版：工作区行数 = 单步 token 上限） | crusoe | 放弃（E/070 @ c960 两次、A/180 @ c992 第一次均在预热第 45–46 分钟 OOM） | 根因为分配器碎片化，由 k23 取代 |
| k23 | k11 + decode max-num-seqs 512 + 6 GiB 预留分配块（instr/d_alloc_cushion）+ decode GMU 0.945（修复 k15 系列的运行期碎片化 OOM） | crusoe | 筛选完成（E/080 c960）；A/200 正式 @ c992 进行中 | 整轮无 OOM、运行期 reserved 不涨；decode KV +9.2%，KV p90 0.99→0.87（vs 同节点 k10）；窗口 768,422 |
| k25 | k23 + P 路由 top-k 用 Triton dsv4_topk（P 侧打开 VPD_D_TOPK1） | crusoe | 放弃（E/100，v3-030） | P 满步拟合截距不变；窗口 +1.6% 为节点漂移 |
| k26 | P MoE 头尾空等回收：共享专家挪进 AG1 / RS3 窗口 + 不等长分块（改 p_moe_chunk2） | crusoe | 放弃（E/110，v3-030） | 单测 −3.44 ms / 步，引擎内 P 满步不变（窗口 +0.3%）；共享专家窗口单测即更差 |
| k39-AUS | k39（k38 + k27 P 侧；AUS 按 crusoe LOG 重建 arm，D a4w4 表在 AUS 生成并 PASS）@ c1152 在 AUS 复现（crusoe 827,487） | AUS | 完成（f05，AUS n04-33，12-05 13:20） | **820,846**（crusoe 827,487 的 −0.8%，跨集群复现成立）；gsm8k 0.970；交互 32.0/30.3；TTFT 4.84/11.32 s；命中 0.980；P 满步 32k、节奏 446 ms；D 拟合 22.6 + 0.129×r、在跑 355 |
| a01 | P wq_b 输出与 q RMSNorm + fp8 量化融合（k39 步分解 #4 衍生项：wq_b 每层 2 GiB bf16 中间结果，预计 P −8…−12 ms / 32k 步）；先可行性分析 + 2 卡单测 | AUS | 放弃（可行性分析，analysis/p-wqb-qnorm-fusion.zh-CN.md） | 前提不成立：V4.1 wq_b 之后无 q RMSNorm（attention.py:1230 apply_q_norm=False，q_norm 在 wq_b 输入侧）；k02 已去掉 wq_b 后的 Q 处理遍。剩余 (a) qr norm+MXFP8 合并 −0.6…−0.9 ms/步（噪声下）、(b) wq_b epilogue 出 fp8 q −4…−8 ms/步但 c1152 仅 +0.1…+0.3%（D KV 封顶前 P 加速不提峰值）→ 暂不做 |
| a02 | k39 + decode 图捕获上限 2304 → 1536（k=2 时纯解码步 ≤ 512 × 3 = 1536 token，上限以上的图从不回放；vLLM 把图池内存从 KV 预算里扣）→ D KV ↑（c1152 下 D KV 是瓶颈） | AUS | 放弃（f06，AUS n04-33） | 817,913（−0.36% vs f05，噪声内）：图共享内存池，池仍 4.48 GiB、D KV 不变 |
| a03 | k39 + decode cushion 6 → 4 GiB + decode GMU 0.945 → 0.952（k=2 验证步 ≤ 1,536 行，瞬时 ~4 GiB；还给 KV 2 GiB → D KV +1.9%） | AUS | 完成（f07，AUS n04-33） | 820,269（与 k39 持平）；D KV +1.9%，无 OOM；c1152 受 P 限制，留作高并发余量 |
| a04 专项 | 主机层（UMBP）写入 / 读取策略专项：为更高并发（c1216+）保住命中——write-back（逐出前保证写出）、写前去重、异步 / 批量 store 与 load、预取；以及 store / load 不干扰 P forward 与调度。分析 analysis/umbp-write-policy.zh-CN.md，AUS 节点自主 A/B | AUS | 阶段完成（f08–f12，AUS n04-33） | c1216：u01 805,621 / u02 去重 812,131 / u05 806,811；c1280：u01 807,180 / u05 800,574。命中 c1152–c1280 均 0.98；load 客户端排队 p50 ~200 → 3 ms，但 P 饱和下无吞吐收益，且 u05 引发 MORI 超时拒绝 → u05 不进默认，u02 可选；u02 @ c1152 同节点确认 815,670 vs 基线均值 815,680（持平）→ 不进默认 |
| a05 | 消除 SWA bounded replay 的窗口重算：把每个请求末尾窗口（128 token）的 SWA KV 存进 UMBP 主机层，命中时加载、不再重算（每请求 ~120–160 token = P 计划 token 的 2.4–3.1%）；先可行性 + 单测 | AUS | 放弃（方案 B 当前形态，AUS n10-29 g01 / g02 / g03） | 外部命中占比 0.44；B 让 replay 2.2% → 1.27%，但吞吐 799,930 vs 夹心均值 815,680（−1.9%），每请求 P token +3.2%（原因待查）；flag 方案不可行（关掉第 21–39 层截断，P −45%） |
| a07 | 加大 UMBP 主机池 800 → 1,100 GB（a05 根因分析：c1152 时 800 GB 池 50–60 min 开始逐出，老会话前缀被挤出 → "无命中整段重算"；GTT 上限 1,511 GiB，当前占 ~1,123 GiB；InferenceX 上限 1.5 TB）@ c1152 | AUS | 放弃（g05，AUS n10-29） | 711,900（−12.7%）：池逐出 −31%、命中 0.981，但 P 满步 +27%（447 → 567 ms）—— 主机内存压力（compact_stall ×13–75、KFD 84.7 s）拖慢 Engram 查表；800 GB 已近本节点可用上限 |
| a08 | P / D 共享同一份 Engram 主机表（同节点同容器，两腿逐字节相同、运行时只读；VMM 创建时 GTT 全记在 card1，共享可省 188.8 GiB）→ UMBP 池 800 → ~1,000 GB 而不加内存压力；env 门控 instr engram_xleg | AUS | 完成（AUS n10-29，h01–h04） | h01 825,266 / h02 820,621 / h03 基线 829,392 / h04 831,215：节点稳定后无净增益（早期"+1.2%"是节点漂移）；消除主机内存压力（KFD 0），作为保险项保留 |
| NVFP4 KV | #57523 的 288 B 记录（= DSV4.1 原生 FP4 主 KV 格式） | crusoe | 待定·延后（12-03 用户决定：B300 对标 recipe 均为 fp8 KV，改用 FP4 KV 有不对等嫌疑；先做其他项，最后再议） | 预期 D KV +26–33%；代价：关闭 aiter sparse MLA，放弃 k02 / c33；如重启需 InferenceX 书面确认 |
| P PP2 | 结构性大项 | 无人 | 未开始 | |
| k27 | k23 + prefill max-num-batched-tokens 32768 + prefill GMU 0.93（k14 的 32k 步 P 每 token −13%，但起栈后空闲仅 0.6 GiB → OOM；降 GMU 留 ~6.4 GiB） | crusoe | 筛选完成（E/130，v3-030） | P 每 token −15%、整轮无 OOM、命中不变；c960 端到端持平（D 受限）→ k29 = k24 + k27 @ c1024 正式（A/240） |
| k28 | k23 + prefill max-num-batched-tokens 24576 + prefill GMU 0.94（k27 的中间点 / 备选） | crusoe | 放弃（E/140，v3-030） | P 每 token −8%（k27 −15%）；被 k27 支配；decode 饱和下 P 余量不转化为吞吐 |
| k93 | decode 剖析诊断（k24 + D rocprofiler + 经典执行器，不计分）→ D 步分解 | crusoe | 进行中（E/150 排队，v3-030） | |
| k30 | k24 + decode VLLM_ROCM_AITER_MOE_DISPATCH_POLICY=1（d-step-breakdown #5）+ d_agrs_probe（查 decode MoE AG/RS 为何不走 aiter IPC，#1） | crusoe | 放弃（E/160，v3-030） | decode 步 88 → 145 ms，吞吐 −36%；单 kernel sort 远慢于 auto 多阶段 |
| k31 | k24 + decode aux（共享专家）流恢复普通优先级（d-step-breakdown #2：共享专家与路由 gate GEMM 抢资源，~1.5 ms / 步） | crusoe | 放弃（A/260，v3-059） | 同请求数下 decode 步长不变（66–81 ms 各档 ±0.6 ms） |
| d_aiter_ag | decode MoE dispatch AG 改走 aiter IPC custom AG（d-step-breakdown #1） | crusoe | 放弃（单测 burst 382527） | 图内逐位正确，但 aiter 比 PyNccl 慢 7–24%（4 次带屏障的 AG vs 1 次分组 RCCL） |
| k33 | k24 + decode 专用 aiter MoE 表：E384/top-6 的 4096 桶改用 2048 桶行（dmv3：MoE 整次 ×1.03–1.10 @ 2070–3072 token） | crusoe | 进行中（E/180 排队，v3-030，12-04 06:10 UTC） | |
| k32 | k24 + decode 共享专家放主流（VLLM_DISABLE_SHARED_EXPERTS_STREAM=1） | crusoe | 放弃（E/170，v3-030） | 同请求数下 decode 步长 +0.2…+1.6 ms |
| k47 (a01 重认领) | P wq_b GEMM 尾段直接写 fp8 q（含 RoPE），注意力回到原生 fp8-q kernel（analysis/p-wqb-fusion） | crusoe | 放弃（单测 wqb2） | 数值 PASS；RoPE 尾段使 GEMM +270–300 µs，抵消注意力收益，净 −27…+144 µs / 层 |
| k45 | k43 + P 共享专家窗口（p_moe_chunk3 SHEXP_WINDOW=1，32k） | crusoe | 完成（H/055 正式 c1152） | **841,193**（crusoe 最好，+1.5% vs k43）；k43 = k39 + D combine / GEMM2 重叠（828,836，交互 +4–11%） |

## 给 crusoe 的请求（AUS，12-06 04:35 UTC）
- crusoe 目录下的 `w/arms` / `w/instr` 最后一次推送是 12-04 10:00：k40 之后的 arm（k43 / k45 / k48 …）和 k43 的 D combine / GEMM2 重叠 instr 都不在仓库里，AUS 无法复现当前最好 k45（841,193）。请把 arms、instr、tune（含 dmoe 表）同步推送一次。

## AUS 状态（12-07 05:10 UTC）
- AUS 优化暂停，转向 upstream（新窗口，基于 k45；记录将放在本分支新目录）。交接：`HANDOFF-upstream-k45.zh-CN.md`；复盘：`RETRO-AUS-1129-1207.zh-CN.md`。AUS 不再认领新的优化项。
| k49 | k45 + mHC 上游 kernel 回移植（vendor/mega-mhc-upstream 预编译，P / D 两侧） | crusoe | 放弃（J/035、J/050） | 漂移修正后 +0.1%；k51（k50 + k49）不优于 k50 |
| k50 | k45 + P --long-prefill-token-threshold 8192（AMD 配方） | crusoe | **采纳（新基线）**（J/030、J/060） | 漂移修正后 +1.2% / +1.7%；单轮最好 **853,677**；TTFT p90 −30% |
| k60 | D 改 DEP2（EP2 + aiter_mega_moe + MoRI + amd_kernels）于新镜像 deepseek-v41-flash-8a13616（Infera 层重建），量化 EP decode 每卡能力 → 决定 P4 + D4（DEP4）| crusoe | 诊断中（K/040 vs K/050 @ c768：−14%，D 步长 ×1.28；c1152 decode OOM；队列 M k96 profile） | DEP4 外推 D 每卡 ~0.95–1.2 < 1.4，暂不申请 8 卡 |
| up-k45 | k45 上游化：nightly c0e35334 + vLLM main + 上游 PR commit 的镜像上重建 k45（记录 `llying/vllm-1p1d-dsv41-upstream-20261207/`） | AUS | 进行中（12-07，v0 镜像构建） | |
| p8d8 | P8D8 两节点：节点 A 4×P2（k50 P）+ 节点 B D8（DEP8：AMD mega_moe + fused_ep8 + S49，对照 k62c）；M0 跨节点 RDMA / Mooncake 测试（scripts/xnode_rdma.sbatch） | crusoe | 进行中（12-10：M0 跨节点 RDMA 通过（rail-only，需 dest affinity）；M1 = 1×P2 + D8 DEP8 两节点，队列 X） | |
