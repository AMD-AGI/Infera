# vLLM P4D4 70k recipe 反向移植到 Infera + SGLang：差距分析与移植方案（2026-12-02，纸面分析，未跑新实验）

对象：GLM-5.2-MXFP4，MI355X 单节点 P4D4（prefill TP1 × PP4 在 GPU 0–3，decode 4 卡在 GPU 4–7），InferenceX AgentX，3600 s，tok/s/GPU。

数据来源（下文简写）：
- **[V-aus]** 本分支 `llying/vllm-p4d4-aus-20261127/`（`SUMMARY`、`LOG`、`kit/`、`patches/PATCHES.md`、`results/pareto/`）。
- **[V-opt]** 本分支 `llying/vllm-pd-opt-20261123/`（`README`、`SUMMARY-20261125`、`ITEMS-STATUS`、`HANDOFF`、`STRUCTURAL-OPTIONS`、`MOE-KERNEL-FEASIBILITY`）。
- **[V-cru]** 本分支 `llying/vllm-p4d4-crusoe-20261117/README.zh-CN.md`。
- **[V-plan]** 本分支 `llying/vllm-pd-opt-plan-20261123/PLAN.zh-CN.md`、`llying/vllm-pd-plan-20261117/PLAN.zh-CN.md`。
- **[V-A]** 本分支 `llying/vllm-decode-trackA-20261118/README.zh-CN.md`。
- **[S-xxx]** `dev/pd_opt/glm_5.2_agentx` 分支：`llying/dp-graph-variant-fix-aus-20261103/{RESULT,BOTTLENECK-PP8-20261109,REANALYSIS-20261112,REVIEW-20261112}.zh-CN.md`、
  `llying/best-4p4-51k-20261103/README.zh-CN.md`、`llying/prefill-opt-20261027/README.zh-CN.md`、`yihou/glm52.llrepro-*`；PR #235 的 kit
  `examples/sglang_pd_glm5.2_agentx/`（head `a1f49449`）。
- sglang 分支历史的整理稿（含每条结论的文件路径）：同目录 `SGLANG-HISTORY.md`。

所有成绩都是 forced / golden 接受（K3 2.99、K4 3.33、K5 3.61），除注明外为单次运行。数字前带"约"、"估"的都是推算。

---

## 0. 结论

1. **vLLM 的 70k 不是"每一步 decode 更快"换来的，而是"能把并发推得更高"换来的。** 同一集群（AUS MI355X）、按交互性对齐：
   - 交互性 p90 ≥ 约 82：两边持平，低并发段 sglang（K5）反而更好（p90 ≈ 98 时 sglang C48 32,819 对 vLLM C32 22,500）；
   - 交互性 p90 ≈ 65–75：vLLM 高约 **17–19%**；
   - sglang 在 C104 到顶（53,460 @ 65.4；C112 −2.2%），vLLM 一路到 C152（70,989 @ 60.1，C168 才掉）。
   同负载下两边的 decode 步长拟合几乎一样（busiest rank 17 个请求、约 2M 上下文时都是约 37–39 ms，见 2.3 节）。
2. **sglang 在 C104 饱和的直接原因：decode KV 被"还没开始 decode 的请求"占住。** sglang 的 decode 在握手时就给请求预分配整段上下文的 KV，
   而这些请求可能还在 prefill 排队、计算或传输。C104 时 decode 上在跑约 49 个、等传输约 17 个、等预分配约 2.6 个，
   **约 1/4 的 decode KV 被不产出 token 的请求占着**。到 C112 时，多出来的 lane 没有变成在跑的请求（中位仍 49），全部堆在 prefill 排队（86%）和预分配等待（2.6 → 7.4）里。
   [S-RESULT §4.8、S-BOTTLENECK-PP8 §4b 第 2 条]
   vLLM 走串行下发：router 等 prefill 回复后才把请求发给 decode，decode 收到后才分配 KV、拉取（约 0.5 s），所以 decode KV 只给"马上要 decode 的请求"用。
   **sglang 自己有同样机制的晚分配**：`--disaggregation-decode-allocation-policy prefill_complete`（v0.5.21 起）。10 月实测三次，结论是"收益约为零"，
   原因是整段 KV 传输进了关键路径，当时单请求约 1.4 GB/s，传输从 2.6 s 涨到 4.7 s。详见 3.3 节。
   现在的条件变了：同节点 RDMA 回环、Mooncake 修复之后，传输快得多；vLLM 承担的是同样的整段传输，在 C152 也成立。所以值得在 P4D4 上重测。
   当时（v0.5.21–v0.5.23）它不允许 PP prefill。**12-03 更正：sglang#45337（11-28 合入）已支持 PP prefill**，main 只禁止 decode 侧开 PP，所以现在可以直接在 P4D4 上测（见 `../sglang-main-rebaseline-20261203/` 的 B7 臂）。
3. **vLLM 的其余结构性优势**：
   - decode KV 池更大：每 rank 3,490,880 token，sglang 3,093,376，多 **+12.9%**。来源是目标层 dense 在线 FP8（+8.1%）、MXFP4 indexer K cache（+2.9%）、decode 激活预留缩小（+6.3%）。
   - MTP 草稿 4：+1.2%。
   - MoE 分发先量化成 FP4，并且每层只做 1 次 all-gather：步长 −1.5–2 ms。
   - decode 的 sparse MLA 与 indexer 更快：sparse MLA 约 3.3 ms/步，sglang 6.8；indexer 打分约 1 ms，sglang 3.4（含 top-k）。
   - prefill 分块 4096 + 长请求阈值 2048：消掉超长冷请求造成的 prefill 停顿。
   - 1.9 TB 写穿式 CPU KV 层。
4. **vLLM 前一半的提升（48.5k → 53.7k）对 sglang 没有借鉴价值**：那是在修 vLLM 自己的问题。主要几项是元数据构建里的 host 同步（+9.1%）和抢占后整段重算（+4.2%）。
   还有几项 sglang 早就有：graph 内 aiter AG/RS（= sglang `ROCM700A=0`）、#47897 / #47872 kernel（= sglang KF overlay）、tokenizer 多 worker、Rust router。见 2.2 节。
5. **移植后的预期（估计，按 4.x 节逐项）**：
   - 只做不改数值的 decode / prefill 项：C104 约 +5–8%（56–58k）。
   - 再做"decode 晚分配"（第 3 节）+ dense FP8（换用快的 GEMM 路径）+ MXFP4 indexer，并把并发推到 C128–C144：约 **63–70k**。
   - 要做到超过 70k，还要同时解决 prefill 的吞吐上限（在 C104 时 sglang 的 prefill 就已经 66% 的时间有排队）。
6. **优先级**（第 5 节）：
   - 第一步，先补一次 sglang P4D4 C104 的 prefill trace（PP 各级），以及一次 decode KV 占用拆解。sglang 侧从没做过 prefill trace。
   - 第二步，decode 晚分配。它是唯一能解开并发上限的结构项，没有它，其他项的收益都会被 C104 的天花板吃掉。
     先用便宜的方法验证传输代价：量现在 P4D4 的单请求传输时间，并在非 PP 的 prefill 形态上直接 A/B `prefill_complete`。
     再决定是让 `prefill_complete` 支持 PP，还是做"prefill 开算时才握手"的折中方案（3.3 节）。
   - 第三步，并行做 decode 的 FP4 dispatch、MXFP4 indexer、dense FP8（快 GEMM 路径）、K4、MLA absorb BMM 表（已调好但没进 kit）。
   - 最后，用加并发来兑现前面几步的收益。

---

## 1. 两边的 recipe 与结果

### 1.1 配置

| 部分 | sglang（PR #235 kit） | vLLM（`vllm-p4d4-aus-20261127` kit F-B0 / crusoe a49） |
|---|---|---|
| 镜像 | sglang v0.5.22（ROCm 7.2）+ 5 个整文件补丁 + KF overlay + 2 份 BF16 GEMM 表 | vLLM nightly `de7cf7f8` + 12 个上游 / fork PR（逐字 `gh pr diff`），无覆盖层 |
| prefill 并行 | TP1 × PP4，层 20/20/20/18，`--pp-async-batch-depth 1`，`SGLANG_PP_COMM_OVERLAP=1` | TP1 × PP4，层 20/20/20/18（vLLM 异步 PP 自带微批流水） |
| prefill 批 | chunk 8192、max-prefill 8192、shortest-prefill-first、mem 0.88 | `--max-num-batched-tokens 4096 --long-prefill-token-threshold 2048`、FCFS + `--cache-aware-admission-window 128`、mem 0.88 |
| prefill 缓存 | HiCache write_back 250 GB / 级（合计 1 TB）+ evict-headroom 512K + backup-quota 16 | OffloadingConnector 写穿 CPU 层 1.9 TB（LRU）+ #69540 / #68845 |
| decode 并行 | TP4 + DP4 attention，MoE TP4（EP1），graph 内 aiter AG/RS | DP4 × TP1，MoE 平铺 TP4（非 EP），graph 内 aiter AG/RS（fork #13） |
| decode 显存 | mem 0.95，`--chunked-prefill-size 32768`，**KV 3,093,376 / rank** | mem 0.95，`--max-num-batched-tokens 2048`，**KV 3,490,880 / rank** |
| decode 准入 | 握手时预分配整段上下文（`CLIP_MAX_NEW_TOKENS_ESTIMATION=8`），无 decode 前缀缓存 | prefill 完成后才下发（`INFERA_VLLM_MOONCAKE_SERIAL=1`），贪心准入 + 抢占；decode 开前缀缓存 |
| 数值 | FP8 KV；**草稿 MoE FP8（`DRAFT_MOE_FP8=1`，InferenceX 不允许）**；dense BF16；indexer K FP8 | FP8 KV；草稿按发布精度；**目标层 0–77 dense 在线 FP8（PTPC）**；**目标层 indexer K MXFP4**、草稿层 FP8 |
| decode kernel | KF sparse MLA（#47278）、KF indexer 打分 + top-k（#47897 / #47872）、KF MXFP4 MoE（无 PR） | aiter asm 稀疏 MLA、MXFP4 paged indexer（#61985）、Triton 精确 top-k（fork #17，源自 #47872）、FP4 dispatch + 一次 AG（fork #15 / #16） |
| MTP | EAGLE K3（低并发 K5），prefill 也带草稿 | MTP 草稿 4（golden 3.33），prefill 也带草稿 |
| 传输 | Mooncake RDMA 回环（`MC_DISABLE_HIP=1`），推送 | Mooncake RDMA 回环（`MC_DISABLE_HIP=1`），decode 拉取 |
| router | Rust kv-aware，20 / 2，session affinity prefill，guard release completion，decode input demand，W = 400,000 | 相同参数，W = 125,000（C ≥ 128）/ 1,000,000（C ≤ 96），串行下发 |
| 最高点 | **K3 C104 53,460 @ p90 65.4**（不用 FP8 草稿：52,830） | **C152 70,989 @ p90 60.1**（C1 四次均值 70,412） |

### 1.2 Pareto 对齐（AUS，单节点，交互性 = 传统口径 p90）

| 并发 | sglang（PR #235） | vLLM（[V-aus] `results/pareto`） |
|---|---|---|
| C16 | — | 10,581 @ 111.8 |
| C32 | 23,530 @ 106.8（K5） | 22,500 @ 97.5（草稿 4） |
| C48 | 32,819 @ 97.8（K5） | 31,673 @ 90.8 |
| C64 | 43,245 @ 81.6（K5） | 43,508 @ 81.9 |
| C88 / C96 | 50,650 @ 69.3（K3 C88） | 56,611 @ 74.6（C96） |
| C104 | **53,460 @ 65.4**（K3，峰值） | — |
| C112 | 52,478（−2.2%，两节点，W=0） | — |
| C128 | — | 65,496 @ 61.4 |
| C152 | — | **70,989 @ 60.1** |

按交互性插值：
- p90 65.4：vLLM 约 62.8k，比 sglang 高 **+17%**。
- p90 69.3：vLLM 约 60.2k，高 **+19%**。
- p90 81.6：两边持平。
- p90 ≈ 98：sglang 32.8k，vLLM 约 22.6k，**sglang 高约 45%**。

**含义**：sglang 在低并发段的每步速度更快。原因有两个：一是 decode 步长拟合的固定部分只有 21.3 ms，vLLM 是 27.5 ms（2.3 节）；二是 K5 的 KF kernel 组合。这一段不需要从 vLLM 移植任何东西，移植时也不能把它弄退化（4.6 节）。
**移植的目标是 p90 ≤ 75 这一段，以及 C104 之后的并发上限。**

---

## 2. vLLM 从 48.5k 到 71k 的每一步，以及各步对 sglang 意味着什么

### 2.1 完整轨迹（成对或单次；来源 [V-cru] 1q、[V-opt] 总览表、[V-aus]）

| 阶段 | 改动 | 成绩 | 增益 | 类别（见 2.2） |
|---|---|---|---|---|
| m10（crusoe） | v0.34 + Rust 串行路由 + #47897 + aiter AG/RS 修正 + renderer 4 + CPU 层 1.9 TB（精确锁页） | 48,572 | sglang 的 91% | 多数 A，CPU 层 B |
| a1 | 去掉 ROCm 稀疏 MLA 元数据里的 `seq_lens.cpu()` 同步（#58710） | 49,476 | +9.1% | A |
| a2 | decode 前缀缓存（消掉抢占后整段重算） | 51,572 | +4.2% | A（sglang 不重算） |
| a3 | vLLM 内部 DP 均衡 | 52,144 | +1.1% | A（sglang 已有 router 均衡） |
| a5 | decode BF16 GEMM 表 + KV 感知 DP 均衡 | 52,784 | +1.2% | A |
| a7 | **FP4 dispatch**（MoE 分发前量化成 MXFP4） | 53,092 | +0.6% | **B** |
| a6 / a8 | **decode `--max-num-batched-tokens 2048`**（激活预留 8192 → 2048，KV +6.3%） | 53,702 | +1.0% | **B** |
| a18 | Triton 精确 decode top-k（#47872 移植） | +1.4% | — | A（sglang KF 已有，见 4.5 节的正确性问题） |
| a19 / a20 / a25 | **prefill 分块 4096 + 长请求阈值 2048**（与 top-k 叠加 +4.5–5.2%） | 56,395 | +5.2% | **B** |
| a34 | **目标层 dense 在线 FP8**（KV +8.1%，步长 −6%） | 58,065 | +3.2%（同节点成对） | **B**（sglang 测过无收益，原因见 4.3 节） |
| a35 / a39 | **MXFP4 indexer K cache**（目标层，KV +2.9%） | 58,901 | +1.3% | **B** |
| a41 | CPU 层 LRU 去 O(n) 停顿（#69540）+ 合并命中区间（#68845） | 59,070 | +0.3% | B（sglang HiCache 无对应问题） |
| a42 | **每层 MoE 的 4 次 all-gather 合成 1 次**（FP4 hidden + topk ids / weights 打包） | 59,470 | +0.7% | **B** |
| a44 | **MTP 草稿 4**（golden 3.33） | 60,170 | +1.2% | **B** |
| a47 / a48 / a49 | **并发 C120 / C136 / C152** | 64,331 / 68,471 / **71,061** | +6.9% / +6.4% / +3.8% | **B（关键）** |
| a50 | C168 | 61,429 | −13.6% | prefill 崩 |
| aus C1 | 同配置全部换成上游 / fork PR 原样 diff | 均值 70,412 | — | — |

### 2.2 分类

- **A 类：vLLM 自己的缺陷或缺项，补上后只是追平 sglang，sglang 不需要移植。**
  - host 同步，+9.1%：sglang 的 decode GPU 空闲只有 0.5–0.8 ms/步。
  - 抢占后整段重算，+4.2%：sglang 用预分配准入，不抢占重算。
  - Python 路由 tokenize 堵塞事件循环：sglang 一直用 Rust 路由。
  - renderer 单线程：等价于 sglang 的 `--tokenizer-worker-num 4`。
  - aiter AG/RS 不进 FULL graph：等价于 sglang 的 `SGLANG_USE_ROCM700A=0` + #48302。
  - #47897 / #47872 kernel：sglang 的 KF overlay 早就有。
  - BF16 GEMM 表：sglang 有两份。
  - DP 均衡：sglang 用 router 权重 400k。
  - 这些项合计约占 vLLM 总提升的一半（48.5k → 约 54k）。
- **B 类：vLLM 真正领先、值得移植的部分。** 按机制分为四组：
  1. decode KV 有效容量：串行下发（第 3 节）、dense FP8、MXFP4 indexer、激活预留缩小；
  2. decode 每步：FP4 dispatch + 打包 AG、sparse MLA / indexer kernel、MTP 草稿 4；
  3. prefill：分块 + 长请求阈值、CPU 层容量；
  4. 用加并发兑现前三组。

### 2.3 同负载下 decode 步长：两边差不多

| | 拟合 | busiest 17 请求、2M 上下文 | busiest 25 请求、3.5M 上下文 |
|---|---|---|---|
| sglang TP4（E11 + fix，[S-RESULT §4.5]） | 21.3 + 0.70·req + 1.66·ctx(M) | 约 36.5 ms | 约 44.6 ms |
| vLLM DP4（a42 逐步日志，[V-opt] 总览 11-26 07:30） | 27.5 + 0.592·req + 0.83·ctx(M) | 约 39.3 ms | 约 45.2 ms |

- 实测：sglang C104 的 verify 约 42.6 ms，ITL p50 14.1–14.5 ms；vLLM C104 K3 中位步长 38–39 ms，ITL 13.0 ms（a41 / a42）。同负载下差距在 10% 以内。
- 差别在斜率。vLLM 的上下文斜率只有 sglang 的一半，因为它用了 MXFP4 indexer 和 Triton top-k；请求数斜率也略低，因为 MoE 的 all-gather 更省。
  这两点让 vLLM 在高并发、长上下文时更占便宜。sglang 的固定部分更低，所以低并发时占便宜。
- 每步构成（两边负载不同，只看方向）：

  | 项 | sglang TP4 C104（[S-RESULT §4.1/§4.6]） | vLLM a41（C104 K3，dp1，约 42.6 ms） |
  |---|---|---|
  | MoE GEMM | 17.7（KF，5.81 TB/s） | 17.4（aiter，带宽上限） |
  | dense GEMM | 7.9（BF16 + 调优表） | 8.95（FP8 hipBLASLt 约 1.9 + BF16 lm_head 等 1.4 + …） |
  | MoE 通信 | 5.2（AG 2.83 + RS 2.32） | 4.15（RS 2.1 + 小 AG 0.78 + …），a42 再 −0.65 |
  | sparse MLA | **6.8** | **3.3** |
  | indexer（打分 + top-k） | **3.4** | **约 1.0 + 约 1.5**（MXFP4 打分 + Triton top-k） |
  | norm / rope | 1.2 | 1.25 |
  | 草稿 | 2.1 + 2.2（verify 外） | 含在步长里 |

  sglang 的稀疏 MLA 多约 3.5 ms、indexer 多约 1 ms、MoE 通信多约 1–1.5 ms；dense 少约 1 ms。

---

## 3. sglang 为什么在 C104 到顶：decode KV 被预分配占住

### 3.1 证据（sglang 分支自己的数据）

| | C104（两节点，53,666） | C112（52,478，−2.2%） | 来源 |
|---|---|---|---|
| decode 在跑中位 / busiest rank | 49 / 16 | 49 / 16 | [S-RESULT §4.8] |
| decode 等预分配 | 2.6 | **7.4** | 同上 |
| decode 等传输（已预分配、KV 还没到） | 17.0 | 19.8 | 同上 |
| prefill 有排队的时间 / 排队均值 | 66% / 3.45 | **86%** / 5.19 | 同上 |
| decode KV 用量 | 均值 0.82–0.92，25% 的时间 ≥ 0.97 | — | [S-best-4p4 结论 2]、yihou llr C104 |
| 其中被预分配给还在 prefill 的请求 | 0.23（10-29 E1 栈） | — | [S-prefill-opt 10-29 03:40] |

- **每个 decode rank 平均有约 4 个请求（17 / 4）在占 KV 等传输。** 它们的 KV 是整段上下文（10 万–25 万 token）。
  按"在跑 49 + 等传输 17"算，约 26% 的 decode KV 不产出 token。
- sglang 自己的结论：[S-BOTTLENECK-PP8 §4b] 第 2 条说"prefill 排队占住了 decode 的 KV：decode 在握手时就为请求预分配整段上下文的 KV，排在 prefill 队列里、还没算的请求已经占着 decode 显存"；
  建议"让 decode 晚一点预分配（例如 prefill 快算完时才握手），或给 decode 更多 KV"。PP8 C208 时，"KV 用量加上预分配 ≥ 0.95"占 90% 的时间。
- **这形成一个反馈环**：decode KV 满 → 新请求等预分配 → sglang 的 prefill 要等 decode 预分配完成才开始算（bootstrap）→ prefill 看起来"排队"。
  但 prefill 单级利用率只有约 62%（[S-BOTTLENECK-PP8 §4a]），所以 TTFT 拉长，lane 周期变长，吞吐不涨。
  到 C112 时，多出来的 8 条 lane 全部变成排队，在跑数一个都没加。

### 3.2 vLLM 怎么避开的

- `INFERA_VLLM_MOONCAKE_SERIAL=1`，即 Infera PR #256 里的 `--vllm-mooncake-serial`：router 先发 prefill，等 prefill 回复，再把请求发给 decode。
  decode 这时才分配 KV 并拉取。
- 最初是为了防止并发预留下的循环等待死锁（[V-cru] 1c、[V-plan] U16）。效果上，decode KV 只给"马上要 decode 的请求"用。
- 代价是 decode 侧多了"等 KV 空间 + 拉取"约 0.65 s（a25：拉取 0.48 s + 等空间 0.17 s，[V-opt SUMMARY §6]）；在 C152 时 decode 排队 2.86 s。
- prefill 算完后要占着自己的 KV，直到 decode 拉走。但 prefill 的 GPU KV 池很空（a8 时只用 12.8%），还有 1.9 TB CPU 层兜底，所以这几乎没有成本。
- 结果：vLLM C104 时 decode KV 平均只用 64%（p90 83%），才有把并发推到 C152 的余量（[V-opt HANDOFF 00000]）。
  到 C152 时，decode KV 平均 87%，prefill 算力也到顶，两者同时饱和（[V-opt] 总览 11-26 18:25、a53）。

### 3.3 sglang 已有的晚分配 `prefill_complete`：之前的实测、为什么当时没收益、为什么值得在 P4D4 上重测

**机制**：sglang v0.5.21 起有 `--disaggregation-decode-allocation-policy {early,prefill_complete}`，默认 early，两个角色都要设。
- prefill_complete 走 optimistic prefill：prefill 不等 decode 分配就开算，算完 `mark_prefill_complete()`，再等 decode 分到 KV 后把整段 KV 推过去。
- decode 只在 prefill 算完后才分配 KV。
- 和 vLLM 串行下发、ATOM 的 router（`http_pd_router.rs` await prefill）是同一类做法。
- 限制（`srt/arg_groups/pd_disaggregation_hook.py` `_validate_prefill_complete`、`disaggregation/common/conn.py`）：
  - prefill HiCache 只能是不带 storage 的 L2 write_back；
  - 不支持 decode radix / decode HiCache；
  - 当时不支持 PP prefill 和 DCP decode（**12-03 更正：PP prefill 已由 sglang#45337 在 11-28 支持**，main 的校验只禁止 decode 侧开 PP 和 attention CP）；
  - 对 DP attention 的校验有 bug（用 `dp_size` 而不是 `attn_dp_size`），要打一行补丁：`yihou/glm52.v0521-prefill-complete.packup_20261014/patches/0001-pcomplete-attndp-validation.diff`。

**之前的三次实测**（都在 sglang 分支）：

| 时间 / 形态 | 结果 | 来源 |
|---|---|---|
| 10-13 yihou，1P1D（TP4 / DPA4 prefill + TP4 / DPA4 decode），C48，K5 | A/B 符号不一致：冷 −5.6%、热 +4.4%（各一次）；decode 的预分配占用 0.22 → 0.09、等传输 3.8–4.1 → 1.6。C48 时 decode KV 本来就不紧 | `yihou/glm52.v0521-prefill-complete.packup_20261014/README.md` |
| 10-15 llying，3P1D（TP4 prefill × 3 + TP8 decode），C192（`t8-pcwb`） | HiCache 一致性检查没过（检查本身有设计缺陷），随后节点不可用，**没有吞吐数据** | `llying/3p1d-tp4-tp8-v0521-20261012/operations/STATUS.zh-CN.md` 10-15 |
| 10-20 llying，AUS 2P1D（TP4 prefill × 2 + TP8 decode），C192（E9 `a1-pcwb`） | **32,339，比同并发 early（33,698）低 4.0%**。设计效果达到了：每 rank 等传输 7.6 → 2.2、KV > 90% 的时间 62% → 10%、在跑 +13%；但整段 6.7 GB KV 传输进了关键路径（2.6 → 4.7 s，单请求约 1.4 GB/s），省下的 bootstrap + 分配等待约 4.8 s 被抵消大半。扣掉当时 decode"冷启动"（后来查明是 prefill 没开 MTP）后估约 34,100，≈ early C192 +1%、early C176 −4% | `llying/2p1d-aus-v0521-20261019/RESULT.zh-CN.md` §2.10–2.13 |

当时的结论（`llying/dcp4-improve-20261023/README.zh-CN.md` 5.C）："晚分配已实测收益约为零，除非传输明显变快，不再作为方向"。之后 v0.5.22 的配置保留 early。

**为什么现在值得在 P4D4 上重测**：
1. **它的代价是传输时间，而传输已经快得多。**
   - E9 时单请求约 1.4 GB/s，整段传输 4.7 s。
   - 现在 P4D4 是同节点 RDMA 回环，用了 `MC_DISABLE_HIP=1` 和 Mooncake dest-local rail 等修复。sglang 自己在 4+4 上测的 transfer_kv p50 约 1.0–1.1 s（跨节点，每次约 20 GiB/s）。
   - vLLM 同节点每段（每个 PP 级一段）约 8 GB/s、平均 0.2 s，4 段并行；拉取约 0.48 s，加上等 KV 空间约 0.17 s。
   - 按这个速度，晚分配加到关键路径上的只有约 0.5–1 s，不是 2.1 s。`dcp4-improve` 5.C 当时也写了"传输快很多时晚分配的代价会变小（推测，未实测）"。
2. **vLLM 就是在承担同样的代价**：Mooncake 不逐块发送，prefill 算完后整段传，但在 C152 仍然成立。vLLM C104 的 TTFT 均值 2.1 s，其中拉取约 0.5 s。
3. **P4D4 C104 正处在晚分配该起作用的状态**：decode KV 是约束（等传输约 17、在跑约 49），而 decode 每步还有余量（vLLM 在同样的 4 卡 decode 上跑到 C152）。
   E9 那次 2P1D C192 的 decode 每步已经走平（ITL 20 ms），多装进来的请求换不来多少输出。
   3P1D 的分析（`3p1d-tp4-tp8-v0521-20261012/RESULT.zh-CN.md` §4.7）也写明它的适用场景是"decode KV 是约束，且有相当比例被等传输的请求占着"。
4. **这三次都不是在当前栈上测的**：
   - 那时还没有 K3 + KF + #48302 + E1 / E10；
   - 10-13 和 10-20 两次 prefill 都没带 MTP 参数（草稿层读未初始化的 KV，decode 慢 12–16%）；
   - 都是 TP4 prefill，不是 PP4。

**移植方案**（按改动量从小到大）：

| 方案 | 做法 | 风险 / 代价 |
|---|---|---|
| **L0 先量代价（不改代码）** | (a) 从现有 P4D4 C104 日志统计单请求 transfer_kv 时间与字节数（同节点 RDMA）；(b) 在当前栈上用非 PP 的 prefill 形态（4+4，TP4 / DPA4 prefill，约 2.75 req/s）做 early 对 prefill_complete 的同节点成对 A/B，C104 / C120 各一次。prefill_complete 要加 attndp 补丁；两侧都带 MTP 参数 | 只能说明"传输变快后晚分配是否转正"，不能直接给出 PP4 的数 |
| **L1 prefill 开算时才握手（折中）** | 保留 early 的"边算边传"，只是 decode 预分配推迟到 prefill 把该请求排进第一个 chunk 的时候，不在请求一到就预分配。decode 占 KV 的时间从"排队 + 计算 + 传输"缩到"计算 + 传输"，传输仍与计算重叠。实现可以在 Infera router（等 prefill 报告该请求开算后再发 decode），也可以在 sglang prefill（bootstrap 推迟到调度时） | prefill 的 bootstrap 等待会出现在开算前，需要确认 sglang prefill 在等握手时不卡住同批其他请求；PP 下开算到首块发出之间的时间更长 |
| **L2 `prefill_complete` 支持 PP prefill** | **12-03 更正：上游已做**（sglang#45337，11-28 合入；PP 下中间块的 KV 等待事件由 #54238 在 12-01 合入）。不用再开发，直接在镜像日期 ≥ 20261203 的 main 镜像上两侧设 `--disaggregation-decode-allocation-policy prefill_complete` | 需要门禁（长上下文、乱码）；见 `../sglang-main-rebaseline-20261203/` 的 B7 臂 |
| L3 只给 decode 更多 KV（不改时序） | 4.3 / 4.4 节的 dense FP8、MXFP4 indexer、降低 decode 激活预留 | 只能把上限推后约 10–15%，不解决"排队请求占 KV" |

**估计收益（不确定性大）**：
- 理想情况下，等传输的请求从约 17 降到个位数，相当于 decode 有效 KV 多出约 20–25%。
- 按 vLLM 的并发曲线（C104 → C136：+13.8%，草稿 4），峰值并发上移到 C120–C136，约 +8–15%。
- **要减掉整段传输进关键路径的代价**：每 1 s TTFT 约 −3% 吞吐（vLLM 的经验值；sglang 侧有"TTFT −14% 只 +0.7%"的弹性，更低）。传输 0.5–1 s 时约 −1.5–3%。
- 净值约 **+5–12%**，前提是 prefill 跟得上（4.7 节）。L0 的结果决定这一项是否继续投入：如果非 PP 形态上 prefill_complete 在 C120 仍不比 early 好，就降级为 L3。

---

## 4. 逐项移植表

列说明：
- "vLLM 实测"：同节点成对或单次增益。
- "sglang 现状"：sglang 分支里有没有、测过没有。
- "估计（sglang）"：按 sglang 的弹性估算。弹性取 10% decode 更快 ≈ +3.4% 吞吐（[S-prefill-opt 10-30]）；KV 受限时更高。
- "数值"：是否改模型数值。改了就要过 InferenceX eval。

### 4.1 汇总

| # | 项 | vLLM 实测 | sglang 现状 | 估计（sglang） | 数值 | 工作量 |
|---|---|---|---|---|---|---|
| 1 | **decode 晚分配 / 串行下发**（第 3 节） | 隐含在 C104 → C152 的 +18% 里 | 有 `prefill_complete`，但**不支持 PP prefill**；10 月三次实测约为零（E9 2P1D C192 −4%，当时传输 1.4 GB/s 进关键路径） | 峰值并发上移，扣传输代价后净 **+5–12%**（不确定） | 不改 | L0 很小 / L1 小–中 / L2 已在上游（#45337） |
| 2 | **加并发到新拐点**（C120–C144） | +6.9% / +6.4% / +3.8%（C120 / C136 / C152） | C112 −2.2% | 依赖 1、3、4、7 | 不改 | 只是扫点 |
| 3 | **目标层 dense 在线 FP8（快 GEMM 路径）** | +3.2%（成对），KV +8.1%，步长 −6% | 测过：53,176 对 53,209，**无收益**（FP8 GEMM 小 M 只有 1.8 TB/s、激活量化 +1.08 ms） | KV +7.7%；换到 hipBLASLt 路径后步长 −1–2 ms。+2–4% | **改**（目标层，eval） | 中 |
| 4 | **MXFP4 indexer K cache（目标层）** | +1.3%，KV +2.9%，上下文斜率降低 | 没有（草稿 MXFP4 测过，中性，那是另一回事） | decode −0.5–1 ms + KV +3% + prefill indexer 读的字节减半。+1–3% | **改**（目标层，eval；草稿层必须保持 FP8） | 中（aiter 有 `paged_mxfp4_mqa_logits`） |
| 5 | **FP4 dispatch + 每层 1 次 all-gather** | +0.6% + 0.7%（−1.5–2 ms / 步） | MoE all-gather 每步 2.83 ms（BF16 hidden），未做 | −1.5–2 ms，**+1.2–1.8%** | 不改（逐位一致：FP4 量化本来就在 MoE 入口） | 中（gather 前量化；sglang `dp_attention` gather + aiter MoE 输入接口） |
| 6 | **decode sparse MLA 换 aiter asm 稀疏 kernel**（`mla_a8w8_qh16_qseqlen4`） | vLLM 默认就用它（3.3 ms 对 sglang KF 6.8 ms；vLLM A 线测 KF #47278 比它慢） | 用 triton DSA + KF sparse | −2–3.5 ms，**+2–3%** | 不改 | 中（sglang 的 aiter DSA decode 后端需验证；prefill 侧 aiter 后端 > 2 GB 池时 OOM/NaN，decode 要单独验） |
| 7 | **prefill 分块 4096 + 长请求阈值 2048** | +5.2%（含与 top-k 的叠加） | chunk 8192 + SPF；16K −2.2%；4096 没测；没有"每请求每步上限" | 不确定（sglang 的单级时间与新 token 数几乎无关，见 4.7 节），先 trace | 不改 | 小（参数）/ 中（阈值要改调度器） |
| 8 | **MTP 草稿 4（K4，golden 3.33）** | +1.2%（C104） | 只测过 K3 / K5；K5/K3 步长比 1.21–1.23 @14–18 请求 | 盈亏点 3.33 / 2.99 = 1.114；若 K4/K3 步长比 ≤ 1.10，有 +1–2%；KV 受限时每请求占 KV 的时间更短，再加一点 | 不改 | 只是扫点（注意 K4 graph 显存，K5 曾 OOM） |
| 9 | decode 激活预留缩小 | +1.0%（vLLM `--max-num-batched-tokens` 8192 → 2048，KV +6.3%） | decode `--chunked-prefill-size 32768`，mem 0.95；激活预留是否随 chunk 变要确认 | 若能省出 5–10 GB，KV +3–6% | 不改 | 小（先核对 sglang 的显存账） |
| 10 | CPU KV 层容量（1.9 TB 对 1 TB） | m6 → m10 是容量项之一 | **12-03 v2 更正：InferenceX 每个角色的内存上限约 1.47 TiB，vLLM 的 1.9 TB 本身超限，sglang 的 1 TB 已接近上限** | 不作为 sglang 的移植项；反过来要按上限重测 vLLM | 不改 | — |
| 11 | Triton 精确 top-k（替换 KF top-k） | vLLM 内 +1.4% | KF top-k 已在用（同源 #47872），但**每行最多 8,192 候选、无溢出回退**，670–700K 上下文实测溢出，我们 p95 上下文 44–52 万未核查 | 性能约持平；**正确性风险项** | 不改 | 小（vLLM 的 `vpd_triton_topk_decode.py` 第三版：每行升序、生产 716 万行逐行精确） |
| 12 | MLA absorb BMM 重调 | — | **已调好、门禁通过、没进 kit**：TP4 3.09 → 2.14 ms/步 | −0.95 ms，+0.8% | 不改 | 很小（mount 表） |
| 13 | KFD 撤队列遥测 / THP 关 | 发现 prefill 30–200 s 停顿来自 CPU 层注册内存被迁移 | sglang 有"节点对之间差 3–4%、原因不明"和"prefill 偶发访存故障" | 不一定有收益；**用来排除噪声** | 不改 | 很小（`scripts/host_telemetry.sh`、`kfd_evict_summary.py`、`overlay-thpoff/`） |
| 14 | DP 均衡权重按负载分段 | C ≥ 128 用 W=125k，C ≤ 96 用 1M | 固定 400k | 交互性 p90 +1–3% | 不改 | 只是配置 |

### 4.2 第 1 / 2 项：晚分配 + 加并发

见第 3 节。补充两点：
- 做完第 1 项后，要重新按 C104 / C120 / C136 / C152 扫点。每点同时记录这几项：decode 在跑数、等传输数、等预分配数、KV 用量、prefill 单级利用率、prefill 排队。
  vLLM 用的是 `kit/tools/metrics_sampler.py` 和 `dp_balance.py` 的口径。
- vLLM 在 C152 时 TTFT 均值 8.2 s、p90 17 s。按 InferenceX 网站默认的 E2E normalized p90 口径，C152 只有约 11，C128 是 24.8（[V-aus] `results/pareto`）。
  **最高吞吐点和对外 Pareto 点可以不一样**，扫点时把两个口径都报出来。

### 4.3 第 3 项：dense FP8 为什么在 sglang 上没收益，在 vLLM 上 +3.2%

- **sglang 测法**（[S-dp-graph-variant RESULT]、[S-best-4p4 §4.2]）：两边都量化 / 只量化 prefill，结果 53,176 / 52,992，对照 53,209。
  原因是小 M 时 FP8 GEMM 只有约 1.8 TB/s（BF16 是 3.3 TB/s），激活量化又多 1.08 ms，decode 步长反而 +0.4 ms。
- **vLLM 测法**：v0.34 自带的 `--quantization-config`，per-channel FP8（PTPC），只作用于目标层 0–77 的 `fused_qkv_a_proj`、`q_b_proj`、`o_proj`、indexer `wq_b` 和前 3 层 dense MLP，共 261 层。
  `kv_b_proj`、路由 gate、第 78 层（草稿）、lm_head 都不动（[V-opt ITEMS-STATUS 9b]、[V-aus] `kit/numerics/dense_fp8_qcfg.json`）。
  这些 GEMM 走 **hipBLASLt**：1 GPU 微基准在 decode M=56 时，dense GEMM 5.64 → 4.48 ms，prefill 形状快 33–54%。
  调好的 CK bpreshuffle 反而更慢，被否掉（[V-opt] 11-27 13:40）。
  P4D4 上步长 −6%，KV +8.1%，GSM8K 全量 97.3%（BF16 基线 96.5%），8.6 万 token needle 32/32。
- **差别**：一是 GEMM 后端，sglang 走的是 aiter / triton 的 FP8 路径，不是 hipBLASLt；二是量化粒度和覆盖范围；三是 vLLM 当时是 KV 受限的。
  sglang 在 C104 也是 KV 受限，但当时被预分配问题（第 3 节）掩盖了：多出的 KV 被等传输的请求吃掉了。
- **移植做法**：
  1. 先在 sglang 里把 PTPC FP8 linear 的 GEMM 指到 hipBLASLt，也就是 `torch._scaled_mm` 的 rowwise scale。用 1 GPU 微基准对齐 vLLM 的 `results/dfp8-bench`。
  2. 层的选择照搬 vLLM 的 261 层。
  3. 在第 1 项之后的高并发点上做成对 A/B（C104 时 KV 收益可能被掩盖）。
- **规则**：目标层降精度在 eval 通过时允许（InferenceX Check 8），草稿层必须排除（Check 13）。

### 4.4 第 4 项：MXFP4 indexer K cache

- vLLM 的做法：#61985 + fork #12。目标层 indexer K 从 132 B/token 降到 68 B/token，草稿层第 78 层保持 FP8（MXFP4 不在草稿 KV 的允许列表里）。
  decode 打分走 aiter `paged_mxfp4_mqa_logits`，top-k 仍是 Triton。prefill 和 decode 两侧都要装，因为 Mooncake 按块长校验。
- 对 sglang 的价值可能比对 vLLM 更大：
  - **decode**：indexer 3.4 ms/步，上下文斜率 1.66 ms/M，是 vLLM 的 2 倍；
  - **prefill**：sglang 的单级时间"由已缓存的长上下文主导（indexer 扫全段上下文、稀疏注意力、HiCache 读回）"（[S-BOTTLENECK-PP8 §4a]），indexer 读的字节减半，直接作用在 prefill 上；
  - **传输与 KV**：−2.8% 字节，KV +2.9%。
- 正确性证据（vLLM）：GSM8K 全量 97.2%；8.6 万 token needle 32/32；去掉失控回答后的真实接受 −0.2%（噪声）。**50–80 万 token 段的打分没有单独验证。**

### 4.5 第 5 / 6 / 11 / 12 项：decode kernel 与通信

- **FP4 dispatch + 打包 AG**：
  - DP attention 下，MoE 前要把各 rank 的 hidden 做 all-gather。sglang 现在每层 gather 的是 BF16 hidden，加上 topk ids / weights。
  - vLLM 在 gather 前先用 MoE 本来就要做的 MXFP4 量化把 hidden 压成 FP4 + scale，再把 topk ids / weights 写进同一缓冲区，每层 1 次 AG。
    hidden AG 每层从 20–29 µs 降到 5–8 µs；打包后每层再省 8.6–8.9 µs，结果逐位一致（fork #15 / #16，`patches/vllm/`）。
  - sglang 的 AG 每步 2.83 ms（含等待 0.87），预计能省 1.5–2 ms。
  - 注意：sglang 用的是 KF MXFP4 MoE（`YIHOU_KF_MOE=1`）。要确认 KF MoE 接收预量化输入的接口；不接受时，第一步先只对 aiter 路径做。
- **sparse MLA**：
  - vLLM A 线把 sglang #47278（KF sparse MLA）移植过去对比，**比 vLLM 默认的 aiter asm 稀疏 kernel 慢**，所以 vLLM 没用（[V-A]、[V-opt ITEMS-STATUS §2]）。
  - 反过来，sglang 应该试 aiter asm kernel。估计每步省 2–3.5 ms，这是 decode 侧单项最大的一块。
  - 风险：sglang 的 aiter DSA 后端在 prefill 侧 > 2 GB 池时出过 OOM / NaN；decode 侧要单独门禁。
  - 另外，KF sparse MLA 的 KV < 2 GiB/层的限制（TP8）也要一起看。
- **top-k（第 11 项，正确性优先）**：KF top-k 每行最多 8,192 个候选、没有溢出回退，作者在 670–700K 上下文上实测溢出（[S-KNOWLEDGE-EXTRACT §1.3]）。
  vLLM 的 Triton 第三版在生产 logits 上用影子比对验证了 716 万行，0 个不精确（[V-opt SUMMARY §4]）。
  建议先用 vLLM 的影子比对方法（`VPD_TOPK_SHADOW`，录进 CUDA graph）在 sglang 生产负载上查 KF 是否溢出；有溢出就换。
- **MLA absorb BMM 表（第 12 项）**：sglang 侧已经调好（TP4 3.09 → 2.14 ms/步，门禁通过），只是没进 PR #235 的 kit，直接加进去即可。

### 4.6 不要移植、或要注意不退化的

| 项 | 原因 |
|---|---|
| vLLM 的 DP4 × TP1 decode 形态 | 与 sglang 的 TP4 + DPA4 等价（MoE 都是 TP4）；sglang 低负载下固定开销更低，不换 |
| decode 前缀缓存 / DP 引擎均衡 / sync skip | 都是 vLLM 特有问题的修法（A 类） |
| decode EP / MoRI / DCP | vLLM 和 sglang 都测过：更慢（vLLM A 线、sglang DCP4 −17%） |
| 同节点 HIP（XGMI）传输 | 发送端有计算时只剩 0.36–0.4 GB/s；两边都用 `MC_DISABLE_HIP=1` |
| `MC_RDMA_SIGNAL_INTERVAL=32 MC_MAX_WR=4096` | vLLM a31：ionic 上发送卡住、请求失败 |
| prefill 批 8192 → 更大 | vLLM a51 −1.3%，sglang 16K −2.2% |
| PP4 prefill 调度覆盖层（#68614 / #68560） | vLLM a32 无收益 |
| FP8 草稿 MoE（sglang 现有） | InferenceX Check 13 不允许；对外配置要按 52,830 这一档比较 |
| 低并发段（C ≤ 64）的 K5 + KF 组合 | sglang 在 p90 ≥ 82 时已经优于 vLLM；移植 decode kernel（第 6 项）时要在 C32 / C48 也做 A/B，避免低并发退化 |

### 4.7 prefill：要先 trace 才能定

- **现状矛盾**：sglang C104 时 prefill 66% 的时间有排队，但单级利用率只有约 62%，单级时间约 266 ms，每批约 7K 新 token + 约 105K 已缓存 token（[S-BOTTLENECK-PP8 §4a]）。
  vLLM 在 C152 时 prefill 各级忙 92–95%，纯计算 85–88%（[V-opt HANDOFF 0000000]）。
- 两种解释，需要 trace 区分：
  1. **排队主要是 decode 预分配反压**（bootstrap 等 decode）。如果是这样，第 1 项做完 prefill 利用率自然上来，第 1 项的收益会更大。
  2. **单级时间被长上下文的固定开销主导**。候选是 indexer 扫全段上下文、HiCache 从主机读回已缓存前缀、page table / 元数据构建。
     这时第 4 项（MXFP4 indexer）和 HiCache 读回的异步化是杠杆。vLLM 的 CPU 层读回是异步的：请求在 Deferred 状态等，不卡住这一步，平均约 0.21 s（[V-opt] TTFT 拆解）。
- sglang 侧从没做过 PP prefill 的 trace（[S-PLAN-REVIEW-20261112 §1]）。vLLM 有现成的 4 级 trace 流式分析脚本（`vllm-pd-opt-20261123/scripts/`，按 trace 流式处理、不落地缓存），可以借用思路。
- **第 7 项（分块 4096 / 长请求阈值）**：vLLM 上的收益主要来自消掉 66–95 万 token 超长冷请求造成的 20–90 s prefill 停顿（[V-opt] "负载里的超大 prefill"）。
  sglang 是 SPF，短请求能插队，但正在做的超长分块仍然每步占 8192。sglang 的单级时间又与新 token 数关系不大，所以减小分块可能只会增加步数。
  **先看 trace 里超长请求所在窗口的吞吐，再决定是否改调度器**。

---

## 5. 建议的执行顺序与预期

| 阶段 | 内容 | 判据 / 预期（估计） |
|---|---|---|
| P0 诊断（1–2 天） | (a) sglang P4D4 C104 prefill 4 级 trace + decode KV 占用拆解（在跑 / 等传输 / 等预分配）；(b) 加 KFD 撤队列遥测（第 13 项）；(c) KF top-k 溢出检查（第 11 项） | 定下 4.7 节的两种解释；确认 KF top-k 是否有不精确的行 |
| P1 便宜项（2–3 天） | MLA absorb 表（第 12 项）、K4 扫 C104 / C120（第 8 项）、DP 权重分段（第 14 项）、decode 显存账（第 9 项） | C104 约 +1.5–3% |
| P2 晚分配（L0 2 天，L1 / L2 1–2 周） | 第 1 项：先 L0（量传输时间 + 非 PP 形态上 early 对 prefill_complete 成对）；转正再做 L1 或 L2；做完后扫 C104–C144（第 2 项） | 峰值并发上移，净 **+5–12%**；decode 在跑数随并发上涨，等传输降到个位数 |
| P3 decode 每步（并行，1–2 周） | FP4 dispatch + 打包 AG（第 5 项）、aiter asm sparse MLA（第 6 项） | 步长 −3.5–5.5 ms（−8–13%），+3–5%；高并发更多 |
| P4 改数值（并行，需 eval） | dense FP8 走 hipBLASLt（第 3 项）、MXFP4 indexer 目标层（第 4 项）；全量 GSM8K + 长上下文 needle + InferenceX eval | KV +10%，步长再 −1–2 ms，+3–6% |
| P5 收尾 | 在新的拐点上重扫 Pareto；按 InferenceX 规则把草稿改回发布精度出对外点 | 对外点与最高点分开报 |

**合计估计**：
- 53.5k × (1.02 P1) × (1.04 P3) × (1.04 P4) ≈ 59k，这是 C104 上的值。
- 再加上 P2 带来的并发上移（+8–15%），约 **63–68k**。
- 如果 P0 发现 prefill 利用率低主要是预分配反压，P2 的收益会落在上沿或更高，接近 vLLM 的 70k。
- **以上都是按 vLLM 的实测增益加 sglang 的弹性推算的，没有在 sglang 上测过。** 每项都要同节点成对 A/B（单次波动 ±1%，跨节点对 3–4%），并检查两件事：
  一是长会话 `16b968359e79` 是否跑完（它占约 3.4% 的分数，[V-opt] 11-25 15:05）；二是计分窗口内有没有 prefill 停顿 / KFD 撤队列。

---

## 6. 需要用户 / 规则确认的问题

1. **InferenceX 的 DRAM 预算（12-03 v2 更正）**：`docs/MODELS.md` 的"每台 ≤ 3 TB、按 GPU 比例"之外，`configs/CONFIGS.md` 还规定每个 inference worker 的 srun 内存上限是 `available-cpu-dram-mib` × 它占的 GPU 数 / 8。`runners.yaml` 里 `mi355x-amds` 是 3,079,397 MiB（约 2.94 TiB），所以 P4D4 的 **prefill（4 卡）整个进程最多约 1.47 TiB**。sglang 线把 HiCache 定在每级 250 GB（合计约 1 TB）在这个上限内，是对的；**vLLM 线 prefill 的 1.9 TB CPU 层超过了上限**，70k 在 InferenceX 上能否原样复现需要按 ≤ 约 1.3–1.4 TB 重测（vLLM 线 m6 → m10 曾从 1.25 TB 加到 1.9 TB，容量对命中有影响，见 `../vllm-p4d4-crusoe-20261117/README.zh-CN.md` 1n / 1o 节）。第 4.1 节第 10 项也相应作废：sglang 不能靠加大 HiCache 追 vLLM。详见 `../sglang-main-rebaseline-20261203/` 第 0、3.3 节。
2. **对外口径**：sglang 53,460 含 FP8 草稿 MoE，合规值是 52,830。vLLM 70k 的草稿是发布精度。合规对比是 **52.8k 对 70.4k（+33%）**。
3. **改数值项（第 3 / 4 项）是否在 sglang 上做**：vLLM 上已经按"eval 通过即采用"的规则做了。
4. **晚分配**：sglang 已有 `prefill_complete`，10 月判为"收益约为零"后放弃。是否按 3.3 节重新评估（L0 只需两天）；
   如果转正，是在 sglang 里让它支持 PP prefill（L2，可作为上游 PR），还是在 Infera router 做折中（L1）。vLLM 侧的串行下发是 Infera 侧改动（#256）。

---

## 7. 附：关键数字的出处速查

| 数字 | 出处 |
|---|---|
| vLLM C152 70,989 / C1 均值 70,412、Pareto 各点 | `llying/vllm-p4d4-aus-20261127/SUMMARY.zh-CN.md`、`results/pareto/README.zh-CN.md` |
| vLLM a1–a53 每步增益 | `llying/vllm-pd-opt-20261123/README.zh-CN.md` 总览、`ITEMS-STATUS.zh-CN.md` |
| vLLM decode 步长拟合 27.5 + 0.592·req + 0.83·ctx | 同上，总览 11-26 07:30 |
| vLLM a41 decode 每步构成 | 同上，总览 11-26 05:00 |
| vLLM decode KV 3,490,880 / rank | 同上，总览 11-27 02:45（a53）、`STRUCTURAL-OPTIONS.zh-CN.md` |
| sglang PR #235 结果、kit 参数 | PR #235 描述；`examples/sglang_pd_glm5.2_agentx/engine/worker.sh`（PR 分支） |
| sglang C104 / C112 decode 在跑 / 等传输 / 等预分配 | `dev/pd_opt/glm_5.2_agentx:llying/dp-graph-variant-fix-aus-20261103/RESULT.zh-CN.md` §4.8 |
| sglang 步长拟合 21.3 + 0.70·req + 1.66·ctx、verify 构成 | 同上 §4.5、§4.1、§4.6 |
| sglang decode KV 3,093,376 / rank | 同上 §4.3 / 6 节 |
| "prefill 排队占住 decode KV"、晚分配建议 | 同分支 `BOTTLENECK-PP8-20261109.zh-CN.md` §4b |
| sglang prefill 单级利用率约 62%、单级 266 ms | 同上 §4a |
| sglang dense FP8 无收益 | `RESULT.zh-CN.md` / `best-4p4-51k-20261103/README.zh-CN.md` §4.2 |
| KF top-k 8,192 候选上限 | 同分支 `KNOWLEDGE-EXTRACT-20261113.zh-CN.md` §1.3 |
| MLA absorb BMM 重调 3.09 → 2.14 ms | 同分支 `dp-graph-variant-fix-aus-20261103/`（kernel 阶段，见 `SGLANG-HISTORY.md` 第 3 节 11-03 至 11-13） |
