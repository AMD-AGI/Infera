# InferenceX MI355X vLLM DSV4.1-Flash：427k → 515.6k 的变化，以及对我们 1P1D 的可借鉴项（2026-12-07，只读分析）

数据来源：
- 本地 `w/InferenceX`（bd334b4f）执行 `git fetch`，看 `bd334b4f..origin/main`（124 个提交，origin/main = 8a4bef400）。
- GitHub PR 正文和评论。
- 两次 CI 运行的 `results_bmk` 产物（`agg_bmk.json`）。
- 没有跑 GPU，没有提交。

**口径**：InferenceX 是单机聚合（agg）拓扑，我们是 4 卡 1P1D。下文只比较 recipe，不比较绝对值。

## 0. 结论

1. **427k 和 515.6k 是两个不同的点，也是两种不同的拓扑。**
   - 427,794 tok/s/GPU：DP2 + UMBP @ c384，2 卡，[#5151](https://github.com/SemiAnalysisAI/InferenceX/pull/5151)，run 44689368479，镜像 nightly-9c1d45c2。我们用的就是这个镜像。
   - 515,633 tok/s/GPU：**DEP8**（TP1×DP8 + EP8）@ c1024，8 卡，**没有主机 KV 层**，[#5195](https://github.com/SemiAnalysisAI/InferenceX/pull/5195)，run 45218564620，12-03 合并，镜像 `vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616`。
   - 同一次 run 里，**旧的 DP2 UMBP c384 recipe 在新镜像上（amd_kernels 关闭）跑出 421,803（−1.4%）**。说明只升级镜像本身没有带来收益，涨幅全部来自 DEP8 新 recipe。
2. **涨幅的来源**依次是：
   - EP8：每卡只放 1/8 的专家，HBM 腾给 KV。KV 占用只有 0.43，因此能去掉 UMBP。
   - AITER MegaMoE + MoRI，加上 amd_kernels 的 `fused_ep8`：dispatch、两段 GEMM、combine 合成一个 launch。
   - 静态专家放置 S49：每 rank 49 个槽位，共 8 个冗余专家。负载 max/mean 从 1.64 降到约 1.02。
   - 另外 20 个 amd_kernels 逐 rank 路由（attention、mHC、router 等）。
   - 跨 DP 的 prefill delayer；MNBT 32k；long-prefill 8192；max-num-seqs 128/160。
   - 作者给的同参数对照：c256 上新路由 + S49 相对 stock **+12%**（vllm#69097）。
3. **FP4 KV：AMD 自己的 InferenceX 提交都没有用。**
   - vLLM DEP8、DP2 用 per-tensor `fp8_e4m3`；ATOM（#5271）用 MXFP8；新的 PD 草案 #5383 也是 `fp8_e4m3`。
   - origin/main 上用 `nvfp4_ds_mla` 的仍然只有 TileRT GB300（`multi_node/.../tilert/gb300-fp4/agentx/disagg-tp-variants.yaml:48`）。
   - 用户"FP4 KV 延后"的决定与 AMD 的做法一致，没有理由改变。
4. **对 4 卡 2+2 来说，主体收益（EP8 / fused_ep8 / S49）不可移植。**
   - 可借的都是小项，单项端到端 ≤ +1%。
   - 最值得做的是"把 amd_kernels 的逐 rank 路由（D 侧）放到我们的 D 上"。但它的门限只覆盖到每 rank 1024 行，我们 D 在 c1152 时约 1,100 行/rank，所以收益受门限限制。

## 1. 相关 PR（bd334b4f 之后，MI355X / DSV4.1）

| PR | 状态 | 内容 | 与我们的关系 |
|---|---|---|---|
| [#5195](https://github.com/SemiAnalysisAI/InferenceX/pull/5195)（f84881058） | 12-03 合并 | 所有 MI355X vLLM DSV4.1 点统一到新镜像；新增 DEP8 c256/512/1024；非 DEP8 点的 `kernel-config` 设为 `amd_kernels.enabled=false` | 515.6k 的来源 |
| [#5323](https://github.com/SemiAnalysisAI/InferenceX/pull/5323) | open | DEP8 把 delayer 换成 prefill hold（vllm#66927，12-05 已合入 main） | c1024 吞吐 +4.1%（约 537k），TTFT p50 −50%，p90 交互 +50%；看板可能还会再涨 |
| [#5383](https://github.com/SemiAnalysisAI/InferenceX/pull/5383) | open（12-07） | **MI355X vLLM PD 分离**：P N×DEP2（aiter MoE，EP2，SimpleCPUOffload 300/150 GB/rank，MNBT 32k，long-prefill 8192）+ D DEP8（MegaMoE + amd_kernels + S49，max-num-seqs 72，MNBT 1024，按 1+5 的倍数逐档建图）；ATOMesh 路由 `dp_sticky`；12–16 卡；运行时打补丁 #71196 / #71862 / #72215（有 waiver） | 与我们最接近的 AMD 官方 PD 配方，但卡数是我们的 3–4 倍；ATOMesh 对比 vllm-router：+5.1% 吞吐，P90 TTFT −46% |
| [#5271](https://github.com/SemiAnalysisAI/InferenceX/pull/5271) | 12-07 合并 | ATOM DSV4.1：DEP8 c128–512，在线 EPLB（无冗余专家），Mooncake Store 卸载，**MXFP8 KV** | 另一引擎，只作参考 |
| #5098 / #5125 / #5158 | open | DEP2 MegaMoE + UMBP、TP4 低并发 | 不影响峰值 |

规则（`docs/`，bd334b4f → main 的变化）：
- `PR_REVIEW_CHECKLIST.md:68` 新增一条：草稿 KV 可以单独设为 fp8 等 dtype（CONTRIBUTING "Draft KV-cache dtype rule"）。FP4 / NVFP4 草稿 KV 仍然只允许在它是框架默认时使用。
- `MODELS.md:153`："EPLB: dynamic only, static EPLB not allowed"。这一条属于 **Kimi K3.1 week-1** 小节，不是 DSV4.1 的规则。AMD 的 DSV4.1 DEP8 用了静态 S49 放置并已合并。
- `MODELS.md` 新增：没有推理 worker 的机器不得持有 KV 池。
- #5195 的签核机器人给了 **REJECTED**，理由有三：非 main 分支镜像、四个未合并的 vLLM PR、router 的 `LD_PRELOAD` shim 没有 waiver。维护者在"上游合并时间表"上点了 lgtm 后合并。说明社区例外的门槛是"有上游 PR + 时间表"。

## 2. 两份 recipe 的逐项对照

文件：`benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml`（origin/main 行号）。master 配置见 `configs/amd-master.yaml` 的 #5195 diff（`@@ -890` 和新增的 `dsv41flash-fp4-mi355x-vllm-agentic-dspark-dep8` 条目，`tp: 8, ep: 8, dp-attn: true, kv-offloading: none, conc-list: [256, 512, 1024]`）。

| 项 | 427k（DP2 UMBP c384） | 515.6k（DEP8 c1024） | 证据 |
|---|---|---|---|
| 镜像 | nightly-9c1d45c2（vLLM 0.34.0rc1.dev897，AITER v0.1.29，MoRI 1.2.3.post1，ROCm 10.0） | deepseek-v41-flash-8a13616 = vLLM 分支 `dsv41f-amd-kernels`（main 647a76866 + 50 个提交，比 9c1d45c2 新 236 个提交）+ amd-kernels（Inferact/amd-kernels#12）+ AITER 0.1.29.post1 / FlyDSL 0.5.0 | amd-master diff；vllm#69097 |
| GPU / 拓扑 | 2 卡，TP1×DP2，MoE 按 TP 切 | 8 卡，TP1×DP8，**EP8** | :317-318 / :472-474 |
| MoE | `aiter`（CK a8w4） | `aiter_mega_moe` + `all2all mori` + amd_kernels `fused_ep8` | :33 / :475-476、:488 |
| 专家放置 | 默认 | 静态 `expert_plan_S49.npz`（384 个专家 → 392 个槽位，每层 1 个热专家复制到每个 rank，每 rank +0.8 GB） | :488；vllm#69097 |
| amd_kernels 路由 | 关 | 21 条全开 | :54 / :488 |
| KV dtype | `fp8_e4m3`（per-tensor） | `fp8_e4m3`（**不是 FP4**） | :327 / :486 |
| 主机 KV 层 | UMBP 449 GB | **无** | :303 / master `kv-offloading: none` |
| Engram | `cpu_offload: true` | HBM + `embedding_across_dp`（按 DP 切表） | :319 / :477 |
| MNBT | 16384 | 32768 | :321 / :479 |
| long-prefill 阈值 | 无 | 8192 | :483 |
| max-num-seqs | 默认 | 128（c1024 为 160）/ rank | :478 |
| prefill 调度 | `prefill-schedule-interval 11` | delayer（vllm#65655，未合并）：interval 96，最长等 5000 ms | :324 / :480-482 |
| 图 | 最大 1024，monokernel 关 | 最大 1024，monokernel 关 | :320 / :484、:490 |
| DSpark | k=5，golden AL 3.51 | 同左 | :45 |
| Router | vllm-router 0.1.14 consistent_hash | 同左，外加 `LD_PRELOAD` listen-backlog shim（backlog 128 → 4096） | :464-467 |
| 环境变量 | 基础 env | 增加 `MORI_SHMEM_HEAP_SIZE=64G`、`VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1`、`VLLM_RPC_TIMEOUT` | :491-494 |
| 每卡并发 | 192 | 128 | |
| 结果 | 427,794；交互 p90 15.8；TTFT p50 1.59 s；命中 0.960（CPU 0.059）；KV 0.79 | 515,633；交互 p90 32.7；TTFT p50 2.59 s；命中 0.959；KV **0.43** | agg_bmk.json |

新镜像里与 DSV4.1 相关、且 9c1d45c2 **没有**的上游 PR（用 compare API 核对过：9c1d45c2 落后于这些合并提交）：

| PR | 内容 | 作者给出的收益 |
|---|---|---|
| #67364 | 压缩 KV 在压缩 launch 内直接插入 | −7.5 µs / 步（C1 时约 −0.17%） |
| #67365 | sparse-MLA ragged top-k 合成一次 launch | −47…−52 µs / 步；DEP8 端到端 −0.64%（不显著） |
| #67906 | wqa_wkv / 共享专家的 MXFP8 输入量化融进上游 kernel | −0.23…−0.38% / 步 |
| #65642 | DSpark packed_modules_mapping | 正确性修复 |

- #65742（单 kernel top-k）我们已经回移植（c32 / k07）。
- vllm#69415（amd_kernels 框架 + DSV4.1 DEP8 路由）**已于 12-07 合入 main**。
- vllm#66927（prefill hold）12-05 合入 main。
- 后续 main nightly 会正式带上这两项，到时不需要 waiver。

## 3. amd_kernels 21 条路由：哪些对我们的 P / D 有意义

来源：vllm#69097 / #69415 的路由表。门限按每 rank 的行数，vLLM 统一封顶 1024 行。

- 我们 D 的 attention / mHC 是 TP1 逐 rank，**形状与 DEP8 每 rank 相同**；MoE 是 TP2，所以 `fused_ep8` 不适用。
- D 在 c1152 时约 371 请求 × (1+k=2) ≈ **1,100 行 / rank**，多数步超过 1024 行的封顶，路由会回退到 stock。
- P 是 32k 行的满步，基本全部回退。

| 路由 | 门限（行） | 作者测得：stock → 路由（769–1024 行） | 我们的 D | 我们的 P |
|---|---|---|---|---|
| router / draft_router | 1–1024 | 28 → 17 µs | ≤1024 的步可用，每步约 −0.45 ms | ✗ |
| wo_a + wo_b（MXFP8 尾段） | 1–1024 / 769–1024 | 86–93 → 75–86 µs | 约 −0.3 ms | ✗ |
| kv_score、compressor | 1–1024 | −4…−5 µs / 次 | 约 −0.3 ms | ✗ |
| wq_b、norm_dual、rope_insert | ≤1024 | −2…−4 µs | 约 −0.1–0.2 ms | ✗ |
| indexer、sparse_mla、dense_gemm | **1–768** | 未单独公布 | 只在低负载时用得上 | ✗ |
| mhc_seam / mhc_tail / mhc_ffn / mhc_wo_b | 1–288、513–720 / 1–1024 / ≤192 | tail 74 → 18 µs | 只有 tail 用得上（每步一次，−0.06 ms） | ✗ |
| markov（5 步草稿合成 1 次 launch） | 1–160 请求 | — | ✗（约 371 请求） | ✗ |
| main_proj、lm_head | 640–1024 / 窄区间 | — | 少量 | ✗ |
| fused_ep8 + S49 | EP8 | 主体收益 | ✗（TP-MoE） | ✗ |

估算：
- 在门限内，D 每步约 −1.3…−2 ms（−2…−3%）。
- 但 c1152 时多数步超过 1024 行，实际兑现可能只有一半。
- 按 k39 的闭环灵敏度（D −1% → +0.35…0.45%，c1152 被 P 封顶），**端到端约 +0.3…+1%**。
- 如果把门限放宽到约 1,200 行（要 amd-kernels 覆盖这些形状并重新测门限），可以拿满，但需要做 kernel 工作。

## 4. 逐项判定（对 4 卡 P DP2 + D DP2，k45）

| # | 差异项 | 判定 | 预期收益（我们） | 代价 / 风险 |
|---|---|---|---|---|
| 1 | amd_kernels 逐 rank 路由放到 D（router、wo_a/wo_b、kv_score、compressor、wq_b、mhc_tail 等） | **候选（最高）** | D 步 −2…−3%（门限内）；端到端 +0.3…+1%；若配一个 P 项，按 k39 的放大效应约 +1.5% | 需要新镜像，或把 amd-kernels 包 + `akr_*` 回移植到 9c1d45c2，并与我们约 20 个 instr 补丁（d_moe_overlap、mhc_upstream、d_smla_flydsl 等）去重；门限 ≤1024 行；路由在镜像默认全开，#5195 中 TP2 点在 kernel warmup 时崩过 → 必须用 `disabled_routes` 逐条开；需过 gsm8k 门禁 |
| 2 | 升级到新镜像 / 新 main nightly（#67364、#67365、#67906，以及之后的 #69415、#66927） | 候选（中，偏"顺带"） | stock 部分 ≈0（DP2 c384 实测 −1.4%，噪声内）；作者单项 −0.2…−0.6% / 步 | 全部 instr 重新移植并验证，约 1–2 天；上游化以后合规更干净。只有在需要 #1 时才值得做 |
| 3 | P 加 `long-prefill-token-threshold 8192` | 候选（低成本） | 0…+1%（只降 TTFT 均值，不减 P 总功；k01 SPF 同机理时吞吐持平、TTFT p90 −35%） | 只改配置；bounded replay 每多切一块多 128 行，可忽略。可以搭车做一次筛选 |
| 4 | prefill hold（vllm#66927）/ delayer（#65655） | 低 | P 两 rank 一满一不满只损失 1.2–2.5% 产能（p-offload-to-d 分析）→ ≤+0.5%；D 只准入 KV 已到的请求，不适用 | 在 9c1d45c2 上需回移植；hold 不能与 PSI>1 同用（D 我们用 D_PSI=2） |
| 5 | MNBT 32k、max-num-seqs 封顶 | 已有 / 不适用 | P 已是 32k（k27）；D 封顶在闭环下会降吞吐（b300-reanalysis 1.2） | — |
| 6 | fp8_e4m3 KV | **已有**（相同） | — | AMD 没有用 FP4 KV → 维持"FP4 KV 延后"的决定 |
| 7 | EP8 + MegaMoE / MoRI + fused_ep8 + S49 静态放置 | 不适用（4 卡 2+2） | — | EP2 MegaMoE 在我们 P 上实测 −35%（R2）。静态放置只有在 EP 下才有意义；规则上 "static EPLB not allowed" 属于 Kimi 条款，DSV4.1 DEP8 已合并先例 |
| 8 | Engram HBM + embedding_across_dp | 不适用 | DP2 时每卡约 95 GiB 表，放不下 | — |
| 9 | 去掉主机 KV 层 | 不适用 | DEP8 能去掉是因为 EP8 腾出约 108 GB/卡的专家权重；我们 P 依赖 UMBP 命中 | — |
| 10 | router listen-backlog shim | 已有（`w/instr/listen_backlog.so`） | — | — |
| 11 | #5383 的 ATOMesh `dp_sticky`、SimpleCPUOffload | 不适用 / 已评估 | 我们用 Infera router 并按会话绑定；Simple 在 GLM 上实测比写穿差 16–20%，UMBP 共享池更好 | — |
| 12 | D 按 1+k 的倍数逐档建图（#5383） | 低 | vLLM 对 spec decode 已按 (1+k) 对齐建图尺寸，差值 ≤0.3% | 改 compilation-config 即可，可搭车 |

## 5. 建议顺序

1. **先做 #3（P long-prefill 8192）**：零代码，与 k45 做同节点筛选，配对 D 项。
2. **再评估 #1**，分两步：
   - (a) 在 burst 上拉起 `deepseek-v41-flash-8a13616`（或含 #69415 的 main nightly），D 单卡微基准：在 1,000–1,200 行时逐条比较路由和我们当前 D 路径（含 k43 / k49 已有优化）的步长，确认去掉重叠后的净收益与超门限步的占比；
   - (b) 净收益 ≥2% D 步，再决定是升级镜像（#2），还是只回移植 amd-kernels 包 + `akr_*` 胶水。
3. #4 和 #12 只在做上述项时搭车，不单独占轮。

## 附：关键数字（`results_bmk/agg_bmk.json`）

| run | 点 | tok/s/GPU | 交互 p90 | TTFT p50 | 命中（GPU / CPU） | KV |
|---|---|---|---|---|---|---|
| 44689368479（#5151，旧镜像） | DP2 UMBP c384 | 427,794 | 15.8 | 1.59 | 0.960 / 0.059 | 0.786 |
| 45218564620（#5195，新镜像） | DP2 UMBP c384 | 421,803 | 15.5 | 1.61 | 0.960 / 0.058 | 0.817 |
| 同上 | DEP8 c256 / c512 / c1024 | 206,961 / 353,736 / **515,633** | 200.2 / 101.8 / 32.7 | 1.49 / 1.93 / 2.59 | ~0.96 / 0 | 0.12 / 0.18 / 0.43 |
| #5323（hold，未合并） | DEP8 c1024 | 约 537k（+4.1%） | 49.1 | 1.29 | | |
