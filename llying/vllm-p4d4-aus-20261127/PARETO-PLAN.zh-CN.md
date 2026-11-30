# GLM-5.2-MXFP4 AgentX Pareto 曲线方案（MI355X，Infera + vLLM P4D4 + sglang mix）

> **已执行完（11-30 00:15）**：结果与最终曲线见 `results/pareto/README.zh-CN.md`。W：C128 及以上 125,000、C96 及以下 1,000,000；草稿 4（5 / 6 收益在波动附近）；decode TP4 因 GPU Hang 暂停；与 mix 交接在交互性 p90 约 100–105。

11-29 讨论后的方案。坐标与 InferenceX 相同：**纵轴吞吐/GPU**（(输入 + 输出 token) / 时间跨度 / GPU 数），**横轴交互性 p90**（每请求输出速度的 p90，约 1/ITL）。

## 1. 曲线怎么组成

| 区间 | 交互性 p90（大致） | 用什么 | 理由 |
|---|---|---|---|
| 高交互性端（并发 1–10） | ~70–110 | **沿用 sglang mix 的曲线**（InferenceX `glm5.2-fp4-mi355x-sglang-agentic-mtp`：TP8/EP1 无 offload，并发 1/2/4/10；TP4/EP4 + HiCache，并发 4/8/10/12） | 用户很少时，PD 分离多出的 GPU（prefill 几乎空闲）换不回吞吐/GPU；mix 在 c4 已到 p90 110.5 |
| 中段到高吞吐端（并发 ~16–152） | ~60–80 | **Infera + vLLM P4D4**（本 kit） | P4D4 C152 时 p90 ~60、70,412 tok/s/GPU；我们组 mix 在 C48 只有 p90 22.7、34,662（prefill 与 decode 混跑，ITL p90 44 ms），P4D4 两个维度都更好 |

**不做的形态**：
- **P8D4**：加 prefill 只缩短 TTFT，TTFT 不进交互性；C152 时 decode KV 和 prefill 同时到顶，只加 prefill 很快又被 decode 卡住，而分母变成 12 卡。
- **P4D8**：高吞吐端瓶颈会转到 prefill，分母 12 卡；高交互性端用 TP8 decode 延迟做得到，但 12 卡（prefill 4 卡几乎空闲）的吞吐/GPU 比不过 8 卡的 mix；中段 P4D4 降并发就能覆盖。

## 2. P4D4 的配置

基础：kit 变体 **C1**（vLLM nightly de7cf7f8 + 12 个上游 / fork PR，`patches/series-C1.txt`），GEM 按节点自动选，C152 已验证：GSM8K 0.9682 / 0.9719，AL 3.254。

| 项 | 配置 | 依据 |
|---|---|---|
| decode rank 选择 | **由 Infera 路由选**（`F-B0`，`--decode-input-demand on --decode-request-weight W`） | 与 Infera + sglang 一致；W=125,000 时 70,989，与引擎选（C1 均值 70,412）持平；W 的最终值见第 6 节 |
| 草稿长度 | 高并发 4（golden AL 3.33）；低并发试 5 / 6（3.61 / 3.78） | crusoe：C104 时草稿 5 的产出增加被步长抵消；低并发时步长里固定开销占比更大 |
| 其余 | 与 C152 相同（prefill PP4、分块 4096 / 阈值 2048、CPU 层 1.9 TB；decode DP4、分块 2048、显存 0.95） | 低并发下 decode KV 不紧，这些参数影响小 |

GEMM 调优表、THP-off 不加（nightly 上没有收益）。

**其他参数不按并发点调**：prefill 分块 / 阈值主要影响 TTFT（不进交互性，C152 时 8192 / 4096 反而 −1.3%）；decode 分块 2048、显存 0.95 只在 KV 吃紧的高并发有用；
decode max-num-seqs 64 远未用满（C152 每 rank ~17）；CPU 层、路由 prefill 缓存权重、会话亲和影响 prefill 命中与 TTFT；`--stream-interval 30` 不影响交互性计算。

## 3. 扫点

| 阶段 | 并发 | 配置 | 说明 |
|---|---|---|---|
| 3a 基线 | C128 / C96 / C64 / C48 / C32 / C16 | F-B0（推荐 W），草稿 4，decode DP4 | **C152 不重做**：W 扫描就在 C152，选定 W 的那几轮即 C152 点（含重复），eval 沿用 C1（路由选 rank 不改数值）。C152 已饱和（decode KV 打满 72–78% 的时间，TTFT 均值 8 s；C168 吞吐 −11%），不扫 C136 / C168 |
| 3b 低并发调参 | C32 → 再用到 C48 / C16 | 第一步：decode DP4 / TP2×DP2 / TP4（草稿 4）；第二步：选出的并行方式 + 草稿 5、6 | 低并发时 DP4 每步读的 MoE 权重不变、步长降不下来，TP 把 dense 和注意力也切开，交互性 p90 是主要收益；先 fast 跑通（TP decode 不走 FP4 dispatch / 打包），新的 decode 并行方式与草稿长度各在其最高并发跑一次 eval |
| 3c 不饱和段调 W | C96、C48（若 3b 后仍是 DP4） | F-B0：W=125,000（C152 选定）、W=1,000,000（近似只看请求数），C48 再加 W=0 对照 | decode 不饱和时，每个 rank 的步长主要取决于请求数（MTP 校验、indexer / 注意力的行数）而不只是 token 数；低并发时每 rank 请求少，最慢的 rank 直接决定交互性 p90。其他并发点按这两点插值；用 TP 的点没有 DP rank，不调 W |

## 4. 测试方法（与 InferenceX 一致）

- **每个并发点重新部署服务器**，不复用、不 flush 缓存：InferenceX 明确要求（"restart the server for every CONC … do not flush caches or reuse a live server"）；`/reset_prefix_cache` 清不掉 1.9 TB 的 CPU 层，路由和 KV 池状态也会留下。
- **正式点用 full 模式**：3600 s，每条通道 10 个预热，InferenceX main 的 `infx.bench agentic`。
- **fast 模式只用于跑通新配置**：1200 s 的上下文比 full 短约 17%（平均输入 105,644 对 123,997），CPU 层命中低 5 个百分点；KV / 负载均衡相关的参数在 fast 下会失真，比较一律用 full。
- **eval**：InferenceX 的规则是每个"部署 + 引擎环境"组在其最高并发跑一次 GSM8K（全量 1,319 题，阈值 0.90）+ AL 门禁。草稿长度会改变 golden AL 和 decode 行为，草稿 5 / 6 各在其最高并发点跑一次 eval；草稿 4 已在 C152 验证。
- 每个点记录：吞吐/GPU、交互性 p50 / p90、ITL、TTFT、decode 各 rank 均衡（`dp_balance.txt`）。

## 5. 时间与节点

- 每个 full 点约 1 小时 40 分（部署 ~15 min、预热 ~18 min、计分 60 min、收尾）；两台节点并行。
- 3a：6 点约 10 小时节点时间；3b：C32 上 5 点 + 推广到 C48 / C16 约 2–4 点，约 12–15 小时，加 2–3 次 eval 约 2 小时。3c：约 5 点，约 8 小时。合计约 32–35 小时节点时间（两节点并行时墙钟约一半）。每个点只跑一次（C1 四次最大差 0.8%），W 在 C152 调一次，不饱和段在 C96 / C48 调，其余插值。
- 集群会抢占 batch QOS 的作业：每个队列任务只跑一个点，被抢占最多损失一个点；中断的结果目录改名 `*-preempted`。
- 不为占满节点排冗余任务；空出的节点时间给其他任务。

## 5b. 执行（11-29 起）

- 只用一台节点：37014 上用 smci355-ccs-aus-n02-21，n04-29 交给用户；37014 结束后在 37019 上同样只用一台（执行器单节点模式 `holder/SINGLE_NODE`）。
- 队列（`holder/q-smci355-ccs-aus-n02-21/`）：先用 fast 跑通 C32 下的 decode TP4 / TP2×DP2；再 3a（C128 → C16，F-B0、W=125,000、DP4）；再 3b 第一步（C32 TP4 / TP2×DP2 正式轮）；草稿长度与 3c 的 W 视结果再排。
- 单节点约 32 小时节点时间，37014（到 11-29 17:49）做不完的部分在 37019 上继续。

## 6. 待定项

| 项 | 怎么定 |
|---|---|
| 路由请求权重 W | C152：W=125,000（W 扫描：125,000 两次 70,989 / 68,577、250,000 70,211，打平；62,500 取消）；其他并发点按 3c（C96、C48）的结论插值 |
| mix 曲线的吞吐/GPU | InferenceX PR 里只给了交互性；需要 InferenceX 网站上这条曲线的数据，才能精确确定两条线的交接点 |
| 节点使用 | 11-29 用户：一台节点跑 sweep，另一台用户另用 |

## 7. 交付

- kit 加 `sweep.sh`（按并发列表逐点部署 + 计分，结果汇总成 Pareto 表）和草稿长度参数（`MTP_N`，golden AL 自动对应）。
- `results/pareto/`：每个点的结果与汇总表、和 mix 曲线合并的 Pareto 图。
- 更新 `kit/README`、`SUMMARY`。
