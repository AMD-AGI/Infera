# 路由对比：Infera router vs vLLM router（u16 配方，AUS，12-14）

用户要求（12-14 11:05）：
- 把新镜像 + PR 配方里的 Infera router 换成 vLLM router，比较性能，并分析两者的策略和处理差别。
- 弄清对齐实验新旧镜像各用的哪个 Infera 版本；如果是旧版，换新版试一下。
- 换路由后要做正确性检查。
- 如果 Infera router 不如 vLLM router，要分析 Infera router 的优化方向。
- 执行前先拉 crusoe 进度，不重复已完成项。

## 1. crusoe 进度核对（12-14 11:10，实查）

| 项 | crusoe 状态 | AUS 处理 |
|---|---|---|
| u16 / k50old 严格配对（ABA） | 010-u16 和 020-k50old 已完成，030-u16-r2 在跑 | AUS 不另排配对。q600（AUS 的 u16 → k50old 配对）在我改计划前（11:32）已在 n05-29 开跑，按"实验没跑完不改方向"让它跑完；它的 u16 轮同时可作为该节点的 Infera 基线 |
| PR 同 GPU ABA 对比 | 在跑（burst） | 不做。14 个重复条目留在 `w/queue/stage/hold-1214-dup/` |
| PR review、tier 分支 | 已完成 / 在做 | 不做 |
| 路由相关 | 无 | 本计划 |

## 2. Infera 版本（实测，读 git 和镜像 tar.info）

| 镜像 | Infera kit | 与 Infera main 的关系 | 路由相关提交 |
|---|---|---|---|
| 旧栈 `infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2` | 054985cc1 | 从 main 962845a65（11-18）分出 | kit 自带 5 个：串行 vLLM Mooncake 两段（`INFERA_VLLM_MOONCAKE_SERIAL`）、DSV4.1 chat 渲染（kv-aware 用）、hyper 1.12、空闲上游连接提前断开、fmt |
| 新栈 `infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1`（infera 0.3.4.dev97） | 3e836a927 | 同一分叉点 962845a65 | 上面 5 个，再加 `--listen-backlog`（默认 4096） |
| Infera main（12-09） | 1a8811983 | — | 我们 kit 里没有的：#262 kv-aware 哈希器的 token 前缀缓存（默认开，2 GB）、#264 kv-event flush 被拒后保留到该 rank 恢复、#265 路由侧 tokenize 转发（只对 SGLang）；#256 带进 main 版的串行 Mooncake（`--vllm-mooncake-serial`） |

结论（实测）：新旧两个镜像的 router 都基于 11-18 的 main，都没有 12-09 的路由更新。所以"新 Infera"一档要另外构建。

新 Infera router 的构建（已完成，12-14 11:50）：
- 分支：Infera `llying/dsv41-router-main-merge`（7fff98fda）= 3e836a927 合入 main 1a8811983，已推 origin。
- 冲突处理：
  - `disagg.rs` 用 main 版（main 的串行路径是 kit 91c930286 的超集）。
  - `config.rs` 保留 kit 的 `--listen-backlog`，加上 main 的 `--vllm-mooncake-serial`；后者也读 `INFERA_VLLM_MOONCAKE_SERIAL`，即 kit 的 start_router 设置的那个环境变量。
  - engine 侧 python 用 kit 版，也就是镜像里的版本。
  - 合并后 block_hasher 的 6 处测试代码对不上（字段和 `render_text` 参数），已修。
- 构建：在新栈镜像里（glibc 2.35）用 rust:1-bookworm 的工具链编译，510 个测试全过。产物在 `w/router_bin_main/infera-router`（sha256 04b3043e…）。
- 部署：只替换二进制，挂到 `/opt/vpd/infera-router`，用 wrapper 覆盖 `/usr/local/bin/infera-router`，再设 `INFERA_ROUTER_BIN` 指向它。启动器 python 和 engine 侧都不动。
- 合并版实际多出什么（12:10 核实）：main 最主要的 #262 token 前缀缓存对 DSV4.1 **不生效**。它要求有 chat_template（`token_cache.rs:182`），而 DSV4.1 的 `tokenizer_config.json` 没有这个字段。所以 I1 相对 I0 只多 #264 的 kv-event flush 修复、main 串行路径的细化，以及 #256 带进来的其他路由改动，预期差别很小（推断）。I1 照计划跑，用来回答"新版 Infera 有没有变化"；要让 #262 对 DSV4.1 生效，需要给 DSV4.1 编码器单独做前缀缓存（见 `ROUTER-COMPARE-1214.zh-CN.md` 第 8 节第 2 条）。

## 3. vLLM router 版本与接法

- 版本：PyPI 最新 0.1.17（★37 推荐）。InferenceX 的 MI355X vLLM PD 配方钉的是 0.1.14；v0.1.18 已打 tag，但还没上 PyPI。
- 接法与 InferenceX 一致：`--vllm-pd-disaggregation --kv-connector mooncake --policy consistent_hash --intra-node-data-parallel-size 2 --request-timeout-secs 14400 --disable-retries`，P 填 `http://IP:31300 28390`（bootstrap 端口），D 填 `http://IP:31301`，再加 listen backlog shim（InferenceX 也加）。
- 协议兼容（读代码，实查）：
  - vllm-router 的 Mooncake 模式：给 P 发 `do_remote_decode` + `transfer_id`；给 D 发 `do_remote_prefill` + `transfer_id` + `remote_bootstrap_addr` + `remote_engine_id`。字段与 Infera router 完全相同（Infera `protocol.rs:165-201`）。
  - engine_id 来自 P 的 bootstrap `/query`，格式 `{dp_rank: {engine_id}}`，与我们 vLLM 的 `mooncake_utils.py:56` 一致。
  - DP rank 都通过 `X-data-parallel-rank` 头指定。
  - 0.1.14 和 0.1.17 在 Mooncake 下都是串行两段（P 返回后再发 D），与 Infera 的 `INFERA_VLLM_MOONCAKE_SERIAL=1` 相同。
- 依赖：wheel 解包到 `w/router_vllm/v0.1.17`；python3.14 用的 orjson / setproctitle 放在 `w/router_vllm/deps`。在镜像里 import 检查通过（12-14 11:45，实测）。

## 4. 实验设计

三档，都是 u16 配方（新镜像 + PR + 融合 Q RoPE + FP8 combine 跟进 + decode MoE 重叠），c1152，满分 AgentX，只有路由不同：

| 档 | 路由 |
|---|---|
| I0 | 镜像自带 Infera router（kit 3e836a927），kv-aware、session affinity off、decode-input-demand，与以往 u16 相同 |
| V1 | vllm-router 0.1.17，InferenceX 参数 |
| I1 | Infera main 合并版 router（只换二进制，启动参数与 I0 相同） |

公共部分：
- 所有轮次用同一个 kit 副本 `kit-run-vr`（Infera 分支 `llying/dsv41-vllm-router-exp`）。它只加了 `ROUTER_KIND=vllm` 分支、smoke 读 vllm-router 的 `/workers`、AgentX 抓 vllm-router 的 metrics 端口；Infera 路径与 kit-run 相同。
- 用 `pipeline_aus2.sh`。

顺序平衡（两台节点）：

| 节点 | 已在跑 | 之后 |
|---|---|---|
| n10-29（38375） | q610：I0 → V1（I1 本该是第 3 轮，但开跑时合并版测试没编过，已跳过；二进制随后在 11:50 编好） | q611（I1 → V1 → I0）或 q612（I1 → V1），先空出来的节点拿 q611 |
| n05-29（38473） | q600：u16（Infera，kit-run）→ k50old | 同上 |

正确性检查（每轮开跑 AgentX 之前，任何一项不过都不出 AgentX 点）：
1. smoke：P/D 配对（vllm-router 读 `/workers`），流式和非流式回答正确，16k 请求期间 RDMA 有字节，decode 拉 KV 不超时，两条腿都是 DP2 + fp8 KV，UMBP 接上，DSpark 在跑。
2. 精度门：gsm8k 200 题 + needle 16k / 128k，走路由。
3. 新增的路由无关前缀复用检查（`scripts/kvreuse_check.sh`）：8 组两轮对话，第 2 轮带同一个会话头，P 的 `vllm:prefix_cache_hits` 加上 `external_prefix_cache_hits` 必须至少达到第 1 轮 prompt 的一半，8 组都要满足；换新会话 id 重发一次，结果只记录。
4. 只对 Infera：原来的 kv-aware 检查（router.log 里第二轮在新会话下也命中）。
5. AgentX 本身：失败率不超过 10%（aiperf 阈值）；decode 处于 golden 接受率。

每轮另外采集：
- `router-telemetry.txt`：路由进程每 30 s 的 CPU 时间和 RSS；vllm-router 记 `/workers` 的各 rank load，Infera 记其 gauge。
- 启动后记录路由进程的 exe 路径和 sha256，用来确认 I1 真的跑的是合并版二进制。
- 以往的 steplog、server metrics、compare_runs。

比较口径：
- 主指标：同节点 tok/s/GPU。
- 辅助指标：TTFT / ITL，P/D 各 rank 的负载均衡（steplog），P 的 HBM / UMBP 命中率，路由 CPU。
- 两台节点顺序相反，用来区分顺序效应（以往 A/A：后起的一档低约 0.6–0.8%）。

## 5. 策略差别（读代码）

见 `ROUTER-COMPARE-1214.zh-CN.md`（子任务读代码整理，逐条带 file:line）。要点（读代码得到；凡涉及性能的都是推断）：
- 两腿时序相同：串行，P 生成 1 个 token 后返回，P 返回时释放 P 的准入。
- P rank：Infera 按 `-20·hits + load` 选；vllm-router consistent_hash 按会话头固定 rank，不看负载。
- D rank：Infera 按"在途输入 token + 125000 × 请求数"选；vllm-router 仍按会话哈希，而 D 关了 prefix cache，粘会话没有收益（推断）。
- 分词：Infera 每个请求在 tokio runtime 线程上同步分词（128k token 约 0.2 s 单核，推断）；consistent_hash 不分词。
- UMBP：Infera 解析 KV 事件时忽略 `medium`，CPU 层事件会改写 GPU 视图。
- 运维风险（vllm-router）：`/health` 每 60 s 一次、超时 5 s，连续 3 次失败会让整个 P 池下线，直接 503；`engine_id` 只在启动时查一次。V1 如果出现成片 503，先查这一条。
- 其他：Infera 的 D 腿把 `max_tokens` 减 1，vllm-router 不减；对 AgentX 输出 token 数的影响很小（推断），比较时记在案。

## 6. 待确认的决策

| # | 决策 | 推荐（★） | 其他选项 | 理由 |
|---|---|---|---|---|
| ★37 | vllm-router 版本 | **0.1.17（PyPI 最新）** | 0.1.14（InferenceX 钉的版本） | 两版 Mooncake 下都是串行两段，0.1.17 修复更多；如果 V1 明显不同，再补一轮 0.1.14 看是不是版本问题 |
| ★38 | "新 Infera" 怎么上 | **只换 router 二进制（main 合并版）** | 整个 infera python 包也换 | infera 包和 engine 在同一个容器里，换包会连 engine 侧（#256 的 GLM 改动）一起换，路由对比就不干净了。router 行为全在二进制里，启动器参数检查过：kit 的所有 flag 合并版都有 |
| ★39 | q600 的 k50old 轮 | **让它跑完** | 中止后改跑路由轮 | 实验已开跑，不中途改方向；AUS 的配对此前从未跑完，可作为与 crusoe 配对的跨集群对照 |

## 7. 执行记录

| 时间（12-14） | 事件 |
|---|---|
| 11:20 | 38375（n10-29，amdgpu 6.16）和 38473（n05-29）同时开始；38473 拿到 q600，11:32 起 u16 轮 |
| 11:33 | 给 `w/scripts/env.sh` 加 `KIT_REPO` 覆盖（默认值不变）。当时没注意到 q600 已在跑，而它的 pipeline 每次 wrap 都会重读 env.sh。改动对默认路径没有影响，以后改共享文件前先查 squeue |
| 11:45 | n10-29 开始 q610。合并版 router 编译失败（只是 block_hasher 测试代码），I1 从该条目跳过；vllm-router 在镜像内 import 通过；I0 轮开跑 |
| 11:50 | 修好测试（7fff98fda），在 n10-29 上用 srun --overlap 并行编译（86 s），510 个测试全过，产物 `router_bin_main/infera-router`。加入 q612（I1 → V1），让 n10-29 也能补 I1 |
| 12:01 | rab-I0-n10-29 门禁全过：gsm8k 0.985，needle 全对；前缀复用 8/8（每次命中 2944/3051 token，换新会话也是 HBM 命中 8/8）；kv-aware 8/8。11:58 起 AgentX。n05-29 的 axf-u16 也在 11:58 起 AgentX |
| 12:10 | 读代码对比完成（`ROUTER-COMPARE-1214.zh-CN.md`）；核实 #262 对 DSV4.1 不生效 |
| 13:43 | **axf-u16-n05-29 完成（实测，q600 的 u16 轮 = n05-29 上的 Infera 基线，kit-run）**：852,104 tok/s/GPU；TTFT p50/p90 3.58/8.48 s；P 端 prefix 命中率 0.981；0 次 KFD 驱逐；d 上 >5 s 的停顿 2 次（各 16 s）。与 n06-25 的 u16（854,302）一致。接着跑 k50oldp |
| 13:51 | **rab-I0-n10-29 完成（实测）**：834,951 tok/s/GPU；TTFT p50/p90 3.49/8.62 s；prefix 命中率 0.980。n10-29（amdgpu 6.16）以往也比 n06-25 低（u14 在 n10-29 为 k50old 的 0.984），所以只做同节点比较 |
| 13:51–14:13 | rab-V1-n10-29 门禁全过：smoke 看到 2+2 个 rank 条目；gsm8k 0.970，needle 全对；前缀复用同会话 8/8，新会话 HBM 2/8、HBM 或 UMBP 8/8（consistent_hash 按会话放置，换会话后多数落到另一个 rank，由 UMBP 兜住）。14:13 起 AgentX |
| 15:41 | **AUS 严格配对第一次跑完（实测，n05-29，u16 在前）**：u16 852,104，k50old 844,105，u16/k50old = **1.0095**；k50old TTFT p50/p90 3.81/9.15 s。之后 n05-29 开始 q611（I1 → V1 → I0） |
| 15:45 | **路由进程开销（实测）**：<br>· I0 Infera router：计分窗口内持续约 5.1 核（12:36→13:46 CPU 时间增加 21,483 s），RSS 约 61 GiB（12:46 后稳定）。<br>· V1 vllm-router：启动后 5,980 s 内共用 1,238 s CPU（平均 0.21 核，含开跑前约 10 分钟空闲），RSS 15.9 GB。<br>这是否影响吞吐或 TTFT 属于推断，等 V1 结果出来再对比 |
| 15:50 | pipeline_aus2 按 `launch_router` 找进程，但 vllm-router 用 setproctitle 把进程名改成了 `vllm::router`，所以 V1 的"router process"行和 CPU 采样是空的；V1 改用 srun 按 `docker top` 每 5 分钟补采（`logs/rab-V1-n10-29-router-cpu.txt`）。新建 pipeline_aus3 / run_aus3（只改进程匹配），尚未开跑的 q612 和模板已改用它。q611 正在跑，按规则不改；它的 V1 轮同样用 srun 补采 |
| 15:59 | **rab-V1-n10-29 完成（实测，n10-29 第 2 轮，I0 在前）**：837,079 tok/s/GPU，V1/I0 = **1.0025**；TTFT p50 3.37 s（I0 为 3.49 s），p90 10.16 s（I0 为 8.62 s）。<br>steplog（计分窗口 3600 s，同节点）：<br>· P：总吞吐相同（V1 134,636 tok/s，I0 134,609 tok/s）。V1 两个 rank 不均：rank0 62,415、rank1 72,221 tok/s，每步 token 数 26,336 / 30,473；I0 为 67,289 / 67,320。P 步长 V1 420 ms、I0 400 ms。<br>· D：V1 每秒步数 14.43、I0 14.26（+1.2%）；步长 69.5 / 70.4 ms；两个 rank 都均衡。<br>· vllm-router 在计分窗口内约 0.42 核（15:43→15:53 CPU 时间增加 251 s），RSS 约 15 GB |
| 15:42–16:27 | **I1 两次都没起来（实测）**：n05-29（q611）和 n10-29（q612）都报"router did not come up"。router.log 显示 `invalid value '1' for '--vllm-mooncake-serial'`：合并时我给这个 flag 加的 env 走的是 clap 的 bool 解析，只接受 true/false，而 start_router 默认传 1，属于我的合并错误。q611 接着跑 V1；q612 的 V1（rab-V1-n10-29）已跑过，直接跳过，n10-29 空闲约 3 分钟 |
| 16:31 | 修复：I1 的 arm 设 `MOONCAKE_SERIAL=true`，二进制不重编。在 n10-29 上用镜像实测：env=1 报错，env=true 正常启动。q613（I1）16:32 在 n10-29 开跑。n05-29 的 I1 等 q611（V1 → I0）跑完再排 |
| 16:44–16:53 | rab-I1-n10-29 门禁全过：路由进程确认为 `/opt/vpd/infera-router`（sha 04b3043e001b，即合并版）；gsm8k 0.975（1 条 runaway），needle 全对；前缀复用 8/8，新会话 HBM 8/8；kv-aware 8/8。16:53 起 AgentX |
| 17:45 | 排队：q614（V1r2 → I0r2，n10-29 跑完 I1 后接，与 q610 顺序相反，用来抵消顺序效应）、q615（I1，给 n05-29 跑完 q611 后接）。模板支持重复轮的后缀（V1r2 等）。若 n05-29 先空出来，两个条目会对调节点，这时我手动处理 |
| 17:55 | **按用户要求暂停并释放节点**：scancel 38375（n10-29，rab-I1-n10-29 的 AgentX 跑了约 1 小时）和 38473（n05-29，rab-V1-n05-29 的 AgentX 跑了约 1 小时 20 分）。两轮都没有结果。q614 / q615 从 `run/` 移到 `stage/hold-1214-paused/`；q611 / q613 记为 `done/*.cancelled-1214`；n05-29 的 CPU 采样循环已停。后续路线等明天讨论 |

## 8. 12-18 复核：首轮规则（12-15 定）下这组数据能用多少

- rab-I0-n10-29（834,951）是作业 38375 在 n10-29 上的第一轮；rab-V1-n10-29（837,079）是第二轮。按"节点首轮不计分、不能拿来对比"，V1/I0 = 1.0025 **不成立**（首轮，不计分）。首轮偏慢的幅度在以往约 0–6%，所以这组数据既不能说明两者持平，也不能说明哪个更好。
- axf-u16-n05-29（852,104）同样是作业 38473 的第一轮，作为 Infera 基线也不计分。
- I1 没有结果（17:55 取消）；n05-29 的 V1 也被取消。之后没有再跑路由对比。
- 可以保留的：同一轮内部的观察（V1 的两个 P rank 不均 62,415 / 72,221 tok/s，I0 为 67,289 / 67,320；router 进程 CPU / 内存），以及 `ROUTER-COMPARE-1214` 的读代码结论（涉及性能的部分仍是推断）。
