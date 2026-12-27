# 上游 PR 全面 review：汇总（12-14）

逐项详细审阅在 `review-1214/`（每份含问题清单、严重度、文件行号、修法、性能分析、与最新 main 的冲突、测试缺口、验证测量方案）。
审阅范围：8 个已开 PR（#72381、#72384、#72385、#72388、#72389、#72394、#72396、#72397）+ 两个待开 PR（融合 Q RoPE、decode MoE 重叠）。
做法：6 个子代理在登录节点只读代码（本地 blobless 仓库 `src/up/vllm`，PR 头 `refs/pr/<n>`，最新 main bded28aa0），不推送、不在 GitHub 留言；
关键事实由我抽查（见各节"已核对"）。约定：**事实** = 读代码 / git 已核实；**推断** = 未验证。

术语（下文和日志目录名里会出现）：

| 写法 | 意思 |
|---|---|
| 队列 UA / UB1 / UB2 | 我提交的三个集群作业的内部名字，每个作业占一台机器的 4 张 GPU、按顺序跑一串测试。UA = agentx 配额作业 419782（crsuse2-m2m-v3-183，跑 ABA 对齐）；UB1 = burst 配额作业 419966（v3-080，PR 对比第 1 次重复）；UB2 = burst 配额作业 419967（v3-222，PR 对比第 2 次重复，GPU 分配与第 1 次不同） |
| r1 / r2 | 同一项对比的第 1 次 / 第 2 次重复（分别在 UB1 / UB2 的机器上） |
| PR 对比（A/B） | 一台机器上同时起两个 vLLM 服务，各用 2 张 GPU：main = nightly 镜像原样，pr = 同一镜像 + PR 改动；同样的负载压两边，比吞吐和精度 |
| A/A | 做法与 A/B 相同，但两边都是镜像原样。两边代码一样，测出的差别就是这套测量方法本身的误差，用来判断 A/B 的差别是否真实 |
| 同节点 A/A | 在跑 PR 对比的同一台机器上先跑的那次 A/A |
| u16 | vLLM 上游 main + 我们的 PR 构成的镜像，本次要对齐的对象 |
| k50old | crusoe 历史最佳配方（k50）用的旧镜像，ABA 里的 B 组 |
| nightly 44d | 对比基准镜像 `vllm/vllm-openai-rocm:nightly-44d15cc43…`（vLLM main 44d15cc43 的 ROCm nightly） |

## 0. 各 PR 结论汇总（12-15 01:52 起草，#72394 一行 02:45 按 E9–E13 更新，#72394 / #72396 两行 17:2x 再更新，#72394、decode MoE 重叠、#72396 / #72397 三行 12-17 03:2x 再更新；数据和分析见 §10、§12）

做法：同一组 2 张卡依次跑 不带 PR → 带 PR → 不带 PR（ABA），每段重新起服务；百分比 = 带 PR ÷ 两次不带 PR 的平均 − 1，括号里是两次不带 PR 之差（这段时间的漂移）。只有结果异常时，先分析原因再做第二次。

| PR | 实测 | 结论 | 下一步 |
|---|---|---|---|
| #72388 MXFP4 dispatch（DSV4.1） | prefill +16.9%（−0.4%），decode512 +4.5%（+0.8%），decode −0.5%（−1.2%）；gsm8k 0.961 / 0.964 / 0.964（§10.1） | 收益真实，是最大的一项 | rebase 到 #71277 新头时，DSV4.1 要显式打开 `allow_mxfp4_dispatch`；修 GPU 测试 helper 的旧签名（§2）。改 PR 前先给你看数据。12-17：新正文草稿（`72388-draft-1215.md`）先不发，你之后专门 review，并和 #71277 合成一个 PR（§12.19） |
| #72385 FP8 combine | prefill +5.3%（−0.2%），decode +0.3%，decode512 +1.2%；gsm8k 不变（§10.1） | 收益真实，不大 | 跟进修复 6e4f92e571 进 PR，用修复后的代码重测 PR 正文里的性能表 |
| #72394 split AG/RS | 默认设置（HIP 动态队列）：单独、纯 prefill、服务的第一个负载 +20–24%（E2、E5、E11），跑过 decode 之后收益消失（E4、E5、E7、E8；E9 原样那组 129,510 → 102,298 tok/s）。设 `DEBUG_HIP_DYNAMIC_QUEUES=0`（静态队列）后同机对比：单独 +22.2% / +22.4% / decode512 之后 +22.2%，decode512 −3.0%（E12）；生产 prefill 配置 +7.1% / +10.2% / decode512 之后 +10.0%，decode512 −2.1%（E13）。队列快照：静态下 RCCL 和专家计算在每个快照里都在不同队列、不同管线；默认下会落到同一队列（E9 从 decode512 起，E11 生产配置从一开始）。试过的代码层面修法都更差：高优先级流 + 让优先级生效 115k（E9），CU 掩码流 115k（E10），`GPU_MAX_HW_QUEUES=16` 113k 且 decode512 16,203（−31%，E10）（§10.15–10.20） | 收益要求 RCCL 和专家计算在不同硬件队列、不同管线上。HIP 默认的动态队列会把通信流挪到计算流的队列上（实测）；静态队列下收益稳定，跑过 decode 也不掉（实测，ABA 负载） | 12-17 更新：整轮 PD（默认队列）开 / 关：847,824（6 轮均值）对 822,207，**−3.0%**，TTFT 约翻倍（T4R-030，§12.18）；P 静态队列在整轮里没有收益（E19 −0.88%）。正文 12-17 03:16 已按这些数据重写并发布（§12.18）。ROCm issue（动态队列选队列的问题）：12-17 你决定不写（§12.19） |
| #72384 UVA 用 HIP VMM | 吞吐不变（prefill −0.2%，decode +0.4%）；PR 自己的单测通过，唯一的失败是 main 原有（§10.2 第 6 条） | 价值在稳定性，不在速度 | 实验分支 3a56908f7e 的两处修改（NUMA 节点只查一次、池槽保持 pinned）进 PR，先给你看 |
| #72381 辅助流高优先级 | 没有测到收益（prefill +1.0%，decode −0.5%，decode512 −2.1% 为整机变化，§10.2 第 6 条）。探针实测：默认设置下 torch 的高优先级流拿到的是普通优先级硬件队列（§10.15） | 在这个 ROCm 版本的默认设置下，优先级本身不起作用；它可能改变用的是哪一条流（高优先级流池是另一套），这点是推断 | 12-17 05:4x 按你的指示关闭，附评论（数据 + HIP 默认忽略优先级，`72381-close-comment-1217.md`，§12.19） |
| #72389 草稿模型不用 a4w4 | 第一次 ABA 的 prefill −3.5% 在 E3、E4 都没有复现；gsm8k、接受长度不变；单测修好后带 PR 4 个全过（§10.7） | 对吞吐没有可测的影响 | 测试修复（fork 31cb515a80）推到 PR 前先给你看 |
| decode MoE 重叠 [#74895](https://github.com/vllm-project/vllm/pull/74895)（Draft） | 生产 decode 批大小（dwave720）+2.3%；每卡 32 并发的 decode −3.8%，decode512 −4.3%（§10.6）。整轮 PD（AUS n06-25，同一作业、非首轮、不交替）：u15 828,498 → u16 854,302（+3.1%），D 每步 −1.9 ms | 大批量有小收益，小批量和混合步是净损失。只加门槛不够：w2 被永久重排成列块，门槛以下也要付列块的代价（查代码，§12.13） | 12-17 03:19 正文补了整轮数据（§12.18）；等审阅 |
| 融合 Q RoPE（未开 PR） | prefill1 +2.5%（漂移 +0.9%）（§10.6） | 收益真实但小；vLLM 侧要等 aiter 发版 | ★33。12-17：aiter #7997 的回复草稿（`aiter7997-comment-draft-1215.md`）先不发（§12.19） |
| #72396 / #72397 | E18（跨机器，u16 去掉 SPF 和预取 @ c1152）：整小时吞吐 −2.2%，TTFT p50 / p90 从 3.6–3.9 / 8.9–10.5 s 升到 7.1 / 17.8 s（§12.8） | 部署保留这两项（★39 已定）；实现要移到 #73258 的 Ordering 上（第四档）。第四档 856,943，TTFT 3.12 / 7.79 s：不比旧实现差；对 E18 +3.6%（跨机器，§12.18） | 12-17：已合到 #73258 新头 7a4bbc2d72（worktree t4-up2），单测 T4UP2 在跑；正文草稿已写、未发布（`72396-draft-1217.md`、`72397-draft-1217.md`）。12-17 07:5x：单测完成，三个树都 0 失败（补跑环境失败的 7 个之后）。你同意后已推送合并提交（#72396 → eb67b5ca11，#72397 → 4857fca825，快进）并发布正文（`72396-after-1217.md`、`72397-after-1217.md`，#72397 改了标题）。两个 PR 现在和 main 冲突，冲突来自 #73258（§12.19） |

待你决定（12-15 17:4x 更新）：★42（第四档方案和 PR 更新方式，§12.12）、★43（decode MoE 重叠的批大小门槛，§12.13）、★41（自主期间不对外发布，§12.10）、cookbook 的 TP2 检查（可选）。已定：★33、★36、★38（依据作废，E19 重测）、★39、★40。

## 1. 跨 PR 的发现

1. **D 上的 combine 路径与此前的理解不同（事实，已核对）。** Model Runner V2 捕获 FULL 图时 `batch_descriptor=None`
   （main `vllm/v1/worker/gpu/cudagraph_utils.py` 的 `forward_fn`），`_can_use_aiter_ag_rs` 要求 `bd is not None and bd.uniform`，所以 **AITER 自定义 AG/RS 在整套部署里从未运行**；
   修复是我们自己的 #71125（OPEN）。因此从 u12 起，D 上 M_total ≥ 1024 的 decode 步一直走 #72385 的 FP8 combine，其余走 RCCL bf16 RS。
   - 推翻的推断：PLAN-1212 §6.4"D 走 AITER bf16 RS，所以 u15 无效"、HANDOFF-1214 §1"u16 的改善 = FP8 combine 取代 AITER RS 再叠加重叠"。
   - 新的推断（未验证）：u16 的 D 每步约 −2 ms 主要来自重叠本身（u14 / u15 的 D 早已是 FP8 combine）。核实办法：D 的 trace 里看 `_quant_kernel` / `_dequant_sum_kernel` + RCCL send/recv 与 AITER `cross_device_reduce` 是否出现。
   - #71125 合入后 decode 会改走 AITER RS，#72385 与 decode 重叠在 D 上的效果都要重测；而且两者对"FP8 与 AITER RS 谁优先"给出了相反的答案（#72385：AITER 优先；decode 重叠：FP8 优先），需要统一成一个判定函数。
2. **#72388 rebase 到 #71277 当前头（4c0326a69a）后，DSV4.1 必须显式 opt-in `allow_mxfp4_dispatch`（事实）。** #71277 新加了按模型的开关（默认 False，只有 GLM-5.x 设 True）；只解决文本冲突的话，DSV4.1 路径变成死代码，实测的预填充 +17–18%、大批 decode +5–8% 都会消失。修法只改 #72388 自己（在 DSV4.1 的 MoE 构造里设 True），不动 #71277。最终镜像若换成 #71277 新头也要注意这一点。
3. **#72396 / #72397 要移到维护者的排序接口上（事实）。** 接口 PR [#73258](https://github.com/vllm-project/vllm/pull/73258)（Yiranwu，12-10，Draft）已删除 #72396 改动的每个挂接点，并已内含 #72396 第一个提交的工具函数；作者还在自己的 fork 上做了"SPF 建在接口上"的预览（Yiranwu/vllm#2）。#72397 里"策略在排序时调用连接器"的做法放不进接口（`OrderingContext` 不含连接器）。
4. **#72394 实测收益依赖的通信流修复不在 PR 里（事实）。** 按 GitHub 上现在的 PR 头合入，DSV4.1 DP2 上得不到 +16–20%；修复改的是 #70331（fanxingran）的函数，需要与原作者协调。
5. **融合 Q RoPE 在 vLLM main 上是死代码（事实）。** main 固定 aiter v0.1.31.post1（`docker/Dockerfile.rocm_base`），没有 `q_rope_positions`，vLLM 的新测试会一直 skip。顺序只能是 aiter PR → aiter 发版 → vLLM bump → vLLM PR。
6. **文档与 env 说明多处落后于实现（事实）**：#72385、#72388、#72389、decode 重叠的 env 文档；#72394 的 PR 描述仍以 CU 掩码队列为前提。

## 2. 逐个 PR

| PR | 结论 | 必须修 | 主要建议 | 详细 |
|---|---|---|---|---|
| #72394 split AG/RS | 逻辑正确；收益依赖修复 | ① 修复 5c1dc7736d 进 PR（或并入 #70331）；② PR 描述 / 提交说明按"普通流"重写；③ 修复改变 #70331 的 DP4 行为，需与原作者协调或补测；④ CI 步骤缺 `num_devices: 2`（已核对），两卡测试可能被跳过 | 共享专家"预测 vs 实际切分"判定统一（`_split_plan`）；最后一段也用私有输出（消除 R(K-1) 与共享专家第 2 段并发读写 workspace 的潜在竞争，已核对代码结构）；CU 掩码分支修复后成死代码，建议删除；`AiterMxfp4Mxfp8Experts`（main 新子类）会被自动纳入切分，需排除或测试 | `pr72394` |
| #72385 FP8 combine | 方向对；当前 main 上 decode 也走 FP8 | ① 跟进修复 6e4f92e571 进 PR（含 pynccl 0 行 `row_numel`），PR 正文的性能表用修复后代码重测 | env 文档写清 AITER 优先依赖 #71125 与 64 MiB 上限；`MIN_TOKENS` 只作用于 eager（图回放下 64 tok/rank 时 FP8 已更快）；与 decode 重叠统一判定函数；解决 `.buildkite/test_areas/distributed.yaml` 冲突 | `pr72385` |
| #72388 MXFP4 dispatch（DSV4.1） | 窗口逻辑正确、图安全 | ① rebase 后 DSV4.1 opt-in `allow_mxfp4_dispatch`；② GPU 测试 helper 用了旧 `convert_weight_to_mxfp4_moe_kernel_format` 签名，在 main / nightly 上直接报错（#71619 的语义冲突，git 查不出）；③ 解决与 #71277 头的 5 处冲突，保留 #71277 已有测试，去掉 CI 重复；④ env 文档 | 窗口依赖 AITER 内部行为，失配时是非法访存而不是退回慢路径：加防护与不变量测试 | `pr72388` |
| #72389 draft 不用 a4w4 | 方向对、风险低 | ① env 文档改为"只作用于 target" | tag 白名单识别 draft 较脆弱（嵌套 tag、`extract_hidden_states`、插件 speculator），建议在 `DraftModelSpeculator.load_model` 统一设标志 | `pr72389` |
| #72381 aux 流高优先级 | 代码对；**价值未证明** | ① 合入前提：拿出收益数据（修复后 P 单引擎开 / 关 443 / 444 ms；修复前关掉反而更快） | 推断：效果可能来自 torch 流池别名（普通优先级池 32 条轮转，aux 流可能与主流 / 捕获流是同一个 HIP 流），而不是优先级；若如此，正确修法是池外专用流（main 已有 `_new_external_stream`）。建议先做机制区分实验，无可复现 ≥2% 收益就关闭 | `pr72381` |
| #72384 UVA 用 HIP VMM | 方向对、实现严谨；价值在稳定性 | ① 与 main 冲突；只保留 PR 一侧会在默认路径 `NameError`（我们本地的解决方式正确） | `_gpu_numa_node()` 每次分配都 init / shutdown amdsmi，需缓存；服务期池扩容会走 VMM 并立即 unmap 旧槽（延迟尖刺、违约时由静默读旧数据变成 GPU 页错误）：建议池槽保持 pinned；内存紧时回退 pinned 恰好失去保护；生产配方里 Engram 表仍可能是 userptr，需配合 `VLLM_ROCM_ENGRAM_HIP_VMM=1` | `pr72384` |
| #72396 最短 prefill 优先 | 实现集中、无硬伤 | ① 移到 #73258 接口；② 本地命中缓存不随前缀增长刷新，且重复了 main 已有的 `WaitingPrefillEstimator` | 推断 + 事实：有 KV 连接器时（含我们的 Mooncake + UMBP）waiting 队列几乎不重排，单独上线 ≈ FCFS；每步无条件重排；"running 优先于 waiting"未变 | `pr72396` |
| #72397 UMBP lookahead | 方向对，是 SPF 在有连接器时生效的前提 | ① 连接器答不上来时每步重复全量本地探测（对所有未实现 hook 的连接器都是回归）；② 设计放不进 #73258 | 连接器 API 可拆成独立的 KV connector PR；预取复用要求 `num_computed_tokens` 完全相等，本地命中漂移会让预取作废；MultiConnector 未跟进 main 的 `range_aware` | `pr72397` |
| 融合 Q RoPE（vLLM a604363116 + aiter#7997 rebase） | 数值语义与单独 Q pass 一致；aiter rebase 忠实 | V1：依赖顺序（见 §1 第 5 条）；aiter：q_norm 变体建议删掉（无调用方、精度测试未过） | V3：门控看整步 token 数，混合步的 decode 行也会走融合路径并失去 AKR decode（当前 D 最大步 1536 < 2048 不受影响，但 SPEC_K≥3 或 max-num-seqs≥683 时会进入）→ 加 `num_decode_tokens == 0`；V2：`_plain_fp8_sparse_mla` 只凭 dtype 判断"原始 q"，对需要 q-norm 的 DSV4（非 .1）语义不对；2048 阈值缺扫描数据；测试未覆盖生产用的 MXFP8 输出与单次分配 cache 布局；两边都要署名 Fangzhou Ai | `fused-q-rope` |
| decode MoE 重叠（374c13fd60） | 机制正确（图捕获、跨 rank 一致、0 行 rank、显存） | ① 与 #72385 的 AITER RS 优先级相反，需统一（当前 MRV2 下无可观测差别） | draft 排除依赖 #72389（upstream main 上 draft 也会被重排并走重叠）；modular kernel 用可变属性交接、跳过 `_finalize`，上游可接受性风险，建议显式传参 + 协议类；依赖 AITER 私有 API（`_fused_moe_impl`、`_stage2_override`），w2 重排后无法回退；重排永久，没有 combine 时也多一次拷贝和 K 次 launch；重排后的权重无标记、不防重入 | `decode-moe-overlap` |

## 3. 对现行实验的影响

- 正在跑的 ABA 配对（队列 UA）测的是 u16 配方本身，不受 review 结论影响，按计划跑完（不中途改方向）。
- u16 用到的代码里，review 没有发现会导致错误结果的缺陷：decode 重叠的问题都是上游可接受性 / 将来的语义风险；融合 Q RoPE 的 V3 在当前 D 配置下不触发（推断，依据配方参数）；#72394 的 V6 竞争今天不触发（共享专家 down_proj 不用 workspace，已核对）。
- 需要补的验证：D 的 combine 实际路径（§1 第 1 条），可在 PR 对比测试或一轮带 profile 的整轮里顺带确认。

## 4. 建议的下一步（★32，待你确认）

| 顺序 | 内容 | 理由 |
|---|---|---|
| 1 | **#72394（+ 修复）、#72385（+ 跟进修复）、#72388（rebase 到 #71277 头 + DSV4.1 opt-in）**：在 fork 实验分支上按"必须修"改，rebase 到最新 main；随后用 `pr_ab`（crusoe 版，burst）做 main vs main + PR | 实测收益最大、配方必需；不改的话 PR 现状复现不出收益（#72394）或 rebase 后功能消失（#72388） |
| 2 | **decode 重叠、融合 Q RoPE**：按"必须修 + 主要建议"改成可开 PR 的形态（统一 combine 判定、显式交接、权重标记、AITER 版本检查；Q RoPE 加 decode 行门控、删 q_norm 变体），新 PR 要你同意后再开；aiter 侧先开 aiter PR | 860k 对齐的增量来自这两项 |
| 3 | #72384（rebase + NUMA 缓存 + 池槽保持 pinned）、#72389（env 文档）、#72381（先做机制区分实验，再决定改为池外专用流还是关闭） | 改动小或需先有数据 |
| 4 | #72396 / #72397：在 #73258 之上做移植分支（参考 Yiranwu/vllm#2），连接器 API 拆成独立 PR | 依赖维护者接口，先准备分支，GitHub 上的沟通由你决定 |

所有代码改动先推 fork 实验分支（`git commit -s`，用 `git commit-tree` 避开环境自动追加的尾注）；PR 本身在你看过数据之前不动。

## 5. 第一档执行记录（★32 = 分档推进，12-14 07:00 起）

对比基准：最新的 ROCm nightly `vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8`
（nightly 每天约 05:35 UTC 一个：c6a0f556 / 5a571ad7 / 44d15cc43；登录节点访问不了 Docker Hub API，用计算节点 `docker manifest inspect` 查）。
实验分支都合入 44d15cc43（不是 main 最新头），覆盖文件因此与镜像逐字节对应；新提交都只有 Signed-off-by（`git commit-tree`），已推 fork：

| PR | fork 分支（`llying-001/vllm`） | 头 | 内容 |
|---|---|---|---|
| #72385 | `llying/exp-72385-on-44d15cc` | 938ddf9691 | PR 头 a2e9f8a155 + 跟进修复 6e4f92e571 + 合入 44d15cc43（CI 冲突：保留 main 把 `test_pp_transport` 移走，只加本 PR 的测试）+ env / docstring 写清 AITER RS 的实际运行条件（MRV2 下 decode 图也走 FP8） |
| #72394 | `llying/exp-72394-on-44d15cc` | 2f49451bbe | PR 头 ef314e2d59 + 通信流修复（与 5c1dc7736d 同一棵树，提交说明改掉"关掉切分 450 ms"的歧义）+ 合入 44d15cc43（无冲突）+ CI `num_devices: 2` |
| #72388 | `llying/exp-72388-on-44d15cc` | 2580a7e8f8 | PR 头 2da8be31bd + 合入 #71277 当前头 4c0326a69a（以 #71277 的代码为底，把按专家形状的窗口叠在 `allow_mxfp4_dispatch` 之上；保留 `mxfp4_dispatch` 布尔属性、另加 `mxfp4_dispatch_tokens`，不牵动 #71278；#71277 的测试全部保留并适配，DSV4.1 GPU 测试改用 `AiterMxfp4Experts.prepare_mxfp4_weights`、去掉 main 已删除的 `fused_moe_supports_quant_dtype_a`；CI 去掉重复）+ DSV4.1 opt-in 提交 + 合入 44d15cc43（`naive_dp_ep.py` 两边各加函数，都保留；localize 在两条路径之后都执行） |

覆盖文件 `w-up/overlay/pr7238{5,8}-44d`、`pr72394-44d`（`make_overlay.sh`：44d15cc43 与分支头之间 `vllm/` 下的差异）。
对比驱动 `pr_ab5.sh`（= 审查过的 `pr_ab4.sh` + GSM8K 用本地 jsonl（与 hfc 同一快照、客户端离线）+ kit-up 探针 + 只拦我们自己的残留容器）；
单测驱动 `pr_unit.sh`（镜像 + PR 文件跑一遍，镜像原样再跑一遍作对照）。spec：`w-up/ab/{aal,pr72394,pr72385,pr72388}-44d.spec`。

| 时间 | 事件 |
|---|---|
| 12-14 07:40 | burst 作业 419883（队列 UB1，v3-031）：三个 PR 的单测 → A/A → #72394 → #72385 → #72388，第一轮（main 组在作业的前两张卡）；419884（UB2，v3-136）：同样四项的第二轮（交换 GPU）。工作负载：prefill（16k/32，2048 条，并发 32）、decode（1k/1k，640 条，并发 64）、decode512（2560 条，并发 512）、GSM8K 1319 题 |
| 12-14 07:26 | **两个作业的全部条目在几秒内失败（实查）**：crusoe 的 docker-authz 拒绝 `--pid=host`（`denied [N1]: --pid=host`）。pr_ab2 起在 AUS 上用它避免两组容器共享 /dev/shm 时的 NCCL 冲突。队列跑空，两个作业结束（各约 15 分钟节点准备）。另：v3-031 上节点体检把集群的指标采集容器 `crusoe-amd-exporter` 当成遗留容器停掉了，已用 `docker start` 恢复，w-up 的 `node_check.sh` 改为跳过它 |
| 12-14 07:45 | 修正：`pr_ab5.sh` / `pr_unit.sh` 去掉 `--ipc=host --pid=host`，两组容器各用自己的 IPC / PID 命名空间（各自的 /dev/shm，不会冲突），第二组仍晚 90 s 启动；在 UA 节点上用 busybox 验证新参数通过 authz、`--pid=host` 被拒。条目加保护：一轮在 5 分钟内失败即 PAUSE 队列，不再连续烧掉后面的条目。重新提交 419914（UB1，v3-024）、419915（UB2，v3-203） |
| 12-14 07:42 | **单测（实查）**：三个 spec 的两遍都在 1 s 内 rc=4：`tests/conftest.py` 需要 `tblib`，nightly 镜像里没有（这轮用的还是修改前的 `pr_unit.sh`）。改为容器内先装测试依赖（`pytest>=9.2.0 pytest-asyncio pytest-forked pytest-timeout tblib`），重跑条目已排 |
| 12-14 07:44 / 07:46 | **两轮 A/A 都在第二组起栈时失败（实查）**：v3-024 上 pr 组（GPU 2,3）、v3-203 上 pr 组（GPU 0,1，交换后）都在 `ncclCommInitRank` 报 `hipIpcGetMemHandle failed : invalid argument`（`logs/prab/cr-UB*-020-aal-44d-r*-1214T0742/pr/server.log`）；先起的 main 组已过 NCCL 初始化、在加载权重。两组 worker 在各自 PID 命名空间里的 PID 相同（都是 59 / 62）。AUS 12-13 16:46 的同一报错也是两组 PID 相同（当时共享 IPC 命名空间、未用 `--pid=host`），加 `--pid=host` 后消失。快速失败保护触发 PAUSE，两个作业结束 |
| 12-14 08:00 | 处理：`pr_ab5.sh` 的 pr 组在启动 python 前先 fork 10000 个短命进程（`PID_OFFSET`），让它的 PID 与 main 组不同（推断：冲突来自相同 PID，未验证）；UB1 队首加 `006-ipc-probe`（`scripts/ipc_probe.sh`：两个容器各跑 2 卡 NCCL all_reduce，分"PID 相同"和"PID 错开"两种），作为直接证据。`pr_unit.sh` 增加 `PR_EXTRA`（aiter 文件）、`UNIT_MOUNTS`、`LINT`（ruff 0.17.2，vLLM pre-commit 的版本；登录节点装不了 ruff）。重排：UB1 = 探针 → 第一档单测重跑（含 ruff）→ A/A 第一轮 → 三个 PR 第一轮；UB2 = 第二档单测 → A/A 第二轮 → 三个 PR 第二轮。提交 burst 419966（UB1）、419967（UB2），排除 v3-183 |

### 5.1 #72394 A/B 两轮（12-14 08:47–09:16，实测；`logs/prab/cr-UB{1,2}-030-pr72394-44d-r*-*/result.txt`）

main = nightly 44d 原样；pr = 同一镜像 + exp 分支的 5 个文件 + `VLLM_ROCM_MOE_SPLIT_AG_RS=1 / CHUNKS=3 / MIN_TOKENS=4096 / SHARED_EXPERTS=1`。两组都是 DP2 + TP1、不开 EP（AllGather + ReduceScatter 派发，与 1P1D 配方的 P 相同）、`max-num-batched-tokens 32768`。负载按 spec 默认：prefill、decode、gsm8k（没有 decode512）。两轮都是起栈约 10 分钟、0 traceback、全部完成 0 失败、gsm8k.jsonl 各 1319 行，产物人工看过。

| pr 相对 main | r1（UB1，main GPU 3,4 / pr 5,6） | 同节点 A/A r1 | r2（UB2，main 2,3 / pr 0,1） | 同节点 A/A r2 |
|---|---|---|---|---|
| prefill 总吞吐 | 75,654 → 75,607（−0.1%） | +4.3% | 76,364 → 73,181（**−4.2%**） | +3.3% |
| prefill TTFT p50 / TPOT p50 | +17.0% / −2.4% | +16.7% / −8.0% | +7.5% / +2.6% | +23.6% / −6.8% |
| decode 总吞吐 / TPOT p50 | −1.6% / +0.6% | −1.3% / +2.3% | −1.1% / −0.2% | −0.3% / 0.0% |
| gsm8k | 0.961 → 0.961（runaway 3 → 0） | 0.962 → 0.960 | 0.963 → 0.956（runaway 1 → 3） | 0.956 → 0.966 |
| MTP 接受长度 decode / gsm8k | 1.979 → 1.959 / 2.565 → 2.542 | | 1.962 → 1.961 / 2.558 → 2.563 | |

- 事实：pr 组的 server log 里没有切分路径的日志（PR 不打印），这两轮无法从日志确认切分实际执行。
- 事实：与 1P1D 配方 P 的差别——配方还开着 `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1`（#72388）、`VLLM_MOE_AG_RS_FP8_COMBINE=1`（#72385）、`VLLM_AUX_STREAM_HIGH_PRIORITY=1`、`VLLM_ROCM_UVA_HIP_VMM=1`、`--long-prefill-token-threshold 8192`；这里按"只带必要依赖"只加 #72394。

推断（未验证，不作结论）：两轮 prefill 都没有看到提升；若 A/A 里"pr 组偏高 3–4%"在这里同样存在，#72394 单独打开时 prefill 低 4–7%。精度与 A/A 的波动同量级。切分是否真的执行、与 FP4 派发 / FP8 combine 叠加时是否不同，需要另外的实验（例如 pr 组加一行一次性日志或 trace、或两组都带 #72385 + #72388 再比 #72394），等第一档跑完与 ★34 一起给方案。

## 6. 第二档：decode 重叠、融合 Q RoPE（12-14 07:50 起）

两个子任务按 review 的"必须修 + 主要建议"改完，我逐个提交看过 diff 和说明后推 fork（只新建分支，不涉及任何 PR）：

| 内容 | 分支 | 头 | 提交 |
|---|---|---|---|
| decode MoE combine 与 GEMM2 按列分块重叠 | `llying/exp-dmo-on-44d15cc`（基于 `exp-72385-on-44d15cc`） | b67787e3c0 | 移植 u16 实现 + 6 个修复：FP8 combine 只判定一次（`moe_combine_uses_fp8`，AITER custom RS 能跑的步不被改成 FP8；低于重叠阈值不再分组 combine）；交接用 `ColumnCombine` 协议 + `try/finally` + 异步 finalize 断言；w2 重排做标记、不重复重排、重新加载时复位；进入 AITER `_stage2_override` 前检查参数；日志 / 文档；env 文档写明 draft 模型靠 #72389 排除 |
| 融合 Q RoPE（vLLM 侧） | `llying/exp-rope-on-44d15cc`（基于 44d15cc43） | 8f663b8dbd | 移植 #67800（Fangzhou Ai，保留 Co-authored-by）+ 5 个修复：带 decode token 的步不走融合；只接受 GPT-J RoPE；`_plain_fp8_sparse_mla` 用显式 `q_rope` 参数并断言 q 的 dtype；KV-only 插入传 `kv_mxfp8`、断言 int64；env 文档 + 一次性日志；测试覆盖 16/32/64 头、单分配交错缓存、MXFP8 输出、两个 CPU 分发测试 |
| 融合 Q RoPE（aiter 侧） | 本地 `llying/sparse-mla-fused-q-rope`（`src/up/aiter-dev/rope`，基于 aiter main c2f0c639c） | 58c369883 | a2a670858 = aiter#7997（作者 Fangzhou Ai）rebase 到 main；58c369883 = 三处检查（`qpos_ptr` 不按对齐特化、q_scale 设备、positions / cos_sin 连续且同设备）+ 删 q_norm 变体 |

我看过的要点（实查代码）：
- 尾注：所有新提交只有 `Signed-off-by: liyingli`（rope 第一个提交另有 Fangzhou Ai 的 Co-authored-by，aiter 第一个提交作者是他），没有助手尾注。
- rope：per-tensor fp8 KV 强制要求 aiter sparse MLA（否则 `_register_plain_fp8_kv_scales` 报错），所以融合路径留下的 bf16 q 只会进 `_plain_fp8_sparse_mla`；AKR decode 用 q dtype 挡住。V4.1 基类的 fp8 插入传 `apply_q_norm=False`（`deepseek_v41/attention.py` 的 full-cache fp8 分支），wq_b 之后本来就没有逐头 norm，融合路径只做 RoPE + fp8 转换是对的。`kv_mxfp8` 在 ROCm 上恒为 False，与基类 KV-only 插入一致。
- aiter：子任务写的提交说明里有"q_norm 变体的精度测试在 gfx950 上失败（max err 0.81 > tol 0.31）"，这条在 crusoe 的原始数据里找不到出处（来自之前会话的结论），已改写说明（树不变，bc875da00 → 58c369883，未推送过）：删除理由只保留"没有调用方"和"标注为未优化"。
- dmo：同步 finalize 本来就不跑 shared experts，跳过 `_finalize` 不漏算（异步的情况有断言）；侧流上用到的张量保留到 `finish` 后才释放，输出由 `finish` 让当前流等待。nightly 44d 的 aiter v0.1.31.post1 有 `_stage2_override`（按 `stage2_args` / `stage2_kwargs` 调用，与 dmo 的检查一致）；它对 one-stage 配置会报错，DSV4.1 a4w4 在这版 aiter 里是不是两段式要由 GPU 单测确认。
- 两条分支 `py_compile` 通过；ruff 在第二档单测条目里跑（`014-unit-t2-44d`）。

待定（要你决定）：aiter 侧没有 fork（`llying-001/aiter` 不存在），建 fork / 开 aiter PR、以及与 #7997 作者的协调，等你决定；vLLM 侧的新 PR 也等你看过单测和对比数据再开。

### 6.1 aiter#7997 的现状与 ★33（12-14 08:15 实查 GitHub）

- [ROCm/aiter#7997](https://github.com/ROCm/aiter/pull/7997)（Fangzhou Ai，11-15 开，OPEN，标签 Triton/Gluon）：sparse MLA gfx950 fp8 kernel 可选地在 kernel 里做 Q RoPE + fp8 转换。vLLM 侧配套的 [vllm#67800](https://github.com/vllm-project/vllm/pull/67800) 已于 12-03 关闭。
- 12-07 我们（llying-001）在 #7997 留言：问是否还打算推进；若不打算，能否由我们 rebase 后另开新 PR 并注明来源。作者至今没有回复（PR 上作者的评论数为 0）。
- 12-13 维护者 vgokhale 给出 CHANGES_REQUESTED（4 条）：F1 wrapper 里 `q_scale.reshape(1).to(torch.float32).contiguous()` 每次调用都在 GPU 上做转换 / 拷贝（团队规则：Triton host 代码不经 PyTorch 发起 GPU 工作）；F2 测试拿同一个 kernel 的两步模式当参考（规则：只和 PyTorch golden 参考比）；F3 q_norm 模式没有测试；F4 新 constexpr（`qcs_stride`、`APPLY_Q_NORM`）没进 `make_kernel_repr` 的名字。
- 本地分支 58c369883 对照：F3 已因删除 q_norm 变体而消失；F1（`sparse_mla.py:1060/1070` 仍是原写法）、F2（测试未改）、F4（repr 仍只列 5 个）都还没改。不论走哪条路都要先改这三条。

| ★33 | aiter 侧怎么提交 | **A：在 #7997 回复维护者和作者，附上我们 rebase 到 main 并改完 F1–F4 的分支（需要先建 `llying-001/aiter` fork），请作者合入或给我们推送权限；作者若 2 个工作日内不回复，再开新 PR，注明 supersedes #7997、保留他的作者身份** | B：现在直接开新 PR（注明来源） | C：只等作者 |
|---|---|---|---|---|
| 理由 | | review 已在 #7997 上进行，另开 PR 会分散维护者的意见；删 q_norm 是对作者设计的改动，应先让他知道；12-07 已问过一次，给一个明确的期限再接手 | 最快，但与仍 OPEN 的原 PR 重复，维护者要在两处 review | 作者 3 周无活动，可能一直等不到 |

### 6.2 单测与探针结果（12-14 08:12–08:20，实测，日志在 w-up/logs/prab/ 与 logs/ipc-probe/）

| 项目 | 带 PR 文件 | 镜像原样（对照） | ruff |
|---|---|---|---|
| 双容器 NCCL 探针（v3-080） | PID 相同：A 通过，B 报 `hipIpcGetMemHandle failed : invalid argument`；B 的 PID 错开 10000：A、B 都通过（PID 166/167 对 10166/10167） | — | — |
| #72394（exp 分支） | 32 passed | 收集报错（新测试文件依赖 PR 代码，预期） | 通过 |
| #72385 | 8 passed | 收集报错（预期） | 通过 |
| #72388 | 63 passed | 见 012 日志 | 通过 |
| decode 重叠（dmo） | 46 passed，4 failed；修测试后重跑 50 passed | 收集报错（预期） | 第一次通过；重跑时 format 不过（测试一行），已修 |
| 融合 Q RoPE vLLM 侧 | 32 passed | 32 failed（预期：分发代码不存在） | 通过 |
| 融合 Q RoPE aiter 侧（`-k "fused_q_rope or fp8"`） | 124 passed | 88 passed、36 failed（36 = 新的 fused 测试全部参数组合；fp8 kernel 的 88 个回归测试有无 PR 都通过） | — |

- 探针证实了 A/A 失败的原因：两个容器的 worker PID 相同会触发这个报错，错开后消失。`pr_ab5.sh` 已带 PID 错开，A/A 两轮已在跑（UB2 08:17 起，UB1 08:20 起）。
- dmo 的 4 个失败都在 `test_column_combine_where_moe_combine_takes_fp8` 的"每 rank 行数相等 + 有 AITER 通信器"组合：测试里的假 `should_custom_rs` 不接受 `dim` 关键字，而代码一直以 `dim=0` 调用。只改测试（6b12ba1b73，已快进推到 `llying/exp-dmo-on-44d15cc`），UB1 已排 `015-unit-dmo-b` 重跑。
- 12-14 08:50 `015-unit-dmo-b`（实测）：带 PR 文件 50 passed；对照 rc=2（收集报错，预期）；ruff check 通过，ruff format 报 6b12ba1b73 改的那一行应合成一行（88 列以内）。只改格式，提交 1ce87287e1（commit-tree，仅 Signed-off-by），已快进推到 `llying/exp-dmo-on-44d15cc`。覆盖文件只含 `vllm/`，不受影响。

### 6.3 A/A 两轮结果（12-14 08:17–08:49，实测；两组都是 nightly 44d 原样，`logs/prab/cr-UB{1,2}-020-aal-44d-r*b-*/result.txt`）

两轮都是两组起栈约 10 分钟（603 s / 615 s）、0 traceback；每个负载两组都是全部完成、0 失败；gsm8k.jsonl 两组各 1319 行，每组 14 个产物文件，人工看过。pr 组晚 90 s 启动、带 PID 错开 10000。

| 负载（pr 相对 main） | r1：UB1 v3-080，main GPU 3,4 / pr 5,6 | r2：UB2 v3-222，main 2,3 / pr 0,1 |
|---|---|---|
| prefill 总吞吐 | 76,421 → 79,714（**+4.3%**） | 74,817 → 77,284（**+3.3%**） |
| prefill TTFT p50 / p90 | +16.7% / +10.9% | +23.6% / +6.8% |
| prefill TPOT p50 / ITL p50 | −8.0% / −20.9%（23.4 → 18.5 ms） | −6.8% / −92.8%（278.9 → 20.1 ms） |
| decode 总吞吐 / TPOT p50 | −1.3% / +2.3% | −0.3% / 0.0% |
| decode512 总吞吐 / TPOT p50 | +1.0% / −1.4% | −0.2% / +0.3% |
| gsm8k（1319 题） | 0.962（runaway 0）→ 0.960（runaway 1） | 0.956（runaway 4）→ 0.966（runaway 1） |
| MTP 接受长度（decode / gsm8k） | 1.984 → 1.966 / 2.543 → 2.547 | 1.971 → 1.976 / 2.561 → 2.543 |

推断（未验证，不作结论）：
- 两轮 GPU 不同，prefill 都是 pr 组吞吐高 3–4%、TTFT 高、TPOT 低，方向一致，像是两组之间的系统差异（启动先后、PID 错开、两组共用一台机器的 CPU 都可能），不是某几张卡。
- prefill 的 ITL p50 在两组相同的情况下能差 20%–93%，不能用来比 PR。decode 类吞吐的 A/A 差距在 ±1.3% 以内；gsm8k 约 ±1 点。
- 影响：#72394（只在 ≥4096 token 的 prefill 上切分 AG/RS）和 #72385 的 prefill 结论若落在 ±5% 以内，单凭现有两轮无法和这个偏差区分。

| ★34 | prefill 偏差怎么处理 | **A：第一档 A/B 照原计划跑完不动；之后加一轮"启动顺序对调"的 A/A（pr 组先起、main 组晚 90 s 并带 PID 错开，新脚本，不改正在用的 `pr_ab5.sh`），看偏差是否跟着"后起的那组"走；若是，prefill 差异在 ±5% 以内的 PR 再各补一轮对调的 A/B** | B：不加轮次，PR 的 prefill 结果直接除以同节点 A/A 的比值报告 | C：prefill 只报"有无回退"，不报提升 |
|---|---|---|---|---|
| 理由 | | 先弄清偏差的来源再修正，成本是一轮 A/A（约 30 分钟）加必要的补轮 | 不花机时，但两轮 A/A 的比值本身不同（1.043 / 1.033），按节点除会把噪声当修正 | 最省事，但 #72394 的主要收益正在 prefill |

## 7. PR 对比方法的问题与 ★35（12-14 09:35，取代 ★34）

现行做法（`pr_ab5.sh`）：一台机器上**同时**起两个服务，各用 2 张卡；不带 PR 的先起，带 PR 的晚 90 s 起、带进程号偏移（避免两个容器进程号相同导致的通信初始化报错）；同一负载同时压两边。两台机器各做一次，第二次只换了 GPU。

问题（事实）：
- 两边除了代码，还在 GPU、启动顺序、进程号、端口上不同，并且同时共用一台机器的 CPU、内存、网卡。A/A（两边都不带 PR）里，prefill 总吞吐两次都是"第二个位置"高 3–4%（时延反而是首 token 延迟更高、每 token 时间更低）。
- 带 PR 的服务两次都在"第二个位置"，这个位置自身的偏差两次都算进了 PR；只换 GPU 的重复消不掉这种偏差，重复多少次都一样。这是我沿用旧脚本时没有重新审视的设计缺陷。

| ★35 | PR 对比改成什么方法 | **A：同一组 2 张卡上依次跑 ABA**：不带 PR → 带 PR → 不带 PR，每段重新起服务，同一组 GPU、同一端口；PR 效果 = 带 PR ÷ 两次不带 PR 的平均，两次不带 PR 之差 = 这段时间的漂移。作业的另 2 张卡同时跑同一个 ABA 作为第二个重复，两组阶段对齐（同时都不带 PR、同时都带 PR），机器上的负载在 A 段、B 段完全相同 | B：保留现行同时跑的方法，按 ★34 加启动顺序对调 | C：一次只跑一个服务，另 2 张卡空着 |
|---|---|---|---|---|
| 理由 | | 比较只在同一组卡内部做，GPU、启动顺序、进程号、同机负载在 A 段和 B 段都一样，偏差相互抵消；一次 ABA 给 2 个重复和漂移估计。耗时：每段 ≈ 起服务 10 分钟 + 负载 14 分钟，一个 PR 一台机器约 75 分钟；两台机器并行，第一档 3 个 PR 约 2.5 小时 | 每个 PR 约 25 分钟，但偏差来源要靠补轮推断，结论仍间接 | 最干净，但卡空转、耗时翻倍 |

若选 A：正在跑的 #72385 旧式对比跑完（约 09:50）后，#72388 的旧式对比不再跑；新脚本 `pr_aba.sh`（新文件，不改 `pr_ab5.sh`）写完、完整审查后排队，#72394、#72385、#72388 都按 ABA 重测。已有的旧式数据保留在文档里作参考，不作为结论。

**你的决定（09:48）：每个 PR 只做一次同卡 ABA，不做第二次重复（ABA 里两次"不带 PR"已给出波动）；4 组卡同时测 4 个 PR。**
**规则（10:00）：只有 ABA 结果看起来异常或不符合预期时，先分析原因，再做第二次；否则不重复。** 我判断"异常"看：两次"不带 PR"的差接近或超过 PR 的效果；效果方向与 PR 声称的相反，或在它不该影响的负载上明显变化；gsm8k 的下降超过两次"不带 PR"之间的差，或生成停不下来的请求明显增多；有失败、报错或产物不全。判断时附原始数据。

执行（12-14 09:58）：
- #72388 的旧式对比在我撤下之前已于 09:42 / 09:46 自动开始（#72385 比我估计的早结束），不打断，约 10:15 结束，只作参考。
- 新脚本 `scripts/pr_aba.sh` + 分析 `scripts/pr_aba_analyze.py`：每组 2 张卡依次 a1（A 配置）→ b（带 PR）→ a2（A 配置），每段重新起服务；PR 效果 = b ÷ (a1 + a2)/2，a2 ÷ a1 = 期间漂移。同一台机器的两组卡步调一致（同时都在 a1 / b / a2）；每段里第一组先起、第二组晚 90 s 并带进程号偏移，这些条件在同一组的三段里完全相同。负载统一为 prefill、decode、decode512、gsm8k。每次约 90 分钟（每段：起服务约 11 分钟 + 负载约 17 分钟）。
- 登录节点上用替身 docker 跑过准备阶段：基线文件不一致时会拒绝运行；四个配置挂载的文件数对（#72394 5 个、#72388 8 个、dmo 的 A = #72385 的 6 个、B = 11 个）。（这次试跑往 `w-up/logs/summary.log` 写了几行 `lyl-aba-dryrun`，已在其后加注说明。）
- 排队：机器 v3-080（作业 419966）`060-aba-72394-72385`：第一组卡 #72394，第二组卡 #72385，A 都是镜像原样；机器 v3-222（作业 419967）`060-aba-72388-dmo`：第一组卡 #72388（A = 镜像原样），第二组卡 decode 重叠（A = 镜像 + #72385 并打开 FP8 combine，B = dmo 分支，两者之差正好是 dmo 的 7 个提交；spec `ab/prdmo-aba-44d.spec`）。第四组卡选 dmo 而不是融合 Q RoPE：后者的 aiter 侧还有维护者要求的 F1/F2/F4 没改。
- 监控换成 `watch_up4.sh`（加上 `psingle-aba` 行）。

## 8. 已开 PR 的提交带助手尾注（12-14 10:25 实查，★36）

实查（本地 `refs/pr/<n>`，与 GitHub 上的 PR 头一致）：下列 PR 的提交说明里有 `Co-authored-by: Claude <noreply@anthropic.com>`：

| PR | 带尾注的提交 / 总提交 |
|---|---|
| #72381 | 1 / 1 |
| #72384 | 2 / 2 |
| #72385 | 1 / 1 |
| #72388 | 3 / 3 |
| #72389 | 1 / 1 |
| #72394 | 2 / 4 |
| #72396 | 2 / 2 |
| #72397 | 4 / 4 |
| #71277 | 7 / 15（按规则不动） |

今天在实验分支上新做的提交都用 `git commit-tree`，只有 Signed-off-by，不带尾注。去掉已有提交里的尾注只能改写提交说明（代码不变），推到 PR 分支需要 force-push，这是现行规则禁止的。vLLM 用 squash 合并，GitHub 默认把各提交的 Co-authored-by 带进 squash 后的提交说明。

| ★36 | 已有提交的助手尾注怎么处理 | **A：每个 PR 在下次更新（推 review 修复）时，一次性改写提交说明去掉尾注（代码树不变）并 force-push 一次；只对我们自己的 8 个 PR，#71277 / #71278 不动；需要你对这一次 force-push 明确授权** | B：不改写，合并时在 PR 里请维护者编辑 squash 说明 | C：不处理 |
|---|---|---|---|---|
| 理由 | | 一次解决，和推修复同时做，不额外打扰 reviewer | 不 force-push，但依赖维护者手动操作，容易漏 | — |

## 9. 第三档与融合 Q RoPE 的准备（12-14 10:55，已排队）

实验分支（都只有 Signed-off-by；推到 fork，不动 PR 分支）：

| PR | fork 分支 / 提交 | 相对 PR 头的改动 | 带 PR 时加的环境变量 |
|---|---|---|---|
| #72384 | `llying/exp-72384-on-44d15cc` 3a56908f7e | a911630132：GPU 的 NUMA 节点每个设备只查一次（原来每次分配都初始化、关闭一次 amdsmi）；49f889eb30：只有 StagedWriteTensor 的 UVA 张量（一次按满尺寸分配）走 HIP VMM，`UvaBufferPool` 的槽位保持 pinned（槽位在服务中按 2 的幂重新分配，原来超过 1 MiB 就会在服务中途做 HIP VMM 分配，旧槽位立即 unmap）；合并 main 44d（buffer_utils.py 冲突取 main 的 pinned 路径）。不设环境变量时行为与 main 完全一致（已逐行核对） | `VLLM_ROCM_UVA_HIP_VMM=1` |
| #72389 | `llying/exp-72389-on-44d15cc` 523e443e8b | 8a07eb04df：envs.py 说明"只作用于目标模型，DSpark / MTP 草稿模型的 MoE 保持 a8w4"；合并 main 44d | 无（作用于基础环境里已有的 `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`） |
| #72381 | `llying/exp-72381-on-44d15cc` 3ee4f6f4c3 | 只合并 main 44d，无冲突、无代码改动。review 结论是"收益待数据证明"，这次 ABA 就是这份数据；有收益再做区分机制（优先级本身 vs 流池复用）的实验 | `VLLM_AUX_STREAM_HIGH_PRIORITY=1` |
| 融合 Q RoPE（aiter 侧） | 本地 `llying/sparse-mla-fused-q-rope` cee731e16（未推，见 ★33） | 4a96ee008（F1）：`q_scale` 原样传给 kernel，只检查元数据（1 个元素、f32、连续、与 q 同设备），去掉每次调用的 GPU 转换；加 CPU 测试。c1f631f4f（F2）：融合测试改为与 PyTorch 参考 `reference()` 比较。cee731e16（F4）：kernel 名里加 `qcs_stride`，区分融合 / 非融合两种变体 | `VLLM_ROCM_AITER_SPARSE_MLA_FUSED_Q_ROPE_MIN_TOKENS=2048`（vLLM 侧 8f663b8dbd 不变） |

F2 改了测试输入（事实）：数据标准差 2 → 1、top-k cache 8 → 0.5、`q_scale` 1 → 2⁻⁴。原因：旧数据下注意力接近 one-hot，e4m3 概率舍入和 MXFP8 输出舍入叠加可能超过与 f32 参考比较的 0.1 容差；非 1 的 `q_scale` 让测试同时覆盖 `1/q_scale` 和缩放折叠。还没在 GPU 上跑过，下面的 `070-unit-rope` 会跑；通过就保留，不通过我分析后再报。

排队（新 spec 都用登录节点检查过文件引用；#72384 的 `rocm_host_memory.py` 是新增文件，脚本会确认镜像里没有它）：
- 机器 v3-222（作业 419967），排在 `070-unit-72389` 后：`072-unit-72384`（test_uva.py、test_engram_dp_shard.py + ruff）、`074-unit-72381`（test_torch_utils.py + ruff）、`080-aba-72384-72381`（第一组卡 #72384，第二组卡 #72381，A 都是镜像原样）。
- 机器 v3-080（作业 419966）：`070-unit-rope`（aiter 的 test_sparse_mla.py `-k "fused_q_rope or fp8 or q_scale"`，再跑 vLLM 侧融合 Q RoPE 测试 + ruff，都用 cee731e16 的 aiter 文件）、`080-aba-rope-72389`（第一组卡融合 Q RoPE，第二组卡 #72389，A 都是镜像原样）。
- 文件：`ab/pr72384-44d.spec`、`ab/pr72381-44d.spec`、`ab/prrope-aiter-44d-b.spec`、`ab/prrope-aba-44d.spec`；overlay `pr72384-44d`（5 个文件）、`pr72381-44d`（2 个）、`prrope-44d/aiter/pr-cee731e16`（旧的 `aiter/pr` 保留）。
- 预计：两台机器当前的 ABA 约 11:40–11:50 结束，单测各 10–25 分钟，新一批 ABA 约 12:10 开始、13:50 前结束。第四档（#72396 / #72397 移到 #73258 上）之后再排。

## 10. 第一批 ABA 结果、逐项分析与补充实验（12-14 18:10）

原始数据：`w-up/logs/prab/<目录>/p{1,2}/{a1,b,a2}/`，第一组卡 = GPU 0,1（p1），第二组卡 = GPU 2,3（p2）。本节数字都从原始 JSON、`/metrics` 快照、服务日志重新算过，没有引用之前会话的 LOG / STATUS。

### 10.1 结果（实测）

百分比 = 带 PR 段 ÷ 两次不带 PR 段的平均 − 1；括号里 = 第二次不带 PR ÷ 第一次不带 PR − 1（这段时间的漂移）。

| PR | 机器、作业、卡、目录 | prefill 总吞吐 | decode | decode512 | gsm8k（不带 / 带 / 不带） | 判断 |
|---|---|---|---|---|---|---|
| #72388 | v3-222 作业 419967，卡 0,1，`cr-UB2-060-aba-72388-dmo-1214T1011` | +16.9%（−0.4%） | −0.5%（−1.2%） | +4.5%（+0.8%） | 0.961 / 0.964 / 0.964 | 符合预期 |
| decode 重叠（A = 镜像 + #72385 + FP8 combine） | 同上，卡 2,3 | +2.9%（0.0%） | −1.7%（−0.2%） | −4.7%（+0.6%） | 0.960 / 0.964 / 0.964 | **异常**：用来提速 decode，实测变慢 |
| #72394 | v3-080 作业 419966，卡 0,1，`cr-UB1-060-aba-72394-72385-1214T1015` | −5.1%（+0.3%） | +0.8%（−0.4%） | −1.5%（−1.0%） | 0.965 / 0.963 / 0.961 | **异常**：用来提速 prefill，实测变慢 |
| #72385 | 同上，卡 2,3 | +5.3%（−0.2%） | +0.3%（+0.9%） | +1.2%（−0.5%） | 0.959 / 0.963 / 0.958 | 符合预期 |
| #72384 | v3-222 作业 419967，卡 0,1，`cr-UB2-080-aba-72384-72381-1214T1146` | −0.2%（+0.6%） | +0.4%（+1.7%） | −1.7%（−0.5%） | 0.964 / 0.959 / 0.963 | 吞吐不变（decode512 见 10.2 第 6 条） |
| #72381 | 同上，卡 2,3 | +1.0%（−0.5%） | −0.5%（−2.5%） | −2.1%（+0.1%） | 0.961 / 0.958 / 0.959 | 没有测到收益 |
| 融合 Q RoPE（vLLM 8f663b8dbd + aiter cee731e16） | v3-080 作业 419966，卡 0,1，`cr-UB1-080-aba-rope-72389-1214T1150` | −2.7%（+3.9%） | +0.2%（−0.7%） | +1.5%（−3.6%） | 0.958 / 0.959 / 0.964 | **异常**：漂移大于效果 |
| #72389 | 同上，卡 2,3 | −3.5%（+0.1%） | −0.2%（−1.1%） | +3.3%（−4.9%） | 0.959 / 0.964 / 0.964 | **异常**：只改草稿模型一层 MoE 的精度，prefill 慢 3.5% |

- 产物：8 组 × 3 段的服务日志、各负载 JSON、指标快照、gsm8k 结果都在；请求全部完成（2048 / 640 / 2560 / 1319），失败 0；服务日志里没有 Traceback。
- 接受长度（每次验证平均产出的 token 数）：每个 PR 的带 PR 段都落在不带 PR 段的范围内（prefill 1.278–1.286，decode 1.93–1.99，decode512 1.958–1.979，gsm8k 2.537–2.570）。
- gsm8k：16 次不带 PR 在 0.958–0.965，8 次带 PR 在 0.958–0.964，没有精度异常。#72384 带 PR 的 0.959 比同组两次不带 PR 低 0.4–0.5 个点，但在全部不带 PR 结果的范围内。以后判断 gsm8k 用全部不带 PR 结果的范围，不只看同组两次（修正 §7 的判断标准）。

### 10.2 逐项分析

**1. decode 重叠（decode −1.7%，decode512 −4.7%）**

实测：
- 只有 b 段的服务日志有 "AITER MoE computes GEMM2 in 2 column blocks and FP8-combines each block as soon as it is computed."，a1 / a2 没有：开关只在 b 段生效。
- decode512：ITL 中位数 63.0 / 63.2 / 63.1 ms（不带 / 带 / 不带）不变，均值 73.9 / 77.3 / 73.4 ms（+5.0%），p90 107.0 / 116.9 / 105.2 ms（+10.2%）；持续时间 207.5 / 217.2 / 206.3 s。（更正 12-14 20:00：这里原来还写了"按每步 token 数的直方图约 90% 的步 ≤ 1024 token"。`vllm:iteration_tokens_total` 是每个 API 服务进程各记一次，每次只记该进程那一半请求本步生成的 token 数 + 计算的输入 token 数，不是一步的总 token 数，所以那句不成立，已删除。）
- decode（64 并发）：ITL 中位数 26.5 / 27.1 / 26.4 ms（+2.3%），TPOT 中位数 15.7 / 16.1 / 15.9 ms。
- 测试服务与生产 decode 实例的差别：测试用 cudagraph 最大 1024 token、`max-num-seqs` 默认、没有 #72389（草稿模型的 MoE 也被改成列块布局并参与重叠）；生产 decode 是纯 decode、每卡约 360 个请求（约 1080 token / 步）、cudagraph 到 2304、带 #72389。

推断（未验证）：占多数的纯 decode 步（走 cudagraph）时间不变；变慢的是少数大步（带 prefill 的混合步，走 eager），重叠在这些步上反而增加了时间。decode 负载每步 token 数远低于 FP8 combine 的 1024 门槛，没有重叠，只付出 w2 列块重排后的额外拷贝 / launch。现有数据回答不了"生产 decode 的批大小下是否有收益"，需要实验 E1 第一组卡。

**2. #72394（prefill −5.1%）**

实测：
- prefill 负载的 TPOT 均值 173.6 / 186.7 / 171.6 ms（+8.2%），ITL 均值 220.7 / 237.2 / 217.5 ms（+8.5%），首 token 延迟均值 1483 / 1438 / 1530 ms（−4.5%）。也就是每步变长，首 token 略早。
- 服务日志里看不到层是否被切分、通信用的是哪种 stream（PR 的代码在这两处不打日志）。
- 这次 B 段的分支 exp/72394（2f49451bbe）包含"计算 stream 占满全部 CU 时，通信改用普通 stream"的修复（e2af0ab6c9，与 fork `llying/split-ag-rs-plain-stream` 5c1dc7736d 内容相同）。代码里仍保留 CU 掩码 stream 的分支，走哪条取决于运行时对计算 stream CU 掩码的检查。
- 12-13 在 AUS 用旧的同时对比方法测到 +16–20%，那次带 PR 的一侧同样只有 #72394、通信也是 bf16。所以差别在镜像、机器或修复是否生效，而不在有没有 #72388 / #72385。

推断（都没验证）：(a) CU 掩码检查在这台机器 / 这个镜像上没有走到"普通 stream"分支，通信仍用 CU 掩码 stream，占掉计算单元（修复前在 MI355X 上 prefill MoE 步慢约 20%，见 CONCLUSION-1211）；(b) 镜像 44d 的其它变化让 bf16 下切成 3 块不再划算。u16 prefill 实例步时间 454 ms 与 k50old 458 ms 相当，说明生产配置下没有这个问题，但不能说明 PR 单独时的情况。需要实验 E2。

**3. 融合 Q RoPE（prefill −2.7%，漂移 +3.9%）**

实测：
- 融合路径只在"这一步没有 decode token"时启用（vLLM 侧 8f663b8dbd 的条件）。旧 prefill 负载（16k 输入 / 32 输出、32 并发）几乎每一步都有正在 decode 的请求，所以这次 ABA 基本没测到融合路径。
- 同组 a1 段的形态与 a2 不同：首 token 延迟均值 1350 vs 1556 ms，TPOT 均值 184.6 vs 169.1 ms，持续时间 452.9 vs 435.8 s。同一台机器另一组卡（#72389）同一时间的 a1 / a2 只差 0.1%，所以不是整机的变化。

推断：这个负载里 prefill 分块与 decode 交织的方式在不同次启动之间会有差别，足以让总吞吐差 ±4%；去掉 decode token（输出只要 1 个）可以同时触发融合路径、减小这种波动。需要实验 E1 第二组卡。

**4. #72389（prefill −3.5%，漂移 +0.1%）**

实测：
- b 段日志里草稿模型（128 个专家、top-3）的 MoE 全部换成 a8w4 kernel（`flydsl_moe1_afp8_wfp4_*`），目标模型（384 个专家、top-6）仍是 a4w4（`flydsl_mxmoe_g1_a4w4_*`）；a1 段两者都是 a4w4。PR 按设计生效。
- 草稿 MoE 每次调用最多 4096 个 token；a8w4 各尺寸都用了调优过的 kernel（日志里没有 MoE 的"未找到调优配置"提示）。
- prefill 负载 TPOT 均值 169.4 / 178.4 / 172.3 ms（+4.4%），首 token 延迟均值基本不变。

推断：只改草稿模型的 MoE（每次最多 4096 token），而目标模型每步要过它全部几十层 MoE、每层 16k–32k token，这点精度变化很难让 prefill 步变长 4%；同一台机器同一批次里，另一组卡两次不带 PR 的 prefill 也差了 3.9%。这次 −3.5% 可能是波动，也可能有我没想到的开销。按规则做第二次 ABA（实验 E3），这次另一组卡三段都跑原样镜像作对照，直接测出整机在 b 段的变化。

**5. #72389 单测（两次都失败 4 个）**

实测：新测试 `test_aiter_moe_a4w4_dsv4_target_model_only` 先调用 `rocm_aiter_ops.fused_moe_supports_quant_dtype_a()` 判断是否跳过；这个函数在 PR 头 ad7078ca92 的基线上有，main 44d 上没有，所以带 / 不带 PR 都报 AttributeError。a4w4 的开关只看环境变量、模型类型和模型 tag，不依赖它；同文件里已有的 `test_aiter_moe_a4w4_dsv4_is_opt_in` 也没有这个检查。

处理：fork `llying/exp-72389-on-44d15cc` 上加提交 31cb515a80（只删这两行，只有 Signed-off-by，快进推送），实验 E3 先重跑单测 + ruff。只改测试，overlay 不变。PR 分支没动。

**6. #72384 单测失败、#72384 / #72381 的 decode512**

实测：
- 带 PR 段唯一的失败 `test_staged_write_token_buffers[False]` 是 main 已有的测试，PR 没改它（PR 对 test_uva.py 只加了开头 1 行和末尾 77 行）。对照段（原样镜像 + 同一份测试文件）报同一个错误：`ValueError: Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)`。所以是镜像 / main 44d 原有的问题，与 #72384 无关。对照段另外 6 个失败都是 PR 新增的测试（镜像里没有 `rocm_host_memory`），属于预期。
- v3-222 上两组卡（#72384、#72381）在同一个 b 段 decode512 都偏低（24582、24520，比各自两次不带 PR 的平均低 1.7%、2.1%）。v3-080 上两组卡（融合 Q RoPE、#72389）在同一个 a2 段 decode512 也都偏低（24210、23806，比各自 a1 低 3.6%、4.9%）。

推断：两组卡同时出现、且两个 PR 都不该影响的变化，更像整机的变化，所以不把 #72384 / #72381 的 decode512 −1.7% / −2.1% 算作 PR 的效果。实验 E3 的对照组会直接测这种整机变化有多大。#72381 结论不变：没有测到收益。

### 10.3 补充实验（12-14 18:12 排队，结果出来后补到本节）

新文件（都不改已跑过的脚本）：
- `scripts/pr_aba2.sh` = `pr_aba.sh` + 两种负载：`prefill1`（16k 输入 / 1 输出、1024 条、32 并发：每步都不带 decode token，与 1P1D 的 prefill 实例相同）；`dwave720`（1k 输入 / 1k 输出、720 条一次全发：前几步 prefill 之后，每卡约 360 个请求纯 decode，与生产 decode 实例的批大小相同）。完整通读过；登录节点用替身 docker 跑过准备阶段，四个实验配置挂载的文件数都与 spec 一致。
- `scripts/pr_aba_analyze.py` 多输出 ITL 均值和 p90（原有输出不变）。
- `overlay/diag-72394/split_ag_rs.py`：#72394 的 `split_ag_rs.py` 原样 + 日志，记录通信 stream 是普通 stream 还是 CU 掩码 stream（以及计算 stream 的 CU 掩码位数）、按 2 的幂次记录切分次数、步大小 ≥ 门槛却没切分时记录原因（各块大小、prepare/finalize 类型、experts 类型）。只加日志，不改逻辑。
- 本地合并分支（未推送，只用来生成 overlay；B − A 的改动行与单个 PR 的改动完全一致，已核对）：`mix/a-72385-72389` 7a0e667c60、`mix/dmo-72389` fcac791fb4、`mix/a-72385-72388` 1fb301a0c6、`mix/72394-72385-72388` eb3b4e11d8。

| 实验 | 机器上的位置 | A（不带） | B（带） | 额外服务参数（A、B 都加） | 负载 | 要回答的问题 |
|---|---|---|---|---|---|---|
| E1 第一组卡 `ab/dmo-recipe-44d.spec` | 队列 E1 `010-aba2-dmo-rope` | 镜像 + #72385 + #72389，FP8 combine（门槛 1024） | 镜像 + decode 重叠 + #72389，同样 FP8 combine + 2 个列块 | `--max-cudagraph-capture-size 2304 --max-num-seqs 512` | prefill1、decode、decode512、dwave720 | 生产 decode 批大小（dwave720）下重叠是否有收益；带 #72389 后 decode / decode512 是否仍变慢。注意：没有 MXFP4 dispatch（#72388），与生产仍差这一项 |
| E1 第二组卡 `ab/prrope-p-44d.spec` | 同上 | 镜像 | 融合 Q RoPE（同第一次 ABA） | `--long-prefill-token-threshold 8192`（生产 prefill 的设置） | 同上 | 不带 decode token 的 prefill 步上融合路径的效果；prefill1 的漂移是否比旧 prefill 小 |
| E2 第一组卡 `ab/diag72394-44d.spec` | 队列 E2 `010-aba2-72394diag` | 镜像 | #72394（诊断版 `split_ag_rs.py`） | 无（重复第一次 ABA 的条件） | prefill1、prefill、decode、gsm8k | 复现 −5.1%；日志给出 stream 类型、是否切分 |
| E2 第二组卡 `ab/diag72394-recipe-44d.spec` | 同上 | 镜像 + #72385 + #72388，MXFP4 dispatch + FP8 combine | A + #72394（诊断版）+ 切分开关（3 块、门槛 4096、shared experts） | `--long-prefill-token-threshold 8192` | 同上 | 生产 prefill 配置下 #72394 的效果 |
| E3 单测 | 队列 E3 `010-unit-72389-b` | — | fork 31cb515a80 | — | test_aiter_moe_a4w4_dsv4_target_model_only + ruff | 修正后的测试能否通过 |
| E3 第一组卡 `ab/pr72389-44d.spec` | 队列 E3 `020-aba2-72389-aaa` | 镜像 | #72389（同第一次 ABA） | 无 | prefill1、prefill、decode、decode512 | prefill −3.5% 能否复现 |
| E3 第二组卡 `ab/aaa-44d.spec` | 同上 | 镜像 | 镜像（对照，三段完全相同） | 无 | 同上 | 整机在 b 段的变化有多大 |

判读方法（事先定好）：
- E1 第一组卡：看 dwave720 的总吞吐和 ITL 中位数。纯 decode 步的 ITL 中位数下降才说明重叠在生产批大小下有收益。decode / decode512 若仍变慢，就说明小批量和混合步上的代价与 #72389 无关。
- E1 第二组卡：prefill1 的 B 比 A 变化超过两次 A 之差，才算测到效果。
- E2：先看诊断日志。若通信用的是 CU 掩码 stream，问题在 CU 掩码检查，接着查检查条件；若是普通 stream 且确实切分了，就是切分本身在这个镜像、bf16 下不划算，再看第二组卡在生产配置下是否转正；若根本没切分，看日志里记录的原因。
- E3：#72389 的变化减去对照组的变化，在两次 A 之差以内就判为没有影响。
- 每台机器约 100–110 分钟（每段起服务约 11 分钟 + 负载 16–19 分钟）。三台机器并行跑，突发队列（可被抢占）；被抢占就检查队列条目后重新排队。

执行：E2 = v3-200 作业 421385（18:25–19:54）；E1 = v3-186 作业 421388（第一次分到的 v3-245 有调度器外的负载，被节点检查拒绝后自动重提；18:46 起）；E3 = v3-217 作业 421389（同样从 v3-245 重提）。

### 10.4 E2 结果：#72394（v3-200，`logs/prab/cr-E2-010-aba2-72394diag-1214T1825`）

实测（总吞吐，括号里是两次不带 PR 之差；请求全部完成，服务日志无 Traceback）：

| | prefill1（纯 prefill） | prefill | decode | gsm8k（不带 / 带 / 不带） |
|---|---|---|---|---|
| 第一组卡：#72394 单独（A = 镜像） | **+19.9%**（−0.5%）：耗时 160.2 / 133.9 / 161.1 s | +21.0%（−2.9%） | −1.2%（−2.0%） | 0.962 / 0.963 / 0.958 |
| 第二组卡：生产 prefill 配置（A = 镜像 + #72385 + #72388，MXFP4 dispatch + FP8 combine，长 prefill 门槛 8192） | **+9.4%**（+2.0%）：耗时 122.1 / 110.5 / 119.7 s | −6.2%（−2.9%）：耗时 275.1 / 297.6 / 283.2 s | −1.5%（−1.5%） | 0.958 / 0.961 / 0.963 |

- 诊断日志：两组卡、两个 DP rank 的通信都用**普通 stream**（"compute stream CU mask 256 bits of 256 CUs -> plain torch stream"），10.2 第 2 条的假设 (a) 排除。层确实在切分（3 块），步大小从 [2048, 2048] 到 [32768, 32768] 都有；没有"达到门槛却没切分"的记录。生产配置那组有两个 rank 很不均衡的切分步，例如 [45, 8234]、[16411, 8219]。
- **E2 的 prefill 负载不是第一次 ABA 的复现**：它排在 prefill1 之后，前缀缓存命中 26% 的输入 token（第一次 ABA 排第一，命中 0.3%）。原因是所有负载用同一个随机种子，prefill 的提示与 prefill1 的相同。decode 的命中也从 40% 升到 65%。同一次 ABA 的三段条件相同，段间比较仍然有效，但不能和第一次 ABA 的数字直接比。prefill1 排第一，命中 0–0.3%，是干净的。E1、E3 也是 prefill1 排第一，同样受影响的是它们后面的负载（E3 的 prefill 有同样的 26% 命中）。这是我设计实验时没有想到的。
- 带 decode 的 prefill 负载里，两组卡的 b 段耗时几乎一样（299.3 s、297.6 s）：bf16 + 切分与 FP4/FP8 + 切分相当，都比 FP4/FP8 不切分（275–283 s）慢。

推断（未验证）：
- 纯 prefill 步上，切分在单独时（bf16 通信）有约 20% 的收益，与 AUS 一致；在生产配置上仍有约 9%（通信量小了，能藏的时间也少了）。1P1D 的 prefill 实例每步都不带 decode，对应的是 prefill1。
- 步里带 decode、两个 rank 的 token 数不均衡时，切分可能不划算：小的一边也被切成 3 块，多出的 launch 和同步大于重叠收益。现在只有个别日志样本，没有直接证据。
- 第一次 ABA 的 −5.1%（干净的 prefill 负载、v3-080）仍然解释不了：E2 在同一 PR、同样的 bf16 条件下，纯 prefill 和带缓存命中的 prefill 都是 +20% 左右。

### 10.5 E4：严格复现第一次 ABA 的 prefill（12-14 19:58 排队）

- 新脚本 `scripts/pr_aba3.sh` = `pr_aba2.sh`，只把新负载的随机种子分开（prefill1 用 101、dwave720 用 102；老负载仍用 1）。老负载按第一次 ABA 的顺序放在最前面，就是严格复现。
- 队列 E4 `010-aba3-72394diag-72389`，负载 prefill、decode、decode512、prefill1：
  - 第一组卡：#72394 诊断版（`ab/diag72394-44d.spec`，与 E2 第一组卡相同）。
  - 第二组卡：#72389（`ab/pr72389-44d.spec`）。E3 的 prefill 排在 prefill1 之后，复现不了第一次 ABA 的 −3.5%。E3 照常跑完，它的 prefill1 和对照组仍然有用。
- 判读：
  - #72394：prefill 又是 −5% 左右、prefill1 是 +20%，说明带 decode 的步上切分不划算（看诊断日志里的步大小）；prefill 也是 +20%，说明第一次 ABA 的 −5.1% 只出现在 v3-080 上或者是偶然。v3-080 现在被别人整机占用，回不到原机器。
  - #72389：prefill 的变化超过两次不带 PR 之差，才算复现。
- 执行：v3-200 作业 421770（20:00 开始）。

### 10.6 E1 结果：decode 重叠、融合 Q RoPE（v3-186，`logs/prab/cr-E1-010-aba2-dmo-rope-1214T1846`，18:47–19:57）

实测（总吞吐，括号里是两次不带 PR 之差；请求全部完成，服务日志无 Traceback）。prefill1 排第一，没有缓存命中；decode、decode512、dwave720 排在后面，有跨负载的缓存命中，但三段条件相同。

| | prefill1 | decode（每卡 32 并发） | decode512（每卡 256 并发，持续有新请求） | dwave720（720 条一次发完，每卡约 360 个请求同时 decode） |
|---|---|---|---|---|
| 第一组卡：decode 重叠（A/B 都带 #72385 + #72389、FP8 combine，cudagraph 到 2304、max-num-seqs 512） | +4.6%（+0.6%） | −3.8%（+0.7%）；ITL 中位数 26.4 / 27.0 / 26.4 ms | −4.3%（+0.4%）；ITL 中位数 62.7 / 61.8 / 63.9，均值 75.2 / 78.6 / 74.9（+4.8%），p90 109.5 / 121.1 / 108.0（+11.3%） | **+2.3%**（−0.2%）；耗时 48.1 / 47.1 / 48.2 s；ITL 中位数 75.3 / 74.0 / 74.6 ms（−1.2%），p90 −3.9% |
| 第二组卡：融合 Q RoPE（长 prefill 门槛 8192） | **+2.5%**（+0.9%）；耗时 163.1 / 158.3 / 161.6 s | −0.3%（+0.3%） | 0.0%（+0.5%） | +2.2%（−4.2%，a2 段偏低） |

- 只有 decode 重叠的 b 段日志有"GEMM2 分 2 个列块、每块算完立即 FP8 combine"；只有融合 Q RoPE 的 b 段日志有"在不少于 2048 token、不带 decode token 的步上，Q 的旋转和 fp8 转换放进 aiter sparse MLA"。两个开关都只在 b 段生效。
- dwave720 的并发：客户端实测最大并发 720，持续 48 s；按 ITL 中位数 75 ms 算每个请求约 520 步，与 360 个请求同时 decode 一致。KV cache 每卡 1183 万 token，不是瓶颈。cudagraph 到 2304 时 dwave720 的 ITL 中位数是 75 ms，没有它（第二组卡，默认 1024，这一步约 1080 token 超出）是 99–102 ms。
- decode 重叠在 decode、decode512 上的变化与第一次 ABA 一致（−1.7% / −4.7% → 这次 −3.8% / −4.3%）。所以带上 #72389 不改变结论。

推断（未验证）：
- decode 重叠：在生产 decode 的批大小下有约 2% 的收益（dwave720 耗时少 2.1%，其中约 0.3 s 来自开头的 prefill，纯 decode 部分约 1.6%）。在小批量（每卡 32 个）和带 prefill 的混合步上是净损失。PR 若要上游，需要一个按批大小的门槛：小批量不走列块路径。列块重排是永久的，门槛以下的代价来自列块布局本身，只关 combine 不够（review 里已指出）。生产 decode 还有 MXFP4 dispatch（#72388），这次没测。
- 融合 Q RoPE：在不带 decode 的 prefill 步上 +2.5%，约为漂移的 3 倍，效果是真的，但不大。1P1D 的 prefill 实例正是这种步。aiter 侧还有维护者要求的修改未推（★33）。

### 10.7 E3、E4 结果：#72389、#72394 复现

**E3（v3-217 作业 421389，GPU 1,2 / 3,4，`logs/prab/cr-E3-*`）**，实测：
- #72389 单测（fork 31cb515a80）：带 PR 4 个全过；原样镜像上恰好是两个草稿模型的用例（`dspark_head`、`eagle_head`）失败，这正是 PR 要改的行为；ruff check / format 通过。
- ABA（prefill 排在 prefill1 之后，有缓存命中）：

| | prefill1 | prefill | decode | decode512 |
|---|---|---|---|---|
| #72389 | −0.1%（+0.3%） | −0.5%（+3.7%） | +0.3%（−0.4%） | −0.6%（+0.8%） |
| 对照组：三段都是原样镜像 | −0.1%（−1.1%） | −0.3%（−0.9%） | +0.2%（+0.1%） | +0.4%（+0.2%） |

**E4（v3-200 作业 421770，GPU 4,5 / 6,7，`logs/prab/cr-E4-010-aba3-72394diag-72389-1214T2008`，20:00–21:43）**：prefill / decode / decode512 与第一次 ABA 完全相同（排在最前、种子相同），最后跑 prefill1（种子 101）。实测（请求全部完成，无 Traceback）：

| | prefill | decode | decode512 | prefill1（最后跑） |
|---|---|---|---|---|
| #72394 诊断版 | **+16.1%**（−0.3%）；不带 PR 76,176 / 75,948 tok/s，与第一次 ABA 的约 76.5k 相同 | −1.8%（−3.0%） | +1.6%（−2.1%） | **−0.3%**（+0.5%） |
| #72389 | −0.9%（−3.4%） | +1.0%（−2.5%） | +1.4%（−4.1%） | +0.3%（−0.5%） |

- #72389：E3、E4 都没有测到影响，第一次 ABA 的 prefill −3.5% 没有复现。结论：对吞吐没有可测的影响；精度（gsm8k、接受长度）也没有变化。
- #72394：严格复现的 prefill 负载 +16.1%，第一次 ABA（v3-080）的 −5.1% 在另一台机器上没有复现。第一次 ABA 时这组卡是 v3-080 的 GPU 3,4（作业分到 GPU 3–6），跨了两个 CPU 插槽；E2、E4 是 GPU 4,5，同一插槽。各机器节点自检的卡间带宽都一样（allgather 约 54 GB/s），两次 b 段服务日志的警告也完全相同。原因没有查到，v3-080 现在被别人整机占用。
- **新的反常**：E4 最后跑的 prefill1，#72394 是 −0.3%；而 E2 在同一台机器、同一对卡（v3-200 GPU 4,5）上把 prefill1 放在第一个跑，是 +19.9%。服务端指标里每个请求在引擎内的 prefill 时间：E2 是 1362 / 1041 / 1248 ms（带 PR 比两次不带 PR 的平均少 20%），E4 是 1594 / 1480 / 1594 ms（少 7%）；排队时间两次都在 3.0–3.7 s。也就是变化发生在引擎内部。不带 PR 的 prefill1 也从 104.7k 降到 101.5k tok/s（−3%）。

推断（未验证）：服务跑过 decode 类负载之后，切分的收益大部分消失。一个可能的机制：PyTorch 显存分配器的缓存变得零碎，切分每块分配缓冲区时触发"释放缓存后重试"，这一步会同步整个设备，重叠就没了。现在没有直接证据。生产的 prefill 实例只做 prefill，不一定受影响；但上游用户的普通（不分离）部署会受影响。需要实验 E5。

### 10.8 E5：#72394 的收益是否取决于服务之前跑过什么（12-14 21:47 排队）

- 新脚本 `scripts/pr_aba4.sh` = `pr_aba3.sh` + prefill1b / prefill1c（与 prefill1 同形状，种子 103 / 104）。
- 诊断 v2 `overlay/diag-72394-v2/split_ag_rs.py` = v1 + 每 2048 次切分记一次，附 PyTorch 显存分配器的计数（重试次数、向设备申请 / 释放的次数、保留和已用显存）。只加日志。
- 队列 E5 `010-aba4-72394-order`，负载 prefill1 → prefill1b → decode512 → prefill1c：第一组卡 #72394 单独（`ab/diag72394-v2-44d.spec`），第二组卡生产 prefill 配置（`ab/diag72394-recipe-v2-44d.spec`）。约 75 分钟。
- 执行：v3-200 作业 422233（21:47 开始）。
- 判读：
  - prefill1、prefill1b 都约 +20%，prefill1c 约 0：跑过 decode512 之后收益消失。再看 b 段日志里 prefill1c 期间分配器重试次数是否增长：增长说明是分配器同步，不增长就另找原因。
  - prefill1b 已经约 0：收益在第一个负载之后就消失，与 decode 无关。
  - 三个都约 +20%：E4 的 −0.3% 解释不了，按偶然处理。

### 10.9 E5 结果：跑过 decode 之后 #72394 的收益消失（v3-200 作业 422233，GPU 4,5 / 6,7，21:55–23:16）

目录 `logs/prab/cr-E5-010-aba4-72394-order-1214T2155`。实测：请求全部完成，6 个服务日志都没有 Traceback。表中是带 PR 对比两次不带 PR 的平均，括号里是第二次不带 PR 对比第一次（漂移）：

| | prefill1（第 1 个） | prefill1b（紧接着） | decode512 | prefill1c（decode512 之后） |
|---|---|---|---|---|
| #72394 单独 | **+22.8%**（−3.4%） | **+23.7%**（−3.3%） | −1.9%（+0.8%） | **−0.9%**（0.0%） |
| #72394 在生产 prefill 配置里（带 #72385、#72388，FP4 dispatch + FP8 combine，long-prefill 8192） | +6.8%（−0.1%） | **−9.1%**（+0.1%） | −3.4%（+0.5%） | −4.9%（+0.4%） |

- 不带 PR 时，四个 prefill 负载之间只差 1–3%：单独组 100.6k–104.8k tok/s，生产配置组 136.6k–141.8k tok/s。前缀缓存命中不到 1%。
- 单独组：收益在 decode512 之后消失，和 E4 一致（E4 是 −0.3%）。E2 里 prefill 排在 prefill1 后面仍有 +21%，也一致：只跑纯 prefill 的负载，收益不会消失。
- 生产配置组：第一个负载之后收益就没了，第二个已经是 −9%。E2 里同一组的第二个负载（prefill）也是 −6.2%。
- 诊断日志（b 段，每 2048 次切分记一次）：
  - 分配器重试次数一直是 0；第一个负载开始后，向设备申请显存的次数只从 2483 涨到 2489，保留显存一直约 172 GiB。**10.7 里"分配器重试导致整卡同步"的猜测被排除。**
  - 切分一直在发生：每步两张卡各 32768 token，分 3 块。prefill1 期间每 2048 次切分用时约 53 s，prefill1c 期间约 66 s，每步慢了约 25%，正好等于吞吐的差别。
  - decode512 期间也有切分，这时两张卡的 token 数不相等（例如 3822 和 771）。
  - aiter MoE 内核全部在启动预热时选定，跑负载期间没有新的选择，**排除了"换了内核"**。
- 推断（未验证）：变慢的是切分路径本身（不带 PR 的同一负载没变），最可能是通信和专家计算不再重叠。候选机制：两条流被排进同一个硬件队列；或 PyTorch 的流池（每张卡 32 条，按顺序轮流分配）被取满一圈后，别的组件拿到了和切分通信流相同的流。光靠现有日志分不清，需要看 GPU 时间线（E6）。

### 10.10 E6：用 profiler 看切分步在 decode 前后的 GPU 时间线（12-14 23:15 开始）

- 新脚本 `scripts/pr_aba5.sh` = `pr_aba4.sh` + 两个选项：只跑指定阶段（`ABA_PHASES`）；`ABA_PROFILE=1` 时两台服务都开 torch profiler（CPU + GPU，不记调用栈，trace 存在 `p{1,2}/b/trace/`）。
- 开 profiler 的代价：
  - 要抓到 GPU 内核，必须去掉 `ROCPROFILER_REGISTER_ENABLED=0`（AUS LOG R13）。
  - 去掉后，HIP 默认的图执行器可能死锁，所以同时加 `DEBUG_HIP_GRAPH_CLASSIC_PATH=1`，换成经典执行器（AUS 12-01）。
  - rocprofiler 注册后会拦截每个硬件队列，队列的实现变了。所以先要用本轮自己的吞吐数字确认现象还在。
- 队列 E6 `010-aba5-72394-profile`，只跑 b 段：GPU g0,g1 是 #72394 单独（诊断 v2），GPU g2,g3 是原样镜像（`ab/aaa-44d.spec`）。负载依次为：
  1. prefill1（测吞吐）
  2. prefill1p（512 条请求，客户端启动后 45 s 两台服务各抓 3 个引擎步）
  3. decode512
  4. prefill1c（测吞吐）
  5. prefill1cp（抓法同 prefill1p）
- 分析脚本 `scripts/trace_split.py` 只看满步（32768 token），给出：步长、每条流的忙碌时间、主流空闲时间、RCCL 内核耗时及其被主流计算覆盖的比例、耗时最多的内核。
- 执行：v3-200 作业 422522，GPU 4–7（与 E2、E4、E5 相同）。第一次提交（422507）在排队时取消了：提交它的 shell 里还留着空跑用的替身函数（docker / curl / sleep），会被 `--export=ALL` 带进作业。
- 判读：
  - 如果现象还在（#72394 的 prefill1 明显快于 prefill1c），就比较 prefill1p 和 prefill1cp 的 trace。RCCL 被覆盖的比例下降，说明通信和计算不再重叠，再找是什么把两条流串在了一起；覆盖比例不变而某些内核变慢，说明是资源争用。
  - 如果现象消失（两次都快或都慢），说明它和硬件队列的实现有关，因为开 rocprofiler 改变的正是这一点。下一步改做不开 profiler 的干预实验。

### 10.11 E6 前半段结果：开着 rocprofiler，切分从一开始就完全不重叠（23:34–23:41，`logs/prab/cr-E6-010-aba5-72394-profile-1214T2324`）

实测：
- 吞吐：#72394 的 prefill1 只有 98,991 tok/s，同时跑的原样镜像是 101,794 tok/s。正常环境下（E5）带 PR 是 125.7k，不带 PR 约 104k。也就是开着 rocprofiler，第一个负载就已经没有收益。
- trace（prefill1p，DP0，`scripts/trace_split.py`）：
  - 带 PR：通信内核所在的 stream 4 上有 360 个 RCCL 内核，共 784 ms，**其中 0.0% 的时间有主流内核在同时运行**。主流忙 1,176 ms，在 1,977 ms 步时间里空等 40.5%。两条流的内核严格交替执行。
  - （12-15 01:10 更正、补充）ROCm 的 torch trace 里 `stream` 字段是硬件队列的编号，不是 HIP 流：计算内核在队列 1，RCCL 在队列 4，队列不同却仍严格交替。同一服务的 DP1 在 prefill1p 里有 45.5% 的 RCCL 时间被计算覆盖，decode512 之后的 prefill1cp 降到 0.0%；DP0 两次都是 0.0%。E6 后半段的吞吐：带 PR 的 prefill1c 101,293 tok/s，原样镜像 102,593 tok/s。
  - 原样镜像：RCCL 在主流上，主流空等只有 2.7%。
- 服务日志里有 `[queue-intercept] ... InterceptQueue` 警告，说明 rocprofiler 拦截了硬件队列。

推断：
- 两条流之间的重叠依赖硬件队列的安排，rocprofiler 拦截队列后两条流被串行化。
- 正常环境里"跑过 decode 之后收益消失"，表现也一样：带 PR 的速度恰好退回到不带 PR 的水平。很可能也是两条流被串行化了，但原因未必相同。profiler 环境里从一开始就是串行的，没法用它观察这个变化，所以改做不开 profiler 的干预实验（10.12）。E6 后半段照常跑完。

### 10.12 E7–E9：不开 profiler 的干预实验（12-14 23:43 排队）

- 诊断 v3 `overlay/diag-72394-v3/split_ag_rs.py` = v2 + 以下内容：
  - 每 2048 次切分的日志里加上计算流、通信流的句柄和线程名。如果 decode 之后计算流变成了通信流那一条，日志会标出 `SAME STREAM`。
  - 两张卡 token 数不相等的切分单独计数，记录前 4 次和之后每 1024 次。
  - 两个开关，默认关闭（关闭时与 PR 只差日志）：
    - `LYL_DIAG_SPLIT_EQUAL_ONLY=1`：两张卡 token 数不相等的步不切分。
    - `LYL_DIAG_COMM_STREAM=pool|high|new`：通信流从 PyTorch 普通流池取（PR 的做法）、从高优先级流池取，或用 `hipStreamCreateWithFlags` 新建一条不属于流池的流。
- 三个作业都用 `pr_aba5.sh`，只跑 b 段，不开 profiler。不带 PR 时这几个 prefill 负载之间只差 1–3%，要分辨的是 +20% 和 0，所以不再跑 A 段。

| 作业 | GPU g0,g1 | GPU g2,g3 | 负载 |
|---|---|---|---|
| E7 | #72394 + 不等不切分 | #72394 + 切分门槛 6 token（几乎所有非 CUDA 图步都切分，通信全在通信流上） | prefill1 → decode512 → prefill1c |
| E8 | #72394 + 通信流用流池外新建的流 | #72394 + v3，开关全关（对照，看流句柄） | 同上 |
| E9 | #72394 + 通信流用高优先级流池 | 生产 prefill 配置 + v3（看它第一个负载里有没有不等切分） | prefill1 → prefill1b → decode512 → prefill1c |

- 判读：
  - E7 只有"不等不切分"那组在 prefill1c 保住收益：触发条件是两张卡 token 数不等的切分步。只有"门槛 6"那组保住：触发条件是同一个通信器先后在两条流上用。两组都没保住：是 decode512 里别的东西。
  - E8 对照组：日志出现 `SAME STREAM`，或计算流句柄在 decode512 后变了，就说明是流池轮转造成的。新建流那组保住收益，说明换掉流池里的流就能避开。
  - E9：高优先级流保住收益，说明是硬件队列的分配问题。生产配置组的第一个负载里如果有不等切分，和 E7 的结论对照。

### 10.13 E7 结果与 HIP 运行时的队列分配（v3-217 作业 422633，GPU 1,2 / 3,4，00:33–00:57；分析 01:10）

目录 `logs/prab/cr-E7-010-aba5-72394-trigger-1215T0033`，请求全部完成，服务日志没有 Traceback。

| | prefill1 | decode512 | prefill1c（decode512 之后） |
|---|---|---|---|
| GPU 1,2：#72394 + 不等不切分 | **100,406**（从第一个负载起就没有收益） | 24,086 | 101,909 |
| GPU 3,4：#72394 + 切分门槛 6 token | **126,066** | 19,179 | **99,164**（收益消失） |

（tok/s；E5 不带 PR 约 100.6k–104.8k，带 PR 的快状态约 125.7k。）

实测：
- "不等不切分"那组在 prefill1 期间（00:44:43–00:47:19）一次两卡 token 数不等的步都没有，第一次出现在 00:47:39（decode512 里）。所以它在 prefill1 里走的代码和原样 PR 完全相同，却只有 100.4k；每 2048 次切分用 67 s（E5 快状态 53 s、慢状态 66 s）。**慢状态可以在服务跑第一个负载之前就存在，不一定要先跑 decode。**
- "门槛 6"那组在 prefill1 一开始就有不切分的步（两卡 1 和 128 token，通信在主流上），之后仍是 126.1k。"同一个通信器先后在两条流上用"不是触发条件。
- 门槛 6 让 decode512 慢 20%（19.2k 对 24.1k）：decode 里 700–3800 token 的步也被切分了。
- 计算流、通信流的句柄在 decode512 前后都没变，没有出现 `SAME STREAM`。**PyTorch 流池轮转被排除。**
- KFD 队列采样（`scripts/kfd_queues.sh`，每 15 s，`…-kfdq.txt`）：每个进程在自己的 GPU 上一直是 5 个计算队列，SDMA 队列从 1 个变成 2 个，没有其他进程。**"队列超过硬件槽位、被硬件调度器分时"被排除。**

HIP 运行时（镜像里的 HIP 7.16.26385，TheRock 构建）：
- 探测（`scripts/hip_queue_probe.py`，v3-200 GPU 7，01:02，E8 的服务启动前；日志 `logs/probe/hip_queue_probe-v3-200-1215T0102.log`，资料包里是 `crusoe-w-up/logs/probe/…log.txt`）。运行中用 `hipExtSetLoggingParams` / `hipExtEnableLogging` 打开运行时日志，实测：
  - 动态队列模式 1（日志 `Selected queue (mode=1)`），每个优先级最多 4 个硬件队列。
  - 优先级 -1 的流被算在普通优先级下（`with high priority: 0`），和普通流共用那 4 个队列：**这个运行时默认忽略流优先级**。
  - 4 个普通队列的编号是 2、4、6、8，运行时按"编号除以 4 的余数"算管线，所以只用到管线 0 和 2，每条管线两个队列。
    - （12-15 02:13 更正）这一条只对探针成立。探针容器开着 rocprofiler 的队列拦截（见 10.15）；正式运行（E9–E11，设了 `ROCPROFILER_REGISTER_ENABLED=0`）里 4 个普通队列的编号是 1–4，4 条管线都用到，专用队列从 5 开始。10.17 的分析用的是正式运行的编号。
  - `hipExtStreamCreateWithCUMask`（全部 CU）新建一个独立队列（编号 10），不进共用池。
  - 第 5 条以后的流开始共用队列；空闲的流会交还队列（`releaseQueue`），下次提交时重新挑。
- CLR 源码（`ROCm/rocm-systems` develop 分支 `rocdevice.cpp`、`rocvirtual.cpp`、`flags.hpp`，与镜像版本未逐行核对）：
  - 默认 `GPU_MAX_HW_QUEUES=4`、`DEBUG_HIP_DYNAMIC_QUEUES=1`、`DEBUG_HIP_IGNORE_STREAM_PRIORITY=true`。
  - 只要普通优先级的流多于 4 条，流在空闲时（异步信号回调里）交还队列；下次提交时重新领取：先挑没人用的队列，没有就按"积压包数×16 + 使用者数"挑最小的，再平手挑管线号小的。CUDA 图用的队列固定不交还。
- 外部资料：PyTorch PR [#188316](https://github.com/pytorch/pytorch/pull/188316)（已关闭，未合入）描述了同一问题：ROCm 上每个优先级最多 4 个硬件队列，多出来的流共用队列，分配每个进程不同，本该重叠的流会被悄悄串行。CLR PR [#17585](https://github.com/ROCm/rocm-systems/pull/17585)（草稿）指出，同一管线上的两个队列之间也会互相拖慢。

推断（未验证）：
- #72394 的通信流和计算流能不能分到不同的队列（或不同管线），取决于运行时当时的队列状态，每个进程、每个 rank 都可能不同。decode512 第一次执行 CUDA 图，可能改变这个状态。这能同时解释三件事：E6 里同一服务的 DP0 一直串行、DP1 先重叠后串行；E7 里一组从一开始就慢、另一组 decode 之后才慢；E4、E5 里 decode 之后收益消失。
- 原来 E8、E9 的干预（新建流、高优先级流）都还在同一个 4 队列池里，按上面的机制预计不会改变结果。E9 的高优先级流在默认设置下等于没改，所以在它开始之前换掉了（10.14）。E8 01:05 已开始，照原计划跑完，可以检验这个推断：新建流那组如果在 decode 之后仍保住收益，说明上面的机制不完整。

### 10.14 E8–E11：用运行时设置和队列快照验证（01:07 排队）

- 诊断 v4 `overlay/diag-72394-v4/split_ag_rs.py` = v3 + 两项：
  - `LYL_DIAG_COMM_STREAM=cumask`：通信流用 `hipExtStreamCreateWithCUMask`（全部 CU）创建，独占一个硬件队列。这是 PR 自己在计算流只用部分 CU 时走的分支。12-11、12-12 在另一个集群上，这种通信流让切分慢了约 20%（CONCLUSION-1211）。
  - `LYL_DIAG_QSNAP_EVERY=2048`（队列快照）：每 2048 次切分，在提交某一层切分的那段时间里打开运行时日志（第 5 级：每个派发包的队列编号和管线、内核名、队列的领取和交还），提交完就关，不做 GPU 同步。两个 rank 错开 1024 次，避免日志交错。解析脚本 `scripts/qsnap_analyze.py`：按进程号把日志归到 rank，逐个快照列出每个队列上 RCCL 内核和其他内核的个数。RCCL 和计算在同一队列标 `SAME QUEUE`；不同队列但管线相同标 `PIPE-MATE`。
- 全部 `pr_aba5.sh`，只跑 b 段，不开 profiler，负载 prefill1 → decode512 → prefill1c（E11 多一个 prefill1b），都带 KFD 队列采样。

| 作业 | GPU g0,g1 | GPU g2,g3 |
|---|---|---|
| E8（v3-200 作业 422807，01:05 开始，原计划） | 通信流用流池外新建的流（v3） | 原样 PR + v3（对照） |
| E9（作业 422808，排队中；01:07 换掉原条目） | v4 + 高优先级通信流 + `DEBUG_HIP_IGNORE_STREAM_PRIORITY=0`（让优先级真正生效） | 原样 PR + v4 队列快照 |
| E10（第一次 v3-217 作业 422908 启动失败；01:15 重提作业 422930，条目 `020-aba5-72394-hwq16-cumask-rerun.sh`） | v4 + `GPU_MAX_HW_QUEUES=16` | v4 + 通信流独占队列（cumask） |
| E11（作业 422909，排队中） | v4 + `DEBUG_HIP_DYNAMIC_QUEUES=0`（流一直用创建时拿到的队列） | 生产 prefill 配置 + v4 队列快照 |

- 判读：
  - 队列快照：慢状态里 RCCL 和计算内核在同一队列（或同一管线），快状态里分开，就证实了上面的机制。慢状态里两者也分开，说明是别的原因。
  - 干预：某个设置让 prefill1 和 prefill1c 都在约 125k，就说明它能避开问题，这是给 PR 写说明或改代码的依据。只在一次运行里保住，还不能说明问题已经解决：这个问题本来就因进程而异，需要再跑一次。
- 事故记录：01:09:14 我用"临时文件 + mv"改了 v4 文件头里的时间注释，当时 E10 已在运行。NFS 上被替换的文件，对已经挂载它的容器会变成 "Stale file handle"：E10 第一组的容器（01:07:53 启动）现在读不到这个文件。（01:15 更正）当时推断"模块已在内存里"是错的：这个模块要到第一次前向（01:14:05，显存预估阶段）才导入，第一组两个 rank 报 `ModuleNotFoundError: No module named 'vllm.model_executor.layers.fused_moe.split_ag_rs'`，`pr_aba5.sh` 随即把第二组（01:09:23 启动，挂到的是新文件 md5 8638…）也停了，条目 rc=1、用时 6 分钟，作业 422908 结束（日志 `logs/prab/cr-E10-010-aba5-72394-hwq16-cumask-1215T0107/`）。01:15 原样重新排队（新条目只改了文件头说明，正文与原条目逐字相同），作业 422930。以后不替换正被挂载的覆盖文件，要改就新建版本目录；v4 文件从 01:09 起不再改动。

### 10.15 E8、E11 结果：RCCL 和专家计算在同一个硬件队列时 #72394 没有收益；关掉动态队列后 decode 之后仍有收益（分析 01:43）

**E8**（v3-200 作业 422807，GPU 4,5 / 6,7，01:05–01:28，`logs/prab/cr-E8-010-aba5-72394-stream-1215T0105`），实测（总吞吐 tok/s，只跑 b 段；请求全部完成，两组服务日志都没有 Traceback）：

| | prefill1 | decode512 | prefill1c（decode512 之后） |
|---|---|---|---|
| GPU 4,5：通信流用流池外新建的流（v3，`LYL_DIAG_COMM_STREAM=new`） | 127,015 | 23,828 | 101,132 |
| GPU 6,7：原样 PR + v3（对照） | 129,247 | 23,590 | 101,165 |

- 两组在 decode512 之后都失去收益，新建的流没有用。日志确认两组的通信流种类分别是 new / pool。
- KFD 采样（`logs/prab/cr-E8-…-kfdq.txt`）：4 个服务进程全程各 5 个计算队列，新建的流没有多占硬件队列。

**E11**（v3-217 作业 422909，GPU 1,2 / 3,4，01:14–01:40，`logs/prab/cr-E11-010-aba5-72394-static-recipe-1215T0114`），实测（请求全部完成，两组都没有 Traceback）：

| | prefill1 | prefill1b | decode512 | prefill1c（decode512 之后） |
|---|---|---|---|---|
| GPU 1,2：#72394 单独 + `DEBUG_HIP_DYNAMIC_QUEUES=0`（流一直用创建时拿到的硬件队列） | 129,684 | 130,847 | 23,863 | **131,790** |
| GPU 3,4：#72394 在生产 prefill 配置里（默认动态队列） | 128,162 | 131,480 | 24,900 | 132,622 |

队列快照（`python3 scripts/qsnap_analyze.py …/p{1,2}/b/server.log`；每 2048 次切分记录一层的提交，两个 rank 轮流）：
- GPU 1,2：20 个快照，从 prefill1 到 prefill1c 全部是"分开"：专家计算等内核都在队列 2（管线 2），RCCL 都在队列 4（管线 0），两个 rank 一样，全程不变。
- GPU 3,4：19 个快照全部是"同一队列"：DP1 的 RCCL 和其他内核都在队列 1，DP0 都在队列 2（每层 6 个 RCCL 内核、约 30 个其他内核）。
- GPU 3,4 的 DP0 在 decode512 期间（01:34:12）有一次重新选队列，运行时日志写 `Selected queue (mode=1): … refCount: 63, depth: 0, metric: 63, pipe: 2`：选中的队列当时被 63 条流引用。按 CLR 的选法取度量最小的队列，所以另外 3 个队列的度量都不小于 63。
- 快照里每个包都带"已提交、GPU 还没读到的包数"：计算队列约 1,900–3,500 个，RCCL 队列约 360–630 个，CPU 远远跑在 GPU 前面。快照看到的是提交到哪个队列，不是执行时刻。
- KFD 采样：4 个进程全程各 5 个计算队列，和动态队列时一样。

和别的机器比（只作参考，不是同机对比）：E5 在 v3-200 上，生产配置不带 #72394 的 prefill1 是 139.5k / 139.3k，带 #72394、处在快状态时是 148.9k。E11 GPU 3,4 全程 128k–133k，低于不带 PR 的水平。同机的基线由 E12 测。

探测日志（`logs/probe/hip_queue_probe-v3-200-1215T0102.log`）补充两点：
- 实测：torch 的高优先级流（priority −1）拿到的是普通优先级的硬件队列（队列 4），运行时报告的高优先级硬件队列数一直是 0。也就是默认设置下流的优先级在这个运行时上不起作用。#72381（辅助流设高优先级）在这个镜像上等于没改，和 10.1 里"没有测到收益"一致。
- 探测容器没有设 `ROCPROFILER_REGISTER_ENABLED=0`，rocprofiler 拦截了硬件队列，日志明确说 CU 掩码和优先级没有保留。所以探测里 CU 掩码流那一步不代表正式运行（正式运行都设了这个变量）。上面高优先级那一条是 CLR 自己在选队列时的计数，在拦截层之上，不受影响。

推断（未验证）：
- #72394 有没有收益，取决于 RCCL 内核和专家计算是不是提交到同一个硬件队列：同一队列里的内核按顺序执行，就没有重叠。E11 是第一次直接看到两者对应：分开的那组快、同一队列的那组慢。同一进程里先分开、后合到一个队列，这一面要看 E9 GPU g2,g3（原样 PR + 队列快照）。
- refCount 63 说明 4 个硬件队列上挂了很多条流（可能来自 CUDA 图和 torch 流池）。通信流空闲后重新选队列时，选到哪个基本取决于当时的计数，可能正好选中计算流所在的队列。生产配置多了 FP8 combine 等组件，流更多，可能因此一开始就撞上。
- `DEBUG_HIP_DYNAMIC_QUEUES=0` 是调试变量，不适合写进 PR。静态模式下流按创建顺序分配队列，同样有可能撞上；E11 里没撞上，可能因为启动顺序固定，也可能是碰巧。PR 里需要代码层面的办法让通信流独占一个队列：E10 GPU g2,g3（CU 掩码流，运行时给它单独建队列）和 E9 GPU g0,g1（高优先级 + 让优先级生效）测的就是两个候选。
- 静态模式也可能改变不带 PR 的性能（其他流的队列也固定了），所以 E11 GPU 1,2 的 130k 里有多少来自这个设置本身，要看 E12。

### 10.16 E12、E13：静态队列下的同机对比（01:41 排队，01:45 改排法）

全部 `pr_aba5.sh`，只跑 b 段，负载 prefill1 → prefill1b → decode512 → prefill1c（与 E11 相同），两组卡都设 `DEBUG_HIP_DYNAMIC_QUEUES=0`，都带 KFD 采样。新 spec 在登录节点用替身 docker 空跑过（资料包 `crusoe-w-up/dry/`：pr_aba5.sh 前 121 行 + 替身 docker，bad=0，挂载文件数与 spec 一致）。

- 01:41 第一版把基线（原样镜像、生产配置不带 PR）都放在 E12、带 PR 的放在 E13，两个作业会分到不同机器（E12 分到 v3-190），基线和 PR 不在同一台机器上，比不干净。01:44 在 E12 的队列脚本开始之前，把两个条目移到 `queue-replaced/E12`、`queue-replaced/E13`，换成下面的排法：每个作业一组跑基线，另一组跑带 PR 的配置，同机同时。spec 文件不变，只是重新组合。

| 作业 | GPU g0,g1（基线） | GPU g2,g3（带 #72394，带队列快照） |
|---|---|---|
| E12（v3-190 作业 422986，01:43 开始准备） | 原样镜像 + 静态队列（`ab/aaa-static-44d.spec`） | #72394 单独 + 静态队列（`ab/diag72394-v4-static-44d.spec`，E11 GPU 1,2 的第二次） |
| E13（作业 422987，排队中） | 生产 prefill 配置、不带 #72394 + 静态队列（`ab/recipeA-static-44d.spec`） | 生产 prefill 配置 + #72394 + 静态队列（`ab/diag72394-recipe-v4-static-44d.spec`） |

- 判读：
  - 每个作业里 GPU g2,g3 对 GPU g0,g1 的比值，就是静态队列下 #72394 的收益（单独 / 生产配置）。
  - E12 GPU g2,g3 再次在 prefill1c 保住收益、快照仍是"分开"，静态队列这条才算复现。
  - E12 GPU g0,g1 和动态队列下的原样镜像（同为 v3-200 的 E5 a 段约 101–104k，不同机器）差得多，说明静态队列本身也影响基线。
- 第二次跑 E11 GPU 1,2 的配置，不是因为结果异常：10.14 里事先写明，这个问题因进程而异，单次保住不算解决。

### 10.17 E10 结果：只分到不同队列还不够，要在不同管线上（分析 02:06）

**E10 重跑**（v3-217 作业 422930，GPU 1,2 / 3,4，01:40–02:04，`logs/prab/cr-E10-020-aba5-72394-hwq16-cumask-rerun-1215T0140`），实测（只跑 b 段；请求全部完成，两组都没有 Traceback；日志确认第一组通信流是流池的流，第二组是 CU 掩码流）：

| | prefill1 | decode512 | prefill1c |
|---|---|---|---|
| GPU 1,2：#72394 单独 + `GPU_MAX_HW_QUEUES=16` | 113,091 | **16,203**（ITL 中位数 102.4 ms） | 113,868 |
| GPU 3,4：#72394 单独 + 通信流用 CU 掩码流（全部 CU） | 114,587 | 23,486（ITL 中位数 66.1 ms） | 114,915 |

队列快照（每组 15 个，两个 rank 轮流，从 prefill1 到 prefill1c 全程不变）：

| | DP0 | DP1 |
|---|---|---|
| GPU 1,2（16 个队列） | 计算队列 1（管线 1），RCCL 队列 15（管线 3）：分开 | 计算队列 11（管线 3），RCCL 队列 15（管线 3）：**不同队列、同一管线** |
| GPU 3,4（CU 掩码） | 计算队列 1（管线 1），RCCL 队列 5（管线 1）：**不同队列、同一管线** | 计算队列 3（管线 3），RCCL 队列 5（管线 1）：分开 |

- KFD 采样：GPU 1,2 的两个进程在启动阶段（01:41–01:47，跑负载之前）计算队列从 9 个涨到 17 个，之后不变；GPU 3,4 是 5 个，建 CU 掩码流后变 6 个。
- 两种设置在 decode512 之后都没有掉，但都只到约 114k。
- `GPU_MAX_HW_QUEUES=16` 让 decode512 慢了约 31%（其他各组 23.5k–23.9k），不能用。

把 E10、E11 放在一起（都是 #72394 单独、只跑 b 段的实测；管线 = 队列编号除以 4 的余数，与运行时日志里的 `virtual_pipe_id` 一致）：

| RCCL 和专家计算的关系 | 运行 | prefill1 |
|---|---|---|
| 两个 rank 都在不同管线 | E11 GPU 1,2（静态队列） | 129,684（prefill1c 131,790） |
| 一个 rank 不同管线，另一个 rank 同管线不同队列 | E10 两组 | 113,091 / 114,587 |
| 两个 rank 都在同一队列（生产配置） | E11 GPU 3,4 | 128,162（生产配置的同机基线等 E13） |
| 参照：不带 PR | E5 a 段（v3-200） | 100.6k–104.8k |

推断（未验证）：
- 同一管线上的两个队列不能同时往 GPU 上派发，效果介于"分开"和"同一队列"之间（CLR PR #17585 描述过同管线队列互相拖慢）。DP2 下每一步两个 rank 要在集合通信上对齐，一个 rank 慢就拖慢整步，所以 E10 两组都只有约 114k。
- 默认每种优先级 4 个硬件队列时，编号连续的 4 个队列正好分在 4 条管线上，所以"不同队列"等于"不同管线"，失败的方式只有"同一队列"。队列多于 4 个时（16 个队列，或 CU 掩码流另建的队列）才会出现同管线不同队列。
- 所以两个候选修法都不能保证：CU 掩码流有自己的队列，但不保证和计算流不在同一管线；16 个队列还拖慢 decode。HIP 接口不能指定管线。目前最好的是静态队列：默认 4 个队列下，只要两条流不在同一队列就一定在不同管线。它是否每次都不撞，要看 E12、E13 的快照。

### 10.18 E9 结果：同一进程里，decode512 期间 RCCL 被挪到计算所在的队列，收益随之消失（分析 02:12）

**E9**（v3-200 作业 422808，GPU 4,5 / 6,7，01:48–02:10，`logs/prab/cr-E9-010-aba5-72394-prio-qsnap-1215T0148`），实测（只跑 b 段；请求全部完成，两组都没有 Traceback）：

| | prefill1 | decode512 | prefill1c |
|---|---|---|---|
| GPU 4,5：高优先级通信流 + `DEBUG_HIP_IGNORE_STREAM_PRIORITY=0`（让优先级生效） | 115,168 | 23,385 | 115,592 |
| GPU 6,7：原样 PR（默认动态队列）+ 队列快照 | **129,510** | 23,755 | **102,298** |

队列快照：
- GPU 6,7（原样 PR）：
  - prefill1 期间和 decode512 刚开始时（到 02:02:54，共 6 个），两个 rank 都是 RCCL 在队列 1（管线 1）、计算在队列 2（管线 2），分开。
  - 从 02:03:36 起（共 8 个，到 prefill1c 结束），两个 rank 的 RCCL 和计算都在队列 2。
  - prefill1 在 02:02:15 结束，decode512 从 02:02:31 跑到 02:06:30。换队列发生在 decode512 期间（02:02:54 到 02:03:36 之间），换的那一刻不在快照窗口里。
- GPU 4,5（高优先级）：通信流拿到一个单独的高优先级队列（队列 5，日志里优先级 3），全程不变。DP0 计算在队列 1（管线 1），和队列 5 同管线；DP1 计算在队列 3（管线 3），分开。这和 E10 的 CU 掩码那组完全一样（计算 1 / 3，通信 5）。
- KFD 采样：GPU 4,5 每个进程 5 个计算队列，建高优先级流后 6 个；GPU 6,7 全程 5 个。

结论（实测）：
- 同一个进程里，"RCCL 和计算分开 → 快；decode512 期间 RCCL 挪到计算的队列 → 慢"，这次是直接看到的，10.13 的推断得到证实。
- 另起一个专用队列（高优先级、CU 掩码）都能防止换队列，但这个队列（编号 5）在管线 1，在 E9、E10 两台机器上都和 DP0 的计算队列（编号 1）同管线，所以只到约 115k。

推断（未验证）：专用队列的编号是池里 4 个队列之后的下一个（5），计算流在动态模式下分到哪个队列取决于当时的状态（这里两台机器上 DP0 都是 1）。用"另建队列"的办法，HIP 接口指定不了管线，也就保证不了不撞。

补充（02:13，实测，E11 GPU 3,4 的 DP0，进程号 10060）：
- 这个 rank 的全部 537 个派发包都在同一个硬件队列上（HWq 0x78b225400000，编号 2），RCCL 和专家计算都在这里。
- 01:34:12 的那次事件：先是异步回调线程（tid 0x67172）交还这个队列（`releaseQueue refCount … (62)`）；49 µs 后提交线程（tid 0xe935f）重新选队列，选回同一个（`Selected queue (mode=1): … refCount: 63, depth: 0, metric: 63, pipe: 2`）。
- 运行时选队列时记这个队列的积压（depth）是 0，可前后快照里它上面已提交、GPU 还没读到的包有约 2,700–3,500 个。

推断：运行时选队列用的"积压"不反映 GPU 上实际排着的工作，所以选中最忙的计算队列并不奇怪。运行时内部怎么算这个值我没核实。这条可以作为给 ROCm 报问题的材料。

### 10.19 E12 结果：静态队列下 #72394 单独在 decode 之后仍有 +22%，同机基线不变（分析 02:23）

**E12**（v3-190 作业 422986，GPU 0,1 / 6,7，01:56–02:22，`logs/prab/cr-E12-020-aba5-72394-static-vs-image-1215T0156`），两组都设 `DEBUG_HIP_DYNAMIC_QUEUES=0`，实测（只跑 b 段；请求全部完成，两组都没有 Traceback，每组 b 目录 14 个文件、没有空文件）：

| | prefill1 | prefill1b | decode512 | prefill1c（decode512 之后） |
|---|---|---|---|---|
| GPU 0,1：原样镜像 | 105,430 | 106,572 | 24,680 | 107,598 |
| GPU 6,7：#72394 单独 + 队列快照 | 128,862 | 130,416 | 23,951 | 131,481 |
| #72394 ÷ 原样镜像 | **+22.2%** | **+22.4%** | −3.0% | **+22.2%** |

- 队列快照：20 个全部是"分开"，两个 rank 都是计算在队列 2（管线 2）、RCCL 在队列 4（管线 0），从 prefill1 到 prefill1c 不变。和 E11（v3-217）的编号完全相同。
- KFD 采样：我们的 4 个进程全程各 5 个计算队列。另有一张不属于这个作业的 GPU（gpu_id 16161）上，有别人的短进程出现过。
- 静态队列下的原样镜像（105.4k–107.6k）和动态队列下的不带 PR 结果（E5 a 段 100.6k–104.8k，v3-200）在同一范围，没看出这个设置本身让基线变快或变慢（不同机器，只作参考）。decode512 24,680 也在其他各组的范围里（23.4k–24.9k）。

结论（实测，两台机器各一次）：设 `DEBUG_HIP_DYNAMIC_QUEUES=0` 后，两个 rank 的 RCCL 和计算都分在不同管线，#72394 单独在纯 prefill 上的 +22% 在 decode512 之后保持不变。decode512 −3% 与以前各次一致（E2 −1.2%、E5 −1.9%）：这个负载里有两卡 token 数不等的步也被切分。

### 10.20 E13 结果：生产 prefill 配置在静态队列下，#72394 同机 +7–10%，decode 之后不掉（分析 02:42）

**E13**（v3-036 作业 422987，GPU 0,1 / 2,3，02:04–02:38，`logs/prab/cr-E13-020-aba5-recipe-static-vs-72394-1215T0204`），两组都是生产 prefill 配置（MXFP4 dispatch + FP8 combine，long-prefill 8192）+ `DEBUG_HIP_DYNAMIC_QUEUES=0`，实测（只跑 b 段；请求全部完成，两组都没有 Traceback，每组 b 目录 14 个文件、没有空文件）：

| | prefill1 | prefill1b | decode512 | prefill1c（decode512 之后） |
|---|---|---|---|---|
| GPU 0,1：不带 #72394 | 139,741 | 141,890 | 25,732 | 142,303 |
| GPU 2,3：带 #72394 + 队列快照 | 149,638 | 156,331 | 25,204 | 156,547 |
| 带 ÷ 不带 | **+7.1%** | **+10.2%** | −2.1% | **+10.0%** |

- 队列快照：每个 rank 10 个，共 20 个，都是专家计算在队列 2（管线 2），RCCL 在队列 4（管线 0），全程不变。
- 解析脚本更正（02:39）：第一次解析把这 20 个快照都标成了"同一队列"。原因是生产配置里通信流上除了 RCCL，还有 FP8 combine 的 `_quant_kernel` / `_dequant_sum_kernel` 和一个按组量化的内核，脚本把"RCCL 所在队列上有任何其他内核"都算成同一队列。现在改成：RCCL 所在队列上出现专家计算内核（GEMM、MoE 排序、激活）才标"同一队列"。用新判定重跑 E9–E13 的全部日志，除 E13 之外结论都不变；E11 生产配置那组仍是"同一队列"（那个队列上有 GEMM 等专家内核）。

和动态队列下的生产配置比（实测，不同机器或不同次）：E2 prefill1 +9.4%（第一个负载）；E5 prefill1 +6.8%，之后 prefill1b −9.1%、prefill1c −4.9%；E11 GPU 3,4 每个快照都是同一队列，全程 128k–133k，低于这里不带 PR 的 139.7k–142.3k。

结论（实测）：静态队列下，生产 prefill 配置里 #72394 有 +7–10%，跑过 decode512 之后不掉。默认动态队列下，同样的配置可能一开始就落到同一队列，比不带 PR 还慢。

### 10.21 整轮验证：u16 c1152，P 实例用静态队列（02:41 提交）

先看已有的整轮数据（实测，`w-up/logs/cr-UA-010-*`、`w/logs/cr-UA-020-k50old-*`、`w-up/logs/cr-UA-030-*` 的 `steplog-p`。从 P 第一个真实步算起，每 15 分钟一个窗口，取 32768 token 满步耗时的中位数，单位 ms；计算脚本拷在打包目录 `scripts/steplog_windows.py`）：

| 运行（都在 v3-183） | 总吞吐 tok/s/GPU | 0–15 分 | 15–30 | 30–45 | 45–60 | 60–75 | 75–90 | 90–105 | 105– |
|---|---|---|---|---|---|---|---|---|---|
| u16 第一次（rank 0） | 794,702 | 456 | 472 | 507 | 484 | 492 | 492 | 500 | 499 |
| k50old（rank 0） | 835,496 | 431 | 451 | 483 | 464 | 464 | 469 | 474 | 468 |
| u16 第二次（rank 0） | 842,331 | 428 | 447 | 478 | 453 | 465 | 466 | 472 | 465 |

- 两次 u16 配置完全相同，第一次的 P 满步从第一个窗口起每个窗口都长 5.6–7.3%（全程中位数 485 vs 456 ms），不是中途变慢。rank 1 与 rank 0 相差不超过 9 ms。

推断（未验证）：这像是 u16 第一次的 P 一启动就处在较慢的队列状态（10.15–10.20 里看到的那种）。整轮测试没有队列快照，不能确认。如果是这样，u16 和 k50old 对齐时的差距，有一部分来自每次启动不同的队列分配。

执行（02:41 提交，两台机器同时，作业 423136 = 队列 E14，作业 423137 = 队列 E15，burst 配额）：每个作业按顺序跑两轮，构成同机对比。
1. `010-u16-c1152-pstatic.sh`：与 u16 第二次的条目（`queue/UA/done/030-u16-c1152-r2.sh`）相同，只给 P 实例加 `DEBUG_HIP_DYNAMIC_QUEUES=0`（`P_DIAG_ENV`，D 不变）。开跑前先在节点上检查 u16 镜像里的 HIP 库是否包含这个变量名，没有就不跑（登录节点上用替身 docker 测过三种情况）。
2. `020-u16-c1152-default.sh`：u16 第二次的条目原样（只加一行说明）。

- 每轮约 130 分钟。第一轮预计 05:10 前后出结果，第二轮约 07:30。
- 判读：两台机器上静态那轮都在 u16 第二次的水平（约 840k，P 满步中位数约 430–470 ms）或更好，且各自比同机的默认那轮快或持平，静态队列才算在整轮上有效。默认那轮如果也快，说明那次碰巧分开了；那样两轮比不出差别，要看更多次。

### 10.22 #72385：用修复后的代码重测 PR 正文里的集合通信耗时表（02:53 提交）

已有（实测）：修复后代码（fork `llying/exp-72385-on-44d15cc` 938ddf9691 = PR 头 a2e9f8a155 + 跟进修复 6e4f92e571 + main 44d15cc43）的单测在 12-14 08:18 已跑过：`test_moe_fp8_combine.py` 8 passed，ruff check / format 通过；原样镜像上 1 个 error（测试文件导入了 PR 新增的模块，属预期）（`logs/prab/cr-UB1-012-unit-44d-b-1214T0816-pr72385`）。

缺的是 PR 正文 Result 里的集合通信耗时表（在 a2e9f8a155 上测的）。跟进修复改了"自己那份不量化、不发送"和 pynccl 0 行时的行大小，耗时可能变，更新 PR 时表要用修复后的代码重测。

执行：作业 423155（队列 E16，burst 配额，1 小时）：
- `scripts/pr_bench_72385.sh`：nightly 44d 镜像 + overlay `pr72385-44d` 的 6 个文件（先做和 `pr_unit.sh` 相同的基线文件比对）。
- 跑 PR 正文里的基准脚本，原文照抄存为 `scripts/bench_72385_combine.py`，2 张卡，连续跑两次看波动。
- bf16 reduce-scatter 那一列和 a2e9f8a155 走的是同一段代码，可以用来判断这台机器和 PR 正文的测量条件是否相当。

### 10.22 续：结果（作业 423211 = 423155 的自动重提，v3-137 GPU 4,5，03:47–03:48；分析 03:49）

423155 先分到 v3-200，那台机器有 6 个调度器之外的容器、负载 136，作业按规则拒绝并自动重提。产物：`logs/prab/cr-E16-010-bench-72385-1215T0345/bench-{1,2}.log`，两次都是 rc 0、5 个大小都有结果、没有 Traceback；基线文件比对通过。单位 µs，每格是"第一次 / 第二次"：

| 每卡 token | bf16 RS eager | bf16 RS 图 | FP8 eager | FP8 图 | PR 正文（a2e9f8a155）bf16 eager / FP8 eager |
|---|---|---|---|---|---|
| 64 | 34.1 / 33.9 | 34.2 / 34.2 | 64.1 / 62.6 | 22.1 / 22.4 | 33.1 / 63.4 |
| 512 | 120.1 / 119.7 | 119.1 / 119.3 | 82.1 / 82.1 | 78.5 / 78.7 | 117.0 / 83.2 |
| 1536 | 336.8 / 337.0 | 336.2 / 336.3 | 191.4 / 190.7 | 189.5 / 189.1 | 328.4 / 189.9 |
| 4096 | 840.7 / 841.5 | 843.4 / 839.8 | 454.2 / 453.7 | 452.6 / 451.8 | 825.2 / 456.6 |
| 16384 | 3373.8 / 3372.8 | 3379.6 / 3370.9 | 1758.6 / 1759.8 | 1756.9 / 1761.0 | 3287.5 / 1807.5 |

- 两次之间相差都在 2.4% 以内，大多数格子在 0.5% 以内。
- 没改动的 bf16 路径在这台机器上比 PR 正文慢 1.9–3.0%（机器 / 链路差异）。FP8 路径却更快：16384 token 时 FP8 ÷ bf16 从 0.550 降到 0.521，4096 时从 0.553 降到 0.540，512 时从 0.711 降到 0.684。
- 结论（实测）：修复后 FP8 combine 在 512 token 以上快了 1.7–5.2%（按同机 bf16 折算）；64 token 的结论不变（eager 比 bf16 慢、图回放更快）。
- PR 正文的表要换成这组数字，并注明提交 938ddf9691 和机器。等 ★36 定了以后和其他 PR 的正文一起改。

## 11. 12-15 03:41 你的六个问题：推送记录与查证（03:48 写）

### 11.1 修复已推到 PR 分支（03:44，实测）

都是普通 push（快进，没有 force-push），推送后 GitHub 显示五个 PR 都是 MERGEABLE。推上去的代码就是单测和 ABA 实际用的版本（overlay 的 SOURCE 与分支头相同）：

| PR | 旧头 → 新头 | 新增提交 | 覆盖这份代码的测试 |
|---|---|---|---|
| #72385 | a2e9f8a155 → 938ddf9691 | 6e4f92e571 只量化、只发送给其他卡的行，pynccl 0 行时的行大小；合并 main 44d；938ddf9691 说明 AITER RS 优先 | 单测 8 passed、ruff 通过；ABA prefill +5.3% |
| #72384 | c508ebb609 → 3a56908f7e | a911630132 每张卡只查一次 NUMA 节点；49f889eb30 池槽保持 pinned；合并 main 44d | 单测 72 passed，1 failed（原样镜像上同样失败）；ABA 吞吐不变 |
| #72389 | ad7078ca92 → 31cb515a80 | 8a07eb04df env 说明；合并 main 44d；31cb515a80 修测试 | 单测 4 passed；ABA 无影响 |
| #72388 | 2da8be31bd → 2580a7e8f8 | 合并 #71277 的当前头 4c0326a69a（不是 rebase，#71277 本身没动）；85c11d3d79 DSV4.1 显式打开 `allow_mxfp4_dispatch`；合并 main 44d；测试 helper 改成新签名，保留 #71277 的测试 | 单测 63 passed；ABA prefill +16.9% |
| #72394 | ef314e2d59 → 2f49451bbe | e2af0ab6c9 计算流用全部 CU 时，通信用普通流（不再用 CU 掩码队列）；合并 main 44d；2f49451bbe CI 步骤要 2 张卡 | 单测 32 passed；ABA 见 §10.15–10.20 |

- 我们新加的提交都只有 Signed-off-by。#72388 的提交列表会连带出现 #71277 已公开的提交（其中有带尾注的），因为 #72388 本来就叠在 #71277 上。
- PR 正文还没改：#72385 的耗时表已重测（§10.22 续），等 ★36 定了一起改；#72394 的正文仍按 CU 掩码队列写，要按普通流和队列分配的实测重写，等整轮验证（作业 423136 / 423137）的结果；#72388 要写明现在依赖 #71277 的当前头和 DSV4.1 的显式开启。

### 11.2 ★36 更正：vLLM 要求 AI 辅助的提交带尾注（事实，03:46 查证）

vLLM main 的 `docs/contributing/README.md` "AI Assisted Contributions"（最后修改 e07cf4be9f，12-07）明文要求：AI 提供了实质帮助时，要在 PR 正文里说明，并且 **"Mark commits: Add attribution using commit trailers such as `Co-authored-by:`"**，示例里就有 `Co-authored-by: Claude`；`docs/contributing/agent-workflow.md` 的 Commits 一节要求相同。

- 所以 §8 推荐的"改写提交说明、去掉尾注"会违反 vLLM 的规定，**撤回**。已有的尾注正是 vLLM 要求的，留着不动。
- 我们 9 个开着的 PR 正文都已经写明用了 AI 辅助（实查）。
- 不符合 vLLM 规定的反而是"第三方仓库提交不带助手尾注"这条规则下做的提交：今天推上去的 15 个新提交（五个 PR 各 3 个）都没有尾注。
- aiter（ROCm/aiter）只有 `.github/pull_request_template.md`，里面没有相关规定（实查）。

| ★36（更正） | 尾注怎么处理 | **A：vLLM 的提交按 vLLM 规定带 `Co-authored-by: Claude`（只对 vLLM 改这条规则；aiter 没有规定，照你的规则不带）。已有提交都不改写、不 force-push；今天 15 个没带尾注的提交，在相关 PR 正文的 AI 说明里补一句"后续修复提交同样有 AI 辅助"** | B：保持现在的规则，vLLM 提交也不带尾注（与 vLLM 规定不一致，reviewer 可能提出） |
|---|---|---|---|
| 理由 | | 符合 vLLM 的明文规定，不需要改写历史 | 与规则一致，但有违上游要求的风险 |

### 11.3 #72381：旧镜像里的收益，以及"默认忽略流优先级"的出处

旧镜像里的数据（实测，旧文档）：
- AUS a02（`vllm-1p1d-dsv41-aus-20261129/LOG.zh-CN.md` 第 17 行）：D 的共享专家放到辅助流（`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536`）**同时**开高优先级，整轮 543,140（+1.0%），D decode 步 101.2 → 99.8 ms。这里是两个改动一起测的。
- k31（crusoe v3-059，`COORDINATION.md` 第 57 行）：只把辅助流改回普通优先级，同请求数下 decode 步长不变（66–81 ms 各档 ±0.6 ms）。
- P（`CONCLUSION-1211`）：通信流修复后开 / 关 443 / 444 ms；修复前关掉反而更快（545 → 529，538 → 516 ms）。
- 本轮 ABA（nightly 44d）：prefill +1.0%，decode −0.5%，decode512 −2.1%，都在漂移范围内。
- 实测：优先级本身在哪个镜像上都没有测出收益。
- 推断（04:29 更正，原来误写成实测）：那 +1.0% 主要来自把共享专家放上辅助流（vLLM 已有的阈值变量，不是这个 PR）。依据是 a02（两者一起开）和 k31（只去掉优先级，decode 步不变）两次实测，但两次的基线不同（AUS c1 / crusoe k24），没有在同一基线上拆开测过。见 §12.1。

"默认忽略流优先级"的出处（事实）：
- ROCm/rocm-systems [PR #8485](https://github.com/ROCm/rocm-systems/pull/8485)，"fix(clr): Disable Stream priorities in HIP to reflect KFD functionality"，2026-08-06 合入。理由原文：KFD 并不按优先级建队列，只是为高优先级请求额外建一个队列；这个队列与已有队列争用同一条硬件管线，在 JAX 把 RCCL 放到高优先级队列时造成性能下降；需要更多队列的应用应该用 `GPU_MAX_HW_QUEUES`。
- [PR #12943](https://github.com/ROCm/rocm-systems/pull/12943)（2026-10-09 合入）据此更新了 HIP API 文档和 changelog。
- CLR 源码 `projects/clr/rocclr/utils/flags.hpp` 第 281 行（develop，该文件最后提交 09e6ec5ef7，2026-11-20）：`release(bool, DEBUG_HIP_IGNORE_STREAM_PRIORITY, true, "Treat all streams as normal priority")`。

我们的实测与之一致：
- v3-200（作业 422808，没开 profiler）上，设 `DEBUG_HIP_IGNORE_STREAM_PRIORITY=0` 后，RCCL 落在一个高优先级（priority 3）的独立队列 5 上。这个队列和计算用的队列 1 在同一条管线（管线 1），吞吐 115k，比两者分开管线时的约 130k 低。
- 同一服务里不设这个变量的那组，所有队列都是普通优先级。
- 开着 rocprofiler 的探针也记录到高优先级流被算作普通优先级（`with high priority: 0`）。
- 这正是 #8485 描述的情况。

### 11.4 #72396 / #72397：旧栈上的收益，以及为什么放不进 #73258

收益（实测，旧栈上的运行时补丁版本，不是 PR 代码）：
- e03（只有最短 prefill 优先，没有预取，c832）：661,150（+0.4%，同配置噪声约 0.5%）。统计 `known: 0`，排队时不知道 UMBP 命中，一次也没重排（AUS LOG 第 240–242 行）。
- k01（最短 prefill 优先 + UMBP 命中预取，c896）：窗口吞吐 −0.4%（B）/ +1.0%（A），持平；TTFT p90 降 33–41%（`COORDINATION.md` 第 17 行）。
- 结论：两项合起来只改善 TTFT 尾部，不提高吞吐；单独的最短 prefill 优先在有 KV 连接器时等于先来先服务。

#73258 的现状（03:43 实查）：仍是 Draft、未合入，头已从我们审阅时的 8b1c06c8ca 变成 27a59f0e92（7 个提交）。12-14 新加的三个提交把运行中的 decode 排到 prefill 分段之前，作者写明这是为了让最短 prefill 优先这类策略能按同一个键给运行中的 prefill 分段排序，正好覆盖了 #72396 原来需要的接口扩展。`OrderingContext` 仍只有 `scheduler_config`、`kv_cache_manager`、`enable_prefix_caching`，"不给 Scheduler 引用"，也没有连接器。

- **#72396 放不进去的原因：** #73258 删掉了它改动的每个挂接点（`SchedulingPolicy`、`create_request_queue`、`_reorder_waiting_by_cached_prefix` 等），所以代码要重写成接口上的一个策略类。改写后可以放进去：作者已经在 Yiranwu/vllm#2 做了这样的预览，并写明要上游的话应走 #72396。
- **#72397 放不进去的原因：** 它的设计是"策略在排序时调用连接器"，而接口不给策略连接器，`key()` 还要求开销低。改法是把连接器 API 拆成独立的 KV connector PR，再把预取挪到调度器核心：由调度器挑要查的请求，结果写进 `WaitingPrefillEstimator`（预览原文："A lookahead can call `prefill_estimator.record_lookup` without a new interface, as long as the scheduler chooses which requests to look up (not tried)"）。改完在接口层面能放进去，但调度器核心的那部分维护者是否接受，要等提交后看。

**你的决定（12-15 04:21 前后）：★36 → 按各仓库自己的规定做。** vLLM 的提交带 `Co-authored-by: Claude`（vLLM 贡献指南的要求），已有提交不改写、不 force-push。今天 15 个没带尾注的提交，在 PR 正文的 AI 说明里补一句"后续修复提交同样有 AI 辅助"。aiter 没有书面规定，下次往 aiter 提交前先看它的 PR 模板和最近的提交惯例再定。

## 12. 12-15 04:26 你的两个问题（04:29 写）

### 12.1 #72381 和"共享专家放辅助流"是两个开关

- 共享专家放辅助流：`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`，vLLM main 上本来就有（44d15cc43 的 `vllm/envs.py` 里有），不需要 PR。
- #72381：只加一个开关 `VLLM_AUX_STREAM_HIGH_PRIORITY`，让 `aux_stream()` 以最高优先级创建。高优先级就是这个 PR 的全部内容。

实测：
- 旧镜像 AUS a02（`vllm-1p1d-dsv41-aus-20261129/LOG.zh-CN.md` 第 17 行）：阈值 65536 和旧补丁的 `AUX_STREAM_PRIORITY=1` 一起开，整轮 543,140（+1.0%），D 的 decode 步 101.2 → 99.8 ms。两个开关没有分开测。
- k31（crusoe v3-059，`vllm-1p1d-dsv41-aus-20261129/COORDINATION.md` 第 57 行）：在 k24 上只把辅助流改回普通优先级，同请求数下 decode 步长不变（66–81 ms 各档 ±0.6 ms）。
- P 单引擎（`CONCLUSION-1211.zh-CN.md` 第 123、134、146–147 行）：通信流修复后，辅助流优先级开 / 关是 443 / 444 ms；修复前关掉反而更快（545 → 529 ms、538 → 516 ms）。
- nightly 44d 上的 ABA（HIP 7.16.26385）：prefill +1.0%，decode −0.5%，decode512 −2.1%，都在整机变化范围内。探针实测这个运行时把高优先级流算成普通优先级（§10.15）。

推断：
- "只开高优先级、不用这个 PR"不成立，因为高优先级只能靠这个 PR 打开。反过来，"只开辅助流、不开高优先级"不需要任何 PR，k31 表明效果和两个都开一样。

u16 里用了 #72381（实测，看的是 UA-030 r2 的 `prefill.cmd` / `decode.cmd`）：
- 镜像 3e836a927 的 PR 清单里有 #72381（dce94d16af）。
- P、D 都设了 `VLLM_AUX_STREAM_HIGH_PRIORITY=1` 和 `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536`。
- 条目里的 `AUX_PRIO=0` 是旧的运行时补丁（`instr/aux_prio.py`），没有开。
- u16 镜像的 HIP 是 7.16.26402（E14 条目找到的库文件 `libamdhip64.so.7.16.26402-4baa067054`）。它是否也默认忽略优先级，没有直接测过；如果是，那 u16 里 #72381 实际不起作用（推断）。

### 12.2 u16 用了哪些特性

u16 = 镜像 `infera-vllm-dsv41:3e836a927fe5-…`（vLLM 899943466 + `vllm-prs.txt` 里的 PR）+ 两个覆盖文件特性 + vLLM 已有选项。下表的开关都在 UA-030 r2 实际的启动命令里（实测）。

| 特性 | 来源 | u16 里的开关 | 单独测的效果（出处） |
|---|---|---|---|
| Mooncake 连接器修复 | #63998、#72215、#71195 | 无开关 | PD 能跑的前提，不是性能项 |
| decode 验证步 logits 计入显存估算 | #69230 | 无开关 | 替代旧的显存余量补丁，不是性能项 |
| MXFP4 dispatch | #72388 | `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1`（P、D） | prefill +16.9%，decode512 +4.5%（§10.1） |
| a4w4 只用于主模型 | #72389 | `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`（P、D） | 没有可测影响（§10.7） |
| FP8 combine | #72385，加跟进修复 bef7f914f1（覆盖文件） | `VLLM_MOE_AG_RS_FP8_COMBINE=1` | prefill +5.3%（§10.1） |
| 切分 AG/RS | #72394，加普通流修复 | `VLLM_ROCM_MOE_SPLIT_AG_RS=1`（P） | 依赖 HIP 队列状态，见 §0 |
| UVA 用 HIP VMM | #72384 | `VLLM_ROCM_UVA_HIP_VMM=1` | 吞吐不变，价值在稳定性 |
| 辅助流高优先级 | #72381 | `VLLM_AUX_STREAM_HIGH_PRIORITY=1` | 没有测到收益（§12.1） |
| 最短 prefill 优先 + UMBP 命中预取 | #72396 + #72397 | P：`--scheduling-policy shortest_prefill_first`，UMBP `lookup_prefetch_limit 8` | 见下 |
| 融合 Q RoPE | 覆盖文件（vLLM + aiter），未开 PR | 无开关 | prefill1 +2.5%（§10.6） |
| decode MoE combine 重叠 | 覆盖文件 a7fbaaad98，未开 PR | `VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2`（D） | 生产 decode 批大小 +2.3%，小批量 −3.8% / −4.3%（§0） |
| vLLM 已有选项 | 无 PR | `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536`，P 的 `--long-prefill-token-threshold 8192`，`VLLM_ROCM_ENGRAM_HIP_VMM=1` | — |

最短 prefill 优先和 UMBP 命中预取：u16 两个都用了。收益（实测，旧栈上的运行时补丁版本，不是 PR 代码）：
- e03（只开最短 prefill 优先，c832；AUS LOG 第 240–242 行）：661,150（+0.4%，同配置噪声约 0.5%）。统计 `known: 0`：排队时不知道 UMBP 命中，一次也没重排，等于先来先服务。
- k01（两个都开，c896；AUS LOG 第 348–352 行，COORDINATION 第 17 行）：窗口吞吐 −0.4% / +1.0%，持平。TTFT p90 降 33–41%，5.03 s 是 crusoe / AUS 所有轮次里最低的。这时排序真的在起作用（`known` 56–57 万，`unknown` 5.2–5.5 万）。
- 两项都没有在 c1152 上测过。这次的 PR 代码（#72396 / #72397）也没有测过。

PR 是否必要：
- 实测：两项对吞吐都没有可测收益；单开最短 prefill 优先完全不生效。两个一起开只改善 TTFT 尾部。
- ~~推断：我们的目标是对齐 k50 c1152 的吞吐，这两项不在关键路径上。~~（04:44 作废：这个推断依据的是 c896 的数据，那时 P 有余量；c1152 下 P 是饱和的，见 §12.4。）k50 配方里有它们（k45 的 `p_spf` + lookahead），所以 u16 带着它们是为了和 k50 一致。不带它们时 u16 的 c1152 吞吐会不会变，没有测过。
- 进上游的代价：#73258 删掉了 #72396 的挂接点，要重写成策略类。#72397 要先拆出连接器 API，再改调度器核心，维护者是否接受不确定（§11.4）。

~~★37（推荐）：暂停第四档。~~（04:44 撤回，改为 §12.4 的 ★37。）

### 12.3 PR 正文更新（实测，04:1x–04:2x）

#72385、#72384、#72389 的正文已经更新：跟进提交的说明、新头上的单测原文、ABA 数据，以及"12-15 推送的跟进提交同样有 AI 辅助"的说明。新旧正文都存在 `crusoe-w-up/pr-bodies/`。#72388 和 #72394 还没更新；#72394 要等 E14/E15 的结果。

### 12.4 TTFT 降低会不会让闭环变快；去掉这两项能不能撑住 c1152（04:44 写）

闭环怎么算（事实）：AgentX c1152 一直保持 1152 个会话，每个会话等上一轮回答完才发下一轮。所以吞吐取决于**一轮请求的平均总时长**（TTFT + 生成时间）。只降 TTFT 的尾部、平均总时长不变，吞吐就不会变。

实测一：c896，同一台机器 v3-221，各跑满一小时（`vllm-1p1d-dsv41-crusoe-20261202/raw/` 下 `cr-B-040-c30-c896-base-rerun` 和 `cr-020-k01-spfla-c896-1202T1105` 的 `compare.txt`；k01 是第 2 轮，基线重跑是第 4 轮，中间节点状态有变化）：

| | 不带（B/040） | 带最短 prefill 优先 + 预取（B/020） |
|---|---|---|
| 客户端 TTFT 平均 / p90 | 4.37 / 9.73 s | 3.37 / 5.03 s |
| P 排队时间平均 / p90 | 2.88 / 8.58 s | 1.84 / 3.79 s |
| P 每卡等待请求数平均 | 31.0 | 20.4 |
| 客户端一轮总时长平均 | 33.50 s | 33.24 s |
| D 每卡在跑请求数平均 | 310 | 320 |
| D KV 使用率平均 | 0.750 | 0.779 |
| 吞吐（tok/s/GPU） | 658,755 | 661,359（+0.4%） |

- 平均 TTFT 降了 1.0 s，一轮总时长只降 0.27 s（−0.8%）。P 上省下的时间大部分又花在了 D 上：请求更快到 D，D 同时在跑的请求变多，每步更慢。c896 受 D 限制，所以 TTFT 的改善几乎没变成吞吐。
- 另一台 v3-059 修正漂移后是 +1.3%（§AUS LOG 12-03 00:55 夹心表）。

实测二：u16 @ c1152（v3-183，UA-030 r2，`logs/cr-UA-030-u16-c1152-r2-1214T1047/analysis/compare.txt`），带着这两项：
- P 是饱和的：每卡等待请求数平均 56（p90 约 118），P 排队时间平均 4.0 s（p90 8.6 s）；P 每步平均 30,143 token（满步 32,768，p50 就是满步）。c896 时 P 每卡等待平均约 31，每步平均 13,062 / 16,384（k01 那轮）。
- D 也接近上限：KV 使用率 p50 0.92、p90 0.99，每卡在跑平均 377。
- 客户端一轮总时长平均 33.9 s，其中 TTFT 平均 6.2 s。
- 计分阶段 0 个错误（`runner.log`：completed 97,299，errors 0；"110047" 里另有 12,748 个是预热请求，结束时 406 个在途请求被取消，这是正常的收尾）。
- 所有 c928 以上的运行（k05 起）都带着这两项；**从来没有在高并发下不带它们跑过。**

推断（没有验证）：
- 这两项只改变 P 的处理顺序，不改变每个请求的计算量（k01 的 P 满步不变），所以去掉后 P 的处理能力不变。c896 不带它们时 0 错误；在 c1152 直接跑不起来或大量报错的可能性小。
- 但 c1152 下 P 是饱和的，排队更长。最短优先在有排队时能缩短平均等待，所以去掉后平均 TTFT 和一轮总时长可能比 c896 时涨得更多，吞吐可能下降，幅度未知。D 也接近上限，会吃掉一部分差别。c896 的 +0.4% / +1.3% 不能直接搬到 c1152。

**★37（推荐，替换 12.2 里撤回的那条）：测一次再决定。** 在 E15（v3-190）的队列末尾加一轮"u16 去掉这两项 @ c1152"（P 不加 `--scheduling-policy shortest_prefill_first`，UMBP 不加 `lookup_prefetch_limit`，其他与 u16 完全相同），和它前面同一台机器的 u16 默认轮比较。多用约 2 小时机时，预计 09:30 前后出结果。结果在 ±1% 以内，就说明这两项对吞吐不是必需的，第四档暂停；明显下降，说明它们在 c1152 下是必需的，第四档（改写到 #73258）值得做。结果看起来异常时，分析原因后再补一轮。
其他选项：不测，u16 和最终镜像照旧带着它们，第四档暂停；或者不测，直接做第四档。

### 12.5 ★37 实验方案：u16 去掉最短 prefill 优先和预取 @ c1152（你 04:5x 同意；04:58 已排队：作业 423802，队列 E17，固定 v3-190，等 423137 结束后开始）

- arm：`w-up/arms/u16-nospf.sh` = `u16-dmo.sh` 去掉 P 的 `--scheduling-policy shortest_prefill_first`（回到 vLLM 默认 fcfs），`UMBP_EXTRA_JSON` 置空（`lookup_prefetch_limit` 回到默认 0，即关闭；#72397 文档写明默认 0）。kit 的 recipe 本身不设这两项（已查 `kit-up/.../engine/leg.sh`，`UMBP_EXTRA_JSON` 为空时连接器配置里不加任何字段）。
- 核对（实测，在登录节点只 source 两个 arm，不起服务）：去掉的只有这两项。P 参数变成 `--compilation-config {"cudagraph_mode":"NONE"} --max-num-batched-tokens 32768 --long-prefill-token-threshold 8192`；D 参数、P/D 环境变量、覆盖文件挂载、GMU、投机设置逐字节相同。
- 条目：`w-up/tmp/030-u16-c1152-nospf.sh`，和 E15 的 `020-u16-c1152-default.sh` 只差 `ARM=` 一行。
- 机器和时间：E15 作业 423137（v3-190）时限 6 小时，到 08:43 左右结束。020 默认轮大约 07:10 跑完，剩下约 93 分钟，排不下 200 分钟的条目，所以另开队列 E17，提交一个固定在 v3-190、等 423137 结束才开始的作业：
  `sbatch -A amd-agentx -q amd-burst-qos -t 6:00:00 -J lyl-dsv41-q-E17 -w crsuse2-m2m-v3-190 --dependency=afterany:423137 --export=ALL,QUEUE=E17,RESUB=4 run_queue.sbatch`
  `RESUB=4`：机器检查不通过时不自动重提（重提会去掉 `-w`、换到别的机器，那样就不是同机对比了）。
- 预计：07:10 前后开始，节点准备约 15 分钟，09:40 前后出结果。
- 资料包：`crusoe-w-up/queue-E/E17/010-u16-c1152-nospf.sh`，arm 链在 `crusoe-w-up/arms/`（`u16-nospf.sh` → `u16-dmo.sh` → `u13-lpt.sh` → `u12-full.sh`）。
- 比较：和 E15 的 020（同一台机器、紧挨着的前一轮）比整小时吞吐、1200–2400 s 稳态窗口吞吐、TTFT 平均和 p90、P 排队时间、P 每卡等待数、D 在跑数和 KV、一轮总时长。确认 `prefill.cmd` 里没有 `shortest_prefill_first` 和 `lookup_prefetch_limit`。
- 和 020 不完全相同的地方（事实）：新作业会重新做节点准备（页缓存多时跑 node_prime），分到的 4 张 GPU 和同机的其他作业也可能不同。用 P 满步耗时和 KFD 撤队列量来判断节点状态是否可比。结果看起来异常，分析原因后再补一轮默认 u16。

### 12.6 E14 / E15 结果：u16 @ c1152，P 用静态 HIP 队列 vs 默认（08:05 写）

两台机器都是先跑静态（P 设 `DEBUG_HIP_DYNAMIC_QUEUES=0`），再跑默认，其他完全相同。数字来自 `w-up/logs/summary.log`、各轮 `analysis/compare.txt`、`analysis/steplog.txt`，P 满步按 15 分钟窗口用 `scripts/steplog_windows.py` 算。

| | v3-217 静态（E14/010） | v3-217 默认（E14/020） | v3-190 静态（E15/010） | v3-190 默认（E15/020） |
|---|---|---|---|---|
| 整小时 tok/s/GPU | 723,515 | 856,251 | 800,093 | 839,043 |
| 稳态窗口 1200–2400 s | 759,318 | 884,309 | 822,724 | 850,417 |
| P 满步中位数（两卡） | 553 / 554 ms | 445 / 445 ms | 448 / 448 ms | 443 / 443 ms |
| P 每卡等待平均 / P 排队时间平均 | 235 / 20.2 s | 48 / 3.4 s | 36 / 2.6 s | 46 / 3.2 s |
| D 每卡在跑平均 / KV p50 | 254 / 0.61 | 379 / 0.93 | 402 / 0.98 | 384 / 0.94 |
| D 拟合（rank0） | 23.1 + 0.122 ms×请求 | 23.4 + 0.120 | 21.4 + 0.139 | 22.1 + 0.127 |
| KFD 撤队列（≥500 ms，整轮） | 108 次 / 383.6 s | 100 次 / 135.0 s | 214 次 / 292.8 s | 205 次 / 276.3 s |
| 页迁移 / 规整停顿 | 2,062 万 / 24,887 | 618 万 / 8,189 | 1,155 万 / 19,185 | 833 万 / 16,199 |

实测：
- v3-190：静态和默认的 P 满步一样（448 对 443 ms，+1%），P 排队还略少。整小时吞吐 −4.6% 来自 D：D 每请求的斜率 0.139 对 0.127 ms，同请求数下每步更慢。D 没有设这个变量，所以这一差别和静态队列无关。
- v3-217：静态时 P 满步每个 15 分钟窗口都慢约 100 ms（第一个窗口 522 对 418 ms，之后 537–568 对 438–470 ms），P 成了瓶颈（每卡等待 235，排队 20 s），D 吃不饱，吞吐 −15.5%。同一轮的页迁移和规整停顿是默认轮的 3 倍，撤队列时间 383.6 对 135.0 s。
- 默认轮两台 839k / 856k，与昨天 v3-183 的 u16（842,331）一致。

推断：
- 在 PD 部署里 P 只做 prefill，不会进入"跑过 decode 之后变慢"的状态（§0 #72394 那一行，ABA 是同一服务先后跑 prefill 和 decode）。所以静态队列在 P 上没有可拿的收益，v3-190 的结果与此一致。
- v3-217 的慢可能来自静态队列，也可能来自节点状态（两台都是静态先跑，v3-217 静态轮的规整量是默认轮的 3 倍）。没有拆开。两种解释都指向同一个做法：部署里不设静态队列。所以不再补一轮去拆它。

**★38（推荐）#72394 怎么收尾：** 部署保持默认 HIP 队列，不加任何环境变量；PR 正文按"切分的通信用普通流"重写（代码已在 PR 分支 2f49451bbe 上），写明默认动态队列下同一服务先 decode 后 prefill 时收益会消失（§10.15–10.20 的实测）和 PD 部署里 P 不受影响（本节）；ROCm 的队列分配问题另写一个 issue 给 ROCm/rocm-systems，附探针日志，不在 vLLM 里改代码。正文改好后先给你看再更新。

### 12.7 E17 被抢占（08:2x 写）

- 实测：作业 423802 07:09 在 v3-190 上开始，正式 c1152 07:39 开始，08:09:57 被抢占（`sacct` 状态 PREEMPTED），这一轮作废。v3-190 随后被另一用户的 8 卡作业（amd-burst-qos，时限 4 小时，08:10 开始）整机占用。
- 监控 `watch_up4.sh` 08:10 就打出了"PREEMPTED?"和"IDLE"，但那个实例是上一个会话起的，只写终端、不通知我，所以 13 分钟后我才看到；05:00 E14/E15 出结果时也是同样原因没有及时分析。08:24 另起了一个会通知我的实例（抢占、空闲、卡住、条目开始/结束、失败、AgentX 结果、作业状态变化）。
- 08:23 已按规则把条目放回 `queue/E17/`，重新提交作业 424194（固定 v3-190，等资源）。v3-190 最晚 11:57 前后释放，那样结果在 14:30 前后。
- 09:4x 你的决定（我 08:3x 提问，09:4x 收到回复；条目 09:43 写好，作业 09:44:14 提交）：换一台空闲机器，同一个作业连跑两轮，两轮都是去掉这两项的 u16；第一轮缩短（节点首轮总是偏慢）；agentx QOS 方便就用它。
  - amd-agentx-qos 这时不方便：组额度 10 个节点已用满，另一用户以 QOSGrpNodeLimit 排队，所以仍用 amd-burst-qos（被抢占时作业直接取消）。
  - 取消了 424194，E17 的条目移到 `queue-replaced/E17/`。
  - 队列 E18（作业 424588，不固定机器）：010 = 预热轮，`DURATION=1200 WARMUP_PER_LANE=1`（AgentX 计分 20 分钟、每条 lane 1 个预热请求），不计成绩；020 = 正式轮，和 E17 的条目逐字相同。条目在独立子 shell 里跑，010 的 `DURATION` / `WARMUP_PER_LANE` 不会带进 020（`scripts/queue_loop.sh` 的 `( ... )`）。
  - 正式轮和三轮 u16 默认比：E14/020（v3-217，856,251）、E15/020（v3-190，839,043）、UA/030 r2（v3-183，842,331）。是跨机器比较，节点差要用 P 满步耗时、D 拟合和 KFD 撤队列量来判断。
  - 资料包：`crusoe-w-up/queue-E/E18/`。
  - 09:45 实测：作业 424588 在等资源，调度器估计 11:22 开始。看起来空闲的机器都在别的分区（amd-di-exp、amd-aig-sw-shared、amd-aifw-sglang-ci），我们的分区没有空闲机器。按 11:22 开始算，节点准备约 15 分钟、预热轮约 65 分钟、正式轮约 130 分钟，结果在 14:50 前后。

### 12.8 E18 结果：u16 去掉最短 prefill 优先和预取 @ c1152（16:2x 写）

作业 424588 在 v3-186 上 10:06 开始：010 预热轮（不计成绩）11:33 结束，020 正式轮 13:39 结束。监控 13:39 就报了结束和"IDLE"，但我那时不在进行中的一轮里，通知没能叫醒我，所以 16:18 你问起时才分析，机器从 13:39 起空着。
正式轮核对：`prefill.cmd` 里没有 `shortest_prefill_first` 和 `lookup_prefetch_limit`；计分阶段 95,518 个请求，3 个错误（0.003%）。

和三轮 u16 默认（都带这两项）比，跨机器（实测，各轮 `analysis/compare.txt`、`steplog.txt`，P 满步用 `scripts/steplog_windows.py`）：

| | 去掉两项（E18/020，v3-186） | u16 默认（E14/020 v3-217 · E15/020 v3-190 · UA/030 r2 v3-183） |
|---|---|---|
| 整小时 tok/s/GPU | 826,862 | 856,251 · 839,043 · 842,331（均值 845,875） |
| 稳态窗口 1200–2400 s | 876,035 | 884,309 · 850,417 · 878,236（均值 870,987） |
| 客户端 TTFT 平均 / p50 / p90 | 9.01 / 7.11 / 17.83 s | 5.62–6.21 / 3.65–3.93 / 8.90–10.52 s |
| P 排队时间平均 | 6.76 s | 3.44 · 3.22 · 4.00 s |
| P 每卡等待平均 | 92 | 48 · 46 · 56 |
| 客户端一轮总时长平均 | 35.25 s | 33.05 · 33.98 · 33.90 s |
| D 每卡在跑平均 / KV 平均 | 351 / 0.79 | 379 / 0.85 · 384 / 0.87 · 378 / 0.85 |
| P 满步中位数 | 450 ms | 445 · 443 · 456 ms |
| KFD 撤队列（≥500 ms，整轮） | 157 次 / 691.0 s | 100 / 135.0 s · 205 / 276.3 s · — |

实测：
- 去掉后 P 排队翻倍（6.8 s 对 3.2–4.0 s），TTFT p50 和 p90 都约为 1.7–2.0 倍，一轮平均总时长长 3.7–6.7%；D 同时在跑的请求少了约 30 个，KV 使用率从 0.85–0.87 降到 0.79，D 吃不饱。
- 整小时吞吐比三轮默认低 1.5–3.4%（比均值低 2.2%）；稳态窗口比均值高 0.6%，在三轮默认的范围内（850k–884k）。
- 没有跑崩，错误率 0.003%。
- 这台机器的 P 满步和默认轮相同（450 对 443–456 ms），但 KFD 撤队列时间是默认轮的 2.5–5 倍。

推断：
- 机理和 c896 时一致，只是方向反过来：P 饱和时，最短优先缩短了平均排队，请求更快到 D。去掉后 P 排队变长、D 吃不饱，所以吞吐下降。c1152 下 P 排队比 c896 长，所以影响比 c896 的 +0.4% / +1.3% 大。
- −2.2% 是跨机器比较，这台机器的撤队列更多，会让它偏低一些；稳态窗口没有差别。可以确定的是 TTFT 和 P 排队的变化（远大于机器间差异），吞吐的影响在 0 到 −3% 之间。
- 对照 ★37 定的标准（±1% 以内暂停第四档，明显下降就做）：整小时 −2.2%、TTFT 约翻倍，我判断这两项在 c1152 下是需要的。

**★39（推荐）：** u16 和最终镜像继续带着这两项；第四档值得做：#72396 按 #73258 的接口改写成一个策略类（作者在 Yiranwu/vllm#2 的预览里已经这样做过），#72397 先拆出连接器 API，再按预览里的 `prefill_estimator.record_lookup` 思路改。PR 正文补上这组 c1152 数据。改代码前先给你看方案。

### 12.9 剩余工作和推荐顺序（12-15 16:2x 写，★40）

现在没有作业在排队或运行。等你决定的：★38（#72394 收尾，§12.6）、★39（最短 prefill 优先 / 预取，§12.8）、★33（aiter #7997，§6.1）、cookbook TP2 检查（可选）。

| 顺序 | 工作 | 要不要机器 | 前提 |
|---|---|---|---|
| 1 | §0 汇总表更新到最新实测（#72394 那一行还写着"E14、E15 进行中"；加上 E18） | 不要 | 无 |
| 2 | #72388 正文：合入 #71277 新头 4c0326a69a、DSV4.1 显式打开 85c11d3d79、测试 helper 改新签名、单测结果、ABA prefill +16.9%（数字从原始日志重新取） | 不要 | 改好先给你看 |
| 3 | #72394 正文：按"切分的通信用普通流"重写；ROCm 队列分配问题写 issue 草稿 | 不要 | ★38；改好先给你看 |
| 4 | aiter #7997：建 `llying-001/aiter` fork，推本地 cee731e16（F1/F2/F4 已改），在 #7997 回复维护者和作者 | 不要 | ★33 |
| 5 | 第四档：先写方案（#72396 改成 #73258 上的策略类；#72397 先拆连接器 API），给你看后再改代码；改完推 fork 实验分支，c1152 整轮对比"现有实现 vs 新实现"（同一作业连跑，第一轮缩短） | 方案阶段不要；对比要 1 台 | ★39 |
| 6 | decode MoE 重叠：加按批大小的门槛（小批量 −3.8%），ABA 确认后再问你是否开 PR | 1 台（ABA） | 你同意开新 PR |
| 7 | 最终镜像组成、英文 PR 草稿 | 最终镜像要 1 台跑整轮 | 5、6 的结果 |

**★40（推荐）：** 先做 1–3（不用机器，约 1–2 小时，正文先给你看）；同时写第 5 项的方案。第 5、6 项代码就绪后再申请机器，避免拿了机器空等代码。有作业在跑时，我不结束这一轮，一直等监控事件（每次最多等几十分钟），作业一结束就分析、排下一项。

### 12.10 你 16:2x–16:32 的决定、新规则与自主推进计划（16:3x 写）

**你的决定：** ★40、★38、★39、★33 都选推荐方案（16:2x）。16:30：先自主推进，需要你选择的地方在文档里重点标注，12 小时后 review。16:32：节点首轮计分不能用，记入长期规则。

**新规则（已记录）：** 每个作业在节点上的第一轮（含抢占后重提的第一轮）偏慢，只当预热（可缩短），A/B、ABA 都排在预热之后；分析旧数据先查是否首轮。写进了 `/shared_nfs/liyingli/vllm-pd-dpsk/.cursor/rules/experiment-first-round.mdc`（每次会话自动加载）和 `HANDOFF-PROMPT-1214-crusoe.zh-CN.md` 的"必须遵守"。实测依据：v3-183 u16 首轮 794,702 对第三轮 842,331；E18 预热轮 719,522 对正式轮 826,862。

**按新规则复查旧结果（实测，`w-up/logs/summary.log` 的 START 行）：**
- E14（v3-217）、E15（v3-190）的第一个条目都是 `010-u16-c1152-pstatic`，静态那一轮正好是作业首轮。所以 §12.6 的"静态 −4.6% / −15.5%""P 上没有可拿的收益"都不能用，★38 里"部署保持默认队列"的依据作废。两轮默认（E14/020、E15/020）是第二轮，可以用（§12.8 用的就是它们）。
- UA（v3-183）：u16 第一轮 794,702 是首轮，之前的对比已经只用 k50old（第二轮）和 u16 第二轮（第三轮）。
- E18：有预热轮，正式轮不受影响（但仍是跨机器比较）。

**E19（16:34 提交，作业 425664，v3-213，amd-agentx-qos 不可抢占，时限 11 小时）：同机重测 P 静态队列。**
- 条目：`005-u16-c1152-warm`（默认 u16，AgentX 缩短到 1200 s，不计分）→ `010` 默认（A1）→ `020` P 用 `DEBUG_HIP_DYNAMIC_QUEUES=0`（B）→ `030` 默认（A2）。010 / 030 与 E14/020 逐字相同，020 与 E14/010 逐字相同（只多一行说明）。
- 预计：预热约 1.5 小时，之后每轮约 2 小时，全部约 00:40 结束。
- 判读：B ÷ (A1, A2 的平均)；A2 ÷ A1 是漂移。同时看 P 满步、P 排队、D 每卡在跑、撤队列时间。B 比两轮 A 都高且超出漂移 → 静态队列对 PD 的 P 有收益，部署和 #72394 正文都要写；否则维持默认。
- #72394 的正文先只改"切分的通信用普通流"那部分，部署建议等 E19 结果再写。

**监控：** 新脚本 `w-up/scripts/wait_event.sh`：后台跑 watch_up4，遇到条目结束、失败、停滞、抢占、暂停、没有作业、队列只剩最后一条、作业状态变化就打印 `EVENT` 并退出。我在这一轮里一直等它，不结束这一轮；每次事件处理完再重新挂上。

**接下来的顺序（不用机器的先做，E19 跑着）：**
1. #72388 正文草稿（数字已从原始日志重新取：单测 63 passed、ABA prefill +16.9%，见 §12.11）。
2. #72394 正文草稿（普通流部分）+ 给 ROCm 的 issue 草稿。
3. aiter：建 `llying-001/aiter` fork，推 cee731e16 分支；#7997 的回复写草稿。
4. 第四档方案（#72396 → #73258 的策略类，#72397 拆连接器 API），然后在 fork 实验分支上写代码、跑单测。
5. §0 汇总表更新。
6. decode MoE 重叠的批大小门槛排在第四档之后（理由：列块重排是永久的，门槛以下没有原布局可用，要另想办法，见 §10.6；而且开不开新 PR 还没问你）。

**★41 待你确认：对外发布的东西先不发，等你 review。** 自主推进期间，PR 正文更新、在别人的 PR（aiter #7997）上留言、给 ROCm 提 issue，都只写草稿，放在 `crusoe-w-up/pr-bodies/` 并在本节列出，不发布。理由：你的规则是"更新 PR 前先把数据给用户看"，对外的话发出去收不回来。代码只推 fork 实验分支，不推 PR 分支。如果你希望我直接发布，回来后告诉我。

### 12.11 #72388 正文草稿、aiter fork 和 #7997 回复草稿（16:4x 写，都没发布，★41）

**#72388 正文草稿：** `crusoe-w-up/pr-bodies/72388-draft-1215.md`（现在的正文存为 `72388-before-1215.md`）。
- 改动：开头改为"合入了 #71277 当前头 4c0326a69a（376a27919f）"，给出相对 #71277 的对比链接 `4c0326a69a...85c11d3d79`，写明合入 main 44d 时 `naive_dp_ep.py` 的冲突怎么解决；Motivation 加上"DSV4.1 没有设 `allow_mxfp4_dispatch`"；Modifications 按现在的代码重写（`use_mxfp4_dispatch` 接收窗口、`mxfp4_dispatch_tokens`、DSV4.1 的显式打开、测试和 CI 不再单独加步骤）；Result 换成 2580a7e8f8 的单测和端到端 ABA；"待补"一句删掉；原型数据移到折叠段；提交说明缺 `Co-authored-by` 的三个跟进提交写进 checklist。
- 数字（实测，都从原始文件重新取过）：单测 `cr-UB1-012-unit-44d-b-1214T0816-pr72388/unit-pr.log` 63 passed、ruff 0.17.2 通过；ABA `cr-UB2-060-aba-72388-dmo-1214T1011/p1` 的 JSON：prefill 77,162 / 90,017 / 76,851（+16.9%，漂移 −0.4%），decode 7,783 / 7,696 / 7,687（−0.5%，−1.2%），decode512 24,836 / 26,064 / 25,043（+4.5%，+0.8%），全部完成、0 失败；gsm8k 0.961 / 0.964 / 0.964；接受长度 2.554 / 2.547 / 2.560。挂载的 8 个文件与 2580a7e8f8 逐字节相同（已比对）。这次 ABA 不是作业首轮（同一作业之前跑过单测和其他条目），漂移 −0.4%。
- 相对误差表是旧头 2da8be31bd、旧镜像上测的，草稿里写明了；同样的比较由 GPU 测试在 2580a7e8f8 上检查（上限 5e-3，通过）。

**aiter（★33 A）：**
- 已建 fork `llying-001/aiter`（16:38），已推 `llying/sparse-mla-fused-q-rope` = cee731e169（rebase 到 aiter main c2f0c639c 的 a2a670858，作者仍是 Fangzhou Ai，后面 4 个我们的提交）。没有开 PR。
- 逐条对照维护者 4 条意见的"完成标准"（实测，查代码）：F1 `q_scale` 只检查不转换；F2 参考侧只有 PyTorch（`_rope_cast_q` + `reference()` + `_inv_rope_ref`），没有 `sparse_mla_fwd`；F3 `q_norm_eps` / `q_raw_norm` 已删；F4 `qcs_stride` 在 kernel 名里。都达标。
- GPU 单测（12-14，作业 419966，`cr-UB1-070-unit-rope-1214T1147-aiter`）：带分支文件 125 passed、62 deselected；镜像原样 37 failed（镜像没有这个功能，预期）。
- 没做到：aiter CI 的 black 26.10.1 / ruff 0.16.0 检查。登录节点没有 pip，建临时环境的命令被权限设置拦了，我没有绕过；放进下一次计算节点作业里跑。
- #7997 回复草稿：`crusoe-w-up/pr-bodies/aiter7997-comment-draft-1215.md`。逐条说明 F1–F4 的改法和提交号、测试结果，请作者合入或给推送权限；"2 个工作日内无回复就开新 PR、注明 supersedes #7997、保留作者身份"的日期留空，发布时按发布日填。

### 12.12 第四档：最短 prefill 优先改到 #73258 的 Ordering 上，连接器前瞻重写（17:0x 写，★42 待你看）

**先说明：** ★39 你选的是"先看方案再改代码"，16:30 你又让我按推荐方案自主推进。所以我先把代码写在了 fork 实验分支上，并排了整轮对比；PR 分支（#72396 / #72397）一个字没动。下面的方案和 ★42 是给你回来 review 的，不同意的话实验分支直接丢掉。

**背景（实测，查代码）：**
- #73258（Yiranwu，Draft，头 f49512d282）把调度策略改成 `Ordering` 类（`key`、`create_queue`、`refresh_queues`、`pick_victim` 等），FCFS 和 priority 都改写成 Ordering。
- 预览 Yiranwu/vllm#2（头 f3bce213d8，直接叠在 f49512d282 上）把最短 prefill 优先写成 `ShortestPrefillFirstOrdering`：每步刷新等待队列最前面 64 个（`REFRESH_TOP_K`）的排序键；等待超过 `shortest_prefill_first_max_wait`（默认 120 s）的请求排最前；外部命中由 `WaitingPrefillEstimator.record_lookup` 记录，`awaits_lookup` 表示"命中还不知道"。预览里写明上游走 #72396。
- 预览本身只在准入时问连接器。所以在被准入之前，排队中的请求的外部命中都是未知的，只能按到达顺序排在已知请求后面。在 PD 的 P 上（Mooncake 收请求、UMBP 存 KV），排队的请求几乎都没被问过，SPF 就排不准 UMBP 命中长的请求。旧 #72397 的做法是让策略自己调用连接器的前瞻接口。

**方案（推荐，已按此写代码）：**
1. 连接器接口（由旧 #72397 第 1 个提交改写）：新增 `KVConnectorBase_V1.lookahead_num_new_matched_tokens(request, num_computed_tokens) -> int | None`。它不阻塞：已知就返回准入时 `get_num_new_matched_tokens` 会给出的数，未知返回 None；默认实现返回 None，现有连接器行为不变。MultiConnector 转发给每个子连接器，规则与准入一致（第一个有命中的为准；有一个不知道就算不知道）。Mooncake 直接从 `kv_transfer_params` 回答，不需要查询。
2. 调度器发起前瞻（新写）：Ordering 加类属性 `connector_lookahead`（默认 0）。有连接器、而且本步能准入 prefill 时，调度器在 `refresh_queues` 之前，从等待队列里按到达先后挑最多 `connector_lookahead` 个命中仍未知的请求，用块对齐后的本地命中去问连接器；已知的结果用 `record_lookup` 记下，和准入时一样减去 SWA 回放窗口。SPF 设为 64（和它的刷新窗口一致）；FCFS 和 priority 为 0，从不提前问。这样做的理由：Ordering 只管排序、不接触连接器，问谁由调度器决定，和准入时的调用方式一致，#73258 的接口也不用改。
3. UMBP 预取（旧 #72397 第 2 个提交，原样保留）：前瞻时发起池查询，准入时直接用它的结果。开关是 `lookup_prefetch_limit`（默认 0，关闭）和 `lookup_prefetch_ttl_s`（默认 2 s）。
4. 测试：调度器测了 4 种命中组合（都未知、都已知、长请求命中多、一个已知一个未知），外加 FCFS 不前瞻；Mooncake 测了前瞻值等于准入计数；MultiConnector 和 UMBP 的测试沿用旧 #72397。

**代码（实测）：** fork 实验分支 `llying-001:llying/exp-t4-on-899943466`，头 a3546d60f7。
- 基底：899943466 + 现在镜像的 PR 栈（去掉旧 #72396 / #72397 的 4 个提交）+ #73258 的 7 个提交 + 预览的 4 个提交。cherry-pick 保留了原作者 Yiran Wu。预览第 1 个提交在 899943466 上有一处冲突，我按预览的意图解决：保留 `record_lookup` 调用，去掉这个基底上不存在的 `defers_hit` 段。
- 我们的 4 个提交，都带 `Co-authored-by: Claude` 和 Signed-off-by：
  - 1a9802c2fa 连接器接口：由 373db1bb5f 改写，去掉了旧策略调用的部分。
  - f4f8084559 UMBP 预取：cbb8df196c 原样。
  - 7a79e4f760 调度器前瞻：新写。
  - a3546d60f7 Mooncake 前瞻测试：新写，只改测试，所以不进镜像。

**镜像和整轮对比（排队中，作业 425713，crsuse2-m2m-v3-001，16:58 开始）：**
- 新开了一个 Infera worktree `/shared_nfs/liyingli/vllm-pd-dpsk/kit-t4`（3e836a927 加 20b31117e：把 vllm-prs.txt 的 #72397 那一行换成上面的分支）。这样不碰 E19 正在用的 kit-up。镜像 tag 是 `infera-vllm-dsv41:20b31117e8d0-nc0e35334-m89994346-p95daf6e5`；我用同样的算法对现有 u16 镜像算出 p2d4969d1，和实际一致。
- 队列 T4：
  - 000 构建加检查（`w-up/scripts/t4_build_unit.sh`）：VLLM_BUILD_INFO 是 32 个提交；镜像里的 22 个 vllm 文件和分支逐字节相同；u16 和 rope 的 overlay 基准文件和镜像相同；保存 tar。然后跑 vLLM 单测，共 16 个文件（调度器、前缀缓存、DP prefill hold、MultiConnector、UMBP、Mooncake 等），ruff 0.17.2 检查 4 个提交改到的文件，aiter 3 个文件用 black 26.10.1 / ruff 0.16.0 各查一次（分支和 aiter main 都查，补上 §12.11 没做的那项）。构建或镜像检查失败会写 `queue/T4/PAUSE`，后面的轮次不跑，作业结束。
  - 005 预热：用第四档镜像，同时也是新调度代码第一次上负载，不计分。
  - 010 u16 镜像（A1）→ 020 第四档镜像（B）→ 030 u16 镜像（A2）。三轮的条目除了镜像那两行之外逐字相同：同样的 `--scheduling-policy shortest_prefill_first`、UMBP `lookup_prefetch_limit 8`、u16 的 overlay。我核对过：这两个版本改到的文件和 u16 的 overlay 文件没有重叠。
  - 判读：B ÷ (A1, A2 的平均)，A2 ÷ A1 是漂移；另外看 P 排队时间和 TTFT，那是 SPF 起作用的地方。B 不低于 A（在漂移范围内），第四档就可以替换旧提交进最终镜像。
  - 时间：作业开始后约 9 小时（准备约 15 分钟，构建加单测约 40 分钟，预热约 1.5 小时，每轮约 2 小时，按 E14 / E18 的实际时长估）。
- 这一组不包括"新 SPF 对比 FCFS"，也就是 #72396 / #72397 自己的"main vs main + PR"数据。原因是 5 轮要 13 小时以上。E19 结束（约 00:40）、腾出槽位后，再看是用那个槽位做这一组，还是做 E19 需要的复测。

**正式 PR 形态还差一步（实测，17:00 试过）：** 预览直接叠在 #73258 头上，而那个头比 899943466 新 673 个提交。我在 f3bce213d8 上试 cherry-pick 我们的提交：连接器接口那个提交在 `test_multi_connector.py` 有冲突（新 main 在同一位置加了上千行测试）。另外有一处语义要重新定：新 main 的 MultiConnector 加了"区间加载"模式，准入时的命中可以由几个子连接器拼起来，比任何一个子连接器单独的命中都长；`get_num_new_matched_tokens` 也可能返回 None（查询未完成）。前瞻在这个模式下返回什么要另外定义。推断：返回各子连接器里最长的命中，作为准入值的下界，比较稳妥。这一步排在 T4 单测结果出来之后做，还要在新 main 对应的镜像上跑单测。

**★42 待你看（我先按推荐推进，只做到 fork 实验分支和草稿）：**
1. **方案本身**：Ordering 加 `connector_lookahead`，由调度器发起前瞻，而不是让 Ordering 直接调用连接器（旧做法）。推荐前者，理由见上面第 2 点。
2. **#72396 怎么更新**（推荐）：分支上加一个合并提交，它的内容（树）等于"#73258 头 + 预览 4 个提交"，然后正文写明叠在 #73258 上。这和 #72388 合入 #71277 头的做法相同，不需要 force-push，也不用关 PR；vLLM 是 squash 合并，旧提交留在历史里不影响。预览代码是 Yiranwu 写的，提交保留他的作者身份，正文里要写明，并请他确认。备选：请 Yiranwu 自己开 PR，然后把 #72396 标成 superseded。不过按你的规则不关 PR，这样 #72396 会一直挂着。
3. **#72397 怎么拆**（推荐）：仍然是一个 PR，叠在新的 #72396 上，按 4 个提交分开（连接器接口 → UMBP 预取 → 调度器前瞻 → 测试）。审阅者如果要求，再把连接器接口单独拆成 PR。不一开始就拆的理由：单独的连接器接口在 main 里没有调用方，审阅者通常不收没有调用方的接口。更新方式和第 2 点一样，用合并提交。
4. **对外发布**按 ★41：正文草稿等 T4 结果出来再写，放进 `crusoe-w-up/pr-bodies/`，不发布。

### 12.13 decode MoE 重叠的批大小门槛：为什么不能只加门槛，有哪几条路（17:1x 写，★43 待你选）

**现状（实测，查代码：`src/up/dev/dmo`，exp/dmo 1ce87287e1）：**
- 已经有门槛：`VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_MIN_TOKENS`，默认 1024，按各卡 token 数之和算。门槛以下的步不做重叠，但 GEMM2 照样按列块算，算完再拷回 `[M, H]`，然后走原来的 combine（`_gemm2_in_column_blocks` 里 `combine is None` 的分支）。
- 原因：w2 和它的 scale 在加载时被永久重排成列块布局（`rearrange_column_blocks_`），按列块排、跨专家连续。原始布局已经不存在，门槛以下没法调用原来那一次完整的 GEMM2。
- E1 的数据（§10.6）：每卡 32 并发 −3.8%。这时每步 token 数在门槛以下，走的就是"列块 + 拷回"，所以这 3.8% 是列块布局本身的代价。decode512 −4.3%，每步超过 1024 token，走的是重叠路径，也是净损失。生产 decode 批大小（dwave720，每卡约 360 个请求）+2.3%。
- AITER 一侧（实测，查 aiter 源码 `aiter/ops/flydsl/moe_kernels.py` 的 `_flydsl_moe_stage2_impl`）：能用 `_stage2_override` 的只有 FlyDSL 的 MXFP4 stage2。它从 `w2.shape` 取专家数和 model_dim，按连续布局寻址，其中一条路径还会对 w2 做 `.contiguous()`。所以"在原始布局上取列块视图"（专家之间的步长不连续）不能直接传给它。

**几条路：**
| | 做法 | 代价 | 我的看法 |
|---|---|---|---|
| G1 | 给 AITER 的 FlyDSL MXFP4 stage2 加"专家步长"（或"只算输出列 [n0, n1)"），权重和 e8m0 scale 都要支持。vLLM 去掉永久重排，在原始布局上按列块算；门槛以下调用原来那一次 GEMM2，没有任何代价，门槛就能按实测的分界点设 | 要开 aiter 新 PR，等 aiter 发版之后 vLLM PR 才能用；kernel 改动要 aiter 维护者认可 | 上游最干净的做法；周期长 |
| G2 | 不改 AITER：保持现在的实现，开关默认关闭（本来就是）；PR 里写清楚只适合大批量 decode（例如 PD 的 decode 实例），小批量和混合步会变慢，附 E1 的数据；PR 以 Draft 形式开 | 上游可能不收"会让小批量变慢的开关"；门槛的意义有限 | 能最快拿到审阅意见 |
| G3 | 两种布局各存一份，门槛以下用原始布局 | 实测计算（按模型 config：384 专家、hidden 5120、moe_intermediate 2304、fp4、40 层）：w2 每层 2.26 GB + scale 0.14 GB，每张卡多占约 96 GB（DP2 不开 EP，每卡存全部专家） | 不可行 |
| G4 | 先测分界点：纯 decode（不混 prefill）在每卡 64 / 128 / 256 / 360 个请求下各做一组 ABA，找出重叠从什么批大小开始划算 | 1 台机器约 2–3 小时（4 组负载） | G1、G2 都需要这个数据来定门槛默认值 |

**★43 推荐：** 先做 G4，等有空的槽位再排。我不会挤掉 E19 和 T4 去跑它，最早是 E19 结束（约 00:40）之后，和"新 SPF 对比 FCFS"那组二选一，到时看哪个更急。拿到分界点后，PR 按 G2 开 Draft，附上分界点和建议的门槛；同时把 G1 作为改进方向，写进 PR 正文，并去 aiter 问维护者。开新 PR、在 aiter 开 issue 或 PR，都要你点头之后才做（★41）。

### 12.14 17:0x–17:35 两个作业重排：v3-213 内存不够；T4 的一项检查是我写错了（17:4x 写）

**E19 在 v3-213 上三轮全部无效，已换机器重排（实测）。**
- 作业 425664 的预热轮（005）、A1（010）、B（020）每轮起栈后都判无效，没有负载数据，每轮 13–15 分钟就退出。原因：prefill 和 decode 的 Engram host table 都没能用 HIP VMM 内存，退回到了 /dev/shm。报错是 `NUMA node 0 fell below its 68.9 GiB reserve after 44.0 of 94.4 GiB`（vLLM 的 `rocm_host_memory._check_reserve`：表要放在 GPU 所在的 NUMA 节点，按节点总量的 5% 留保留线）。
- 这台机器本身就不一样。作业开始时 node_ok 记的整机可用内存：v3-213 是 2454 GB；以前每个作业的节点都是 2647–2658 GB（作业 419782、423136、423137、423802、424588），T4 的 v3-225 是 2650 GB。少的约 200 GB 是什么占的没查到，起栈前也没有别的作业或容器。以前所有轮次都没出现过 Engram 退回 /dev/shm（查了 E1x、UA、UB 的 prefill / decode 日志）。
- 在机器上看到的（17:1x，第二轮跑着时）：NUMA 节点 0 只剩 8.8 GB 空闲，Shmem 371 GiB（就是退回 /dev/shm 的 Engram 表），另外约 980 GiB 不在页缓存和匿名内存里（应是 UMBP 池和引擎的 HIP VMM / GTT 内存）；NUMA 节点 1 空闲 818 GB。
- 处理：给 E19 放了 PAUSE，020 判无效后作业在 17:31 结束（容器由作业的 trap 清掉）；v3-213 加进 `exclude_nodes.txt`；005 / 010 / 020 原样放回队列（旧文件在 `queue/E19/done/old/`），17:33 重新提交为**作业 425771，落在 v3-072**（可用 2648 GB）。预热不计分，三轮 ABA 照原计划，估计 01:00–01:30 结束。
- `node_check.sh` 的 node_ok 多打一行各 NUMA 节点的可用内存（和 vLLM 同一个算法：空闲 + 文件页 + 可回收 slab）。只记录，不据此拒绝节点：好节点上的数值才开始收集（v3-225：1335 / 1329 GiB；v3-072：1338 / 1332 GiB），门槛要等数据够了再定。

**T4 作业 425713 在构建完后就结束了，原因是我写的检查条件有错，已改正重排（实测）。**
- 镜像构建成功（8 分钟，tag 对，VLLM_BUILD_INFO 32 个 PR 提交，前瞻提交和切分通信流修复都在），镜像里的 vllm 文件和 t4-try 逐个比对，没有不同。但我设的"t4-try 列出的文件数要大于 20"不对：`git diff --name-only 605ece3572 a3546d60f7 -- vllm` 实际是 19 个。这一项失败会写 `queue/T4/PAUSE`，作业在 17:20 结束。
- 改成"正好 19 个"，脚本整体重新审了一遍；000 放回队列，17:22 重新提交为**作业 425757，落在 v3-225**（GPU 1–4；这台机器上还有别人一个 1 卡作业，ABA 三轮都在同一作业里，受到的影响相同）。T4 预计在 17:22 之后约 9–10 小时跑完。
- 17:36 重排的 T4（作业 425757，v3-225）又失败了：构建脚本的第一步是用 curl 调 GitHub API（`compare/<nightly>...<vLLM commit>`，不带 token），1 秒内返回 403；同样的构建 17:11 在 v3-001 上是通过的。我想在节点上查 GitHub 的限流状态，那条 curl 被权限拦了，没有绕过，所以"是限流"只是推断。处理：
  - 构建条目改名为 `002-build-unit.sh`，排在 `001-unit-t4up.sh`（用 nightly-44d 镜像，不需要构建）后面；
  - `t4_build_unit.sh` 遇到"1 分钟内以 403 失败"时，等 15 分钟再试，最多 4 次；
  - 17:40 重新提交（作业 425797 落到 E19 所在的 v3-072，按规则拒绝并自动重提为 425798，排队中）。

**#72394 的同机数据也是首轮，排了 E20 重测（17:4x，实测 + 一处推断）。**
- 查 summary.log 的 START 行：E2（v3-200 作业 421385）、E4（421770）、E5（422233）、E11（v3-217 422909）、E12（v3-190 422986）、E13（v3-036 422987）的计分条目，都是各自作业在那台机器上的第一个（也是唯一一个）条目。
- E2 / E4 / E5 是 a1 → b → a2 顺序跑，只有 a1 是首轮。从原始 json 重算 a2 ÷ a1（总吞吐）：E2 −2.9%～+2.0%，E4 −4.1%～+0.5%，E5 −3.4%～+0.8%，首段 a1 没有比 a2 慢。也就是说，c1152 整轮里的"首轮偏慢"在这类双卡单实例测试里没看到（实测）。只用 b ÷ a2 的话，#72394 的结论也不变（E2 GPU 组 1 prefill +22.8% / prefill1 +20.2%；E5 GPU 组 1 prefill1 +25.0% / prefill1b +25.8%）。
- E12 / E13 是基线和带 PR 两组同时跑、只跑 b 段，两组都在首轮。首轮对两组影响是否相同，是推断。按你的规则"首轮计分不能用"，#72394 正文要引用的静态队列数据（单独 +22%、生产配置 +7–10%）需要非首轮的复测。
- **E20（作业 425795，v3-225，amd-burst-qos 可抢占，时限 4 小时）：** `005` 预热（E12 的条目体原样，不计分）→ `010` E12 原样重跑 → `020` E13 原样重跑。条目体和 E12 / E13 逐字相同（diff 过）；E12 / E13 用到的全部覆盖文件（4 / 9 / 50 / 55 个）md5 和当时一致，`pr_aba5.sh`、spec、`env.sh` 之后都没改过。预计约 2 小时。被抢占的话，重提后第一轮要再加预热。
- E20 和 T4 原来所在的 v3-225 是同一台机器，T4 已经退出，不冲突。

### 12.15 12-16 03:1x：E19 / E20 / T4 结果，T4 作废及重排，逐个 PR 状态

**E19（作业 425771，v3-072，预热之后同机 ABA；只改 P 的 `DEBUG_HIP_DYNAMIC_QUEUES=0`，已在 020 的 prefill.cmd 里核对）：**

| | A1 默认 | B P 静态 | A2 默认 | B ÷ A 平均 | A2 ÷ A1 |
|---|---|---|---|---|---|
| AgentX 总吞吐 tok/s/GPU | 849,514 | 843,964 | 853,339 | −0.88% | +0.45% |
| 稳态窗口 1200–2400 s | 892,762 | 863,625 | 905,393 | −3.94% | +1.41% |

结论（实测）：整轮 PD 里 P 用静态队列没有收益（B 低于两轮 A）。★38 的推荐"部署保持默认队列"现在有非首轮数据支持。

**E20（作业 425795，v3-225，预热之后；E12 / E13 条目原样重跑；全部请求完成 0 失败）：**

| 带 #72394 ÷ 不带（两组同机同时，都设静态队列） | prefill1 | prefill1b | decode512 | prefill1c（decode512 之后） |
|---|---|---|---|---|
| #72394 单独（不带：104,519 / 105,588 / 24,360 / 106,103） | +23.7% | +24.2% | −2.5% | +23.8% |
| 生产 prefill 配置（不带：139,136 / 143,629 / 25,262 / 143,411） | +9.6% | +9.5% | −1.4% | +9.6% |

和首轮的 E12（+22.2 / +22.4 / −3.0 / +22.2%）、E13（+7.1 / +10.2 / −2.1 / +10.0%）结论一致。

**T4（作业 425798，v3-019）作废：三轮跑的都是 u16 镜像。** `pipeline_cr.sh` 先加载 `env.sh`，里面写死了 IMAGE = u16 镜像（p2d4969d1）。按设计只有 arm 文件能换镜像，我把 IMAGE 写在了队列条目里，被覆盖了。三轮的 up.log 都写着容器镜像 p2d4969d1（实测）。所以这组只能当作"同一配置三轮"的 A/A/A：847,534 / 844,730 / 849,497，中间一轮比两头的平均低 0.45%，这就是同机相邻轮次的噪声量级。E19 的 −0.88% 约是它的两倍，所以 E19 只能说"没有收益"，不能说"有损失"。
- 修正：新 arm `arms/t4-dmo.sh`（u16-dmo + 第四档镜像）和 `arms/t4-nospf.sh`（再去掉 SPF 和 UMBP 预取）。在登录节点按流水线的加载顺序空跑核对过：t4-dmo 拿到 p95daf6e5，参数和 13 个覆盖文件都和 u16 一样。
- 03:0x 提交两个作业（都在等 agentx QOS 的节点额度）：
  - **T4R（作业 427181）**：预热（第四档，不计分；也是新调度代码第一次上负载）→ u16 → 第四档 → u16。问题：第四档有没有比旧实现差。
  - **E21（作业 427182）**：预热 → 第四档关 SPF 和预取（fcfs）→ 第四档开 → 第四档关。问题：#72396 / #72397 按第四档形态，开和关差多少（即 PR 自己的"main 对比 main + PR"）。
- T4 的构建和静态检查有效：镜像 = t4-try 的 19 个文件，u16 / rope 覆盖文件的基准和镜像一致，vLLM ruff 13 个文件通过，aiter 分支 black / ruff 通过（aiter main 本身有一条 ruff 报错）。
- **单测无效（实测）：** 001（t4up）和 002 里共 591 处失败都是同一个错：离线（`HF_HUB_OFFLINE=1`）找不到 `facebook/opt-125m` 的配置。我们新加的 13 个测试也是这个错，没有跑到代码。要把模型配置挂进容器后重跑。

**逐个 PR 状态（12-16 03:1x，GitHub 状态用 gh 实查：8 个 vLLM PR 都开着、都是 Draft；aiter #7997 开着，不是 Draft）：**

| PR | 代码 | 性能数据（同机 ABA，非首轮） | 单测 | 正文 | 还缺什么 |
|---|---|---|---|---|---|
| #72388 MXFP4 dispatch | 已推（2580a7e8f8，12-15 03:44） | prefill +16.9%，decode512 +4.5%，decode −0.5%；gsm8k 0.961 / 0.964 / 0.964 | 63 passed | 草稿已写，未发布（★41） | 发布正文；依赖 #71277（别人的 PR）先合 |
| #72385 FP8 combine | 已推（938ddf9691） | prefill +5.3%，decode +0.3%，decode512 +1.2%；gsm8k 不变 | 8 passed | 未改 | 正文里的耗时表换成重测值（§10.22） |
| #72394 split AG/RS | 已推（2f49451bbe） | 静态队列下：单独 +23.7%、生产配置 +9.6%，decode512 −1.4%～−2.5%（E20）。默认动态队列下跑过 decode 后收益消失（E4 / E5 / E9） | 32 passed | 第一部分草稿 | ① 收益依赖 HIP 调试变量，代码层面试过的三种办法都更差；② 整轮 PD 里 #72394 开 / 关没做过同机对比；③ 第二部分正文和 ROCm issue 草稿 |
| #72384 UVA 用 HIP VMM | 已推（3a56908f7e） | 吞吐不变（prefill −0.2%，decode +0.4%） | 72 passed，1 failed（原样镜像同样失败） | 未改 | 正文说明价值在稳定性；这次没有专门测稳定性 |
| #72381 辅助流高优先级 | 未动（12-07） | 没有收益（prefill +1.0%，decode −0.5%）；探测：默认设置下高优先级流拿到的是普通优先级硬件队列 | 跑过 | 未改 | 没有收益证据；按规则不关，贴数据后由你定 |
| #72389 草稿模型不用 a4w4 | 已推（31cb515a80） | 吞吐无影响；gsm8k、接受长度不变 | 4 passed | 未改 | 是正确性修复，可以按现状推进 |
| #72396 / #72397 SPF + UMBP 预取 | PR 分支仍是旧实现（12-10）；第四档代码在 fork 实验分支（a3546d60f7；按上游形态的 0aa1474d3c） | 旧实现：E18 关掉两项 −2.2%，TTFT p50 / p90 从 3.6–3.9 / 8.9–10.5 s 升到 7.1 / 17.8 s（跨机器）。第四档：还没有有效数据（T4 作废，T4R / E21 排队） | 无效（缺模型配置），待重跑 | 未写 | T4R、E21、单测重跑；★42 定了才动 PR 分支 |
| aiter #7997 融合 Q RoPE | 已开（b7c8a1ccde） | prefill1 +2.5%（漂移 +0.9%） | black / ruff 通过 | 回复草稿未发布 | 等 aiter 审阅；vLLM 侧要等 aiter 发版 |
| decode MoE 重叠 | 未开 PR | 大批量 +2.3%，小批量 −3.8%，decode512 −4.3% | — | — | ★43 |

**总目标（main + PR 达到 k50 的 c1152 吞吐）：** 同机 UA（v3-183）里 u16 第二轮 842,331 对 k50old 835,496（+0.8%，各一轮，不是 ABA）。之后 u16 在 v3-072 / v3-019 上的 5 轮是 844,730–853,339（跨机器，只作参考）。注意：u16 不只是"main + 已开的 PR"，还覆盖了两项没开 PR 的代码（vLLM 侧融合 Q RoPE、decode MoE 重叠），并用了还没合入的 aiter #7997。"只用已开 PR"的整轮数据还没有。

### 12.16 12-16 03:2x：按你 03:13 的意见调整实验、补检查，几个问题的说明

**T4R 只测新实现，E21 取消（03:16 改，两个作业当时都还在排队，没有跑过）。**
- 旧实现（u16 配置）已经有 6 轮非首轮正式轮，都用 `arms/u16-dmo.sh`：UA 842,331（v3-183）、E19 849,514 / 853,339（v3-072）、T4 847,534 / 844,730 / 849,497（v3-019）。均值 847,824，最低和最高离均值都约 0.65%；TTFT p50 3.69–4.18 s，p90 9.48–11.88 s。
- T4R（作业 427181）现在是：`001` 单测重跑 → `002` decode MoE 重叠分支的 ruff 复查 → `005` 预热（第四档，DURATION=1200，不计分）→ `020` 第四档正式轮。两轮 u16 移到 `queue/T4R/dropped/`。正式轮保持和上面 6 轮相同的时长和参数，否则没法和它们比。
- 判读：第四档落在 842k–853k 之内，就说"和旧实现看不出差别"（跨机器，只能到这个精度）；TTFT 要和 u16 的 3.7–4.2 / 9.5–11.9 s 同一水平，而不是 E18 关掉 SPF 时的 7.1 / 17.8 s。
- E21（作业 427182，新实现开 / 关 ABA）已取消，条目在 `queue/E21/dropped/`。开 / 关的对比用旧实现的 E18（−2.2%，TTFT 翻倍）。**★44：** 如果 PR 正文需要第四档自己同机的开 / 关数据，可以在 T4R 正式轮后面加一轮 `t4-nospf`（约 2 小时，不用另外预热）。我的推荐是先不加，等 T4R 的正式轮出来再定。

**加了两项早停检查，防止跑完才发现配置错了。**
- 镜像：条目可以写 `EXPECT_IMAGE`。`pipeline_cr.sh` 加载 env.sh 和 arm 之后，如果 IMAGE 和它不一致，就记一行 INVALID、给队列放 PAUSE，然后直接退出，不起容器。T4R 的两轮都写了第四档镜像；登录节点上空跑过：t4-dmo 通过，u16 arm 会被拦下。
- 单测：新脚本 `scripts/unit_rerun_t4.sh` 让容器联网下载 `facebook/opt-125m`（`HF_HUB_OFFLINE=0`，只下配置和分词器）。每个镜像先单独跑 2 个需要建 scheduler 的测试（`test_add_requests` 和我们新加的 `test_shortest_prefill_first_admits_shorter_prompt_first`），不通过就整段停下、报出第一行错误，几分钟内就能知道环境对不对，然后才跑全量。总结行会分开统计"环境错误"的条数。

**为什么两次都是跑完才发现（说明）。**
- 镜像：我只核对了条目文件，没核对流水线实际用的镜像；每轮的 up.log 第一屏就写着镜像 tag，但没人看。同时监控在 17:45–02:36 之间断了，预热轮 20:04 结束时的那行也没被处理。
- 单测：脚本只在最后报"多少通过 / 多少失败"，没有先跑一个小样本；t4up 那一组拿"PR 对比对照"来判断，两边都因为同一个环境错误失败，差值看起来正常。我报了数字，没有打开日志看失败原因。之前 #72394 等 PR 的单测能过，是因为那些测试不需要模型配置，我就以为这套环境没问题。

**#72394：两个结论说的是两件事。**
- "收益靠静态队列"说的是 #72394 自己的双卡单实例测试（实测）：默认动态队列下，跑过 decode 之后收益消失（E9：129,510 → 102,298）；静态队列下收益一直在（E20：+23.7%，decode512 之后仍在）。
- "默认队列更好"说的是 PD 整轮部署（实测）：E19 只把 P 改成静态队列，−0.88%，在同机噪声（约 0.45%）的两倍左右，结论是"没有收益"，不是"有损失"。E14 / E15 的"静态更差"是首轮，作废。
- 为什么两者不矛盾（推断，未验证）：双卡测试里收益消失是在跑过 decode 之后，而 PD 里的 P 实例只跑 prefill；P 在默认队列下的队列分配情况，整轮里没有采集过。
- 缺的数据：PD 整轮里 #72394 开 / 关的同机对比，一直没做过。**★45：** 按你的方法只测新的一组：预热之后跑一轮"u16 去掉 #72394"，和上面 6 轮 u16 比（跨机器，判读精度 ±0.65%）。可以追加在 T4R 后面（约 2 小时，不用另外预热）。推荐做，因为 #72394 正文和 ROCm issue 都需要这个数字。

**decode MoE 重叠：按你的意见开成可选功能（★43 改为 G2）。**
- 代码本来就是可选的：`VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS` 默认 0（关），关的时候不重排 w2，行为和 main 一样。之前没开 PR 有两个原因：我想先测出从多大的批开始划算（G4），以及自主期间不对外发布（★41）。
- 开之前要做的：`002` 在节点上复查 ruff（12-14 那次 format 没过，1ce87287e1 修完后没复查）；和当前 main 做合并检查；正文写清楚只适合大批量 decode 实例，附 E1 的全部数据，包括亏的两项（每卡 32 并发 −3.8%、decode512 −4.3%；生产 decode 批 +2.3%）。它建在 #72385（FP8 combine）上，以 Draft 形式开，正文注明依赖。分界点测试（G4）以后补。

**03:3x 你的选择和随后的进展：**
- ★45 选了"加"：`queue/T4R/030-u16-no72394-c1152.sh`，arm `arms/u16-no72394.sh` = u16-dmo 去掉 P 上的 4 个 `VLLM_ROCM_MOE_SPLIT_AG_RS*` 变量（PR 默认关），镜像、D 端、13 个覆盖文件不变（登录节点空跑核对）。排在第四档正式轮之后。T4R 估计总共约 7.5 小时，作业时限 11 小时。
- ★44 选了"先不加"。
- decode MoE 重叠选了"检查通过后直接开 Draft"。已做：
  - 和当前 main（b85b9a354f，比 44d15cc43 新 196 个提交）做 `git merge-tree`：dmo 和 #72385 都没有冲突。main 改过 dmo 涉及的 8 个文件（共 276 行），其中可能有关的是 #73188（expert bias 改成内核可选能力）和 #69006（device communicator）。没有在合并后的代码上跑单测（没有匹配新 main 的 ROCm 镜像）。
  - 查重：在 vLLM 开着的 PR 里按 3 组关键词搜，没有同样的工作。
  - 9 个提交原来都缺 vLLM 要求的 `Co-authored-by: Claude` trailer。用 commit-tree 补上，树和 1ce87287e1 完全相同，推到 fork 新分支 `llying/rocm-moe-combine-overlap`（7b5aab8276），没有开 PR。
- **★46（新情况，需要你再确认）：** vLLM 的 `AGENTS.md` 写明：不允许纯 agent 提交的 PR，提交人必须逐行审过改动并跑过相关测试；开 PR 前（Draft 也算）要跑 `pr-checklist`。违反可能被封号。另外 checklist 写着：可选开关不能代替对各种配置的评估；主体代码超过 250 行算高复杂度，收益要大到足以抵消复杂度。这个分支主体代码约 740 行（不算 865 行测试），收益只有生产 decode 批 +2.3%，开启后小批量 −3.8%、decode512 −4.3%。
  - 我的推荐：我先把正文草稿和 checklist 的逐项结论放进 `crusoe-w-up/pr-bodies/`，你过一遍改动和正文后再开 Draft。分界点测试（G4）能补上"什么批量开"这个问题，有空槽位时再排。

**★46 你选了"已了解规定，ruff 复查通过后直接开 Draft"（03:4x）。准备情况：**
- T4R `002` 改为按 12-14 UB1 015 的方式完整重跑：`pr_unit.sh` + `ab/prdmo-44d.spec`（单测 PR / 对照 + ruff 0.17.2），测试文件取自最终提交 1ce87287e1。spec 的 overlay 和最终代码的 11 个 vllm 文件逐个比对过，一致（b67787e3c0 之后只改了测试文件）。另外记录 nightly-44d 镜像的 Python 版本。
- 正文草稿：`crusoe-w-up/pr-bodies/dmo-draft-1216.md`（英文，按 vLLM 模板）。剩下 3 处等 `002` 跑完再填：Python 版本、单测所在提交、pytest 总结行。
- 性能数据用 E1（`logs/prab/cr-E1-010-aba2-dmo-rope-1214T1846/p1`）。E1 的 B 比 A 多出的代码正好是 `938ddf9691..1ce87287e1`，也就是这个 PR 本身。E1 是作业 421388 的第一个也是唯一一个条目（首轮）。按规则用 A2 / A1 的漂移检查：四种负载分别是 +0.6% / +0.7% / +0.4% / −0.2%，A1 没有偏慢，所以数据可用。
- **开 PR 的条件**：`002` 的单测 PR 组通过，ruff check 和 format 都是 rc=0。满足后用 `gh pr create --draft` 开，正文用填好的草稿。不满足就不开，先修。
- Python 版本：vLLM 要求性能结论在 Python 3.14.4 以上测得。如果镜像低于 3.14.4，照样开 Draft（按你的选择），但正文里写明版本，并说明这组数字按 vLLM 的要求不算性能证据。

**pr-checklist 逐项结论（审阅时可能被追问的地方）：**
- 复杂度：主体代码约 740 行（不算 865 行测试），超过 250 行的"高复杂度"线。收益：大批量 decode +2.3%，只测了一次 ABA。这是最可能被质疑的一点。
- 共享路径：`modular_kernel.py`（+89 行）是所有 fused MoE 共用的路径，不在 AGENTS.md 列的核心文件里，但影响面大。
- 两个新环境变量：正文写了为什么不能自动选择（开启后小批量会亏，w2 是永久重排的）。
- CPU/GPU 同步：代码说明里写了"没有主机同步"，但没有用 `VLLM_GPU_SYNC_CHECK=error` 实测过，正文已注明。
- 测试：12 个测试 865 行，用了一个假的 AITER 通信器（checklist 不鼓励 mock），可能被要求精简。
- 已满足的项：CI 加了 MI355 双卡步骤；环境变量文档由 envs.py 自动生成；端到端用 `vllm bench serve`，正文贴了原始输出、完整命令和 A2 / A1 的漂移；查过没有重复的 PR；写明了 AI 协助；依赖 #72385 写在正文开头。
- 没写进正文的：提交人是否审过每一行。你选择直接开，正文里不替你声明这一点。

### 12.17 12-16 06:4x–08:1x：T4R 开跑，单测重跑结果，decode MoE 重叠 PR 已开（#74895）

**T4R（作业 427181）06:49 在 v3-020 上开始（agentx），burst 没有提交。**
- 作业开始前已改：第四档正式轮 EST 160（实测 116–137 分钟）；第四档正式轮和"去掉 #72394"轮都用 `scripts/fresh_warm.sh`：如果当前作业还没跑过 T4R 的 c1152 轮，先跑一轮缩短预热（不计分）再跑正式轮。正常顺序（005 在同一作业里）时不触发。
- `pipeline_cr.sh`：Engram 表退回 /dev/shm 判无效时，同时给队列放 PAUSE（v3-213 上连续三轮都是这样无效）。
- **v3-020 内存偏少（实测）**：作业开始时（当时节点上没有别的作业）可用 1929 GB，NUMA 0 / 1 = 1067 / 889 GiB。以前成功的节点 2561–2648 GB，NUMA 0 最低 1278 GiB（v3-019）；失败的 v3-213 是 2454 GB。06:52 起这台机器另一半有别人的 4 卡作业。推断可能出现 Engram 退回；按规则不据推断换机器，由 005 预热轮验证（不计分）；如果无效，队列会自动停，剩下的轮次换机器重排（新作业的正式轮会先自动预热）。

**单测重跑（001，实测，`logs/t4/cr-T4R-001-unit-rerun-1216T0659/`）：环境问题已解决，没有我们引起的失败。**
- 冒烟：两组都 3 passed（`test_add_requests` + 我们的 `test_shortest_prefill_first_admits_shorter_prompt_first` 两个参数）。
- 第四档（t4-try a3546d60f7，第四档镜像）：1042 passed，2 failed。两个都是环境：`test_multi_example_connector_consistency` 要下载需要授权的 `meta-llama/Llama-3.2-1B-Instruct`（401）；`test_multi_connector_mixed_hma_disables_hybrid_kv_cache` 导入 `test_nixl_connector` 时缺 `ray` 模块。
- t4up（0aa1474d3c，nightly-44d + 拷入）：PR 组 1208 passed / 7 failed，对照组（f3bce213d8）1190 passed / 7 failed，只在 PR 组失败的 0 个；PR 组多出的 18 个通过就是新加的测试。

**decode MoE 重叠 PR：[#74895](https://github.com/vllm-project/vllm/pull/74895)（Draft，head 7b5aab8276，08:07 开）。**
- 开之前的检查（002，实测）：单测 PR 组 50 passed（78.01 s）；对照组两个测试文件导入失败（预期，原样镜像没有新代码）；ruff 0.17.2 check / format 都是 rc=0；镜像 Python 3.14.10（vLLM 要求 ≥ 3.14.4）。
- 正文：`crusoe-w-up/pr-bodies/dmo-body-final-1216.md`。性能数据 E1，收益和亏损都写了；单测命令、总结行和所在提交都写了。依赖 #72385 写在开头。E1 里的 #72389 是 523e443e8b，`vllm/` 下和 PR head 31cb515a80 相同。

### 12.18 12-16 下午到 12-17 03:2x：T4R 结果，三项误判的更正，PR 正文更新，#72396 / #72397 合到 #73258 新头后的单测（12-17 03:2x 写）

**T4R 结果（实测，作业 428638，v3-160；v3-020 内存不够，换机器重排。两轮都排在预热之后）：**

| 轮次 | 总吞吐 tok/s/GPU | TTFT p50 / p90 | 稳态窗口 1200–2400 s | P 每 rank prefill tok/s | D 每步平均请求数 | gsm8k |
|---|---|---|---|---|---|---|
| T4R-020 第四档（SPF + 前瞻 + UMBP 预取，新实现） | 856,943 | 3.12 / 7.79 s | 890,944 | 68,621 / 68,213 | 362 / 372 | 0.975 |
| T4R-030 u16 去掉 #72394（P 不设 `VLLM_ROCM_MOE_SPLIT_AG_RS*`） | 822,207 | 7.21 / 18.54 s | 862,315 | 64,368 / 64,640 | 313 / 314 | 0.975 |
| 参照：u16 六轮（非首轮，3 台机器） | 842,331–853,339，均值 847,824 | 3.69–4.18 / 9.48–11.88 s | — | 66,624–67,935 | 344–360 | 0.960–0.985 |
| 参照：E18 u16 去掉 SPF 和预取（v3-186） | 826,862 | 7.11 / 17.83 s | 876,035 | 66,598 / 66,392 | 327 / 328 | 0.975 |

- 第四档比 u16 均值高 1.1%（跨机器），TTFT 更低：**新实现不比旧实现差**，可以替换旧提交。
- #72396 / #72397 自己的开 / 关：第四档 856,943 对 E18 826,862，+3.6%，TTFT p50 / p90 都降约 56%（跨机器；u16 六轮跨 3 台机器只在均值 ±0.65% 内，差别远大于机器间差异）。
- #72394 开 / 关：u16 均值对去掉 #72394 的一轮，−3.0%（约为六轮离散的 4.6 倍），TTFT 约翻倍；P 每 rank prefill 慢 4.3%。整轮 PD 里 #72394 在**默认 HIP 队列**下有收益。推断（未验证）：P 实例只跑 prefill，没有 decode 密集的阶段，运行时没有理由把通信流挪到计算流的队列上。

**三项误判的更正（12-17 02:5x，你指出后我查文档确认）：**之前建议的三项实验都不需要跑。
1. "只用已开 PR"的整轮：AUS 上 u13 / u14 已经有答案（PLAN-1212 §6.1，融合 Q RoPE 不改变整轮吞吐）。
2. 第四档关 SPF 和预取：等于 E18。
3. decode MoE 重叠的分界点：E1 已经有三档（每卡 32 / 256 / 约 360 并发）。

**PR 正文更新（12-17，你 03:02 同意把查到的数据补进正文）：**
- `gh pr edit` 现在会报错（GitHub 停用了 classic Projects 的 GraphQL 字段），改用 `gh api -X PATCH repos/vllm-project/vllm/pulls/<n> -F body=@文件`。发布后都取回正文和本地文件比对过，只差末尾一个换行。
- **#72394（03:16 发布）**：`crusoe-w-up/pr-bodies/72394-after-1217.md`（更新前：`72394-before-1217.md`）。
  - 并入第一部分草稿：普通流提交 e2af0ab6c9、CI 提交、合并 main 的说明。原草稿里的 @fanxingran 改成了不 @ 的写法：我们没有测过 #70331 的 DP4 用普通流的情况，需要的话可以加开关。
  - Result 新增：整轮 PD 开 / 关表（上面的数据）、双卡 E20（静态队列 +23.7% / +9.6%，E12 / E13 注明是作业首轮）、HIP 队列一段（默认动态队列会挪队列，E9 实测；静态队列在 PD 里没有收益，E19；代码层面的三种办法都更差；E9 / E10 / E11 注明是作业首轮，但 −21% 远大于首轮偏差，且有快照直接佐证）。
  - 核对过：u16 镜像里 #72394 的代码（exp-split-comm-prio 3e16358f79）和 PR 的 e2af0ab6c9 在 `fused_moe/` 下没有差异；D 的启动命令里没有切分开关。
- **#74895（03:19 发布）**：`74895-after-1217.md`（更新前：`74895-now-1217.md`）。加了 AUS n06-25 的整轮数据：u15 828,498 → u16 854,302（+3.1%），D 在 360 请求时每步 68.8 → 66.9 ms。
  - 两轮在同一个作业（37789）里，都不是首轮，相隔约 9 小时，不是交替跑的。正文写了这些限制。
  - 用的是 PR 第一个提交的代码（374c13fd60 / a7fbaaad98，和 bb36068041 只差提交信息）。后面的审阅修复没在 PD 里跑过。c7c780a2b7 的提交信息和本文 §1 都写明：Model Runner V2 下 AITER 自定义 reduce-scatter 从不启用，所以 decode 步用哪种 combine 不变。据此推断这组数据适用于现在的代码。
  - 更正：本轮中途我一度说"c7c780a2b7 之后 decode 步会改走 AITER reduce-scatter，所以这组数据不能用"，这是错的，前提和 §1 的事实矛盾。
  - E1 的三档原来就在正文里，没有重复加。
- **#72396 / #72397：只写了草稿，没有发布**（按约定先给你看，并且要和代码一起推）：`72396-draft-1217.md`、`72397-draft-1217.md`（更新前：`72396-before-1217.md`、`72397-before-1217.md`）。
  - #72396 写明：现在的 4 个提交是 Yiran Wu 预览（Yiranwu/vllm#2）里的提交，原样挑到 #73258 新头 7a4bbc2d72 上，并 @Yiranwu 请他确认（这一句对外，发布前请你看）。
  - 两份都用 T4R-020 对 E18 作为开 / 关数据，单测一节等 T4UP2 结果填。

**#72396 / #72397 合到 #73258 新头后的单测（T4UP2，进行中）：**
- worktree `src/up/wt/t4-up2`：7a4bbc2d72 上挑了 8 个提交（预览 4 个，作者 Yiran Wu；我们 4 个），`git range-diff` 和原提交逐个相同。和 12-16 测过的 0aa1474d3c 相比，vllm/ 下没有差异；唯一的差别是 #73258 新头自己改的 `tests/v1/core/test_scheduler.py`。
- 脚本 `w-up/scripts/unit_t4up2.sh` / `.sbatch`：Docker Hub 上 44d15cc43 之后 112 个 main 提交都没有 nightly 镜像，所以用 nightly-44d15cc43，把每个树和 44d 不同的 `vllm/*.py` 拷进去（HEAD 280 个文件）。依次测三个树：pr72397（HEAD ba8b00b4e2）、pr72396（556e1bbced）、pr73258（7a4bbc2d72，对照），共 16 个测试文件，另跑 ruff 0.17.2。总结行给出"只在加了我们提交后失败的"和"只在加了预览后失败的"。
- 作业：431874（burst，v3-215，03:08 开始；冒烟 3 passed），431873（agentx，排队，作为备份；前一个正常结束后会被取消）。

### 12.19 12-17 04:xx–07:5x：单测结果、补跑环境失败的 7 个测试、#72381 关闭、两处更正、你的三项决定（07:5x 写）

**#72396 / #72397 合到 #73258 新头后的单测：三个树都 0 失败（实测）。**
- 作业 431874（burst）04:00 被抢占。它的 trap 仍写了 DONE，备份 431873 03:30 看到有人在跑就直接退出了，所以没人接着跑。修了 `unit_t4up2.sbatch`：等待中的副本每分钟检查一次，持有者停了就接手；只有脚本本身结束（rc 0 / 1）才写 DONE；接手时用 `RESUME=1` 保留已完成的组。重新提交后由 432170 跑完（`logs/t4/cr-T4UP2-unit-1217T0308`）。
- 第一遍：带我们 4 个提交的树（ba8b00b4e2）7 失败 / 1286 通过；只有预览的树（556e1bbced）7 / 1268；只有 #73258（7a4bbc2d72）7 / 1249。三个树失败的是同样 7 个测试，"只在加了我们提交后失败的"和"只在加了预览后失败的"都是 0。ruff 0.17.2 在 20 个改动文件上通过。
- 这 7 个都在 `test_multi_connector.py`，都要加载模型：6 个用 `meta-llama/Llama-3.2-1B-Instruct`（需要授权的仓库，没有 token，401；NFS 上没有这个模型，`/shared_nfs/models` 只有 Llama-3.1-8B-Instruct），1 个（`test_multi_connector_mixed_hma_disables_hybrid_kv_cache`）缺 `ray`。12-16 的单测就出现过同样的失败，当时没修，这次又跑了一遍同样的失败。这是我的问题：我们的提交改了 MultiConnector，这几个测试根本没跑起来，"三个树一样失败"证明不了什么，应该先修环境再跑。
- 补跑（`scripts/unit_t4up2_env7.sh` / `unit_t4up2_env7b.sh`）：从公开仓库 `unsloth/Llama-3.2-1B-Instruct`（同一份权重）下载，按 meta-llama 的仓库名和测试要的版本放进 NFS 上的 HF 缓存 `/shared_nfs/liyingli/models/hf-cache-llama32-1b`，离线运行（`HF_HUB_OFFLINE=1`），测试文件不改；容器里装 `ray`（2.61.0）。
  - 第一次补跑（`cr-T4UP2-env7-1217T0543`）：三个树都是 6 通过、1 失败。失败的是混合 HMA 那个：装上 ray 后它走到了加载模型这一步，要的是另一个模型 `Qwen/Qwen3-0.6B`，离线缓存里没有。之前它在导入阶段就因为缺 ray 失败，所以没暴露。
  - 第二次（`cr-T4UP2-env7b-1217T0556`，只跑这一个）：把 `Qwen/Qwen3-0.6B`（公开）也放进缓存，三个树都通过。
  - 合计：ba8b00b4e2 1,293 通过、0 失败；556e1bbced 1,275 / 0；7a4bbc2d72 1,256 / 0。
- 结果已填进 `72396-draft-1217.md`、`72397-draft-1217.md` 的单测一节，等你看过再推代码、发正文。

**#72381：12-17 05:4x 按你的指示关闭**，附评论（`crusoe-w-up/pr-bodies/72381-close-comment-1217.md`）：同机 ABA prefill +1.0%、decode −0.5%、decode512 −2.1%，都在漂移内；HIP 默认忽略流优先级（ROCm/rocm-systems#8485），探针里高优先级流拿到的是普通优先级硬件队列。

**两处更正：**
- #72385 的通信耗时表：12-15 04:25 就已换成跟进修复之后的重测值并发布（例如 16384 token 时两种传法 3373.8 / 1758.6 µs）。12-17 04:5x 的汇报把它列成"待做"是错的。
- #72381 加高优先级的是辅助流（共享专家和路由专家并行算用的那条流，`aux_stream()`），不是通信流。12-17 05:4x 的回复里写成了"通信流"，是错的。

**你问"ROCm 忽略优先级后新栈吞吐为什么没掉"的回答（07:3x）：** 优先级本身在哪个镜像上都没测出收益（k31 只去掉优先级 decode 步不变；P 单引擎开 / 关 443 / 444 ms；nightly 44d ABA 在漂移内），所以没有东西可丢。旧 AUS a02 的 +1.0% 是"共享专家放辅助流"和"高优先级"一起开测的，推断收益来自前者（vLLM 自带选项 `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536`），新栈仍然开着它。nightly 44d（HIP 7.16.26385）实测忽略优先级；新栈（HIP 7.16.26402）和旧栈镜像没直接测过，推断也忽略。

**你的三项决定（12-17 07:4x）：**
- #72388 新正文草稿先不发；你之后专门 review，并和 #71277 合成一个 PR。（核对过：PR 分支 2580a7e8f8 和 #71277 的 4c0326a69a 自草稿写完后都没变，GitHub 显示可以无冲突合入 main。）
- aiter #7997 的回复草稿先不发。
- 给 ROCm 的 HIP 动态队列 issue 不写。

**#72396 / #72397 推送和发布（12-17 07:52，你同意后）：**
- 按你的意见删掉了 @Yiranwu 请他确认的那句；正文里其余几处 `@Yiranwu` 也改成不带 @ 的 "Yiran Wu"（不通知他）。正文仍引用 Yiranwu/vllm#2 和 #73258，作为来源说明。
- #72396 草稿里"我们其他开着的 PR"清单中的 #72381 改注为"已关闭，没有测出收益"。
- 推送（快进，没有强推）：`llying-001/vllm` 的 `llying/sched-spf-main` 52077e2f2f → eb67b5ca11（树等于 556e1bbced），`llying/sched-spf-umbp-lookahead-main` cbb8df196c → 4857fca825（树等于 ba8b00b4e2）。两个合并提交都带 `Co-authored-by: Claude` 和 Signed-off-by；Yiran Wu 的 4 个提交保留他的作者身份。
- 发布正文：`gh api -X PATCH`，文件 `72396-after-1217.md`、`72397-after-1217.md`（更新前：`*-before-1217.md`）；#72397 标题改为 "[KVConnector][UMBP] Let shortest-prefill-first see external hits before admission"。取回比对，只差末尾一个空行。
- GitHub 显示两个 PR 和 main 冲突（mergeable=false）。本地用 `git merge-tree` 对 main 50e9608daf 试合：#73258 的头 7a4bbc2d72 自己就在 `vllm/v1/core/sched/dp_prefill_hold.py`、`scheduler.py` 上冲突，我们两个分支冲突的是同样两个文件。也就是冲突来自 #73258，等它更新后我们再合一次即可，不改它的代码。

### 12.20 12-17 15:xx：#72388 正文的结果部分更新（15:1x 写）

- 你问 #72388 正文为什么还写着端到端和 GSM8K "To follow"。原因：两卡端到端和 GSM8K 12-13、12-14 都测过，12-15 写进了新正文草稿（§12.11），但 12-17 你决定草稿先不发，所以线上正文还是 12-07 开 PR 时的版本。真正没测的是整轮 P/D 的开关对比：12-13 的测试计划只给 #72388 安排了两卡对比；草稿把原文 "P/D" 那半句删了，没有说明。
- 你的决定：先不测整轮 P/D 对比，把已有数据更新进正文。
- 发布前从原始文件重新核对过（`w-up/logs/prab/cr-UB2-060-aba-72388-dmo-1214T1011/p1`）：吞吐、TTFT、完成数、GSM8K（1319 题、并发 64）、接受长度都与草稿一致；镜像 `nightly-44d15cc43d`，A 组是镜像原样，B 组是 PR 文件 + 开关；启动参数 DP2 / TP1、`--moe-backend aiter`、DSpark 2、FP8 KV、`FULL_DECODE_ONLY`、`--max-num-batched-tokens 32768`。
- 只替换了 "To follow" 那一行：换成两卡端到端表、GSM8K，以及"P/D 开关对比没做；1P1D 部署开着开关时 GSM8K 195/200、needle 16k/64k/128k 各 32/32（`cr-E14-010-u16-c1152-pstatic-1215T0244/accuracy`），没有关掉的对照"。正文其余部分（包括"只看 `2da8be31bd`"、单测结果）没动，留到你和 #71277 一起 review 时改。
- 文件：`crusoe-w-up/pr-bodies/72388-before-1217.md`（与 12-15 保存的版本相同）、`72388-after-1217.md`。15:10:21 发布，取回比对只差末尾一个空行。

### 12.21 12-18：把 recipe 做成 Infera example（进行中，07:5x 写）

- 起因：你问 example 这项有没有完成。没有。交接文档 HANDOFF-1214 §2 第 4 项要求"按官方路径构建最终镜像、整轮确认后推到 Infera `llying/example/vllm_1p1d_dsv41_flash`"，两个会话都没做。远端 example 分支还停在 11-30 的旧栈，`llying/dsv41-upstream-wip` 停在 12-12 的修复镜像；Infera main 上没有 DeepSeek-V4.1 的 example（GLM 的是 #256）。
- 你的决定：不放融合 Q RoPE；最短 prefill 优先用新实现（和现在的 #72396 / #72397 一致）；更新 example 分支并像 #256 一样向 Infera main 开 PR，正文先给你看。
- 底座从 vLLM `899943466`（12-07）换到 `44d15cc43`（12-14），nightly 同样换成 `nightly-44d15cc43`。原因（实测）：在 899943466 上 #74895 的第一个提交就冲突（main 之间重构了 `rocm_aiter_moe.py`），#72388 也只能用旧提交；在 44d 上，各 PR 的当前 head 全部能干净应用（用 `@m2` 取各 PR 合并 44d 的那个提交）。两卡 A/B/A 本来就是在 nightly-44d 上测的。代价：底座比 u16 新一周，所以整轮确认必须做。
- 新的 `vllm-prs.txt`（30 个提交）：#63998、#69230、#72384、#72388（含 #71277 的 4c0326a69a）、#72389、#72385、#74895（全部 9 个提交）、#72394（含普通流修复）、#72397（#73258 的 Ordering 接口 + Yiran Wu 的 4 个提交 + 提前查询）。去掉了 #72381（已关闭）、#72215 / #71195（44d 已包含）。本地用 `w-up/scripts/sim_vllm_prs.sh` 重放：30 个提交全部干净应用，不涉及 C++，tree `69e35f4604f6`；只被一个 PR 改的文件和该 PR 的 head 一致，#72397 的 5 个文件改动的行逐行一致（差异只来自 main 版本不同）。
- kit（worktree `kit-ex`，本地分支 `llying/ex-dsv41-upstream`，还没推送）：
  - 合并 Infera main（`14f5523f8`）。6 处冲突：DeepSeek-V4.1 的 router 编码器用 main 的 #271 版本；串行 Mooncake 用 main 的 `--vllm-mooncake-serial`；保留我们的 `--listen-backlog`、`INFERA_VLLM_DP_ENGINE_LB`、canonical_kv、hyper 1.12.0（修 SSE 结束标记卡住）。
  - `58d514f62`：配方写进 `engine/leg.sh`（`RECIPE=agentx` 默认，`RECIPE=c384` 退回 InferenceX 点）；`engine/dmoe_table.py` 在 D 启动时用镜像自己的 aiter 表生成调优表（离线测试：对 u16 那张表重放，输出逐字节相同）；`deploy/docker/native/umbp_vmm_pool.c`（u16 实际用的 12-02 版本，代码一字未改）在镜像里编译，UMBP 服务器默认预加载；router 默认不做会话亲和；crusoe 默认 UMBP 800 GB。用假 docker 空跑 `leg.sh`，生成的 prefill / decode 命令和 u16（E14/020）逐项一致，差别只有：去掉 `VLLM_AUX_STREAM_HIGH_PRIORITY`（#72381）、没有流水线的 steplog 变量、调优表路径。
  - `6457dfdf4`：README / PATCHES.md 改写（结果一节待填）；修第一次构建失败：44d 在 gfx950 上不再编 legacy `vllm._C`（ops 迁到 `_C_stable_libtorch`），Dockerfile 的导入检查改为有才导入。
  - 还没解决、PR 里要说明的：`deploy/docker/native/hip_gem_alloc.c` 是 main 上 `deploy/docker/gem/hip_gem_alloc.c` 的超集（多了 GEM 缓冲区的 HIP IPC，UMBP 独立服务器要用），合成一份会改变 GLM 镜像，先不动。
- 构建：作业 439569（agentx QOS 排不上）取消；439572（burst，v3-080）在导入检查失败；439649（burst，v3-080）进行中。构建作业会核对镜像里 `/opt/vllm` 的 tree 等于 `69e35f4604f6`、在 GPU 上跑一次 `dmoe_table.py`、打印 nightly 的 RepoDigest。
- 整轮确认（队列 `w-up/queue/EX`，构建成功后提交，agentx QOS 单节点）：005 缩短预热（不计分）→ 010 example → 020 u16（同节点对照，E19/010 原样）→ 030 example。example 条目走 `pipeline_ex.sh` / `cluster_ex.sh`（UMBP 池交给 kit，不再从 instr 预加载）。门控里的 kv-aware 检查会验证 main 的编码器和 vLLM 的 token 是否一致。
- 12-18 08:0x–11:0x 续（实测）：
  - 镜像：第一次构建在导入检查失败（44d 在 gfx950 上不编 legacy `vllm._C`），修后 `6457dfdf4` 构建通过：`/opt/vllm` 的 tree 等于本地重放的 `69e35f4604f6`，自检 VERIFY OK，aiter 0.1.31.post1。
  - CI 同等检查（`w-up/scripts/ci_kit_ex.sbatch`，容器里跑 Infera CI 的 lint / unit / rust）：ruff 格式化 3 个文件、rustfmt 2 处后全部通过；单测 3,373 passed，Rust 519 passed。
  - 门控 EXG 010（v3-033）：起服务、smoke、精度都过（GSM8K 0.970，needle 全对，UMBP 池 762,939 MiB HIP VMM 和 u16 一样），kv-aware 两轮检查 0 命中。根因两层：① main 的 router 编码器（#271）默认非 thinking，vLLM 默认 thinking（`Reasoning Effort: 75` + `<think>`）；② router 只对 render probe 确认过的 worker 做 DeepSeek-V4.1 哈希，而 probe 只问 SGLang，所以 vLLM 上 `request_blocks` 永远是 0。离线验证：开 thinking 时 router 的 token 与 vLLM `/tokenize` 39/39 相同。修法：kit 给 router 加 `--kv-default-thinking`（`325251701`）；router 的 render probe 也探测 vLLM worker、SGLang 版本门控只管 SGLang（`265a27ab5`，Infera router 代码改动，进 PR）。
  - EXG 020（v3-033）：只加了 thinking，仍 0 命中（第二层原因）；GSM8K 0.990。EXG 030（v3-202，新镜像 `265a27ab5f87`）：router 对两个 vLLM worker 都 "matched on 5 probe bodies"，但这轮因 NUMA 0 不足、Engram 退回 `/dev/shm` 判无效，命中检查没跑到。v3-092 的 EX 第一次也是同样原因无效。今天 4 台节点里 2 台出现这个问题。
  - 11:04 重新提交 EX（作业 440682，agentx QOS，v3-080，排除 v3-092 / v3-202）：005 预热（含门控和命中检查）→ 010 example → 020 u16 → 030 example，约 12 小时。
  - 你的决定：`llying/example/vllm_1p1d_dsv41_flash` 等 ABA 出结果后再快进推送（工作分支 `llying/ex-dsv41-upstream` 已含最新 main `eff92716a`，已推到 `6b98532bd`）。
- 12-18 12:00–18:2x 续（实测，除标"推断"外）：
  - Engram 退回 `/dev/shm` 的原因：7 次全部发生在 GPU 所在 NUMA 节点挤完页缓存后 MemFree ≤ 1,107 GB 的节点（v3-213、v3-020、v3-092、v3-202、v3-080），通过的都 ≥ 1,280 GB。v3-202 诊断：Shmem 214.6 GB，其中 210.8 GB 在 NUMA 0；作业里看不到占用者（无 SysV 段，作业私有的 `/dev/shm` 为空，看不到别人的进程）。推断：别的作业没释放的私有 `/dev/shm` / tmpfs。与新旧栈无关。`run_queue.sbatch` 加了检查：GPU 所在 NUMA 节点 MemFree < 1,200 GB 就换节点，并记录该节点的 Shmem。v3-080 / v3-092 的诊断仍在排队。
  - 你的决定：EX 只跑预热 + 一轮 example 正式轮（u16 对照和第二轮 example 去掉）。
  - EX（作业 441077，v3-017，节点检查 NUMA 0 MemFree 1,277 GB 通过）：预热 569,258（缩短，不计分）。正式轮 010：**664,471 tok/s/GPU**，TTFT p50 / p90 16.59 / 23.74 s，GSM8K 0.980，needle 全对，kv-aware 两轮检查 8/16（router 修复生效），prefix 命中率 0.980。比 u16 均值 847,824 低约 22%（跨节点）。
  - 和 T4R-020（856,943）对比：
    - decode 可用 KV 104 → 87 GiB（KV 68.0M → 57.0M token/rank）。原因：vLLM main 12-07 之后新加了"serving transients"下限，`amd_kernels` 路由打开时按模型声明至少留 20 GiB（日志：keeps 20.0 GiB free … the profile run peaked at 1.33 GiB）；可用 `--kernel-config` 的 amd_kernels `serving_transient_gib` 覆盖。decode 每步请求 330（T4R 362–371）。
    - decode 每步 27.3 ms + 0.156 ms × 请求（T4R 23.7 + 0.122），斜率 +28%，原因未查；不在 FULL 图的步 10%（T4R 3%）。
    - prefill 每步 token p50 22,353（T4R 32,768），每 rank 吞吐 −18%。推断：decode 成为瓶颈后闭环负载变少的连带结果。
  - 两卡 A/B/A 看不出底座差异（两组都在 44d 上）。example 现在不推、不开 PR。下一步：你要先讨论（可选项：调小 serving_transient_gib 复测；同节点 u16 对照；底座退回 899943466 并手工移植 #74895）。

### 12.22 12-25：example 为什么比 u16 低 22%（只用已有日志和代码离线分析，没有占机器）

- 直接原因：做 example 时把底座从 vLLM `899943466` + nightly-c0e35334 换成了 `44d15cc43` + nightly-44d（vLLM 多 552 个提交，aiter 0.1.30.post2 → 0.1.31.post1，amd-kernels 12-03 → 12-07）。这个底座从来没跑过整轮 PD。正式轮的启动命令和 T4R 逐项比对，有效参数相同。
- 不是 12-11 那个问题复发：当时是 prefill 满步慢约 20%（#72394 的通信流），修复在 example 里。这次 prefill 满步 p50 477 / 482 ms，T4R 449 / 448，u16 460 / 461（慢 4–7%，其中融合 Q RoPE 去掉约占 2%）。节点带宽、算力与 T4R / u16 的节点一致。
- 变慢在 decode：
  - KV 104 → 87 GiB：vllm#71249（12-10 合入）让 KV 容量计算遵守 DeepSeek-V4.1 声明的 20 GiB serving transient。每步请求 330（T4R 367）；计分窗口内两个 rank 共抢占 118 次（T4R 28，u16 14），重算 14.8M token（4.8M / 1.9M），eager 步占时间 16.1%（T4R 5.3%）。
  - 同样请求数下 FULL 图步仍慢 11–16%：150–174 请求 51.4 对 44.3 ms，350–374 请求 77.0 对 69.5 ms，375–399 请求 80.1 对 70.6 ms。原因未查清。
- 更正 1：12-18 写的"每请求斜率 +28%"来自混了 eager 步的线性拟合，应以上面同负载对比（+11–16%）为准。
- 更正 2：12-18 写的"旧底座要手工移植 #74895"不对。`llying/dsv41-decode-moe-overlap-stack` 的 e27558800d + a7fbaaad98 接在 kit-t4 的清单后面，在 899943466 上重放 34 个提交全部干净应用（tree 14dc09bbc95d），FP8 combine / 重叠相关的 6 个文件和 u16 覆盖文件逐字节相同。
- 更正 3：#71249 的 20 GiB 不是必须留的，`serving_transient_gib` 可以调小（实际预留取探测峰值和该值中较大的）。
- 12-25 08:5x–12:41 两卡只跑 decode 的测试（实测，v3-243，`w-up/scripts/dsweep.sh`；每组第一轮不计，表中是第 1、2 轮合并的 FULL 图单步中位数，单位 ms）：

  | 每 rank 请求数 × 上下文 | 带 PR：T4R / example | 比值 | 不带 PR：12-07 底座 / 12-14 底座 | 比值 |
  |---|---|---|---|---|
  | 330 × 混合长度（均值 150k） | 66.6 / 71.3–73.0 | +8.5% | 77.3–77.8 / 84.0–86.5 | +10.0% |
  | 330 × 混合长度（均值 100k） | 64.8–65.0 / 69.2–70.9 | +8.1% | 75.6–76.1 / 83.0–83.6 | +9.7% |
  | 330 × 150k（等长） | 63.0–63.3 / 64.9–65.0 | +2.8% | 73.9–74.4 / 76.2–76.4 | +2.8% |
  | 50 × 850k（等长） | 30.8–30.9 / 30.9–31.1 | +0.4% | 30.2–30.4 / 30.2–30.3 | 0 |

  - 结论：去掉我们全部 PR 后，12-14 底座仍慢约 10%，所以这部分来自底座，不是 PR。只在请求多且长短混合时出现；等长上下文、50–100 请求的长上下文都没有差别。
  - 还不能解释全部 22%：整轮里低请求数（每 rank 25–225）的 decode 也慢约 15%，混合长度的低请求数还没测。
  - 还没确认的怀疑：aiter 0.1.30 → 0.1.31 在单步超过 768 行时用的稀疏 MLA / indexer 内核。
  - 失败两次：035（12:03）amd-kernels 12-03 配 flydsl 0.5.5 编译时 abort，脚本又把另一组一起停了（已改：一组死了另一组继续）；040（12:41）12-25 nightly 在捕获 DSpark draft 图时 `HSA_STATUS_ERROR_MEMORY_FAULT`，原因未查清。之后空了约 4 小时没有处理。
  - 16:4x 重跑：DS2（作业 468921，v3-264）旧内核包整套（aiter + flydsl + amd-kernels）对 12-14 自带，再单独换 aiter + flydsl；DS3（作业 468910，v3-039）12-25 nightly 对 12-14 底座，两边都关掉可扩展 KV（和 Mooncake 部署一致）。
- 12-25 16:46 你的决定：完整轮达到 u16 水平（847,824）后，更新上游 PR、推送 example 分支、开 Infera PR 直接做，不再等确认；没达标就不动。
- **12-27 收尾：三个计分轮均值 831,252（−2.0%），未达标；用户 12-27 16:41 UTC 决定接受并发布（#72384 / #72396 / #72397 已更新，example 已推，Infera#284 已开）。** 交接文档 `HANDOFF-1227.zh-CN.md`。
  - N27-010（v3-265，预热之后）805,664，TTFT p50 / p90 4.99 / 30.02 s，稳态窗口 852,567，GSM8K 0.965，needle 全对，prefill 满步 500 ms，decode 67.2 ms。
  - N28（v3-225，burst）在 12-26 05:50 预热时被终止，应是被抢占，没有查到记录；没有补跑，所以是三轮而不是四轮。
  - #72396 / #72397 新版开关对比（N27-010 开、N27-020 关，同节点同作业）：吞吐 805,664 对 790,587（+1.9%，在波动内），TTFT p50 4.99 对 11.07 s（−55%），p90 30.02 对 24.16 s（变差 24%）。关的一组在启动命令里核对过：`fcfs`，`lookup_prefetch_limit` 0。
  - 三轮的吞吐次序和 prefill 满步（471 / 488 / 500 ms）一致，decode 步时都是 66–67 ms。prefill 为什么波动没查清。
  - 12-26 10:06 之后没有作业，约 30 小时没有推进（监视器已停，agent 没有继续）。
- **12-26 02:58 最终版第二个完整轮：862,384（v3-261，同一镜像同一节点，新作业预热之后）**，高于 u16 均值 847,824 和 T4R 856,943；GSM8K 0.980，needle 全对，TTFT p50 / p90 3.54 / 12.36 s，稳态窗口 911,645，prefill 满步 471 ms（825,708 那轮 488 ms）。两轮均值 844,046（−0.4%），在 u16 六轮的范围内（839,043–856,251），两轮相差 4.3%。不挑好的一轮：再跑两轮（队列 N27、N28，各自先预热），四轮一起判定。N27 在 v3-265、N28 在 v3-225 并行跑；N27 之前派不出去是因为调度器反复挑中 v3-024（作业代理连不上，节点却显示空闲），已加入 `exclude_nodes.txt`。
- 12-26 v3-017 定案：节点慢。两卡 decode 测试直接复测（cr-DS4-010，两个镜像、两次启动、两组卡）全部慢 13–17%（50×90k 32.4 对 28.6 ms，330×150k 84.0 对 72.2 ms）；整轮日志统计（`w-up/scripts/round_modes.py`）里其他 7 台节点 20 多次部署的 decode 步时都在 65–70 ms，只有 v3-017 的两次是 77 ms。
- 12-26 prefill 的差距来源（两卡单引擎，计分轮）：最终版和不带覆盖文件的 T4R 镜像持平（0.994 / 0.993），比 T4R 生产配置（带融合 Q RoPE）慢 2.3% / 1.9%。
- 12-26 prefill 有"慢启动"状态：16k 新提示词满步约 490 ms，正常约 407 ms。最终版默认设置 22 次启动出现 1 次，12-18 的 example 2 次里 1 次；`DEBUG_HIP_DYNAMIC_QUEUES=0`（9 / 9，约 476 ms）、`GPU_MAX_HW_QUEUES=8`（4 / 4，445–470 ms）、#72381 的开关（2 / 2，456–472 ms）每次都慢（统计脚本 `w-up/scripts/psweep_starts.py`，含每个作业的首次启动）。推断是 MoE 通信流 / 辅助流和计算流落到同一条硬件队列（同 §10.15–10.20）。整轮部署里默认设置的最终版还没出现过。已写进 example README 的注意事项。
- **12-25 23:13 最终版完整轮：825,708，比 u16 均值 847,824 低 2.6%，按约定不算达标；PR 更新、example 推送、Infera PR 都没做。** cr-N25-020，v3-261（同作业预热之后），镜像 2e2bf1c67776（vLLM 22b45754a + 15 个提交，没有 #72381，Infera main 9eed44468）；GSM8K 0.965，needle 全对，TTFT p50 / p90 4.78 / 23.67 s。
  - 稳态窗口（1,200–2,400 s）890,837，和 T4R 的 890,944 相同；低在开头 20 分钟（600 / 857k，T4R 657 / 912k）和最后 10 分钟（811k / 859k），都是 prefill 排队最长的时候（TTFT p90 28–41 s）。
  - decode 步时和 T4R 相同，没有抢占。prefill 满步 486 ms，T4R 449、u16 461（慢 5–8%）；和 v3-264 上 12-18 example 的 450 / 483 ms（4–7 / 8–11 个请求）相同（452 / 487 ms）。
  - 两卡 prefill 单引擎首轮（cr-PS-010，不计分）：T4R 镜像不带覆盖文件 / 最终版，16k 新提示词 410 / 391 ms，100k 缓存 + 4k 432 / 436 ms → 新底座的计算没有变慢。
  - 推断（在测，PS 015）：差距主要是融合 Q RoPE。T4R / u16 用覆盖文件带着它，你 12-18 决定 example 不放；以前单引擎测过约 2%，整轮里还没单独测。
  - 最终版再跑一轮看重复性：队列 N26（作业 469607，v3-261，先预热）。
- **12-25 21:47 新底座第一个完整轮：708,989，没达标（u16 均值 847,824，−16%）。** cr-EXA-015，v3-264，镜像 fe674eb79f68（含 #72381、开关打开）；GSM8K 0.980，needle 全对，prefix 命中率 0.980，TTFT p50 / p90 16.35 / 49.62 s。
  - decode 正常：干净步和 T4R 相差 3–4% 以内（1,024 / 1,152 token 66.5 / 70.0 ms，T4R 66.4 / 70.5 ms），不在计算图里的步 0%（T4R 8.9%），KV 67.5M token/rank。
  - 瓶颈在 prefill：满步（32,768 token）中位数 554 ms，T4R 449、u16 461（`w-up/scripts/psteps_cmp.py`）。
  - **#72381 的开关在新底座上让 prefill 变慢（实测，v3-261 同一节点）**：4–7 个请求的满步，开 515 ms（预热轮 N25 015），关 450 ms（最终版 N25 020，进行中），T4R / u16 是 421 / 437 ms。最终版已去掉它（镜像 2e2bf1c67776，kit-n1225 2e2bf1c67）。
  - 最终版的 prefill 仍比 T4R / u16 慢约 3–7%；两卡 prefill 单引擎对比在跑（队列 PS，作业 469572，`w-up/scripts/psweep.sh`：T4R / 最终版、开关、12-18 example / 最终版）。
- #72396 / #72397 / #72384 的更新已在本地准备好（分支 `up/*`，未推送）：#72396 换成 Yiranwu/vllm#6 的重建版，#72397 在它上面重建提前查询，#72384 合 main。单测（作业 469260）：#72397 1,411 通过，只有 6 个需要登录 HF 下载模型的用例失败；#72384 只有原来就有的 1 个失败；ruff 干净。
- 已发布的 +3.6%（#72396 / #72397）两轮所在节点的 decode 干净步互相差 3% 以内（v3-186 / v3-160），不受慢节点影响。
- **12-25 19:30 主要原因：节点 v3-017 本身慢，不是底座，也不是优先级开关（实测）。** 12-18 的 example 镜像、同样的配置（没开 #72381 的开关），换到 v3-264 跑（cr-EXA-010）：
  - decode 干净步和 T4R 重合：1,024 / 1,152 / 1,280 token 是 66.5 / 70.1 / 72.1 ms，T4R 66.4 / 70.5 / 72.0 ms；在 v3-017（EX-010）是 76.7 / 81.0 / 83.0 ms。
  - 首轮预热吞吐 704,638，v3-017 上同样的首轮预热是 569,258（+24%）。其他配置的首轮预热在 719,522–758,923。
  - 所以 12-18 "example 比 u16 低 22%" 的结论把节点差异算成了底座差异；EX 的两轮都在 v3-017，当时没有同节点对照。剩下约 3–5% 的差距和 KV 从 104 降到 87 GiB（vllm#71249 的 20 GiB 预留）方向一致，还没单独测。
  - 为什么 v3-017 慢还不知道：节点检查（带宽、单卡 GEMM）没看出来。已加入 `exclude_nodes.txt`；直接复测（队列 DS4，作业 469230）在排队等该节点空出来。
- 12-25 19:3x N25 的 005 / 010 作废：prefill 在 64k / 128k 提示词上访存崩溃，和 decode 是同一个 aiter `_unsorted` 问题（主模型的 2 token 桶也会触发），之前只给 decode 换了表。`engine/leg.sh` 改为两条腿都用去掉 `_unsorted` 行的表（232872c36）。重跑：v3-264 直接跑完整轮（cr-EXA-015，该节点已不是首轮），v3-261 预热后再跑完整轮（N25 015 / 020）。
- **12-25 17:4x 更正（重要）：两卡测试里"长短混合慢约 10%"主要是假数据造成的，不是 −22% 的主因。** vLLM 的假数据连接器把压缩格式的 index key 缓存填成全 0，每行打分全部相同，top-512 走最慢的分支。单卡测 aiter 内核（作业 469044 随机 key、469065 全 0 key，v3-224，4 个稠密索引层合计每步）：全 0 时 aiter 0.1.31 比 0.1.30 多 7.0 ms（混合 150k）/ 5.3 ms（混合 100k）/ 3.7 ms（90k 加一个 850k），和两卡测到的 +8.4 / +4.6 / +4.0 ms 对得上；随机 key 时只多 0.8 / 1.0 / 1.0 ms（约 1%）。变慢的只有 top-k（每次 534 → 656 μs、1,024 → 1,303 μs、364 → 528 μs），打分内核不变；0.1.32 和 0.1.31 一样。`instr/lyl_decode_bench.py` 已改成填随机 MXFP4 key。
- **整轮日志重新比对（`w-up/scripts/steps_cmp.py`，三轮各取最后 60 分钟）**：同一计算图大小、前后都没有新请求的步，T4R 和 u16 基本重合（0.98–1.05），example（EX-010）在所有大小上都慢 14–21%（128 token 30.5 → 35.6 ms，1,152 token 70.5 → 81.0 ms）；`execute_model` 里的 CPU 时间不变，所以慢在 GPU 执行。同一个 example 镜像在两卡测试里和 T4R 差不到 2%，所以问题只在完整 P/D 部署里出现。
  - 两轮的 decode 启动命令、MoE 调优表逐项相同，唯一差别：T4R / u16 有 `VLLM_AUX_STREAM_HIGH_PRIORITY=1`（#72381，12-17 关闭，做 example 时去掉了）。约 20 轮正常整轮都开着它，分布在多台节点上，同配置之间只差 1–2%；没开的只有 example 的两轮（都在 v3-017）。12-17 判断"没有收益"依据的是单引擎测试，没有在完整 P/D 里关掉测过。
  - 推断（待验证）：HIP 默认 4 条硬件队列按创建顺序轮流分给流，P/D 部署里多了 Mooncake 等组件的流，辅助流可能落到主流所在的队列上，共享专家不再和路由专家并行。高优先级流来自另一个池子，避开了这个冲突。
  - 验证中：队列 EXA（作业 469073，v3-264）：12-18 的 example 镜像，每轮 20 分钟窗口。第一轮（开）没跑出流量：新节点现装的 `pyarrow` 27.0.0 读不了轨迹数据集（CAPACITY），已在 `engine/agentx.sh` 用 `UV_CONSTRAINT` 限制在 27 以下；所以顺序改为 关（首轮，不计分）→ 开 → 关。
- 12-25 18:xx：真实数据版的两卡测试（cr-DS3-030，v3-039，随机 index key）：12-14 自带内核包 / 换成 12-07 内核包，8 个负载的中位比值 0.997（混合 150k 74.2 / 73.4 ms），内核包不影响 decode 步时。12-25 nightly / 12-14（cr-DS3-020）中位比值 1.001。
- 12-25 18:xx 第 2 步完成：单测（`w-up/scripts/unit_quick.sbatch`，作业 469146，v3-246）：我们的分支 144 个失败，原版 nightly 同样 144 个，用例分布相同（136 个是 `test_mooncake_connector_hma.py` 的 HiSparse 用例，6 个要登录 HF 才能下载的模型，其余 2 个）。单测抓到并修好了合并时引入的 3 处问题，其中 UMBP `_lookup_matches` 是静态方法却用了 `self`，会让带提前查询的 prefill 报错。分支头 `ef59e39035`（tree 61c3c965c49e，16 个提交，含移植的 #72381）。
- 镜像 `infera-vllm-dsv41:fe674eb79f68-n22b45754-m22b45754-p97ee63ac`（kit-n1225 fe674eb79）构建和自检通过；自检里 Mooncake 尾部修复的检查改为接受 vLLM #75166 之后的写法。第 3 步整轮（队列 N25，作业 469165，v3-261）已开始：005 预热（不计分）→ 010 完整轮。
- 12-25 17:0x–17:2x（实测，除标"推断"外；其中"长短混合变慢来自内核包"在全 0 key 下成立，见上面的更正）：
  - **长短混合变慢来自内核包，不是 vLLM 自身**（cr-DS2-010，v3-264，第 1 轮；同一个 12-14 vLLM，自带内核包 / 换成 12-07 镜像的 aiter 0.1.30.post2 + flydsl 0.5.3 + amd-kernels 12-03）：混合 150k 86.0 / 77.6 ms，混合 100k 80.7 / 76.1 ms，330×90k 加一个 850k 79.0 / 75.0 ms；150 请求混合 47.7 / 47.9 ms、240×90k 加一个 850k 59.4 / 59.4 ms（没有差别）。换回后等于 12-07 底座的水平（77.3–77.8 / 75.6–76.1）。
  - 机制（代码 + 日志，具体内核待单卡测试确认）：一步超过 768 行（约 256 请求 × 3）时，amd-kernels 的 indexer top-k 和 sparse MLA 都让给 aiter；4 个索引层（2、8、14、20）对全部上下文打分，最长的一行决定耗时，所以只有一个长请求也会变慢，240 请求（720 行）不会。
  - 12-25 nightly 单边值 84.8 / 81.0 ms（cr-DS3-010 第 1 轮，另一台节点，对照组因我的启动试验占卡没起来），也没有恢复。
  - **12-25 nightly 启动崩溃的原因**：aiter 0.1.32（ROCm/aiter#9360，12-08）给 1、2、4 token 的 a4w4 桶换成跳过排序的 `_unsorted` 第一段内核；DSpark draft MoE（128 专家 top-3）的 4 token 桶在捕获计算图时第二段内核 `gemm2_a4w4_…bm16_bn256_bk128` 访存出错。两次崩溃是同一个内核；和可扩展 KV 无关。把这 6 行换成 8 token 桶的行后，114/114 张图捕获成功、能正常服务。example 原来的 `DMOE_MAP` 里 `8=2` 在新 aiter 上会把 8 token 桶也换成 `_unsorted` 行，已去掉。
  - 第 2 步：各 PR 合到 vLLM `22b45754a`（12-25 nightly 的提交）。#73258 / Yiranwu/vllm#6、#72385、#72389、#72394、#74895、#69230 干净；#71277 取 `97b89d9408`（它的最新头合了比 nightly 更新的 19 个 main 提交，含 Rust）；#72388、#72384、#63998 和 #72397 的提前查询手工解决冲突（UMBP 的提前查询改成和准入共用"最多能命中到哪个 token"和"只查全注意力组"的判断）。实验分支 `llying-001/vllm:llying/exp-dsv41-recipe-22b45754a`（169d623101，每个 PR 一个提交，tree 195d3ff221d2，不含编译代码改动）。单测、镜像构建进行中。
  - example 工作树 `kit-n1225`（分支 `llying/ex-dsv41-n1225`，34e791fac，未推送）：底座换到 22b45754a，两条腿加 `serving_transient_gib: 4`，`dmoe_table.py` 自动避开 `_unsorted` 行。整轮队列 `w-up/queue/N25`（005 预热不计分 → 010 完整轮）已写好，等镜像。
