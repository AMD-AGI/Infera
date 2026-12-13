# 上游 PR 的验证数据：方案（12-13 草案，待确认）

## 1. 要求（12-13 16:31 用户）

每个 PR 的描述提供 #71125（bug fix）/ #71277（perf gain）那样的数据：**最新 main 与 main + 本 PR 的精度、性能对比**；
PR 不依赖其他 PR 时单独测，必须叠在其他 PR 上时只叠它必要的依赖。

## 2. 参照 PR 的数据形式（#71125 / #71277，实读）

- **环境说明**：最新 ROCm nightly 镜像（例 `vllm/vllm-openai-rocm:nightly-<sha>`）；核对镜像里被改文件与 PR 的基准一致（md5）；
  PR 组只把 PR 的文件只读挂载进同一镜像，其他一切相同。两组同时跑在节点两半（GPU 0–3 / 4–7），第二轮交换。
- **精度**：GSM8K 全量 1,319 题 5-shot（InferenceX `infx.bench eval` 或 `lm_eval`），带标准误；有 MTP 时加接受长度门。
- **性能**：`vllm bench serve`：长上下文 decode（如 104 × 65,536 入 / 4,096 出，取全部请求都在 decode 的窗口内的步长 p50/p90）、
  random 1k/1k 多个并发（TPOT / ITL p50、输出 tok/s），两轮。必要时跨模型复查。
- **单元测试**：镜像 + PR 文件，命令与 pytest 汇总行。
- 改动只在开关打开时生效的，两组用同一套文件、只差开关（#71277 的做法）。

## 3. 现状（实查）

- 8 个 PR 的描述都有单元测试；没有一个有"main vs main + PR"的端到端精度 / 性能对比，多个写着 "will follow"。
- 最新 nightly：`nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409`（12-13，比镜像基准 899943466 新 516 个提交）。
- 在 5a571ad7 上按依赖挑提交（登录节点模拟）：

| PR | 必要依赖 | 在 5a571ad7 上 |
|---|---|---|
| #72381 辅助流优先级 | 无 | 干净 |
| #72384 UVA 用 HIP VMM | 无 | 冲突：`vllm/v1/worker/gpu/buffer_utils.py`（代码） |
| #72385 FP8 combine（+ 跟进修复 bef7f914f1） | 无 | 冲突：`.buildkite/test_areas/distributed.yaml`（只有 CI 配置） |
| #72388 MXFP4 dispatch（DSV4.1 窗口） | #71277（其前两个提交） | 干净 |
| #72389 草稿模型不用 a4w4 | 无 | 干净 |
| #72394 3 段切分（+ 通信流修复） | #70331（第三方，PR 叠在其上） | 干净 |
| #72396 最短 prefill 优先 | 无 | 冲突：`tests/v1/core/test_scheduler.py`（测试） |
| #72397 UMBP 预取 | #72396 | 同上 |
| 融合 Q RoPE（vLLM，未开 PR） | aiter#7997（rebase 版，aiter 侧两文件） | 干净 |

有冲突的 PR：测试时在本地解决；PR 分支本身需要合入 main（merge，不 force-push），更新 PR 前先给你看。

## 4. 每个 PR 的测试设计（草案）

模型统一用 DeepSeek-V4.1-Flash（MI355X，单节点 `vllm serve`，两组各占半个节点）；与我们 1P1D 配方相同的关键参数（fp8 KV、
`--moe-backend aiter`、DSpark k=2 等），每项只改该 PR 相关的开关。

| PR | 两组 | 负载（`vllm bench serve`） | 精度 | 预期 |
|---|---|---|---|---|
| #72381 | main / main + PR（开关开） | 1k/1k 多并发（默认阈值 256 token 以下共享专家走辅助流，即 decode）；P 侧 32k 预填充 | GSM8K + DSpark 接受长度 | 未知；1P1D 修复后 P 单引擎开关开 / 关同速（443 / 444 ms） |
| #72384 | 同一套文件，只差开关 | 1k/1k（确认无回退）；UVA 用户态锁页内存量与 KFD 撤队列计数 | GSM8K | 性能不变，锁页内存从 GB 级降到百 MB 级 |
| #72385 | 同一套文件，只差开关；DP2，`allgather_reducescatter` | 长 prompt 预填充为主（AITER 自定义 RS 不接管的大小） | GSM8K（有损，必须测） | P 侧 combine 字节约减半 |
| #72388 | main + #71277 / main + #71277 + PR（开关开） | 长上下文 decode、1k/1k、预填充 | GSM8K + 接受长度 | decode / 预填充 MoE 层变快 |
| #72389 | main / main + PR（a4w4 开关开） | 1k/1k | GSM8K + DSpark 接受长度（关键） | 草稿模型回到 a8w4 后接受长度恢复 |
| #72394 | main + #70331 / main + #70331 + PR（含修复） | 长 prompt 预填充吞吐（P 单引擎同类负载）、长上下文 decode（确认 decode 不受影响） | GSM8K | 预填充 MoE 重叠 |
| #72396 | main / main + PR（策略开） | 混合长短 prompt 的 TTFT p50/p90 | GSM8K | 短请求 TTFT 下降 |
| #72397 | main + #72396 / main + #72396 + PR | 需要 UMBP 连接器（P/D）；AgentX 类负载 | GSM8K | 待定 |
| 融合 Q RoPE | main + aiter 覆盖 / 再 + PR | 长 prompt 预填充 | GSM8K | P 满步 −3%（1P1D 实测） |

## 5. 资源估计

每个 PR：两组同时起服务约 20–30 分钟 + 两轮负载约 1 小时 + GSM8K 约 20 分钟，约 2 小时 × 1 个节点；9 项共约 18 节点小时，
两个节点约 1–1.5 天。先做差距最明确、对配方最重要的：#72394（含修复）、#72385、#72388，再做其余。

## 6. 用户决定（12-13 16:33）

DeepSeek-V4.1-Flash 单节点 `vllm serve`、两组各占半个节点同时跑；基准用最新 nightly 5a571ad7 + 挂载 PR 文件；
顺序 #72394（含修复）→ #72385 → #72388 → 其余；有冲突的 PR 本地解决测试，PR 分支之后用合入 main 的方式更新（先给用户看）。
16:42 用户：继续自主推进，约 12 小时后回来 review。decode 重叠的代码由后台子代理写（16:36 起，只用登录节点、不推送）。

## 7. 测试脚本与做法（★27）

- `w/scripts/pr_ab.sh SPEC RUN SWAP`：两组同一镜像，各 DP2 × TP1（与 1P1D 每条腿相同），main 组 = 镜像原样，pr 组 = 挂载 PR 文件 + PR 开关；
  起服务前核对镜像里被改文件与 PR 基准一致（新文件则必须不存在）。同时对两组跑：预填充 `vllm bench serve` random 16384 入 / 32 出、
  512 条、并发 32；decode random 1024 / 1024、640 条、并发 64；GSM8K 全部 1,319 题（kit 的 `accuracy_probe.py`，零样本，
  并发 64）。`w/scripts/pr_ab_analyze.py` 出结果行。
- 两轮分到两台节点同时跑：r1 main 在 GPU 0,1，r2 PR 在 GPU 0,1（与参照 PR"第二轮交换两半"等价，节省一半时间）。
- 与参照 PR 的差别：GSM8K 用零样本全量（参照用 5-shot `lm_eval` / InferenceX），每组 2 卡而不是 4 卡。

## 8. 执行记录

| 时间 | 事件 |
|---|---|
| 12-13 16:38 | #72394（#70331 + #72394 + 修复）在 5a571ad7 上干净应用，改 5 个源文件，覆盖文件 `w/overlay/pr72394-main`（pr/、base/） |
| 12-13 16:45 | q67 两轮开始：r1 在 n10-29（main GPU 0,1），r2 在 n06-25（PR GPU 0,1）；nightly 镜像 n06-25 拉取 18 s；镜像文件核对通过 |
| 12-13 16:46 | r2（n06-25）main 组起不来：`ncclCommInitRank` 报 `hipIpcGetMemHandle failed : invalid argument`。两组容器同时启动、共享宿主 IPC 与 /dev/shm，两组的 worker PID 相同（都是 59 / 62，实查日志）；推断是 NCCL 共享内存 / IPC 名称冲突。r1（n10-29）两组都过了这一步（时序不同）。处理：新脚本 `pr_ab2.sh`（`--pid=host`，PR 组晚 90 s 启动），r2 用它重跑（q67b，运行名 `pr72394-r2b-*`）；正在跑的 r1 不改 |
| 12-13 16:55 | #72385（+ bef7f914f1，CI 配置冲突保留 main 的）与 #72388（含其所叠的 #71277 两个提交）在 5a571ad7 上的覆盖文件生成；spec `w/ab/pr72385.spec`、`pr72388.spec`。新驱动 `pr_ab3.sh` = `pr_ab2.sh` + 负载 decode512（1024 / 1024，2560 条，并发 512，使 decode 步聚合超过 512 token，#72388 的窗口）。通用队列模板 `stage/qab-template.sh`（文件名带 spec 与轮次）；排 q68（#72385 两轮）、q69（#72388 两轮） |
| 12-13 17:05 | 其余 PR 的覆盖文件与 spec：#72381（开关）、#72389（无开关，看 DSpark 接受长度：`pr_ab3.sh` 每个负载后存 /metrics，分析脚本按负载算接受长度）、#72384（在 5a571ad7 上的代码冲突本地解决：main 改为 `current_platform.get_accelerator_view_from_cpu_tensor`，PR 的回退分支改用它，见 overlay 的 `buffer_utils.resolved.diff`）、#72396（测试文件冲突，只挂 vllm/ 下文件；PR 组加 `--scheduling-policy shortest_prefill_first`；新负载 mixed：8192 ±90% 入 / 64 出、768 条、并发 48）。`pr_ab3.sh` 增加 PR_ARGS（只给 PR 组的服务参数）、PR_EXTRA（vllm 包外的文件，如 aiter）。排 q70（#72381）、q71（#72389）、q72（#72384）、q73（#72396）各两轮。#72397 需要 UMBP 连接器（P/D），单节点 `vllm serve` 测不了，另行安排；融合 Q RoPE 需先确认 nightly 里 aiter 的文件版本 |
| 12-13 16:55 | r1（n10-29）两组都在 553 s 内起来、无 traceback，预填充负载开始 |
| 12-13 17:04 | **#72394 r1（n10-29，main GPU 0,1 / PR GPU 4,5，实测）**：预填充总吞吐 78,226 → 75,766 tok/s（−3.1%），TTFT p50 1484 → 1387 ms（−6.6%）、p90 2922 → 3014 ms（+3.1%），该负载里的 ITL p50 20.4 → 23.4 ms（+14.8%）；decode（1k/1k 并发 64）输出吞吐 +1.0%、TPOT p50 −1.4%；GSM8K 1,319 题 0.960 / 0.959。PR 组的预填充吞吐比 main 低，与预期相反；单轮且两组在不同插槽，等 r2（交换 GPU）再判断。aiter 版本检查失败（aiter 导入时探测 GPU 架构、容器没给 GPU），改 q675b 重排 |
| 12-13 17:08 | **#72394 r2b（n06-25，PR GPU 0,1 / main GPU 4,5，`pr_ab2.sh`，实测）**：预填充总吞吐 78,441 → 91,737 tok/s（+17.0%），TTFT p50 −2.6%、p90 2897 → 2407 ms（−16.9%），TPOT p50 −16.2%；decode 输出吞吐 −0.8%；GSM8K 0.962 / 0.964。**main 两轮几乎相同（78,226 / 78,441），PR 两轮差 21%（75,766 / 91,737）**。r1 用的是旧脚本（两组同时启动、容器内 PID 相同，同类条件下 r2 曾出现 NCCL IPC 错误）；推断（未验证）：r1 的 PR 组可能受此影响。处理：同一 spec 另名 `pr72394c` 用 `pr_ab3.sh` 再跑两轮（q67c，排在队首），r1 结果暂不采用 |
| 12-13 17:08 | aiter 检查（q675b）：nightly 5a571ad7 带 aiter 0.1.31.post1，两份 sparse MLA 文件与 v0.1.30.post2 不同 → 融合 Q RoPE 的 aiter 覆盖文件不适用，需要按 0.1.31.post1 重新 rebase 才能在 nightly 上测 |
| 12-13 17:15 | aiter 侧按 0.1.31.post1 做三方合并（base = 我们 rebase 时的 main eff012836，theirs = rebase 后的提交 b8f515608）：两文件都干净合并；0.1.31.post1 的两份原文件 blob 与 nightly 里安装的一致（515f4e4e / 2a27691b）。目录 `pr-work/smla-rope/overlay-aiter-v0.1.31.post1/`。spec `ab/prrope.spec`（vLLM 4 个文件 + aiter 2 个文件，aiter 文件同样先核对基准），排 q74 两轮 |
| 12-13 17:26 | **#72385 两轮（实测）**：预填充总吞吐 +6.1%（r1，n10-29，PR 在 GPU 4,5）/ +8.9%（r2，n06-25，PR 在 GPU 0,1），TTFT p50 −12.8% / −9.4%、p90 −11.9% / −8.0%；decode 输出吞吐 −1.3% / −0.8%；DSpark 接受长度不变；GSM8K main 0.964 / 0.960、PR 0.957 / 0.961（合计 0.962 vs 0.959，标准误 ±0.0054）。拟写的 Result 段落见 `PR-RESULT-DRAFTS-1213.md` |
| 12-13 17:42 | **#72394 重跑 r1（`pr72394c`，n10-29，main GPU 0,1 / PR GPU 4,5，`pr_ab3.sh`，实测）**：预填充总吞吐 79,017 → 94,893 tok/s（+20.1%），TTFT p50 −13.2%、p90 −18.7%，TPOT p50 −17.7%；decode −1.2%；接受长度不变；GSM8K 0.962 / 0.962。与旧 r1（同节点同 GPU 位置，旧脚本）的 −3.1% 相反 → 旧 r1 作废。#72385 与 #72394 的 decode 都是 PR 组低约 1%（两种 GPU 位置都如此），而两个 PR 都不改 decode 路径；新增 A/A 对照（q695，两组都是原镜像，只是第二组晚 90 s 启动）量化这一偏差 |
| 12-13 17:45 | **#72394 重跑 r2（n06-25，PR GPU 0,1，实测）**：预填充 78,210 → 90,949（+16.3%），TTFT p50 −17.5%、p90 −21.2%，TPOT −13.8%；decode −1.4%；GSM8K 0.957 / 0.960。有效三轮：+20.1% / +16.3% / +17.0%。Result 草稿已写入 `PR-RESULT-DRAFTS-1213.md` |
| 12-13 18:07 | **#72388 两轮（实测）**：预填充 +18.5% / +16.8%，TTFT p50 −12.6% / −32.9%；高并发 decode（decode512，进入 512 token 窗口）输出吞吐 +4.8% / +8.3%、TPOT −4.8% / −7.2%；并发 64 的 decode（窗口以下）+0.7% / −1.1%；接受长度不变；GSM8K 0.960→0.962、0.964→0.962。Result 草稿已写入 |
| 12-13 18:27 | **A/A 对照两轮（两组都是原镜像，第二组晚 90 s 启动，实测）**：r1（n10-29，第二组在 GPU 4,5）预填充 −2.0%、decode −0.8%、GSM8K 0.961 / 0.960；r2（n06-25，第二组在 GPU 0,1）预填充 **+7.5%**（TTFT p50 +14.9% 而 TPOT −13.6%）、decode −0.6%、GSM8K 0.963 / 0.956。结论（依据实测）：① PR 测试里 decode 低约 1% 与 A/A 的 −0.6 / −0.8% 一致，属于测试方法的组间偏差，不归因于 PR；② 512 条的预填充负载（约 100 s）组间波动可达 ±5–8%，#72385 的 +6.1% / +8.9% 落在其中，不能下结论；#72394（+16–20%）、#72388（+17–18%）明显超出；③ GSM8K 两组相同代码也会差 0.007。处理：`pr_ab4.sh`（预填充 2048 条，约 4 倍时长），队列模板改用它；先排 A/A 长版（`aal`）量波动，再重测 #72385（`pr72385l`），其余 PR 用新版。现两台节点在跑 u16 整轮（对齐主线） |
| 12-13 20:36 | 37789 只剩约 30 分钟，队列条目被它逐个放回（不够时间）。为免作业结束时条目卡在 running/，把 14 个待跑条目移到 `queue/stage/hold-1213/`；38375 重新开始或 38472 开始后，先放 q76（u16 与旧栈 k50 严格配对），再按 aal → pr72385l → #72381 → #72389 → #72384 → #72396 → 融合 Q RoPE 放回 |
