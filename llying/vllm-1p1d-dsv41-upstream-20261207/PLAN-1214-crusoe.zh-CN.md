# DeepSeek-V4.1-Flash 1P1D 上游对齐：crusoe 上的方案（12-14）

入口文档：`HANDOFF-1214-crusoe.zh-CN.md`。本文记录 crusoe 上已完成的准备（实测）、u16 与旧栈 k50 严格配对的方案、PR review 的安排，以及需要你选择的决策（★）。

术语：**u16** = vLLM 上游 main + 我们的 PR 构成的镜像（本次要对齐的对象）；**k50 / k50old** = crusoe 历史最佳配方及其旧镜像（ABA 里的 B 组）；**队列 UA / UB1 / UB2** = 我提交的三个集群作业的内部名字，每个占一台机器 4 张 GPU、按顺序跑测试：UA = agentx 作业 419782（crsuse2-m2m-v3-183，ABA 对齐），UB1 / UB2 = burst 作业 419966（v3-080）/ 419967（v3-222），跑 PR 对比的第 1 / 第 2 次重复。PR 对比、A/A 的含义见 `REVIEW-1214-PRs.zh-CN.md` 开头的术语表。

## 1. 已完成的准备（实测，12-14 04:40–05:15）

| 项 | 结果 |
|---|---|
| QOS | agentx = `-A amd-agentx -q amd-agentx-qos`（2 天）；burst = `-A amd-agentx -q amd-burst-qos`（1 天，可被抢占）。旧文档里的 `-A amd-hyperloom` 已不再关联（提交被拒） |
| 计算节点网络（作业 419663，v3-014） | GitHub（api / raw / git fetch，含 fork 分支）、Docker Hub（registry、nightly c0e35334 / 5a571ad7 的 manifest）、Hugging Face、PyPI、crates.io、static.rust-lang.org 全部可访问 |
| HF 缓存 | 作业内 `module load hfc` 可用（`HF_HUB_CACHE=/mnt/hf_cache`）；缓存里已有 DeepSeek-V4.1-Flash（rev 314113f8，与现用 `/shared_nfs/huggingface_models/...` 平铺副本同一版本，config 逐字节一致）和 openai/gsm8k（740312ad，与 env.sh 的 `GSM8K_PARQUET` 同一快照）。1P1D 流水线用节点 NVMe 上的模型副本和 `data/gsm8k_test.jsonl`，运行时不访问 HF；PR 对比测试改用 hfc 缓存 |
| 上游 kit | `kit-up` = Infera `llying/dsv41-upstream-wip` 3e836a927 的 worktree（干净）；它包含 crusoe 旧 kit 3a04b8423 + 19 个提交 |
| 修复镜像（作业 419667，v3-014，5 分钟） | `build_image.sh` 打印的 tag 与 AUS 相同：`infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1`；GPU 自检通过；`VLLM_BUILD_INFO` = vllm 899943466 + 22 个 PR 提交，含 `Split AG/RS: plain stream for the collectives when compute has all CUs`；已存 `/shared_nfs/liyingli/images/infera-vllm-dsv41_3e836a927fe5-nc0e35334-m89994346-p2d4969d1.tar`（9.9 G） |
| 覆盖文件基准 | 镜像里被 u16 覆盖的 10 个 vLLM 文件、被 rope 覆盖的 4 个文件，与 `overlay/u16/base`、`overlay/rope/base` 逐字节一致；aiter 两个被覆盖文件（sparse_mla.py / sparse_mla_fp8.py）与 aiter tag v0.1.30.post2 的 md5 一致 |
| w-up | `/shared_nfs/liyingli/vllm-pd-dpsk/w-up`：从 w 拷 scripts / instr / tune / run_queue.sbatch / InferenceX（符号链接）/ data/gsm8k_test.jsonl，放入 crusoe-pack 的 arms / overlay / ab / pr-work / pr_ab4.sh / pr_ab_analyze.py；161 个文本文件里的 `.../w` 绝对路径改为 `.../w-up`；`env.sh`：REPO = kit-up，IMAGE = 修复镜像，BASE_IMAGE = 该镜像的 nightly c0e35334 |
| 队列条目 | `w-up/queue/stage/UA/010-u16-c1152.sh`（包里原样）、`020-k50old-c1152.sh`（包里原样 + `entry_main` 调 w 的 pipeline，并把 w 的 pipeline / env.sh 拷进本轮快照）。**还没放进队列，没有提交队列作业** |
| 干跑（登录节点，只 source 不起容器） | u16：P 有 `--long-prefill-token-threshold 8192`、split AG/RS 三段 + 共享专家窗口、FP8 combine；D 有 `VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2`；13 个挂载源文件都在。k50old：与 12-09 Q/020（863,378）用的 arm 链、instr、tune 相同 |

和 HANDOFF 第 4 节不同的地方（实查）：

- `scripts/queue_loop.sh` 写死了 `source /shared_nfs/liyingli/vllm-pd-dpsk/w/scripts/env.sh`（HANDOFF 只提到改 env.sh 和 run_queue.sbatch）。不改的话，w-up 的队列作业会读 w 的 env.sh（W = w、旧 kit、旧镜像）。已随全局路径替换改掉。
- crusoe 的旧 kit 现在是 028638398，不是 054985cc1。crusoe 的 k50 历史轮（12-07 至 12-09）用的是 3a04b8423；之后的 3 个提交（12-10 至 12-12：多 prefill 实例、UMBP NUMA 绑定、UMBP_SHARED）都只在设置 `PREFILL_GPU_GROUPS` / `UMBP_NUMA_BIND` / `UMBP_SOCK_NAME` 时生效。逐段读 diff，默认路径的命令与参数不变（代码事实；没有跑测试验证）。k50old 照用现在的 w/kit。
- w 的 `env.sh`、`pipeline_cr.sh` 与 Q/020 那轮的快照逐字节相同；k50 的 arm 链（k50 → k45 → … → k02，12 个文件）在 12-07 之后没有改过。

## 2. u16 与旧栈 k50 的严格配对（队列 UA）

### 2.1 做法

1. 提交（agentx，2 天）：
   `cd /shared_nfs/liyingli/vllm-pd-dpsk/w-up && sbatch -A amd-agentx -q amd-agentx-qos -t 2-00:00:00 -J lyl-dsv41-q-UA -x "$(paste -sd, exclude_nodes.txt)" --export=ALL,QUEUE=UA run_queue.sbatch`
2. 节点准备（w-up 的 run_queue.sbatch，与 crusoe 历史轮相同）：节点体检（docker、内存 ≥ 1100 GB、/dev/shm ≥ 450 GB、他人遗留容器只 stop）→ node_prep（模型拷到 NVMe、拉 nightly c0e35334 / rust / etcd、从 tar 加载修复镜像、GSM8K、trace 数据集、kit-up 的 RDMA 预检）→ 页缓存大时 node_prime → node_bench。
3. 条目按名字顺序执行（每轮：起栈 → smoke → 精度门（GSM8K + needle）→ kv-aware 检查 → golden 重启 → AgentX c1152 计分 1 小时 → 节点内分析，约 2 小时）：

| 条目 | 配方 | 代码 / 镜像 |
|---|---|---|
| 010-u16-c1152 | u16 = u13（修复镜像 + k50 参数）+ 融合 Q RoPE + FP8 combine 跟进修复 + decode 重叠（覆盖文件，D 上 PARTS=2） | w-up pipeline、kit-up、修复镜像 |
| 020-k50old-c1152 | crusoe 旧栈 k50 | w pipeline、w/kit、旧镜像 054985cc1e03-nightly-9c1d45c2（第一次用时从 tar 加载，约几分钟） |
| 030-u16-c1152-r2（★29：ABA） | 同 010 | 同 010 |

### 2.2 每轮的有效性检查（人工看文件确认）

- summary 行：`up in`、`RDMA ok`、精度门（gsm8k ≥ 0.95 量级、needle 全对）、`AgentX c1152 rc=0`、请求成功数与历史相当（约 97–99k / 110k）；没有 `INVALID`（Engram 回落到 /dev/shm）、`engine died`、`NOT RDMA`。
- u16 的 D 日志有 `AITER MoE computes GEMM2 in 2 blocks of output columns and FP8-combines each block`；P 日志里融合 Q RoPE 的路径生效（AUS 上的判据同 u14）。
- 产物齐全：`logs/<RUN>/`（prefill.log、decode.log、agentx-c1152 结果、steplog-p / steplog-d、analysis/steplog.txt、window-metrics.txt）与 `packed/<RUN>/`。
- 首轮偏慢的识别（crusoe 实测：L/010 777,383、O/010 692,890 都是新节点第一轮，P 满步中位数 510 / 582 ms，TTFT p50 10.0 / 21.6 s；正常轮 P 约 432–457 ms、TTFT p50 3.7–4.3 s）：某轮 P 满步中位数 > 500 ms 或 TTFT p50 > 8 s，记为"节点状态异常"，不进比值。

### 2.3 判读

- 主指标：同节点 u16 / k50old 吞吐比；分量：P 满步中位数、D 纯解码步拟合（dt = a + b × 请求数，360 请求处的值）、TTFT p50 / p90。
- u16 / k50old ≥ 1.00 → 860k 对齐在 crusoe 上确认，进入 HANDOFF 第 2 节第 4 项（最终镜像）。
- 比值按 ABA 计算：两轮 u16 的平均 / k50old（某轮被判为节点状态异常时不进平均，并写明）。
- 0.99 ≤ 比值 < 1.00 → 不下结论，另排一组反序（k50old、u16、k50old）。
- < 0.99 → 看 D 拟合与 P 满步哪一侧慢，确认 D 上重叠生效；按慢的一侧排查，不改正在跑的队列。
- 额外参照：crusoe k50 历史正常轮 837,729 / 853,677 / 844,613 / 850,351 / 842,445 / 848,053 / 863,378。

### 2.4 失败时

| 情况 | 处理 |
|---|---|
| NOT STARTED（GPU 显存被占、端口占用） | w-up 的条目由 queue_loop 自动放回并重试（最多 3 次，间隔 10 分钟）；k50old 条目走 w 的 pipeline，summary 写在 w/logs，queue_loop 看不到，不会自动重试 → 监控看到后手动放回 |
| 起栈失败 | pipeline 自动把 GMU 降 0.03 重试一次；再失败 → 看 prefill / decode 日志，不进下一轮比较 |
| 精度门或 kv-aware 失败 | 该轮无 AgentX 点；查原因，修好前不比较 |
| 抢占 | 监控报 `PREEMPTED?` → 把 `running/` 里的条目移回队列；配对已拆到两台节点时，在新节点上把整组重跑（已完成的那轮留作额外数据） |
| 节点体检拒绝 | run_queue 自动排除该节点并重提交（最多 4 次） |

### 2.5 监控（已挂上）

`w-up/scripts/watch_up.sh`（登录节点，只读）：w-up 与 w 的 summary 关键行（START / END / 结果 / 失败）、构建结果、作业状态变化、`PREEMPTED?`（队列有条目卡在 running/ 而无作业在跑）、`STALL`（110 分钟无新行）、`IDLE`、`QUEUE-LOW`。

## 3. PR review（进行中，12-14 05:00 起）

按你的要求，在 PR 对比测试之前对每个 PR 做全面 review（实现、逻辑、功能、性能、与最新 main 的冲突、测试缺口）。六个后台子代理并行（只用登录节点读代码，不推送、不在 GitHub 留言、不改分支）：

| 项 | 代码 | 结果文件 |
|---|---|---|
| #72394（+ #70331、通信流修复 5c1dc7736d） | `src/up/wt/pr72394` | `w-up/review/pr72394.zh-CN.md` |
| #72385（+ 跟进修复 6e4f92e571）、decode 重叠（374c13fd60） | `wt/pr72385`、`wt/dmo` | `pr72385.zh-CN.md`、`decode-moe-overlap.zh-CN.md` |
| #72388、#72389 | `wt/pr72388`、`wt/pr72389` | `pr72388.zh-CN.md`、`pr72389.zh-CN.md` |
| #72381、#72384 | `wt/pr72381`、`wt/pr72384` | `pr72381.zh-CN.md`、`pr72384.zh-CN.md` |
| #72396、#72397（含维护者提出的排序接口进展） | `wt/pr72396`、`wt/pr72397` | `pr72396.zh-CN.md`、`pr72397.zh-CN.md` |
| 融合 Q RoPE（vLLM a604363116 + aiter#7997 rebase 的覆盖文件） | `wt/rope`、`src/up/aiter` | `fused-q-rope.zh-CN.md` |

本地仓库：`/shared_nfs/liyingli/vllm-pd-dpsk/src/up/vllm`（blobless；origin = vllm-project，fork = llying-001；PR 头在 `refs/pr/<n>`），最新 main bded28aa0（比 nightly 5a571ad7 新 33 个提交）。

GitHub 上的现状（实查）：8 个 PR 都是 draft；#72384 / #72385 / #72388 / #72396 / #72397 有合并冲突（mergify）；#72396 的维护者（Yiranwu，12-09）要先合一个排序接口，再把 SPF 移到接口上。
另：fork 上有今天新推的 `llying/rocm-moe-mxfp4-dispatch-pack-main`（59ed15c12，#71278），不是本会话推的，不碰。

review 完成后：汇总成一份问题清单（★ 标推荐的修改范围）给你看；需要改的代码先推 fork 实验分支，再用 `pr_ab4.sh` 做"最新 main vs main + PR（只叠必要依赖）"的对比（crusoe 作业 4 卡，两组各 DP2）。PR 本身在你看过数据前不动。

## 4. 待你确认的决策

| # | 决策 | 推荐（★） | 其他选项 | 理由 |
|---|---|---|---|---|
| ★29 | 严格配对跑几轮 | **A：ABBA 四轮（u16、k50old、k50old、u16），约 8.5 小时，一个 agentx 作业内** | B：只跑 AB 两轮（HANDOFF 原方案），约 4.5 小时 | crusoe 新节点第一轮偏慢（L/010、O/010 实测低 8–18%），AUS 上两组配对也都是"后跑的那轮更高"；ABBA 让两种配方各占一次前位和后位，单对的先后顺序影响被抵消 |
| ★30 | 配对什么时候跑 | **A：现在提交，与 PR review 并行** | B：等 review 全部完成、代码改完再跑 | 配对测的是 AUS 上已验证的 u16 配方本身（覆盖文件不变），回答"上游配方能否在 crusoe 达到 k50"；review 引出的代码修改要经 PR 对比测试和（涉及配方时）新一轮整轮确认，不影响这次配对的结论。agentx 作业排队时间不定，先排上可减少等待。代价：若 review 发现 u16 用到的代码（#72385 跟进修复、decode 重叠、融合 Q RoPE、#72394 修复）有需要修的缺陷，配对结果对应的是修改前的代码 |
| ★31 | PR 对比测试的 QOS | **burst**（每项约 2 小时，可被抢占，被抢占后重排） | agentx | agentx 留给需要连续数小时的整轮；PR 对比单项短 |

**你的决定（12-14 05:55）：** ★29 → ABA 三轮（u16、k50old、u16：两轮 u16 的平均对 k50old，第一轮的先后影响由第三轮平衡，比 ABBA 少一轮）；★30 → 现在提交，与 PR review 并行；★31 → PR 对比测试用 burst。

## 5. 执行记录

| 时间 | 事件 |
|---|---|
| 12-14 05:58 | 队列 UA = 010-u16-c1152、020-k50old-c1152、030-u16-c1152-r2（030 与 010 内容相同）；agentx 作业 419782 在 crsuse2-m2m-v3-183 开始 |
| 12-14 06:00 | **模型暂存问题（实查）**：`/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash` 的 48 个 safetensors 自 12-13 15:57 起是指向 `/shared_nfs/models/...` 的符号链接，目标不存在；node_prep 的 `stage_model.sh` 用 `find -type f` 跳过了它们，只拷了约 16 MB 就写了 `.complete`（照此 010 起栈会因缺权重失败）。处理：在队首插入 `005-stage-model-hfc`（新脚本 `stage_model_hfc.sh`：从 hfc 缓存 `/mnt/hf_cache/.../snapshots/314113f8...` 跟随符号链接拷到 NVMe、逐文件核对大小后写 `.complete`；失败则 PAUSE 队列），拷完后按 run_queue 的做法再清一次页缓存（node_prime_ctr，独占节点保留 50 GB），避免第一轮在大页缓存下开跑。w-up 的 `env.sh` MODEL_SRC 与 `stage_model.sh` 已改为走 hfc（临时文件 + mv）。w 的同名脚本有同样问题，未改（w 的 k50old 轮用同节点 NVMe 上已暂存的同一份权重） |
| 12-14 06:22 | 005 完成：从 hfc 缓存拷 510 GB（48 个 safetensors）用 186 s；页缓存 1012 → 66 GB。010-u16 开始 |
| 12-14 06:40 | 010-u16 起栈 902 s，smoke 全过，精度门通过（gsm8k 0.970，needle 全对），kv-aware 通过；D 日志有 `AITER MoE computes GEMM2 in 2 blocks ...`；容器内核对 aiter 两个覆盖文件与 u16 的 vLLM 覆盖文件 md5 一致（`srun --overlap docker exec md5sum`）。进入 AgentX |
| 12-14 06:45 | 10 份 PR review 完成，汇总见 `REVIEW-1214-PRs.zh-CN.md`（详细在 `review-1214/`）。跨 PR 的主要事实：MRV2 下 AITER AG/RS 从不运行，D 上 M ≥ 1024 的步一直走 FP8 combine，HANDOFF / PLAN-1212 对 u16 收益来源的推断需要改写 |
| 12-14 08:00 | burst 侧（PR 对比）第一次重提后两轮 A/A 都在第二组起栈时失败（`hipIpcGetMemHandle`，两组 worker PID 相同），已改 `pr_ab5.sh` 并重提 419966 / 419967，详见 `REVIEW-1214-PRs.zh-CN.md` §5。UA（419782，ABA 配对）不受影响，010-u16 的 AgentX 在跑 |
| 12-14 08:35 | **010-u16 完成（实测，v3-183 上的第一轮）**：有效性条件全部满足（门禁 gsm8k 0.970、needle 全对；RDMA 两侧正常；无 INVALID；P 步长中位数 480.5 / 479.2 ms；TTFT p50 4.88 s）。稳态窗口 1200–2400 s：**799,423 tok/s/GPU**（整轮 794,702；92,500 / 105,248 请求成功，差 12,748 与历史各轮相同）；KFD eviction 76 次 ≥ 500 ms、共 301.7 s（历史 k50 各轮 73–246 次）；D 停顿 > 5 s 2 次。对照：crusoe 历史 k50 整轮 837,729–863,378；历史上新节点第一轮 L/010 777,383、O/010 692,890。结论按 ABA 等 020-k50old、030-u16-r2 |
| 12-14 10:47 | **020-k50old 完成（实测，同一台 v3-183 的第二轮）**：门禁 gsm8k 0.970、needle 全对；RDMA 两侧正常；无 INVALID。整轮 **835,496 tok/s/GPU**（96,782 / 109,530 请求成功），稳态窗口 1200–2400 s **876,719**；TTFT p50 / p90 4.30 / 10.57 s。P 步长中位数 458.0 / 458.1 ms；D 纯解码步拟合 dt = 22.9 ms + 0.125 ms × 请求数（360 请求处 67.9 ms）；KFD eviction ≥ 500 ms 2 次、共 1.6 s；停顿 > 5 s 5 次（都在 P）。10:39 的 stall watch 报警读的是 09:31 的预热进度行，当时正式压测已在 10:32 结束，不影响结果。与 010-u16 对比（实测）：整轮 u16 / k50old = 0.951，稳态 0.912；P 步长 u16 慢 4.9%（480.5 vs 458.0 ms）；D 在 360 请求处 u16 慢 4.6%（71.0 vs 67.9 ms）；KFD eviction u16 76 次共 301.7 s，k50old 2 次共 1.6 s；没有 FULL graph 描述的步 u16 4%、k50old 1%。按 ABA 规则等 030-u16-r2（10:47 开始，约 13:00 出结果）再算比值，现在不下结论 |
| 12-14 12:54 | **030-u16-r2 完成，ABA 三轮跑完（实测，同一台 v3-183）**：门禁 gsm8k 0.985、needle 全对；无 INVALID。整轮 **842,331 tok/s/GPU**（97,299 / 110,047 请求成功），稳态窗口 **878,236**；TTFT p50 / p90 3.93 / 10.52 s；P 步长中位数 453.9 / 455.5 ms；D 拟合 21.8 + 0.126 × 请求数（360 处 67.2 ms）；KFD eviction 94 次共 120.3 s；没有 FULL graph 描述的步 1%。作业 419782 随后按规则（队列空）结束。 |
| 12-14 17:50 | **ABA 结果（实测）**：三轮整轮 u16 第一轮 794,702 / k50old 835,496 / u16 第二轮 842,331；稳态 799,423 / 876,719 / 878,236。按定好的算法（两轮 u16 平均 ÷ k50old）：整轮 **0.980**，稳态 0.957，落在"< 0.99 → 查 D 拟合与 P"那一档。查 D 与 P（实测）：u16 第二轮 P 步长 453.9 / 455.5 ms、D 在 360 请求处 67.2 / 67.4 ms，k50old 458.0 / 458.1 ms、67.9 / 67.9 ms，第二轮两项都不慢于 k50old；u16 第一轮 480.5 / 479.2 ms、71.0 / 72.3 ms，两项都慢约 5%，没有 FULL graph 描述的步 4%（另两轮 1%），KFD eviction 总时长 301.7 s（第二轮 120.3 s、k50old 1.6 s）。同一配置的两轮 u16 相差 5.7%（整轮），比 u16 与 k50old 之间的差还大，所以这组 ABA 分不出 u16 和 k50old 谁高。推断（不当结论）：差距来自第一轮，与历史上新节点第一轮偏慢（L/010、O/010 低 8–18%）一致；单看第二轮，u16 / k50old = 1.008（整轮）、1.002（稳态）。下一步见 ★37 |

| ★37 | ABA 结果分不出高低，下一步 | **A：再提交一个 agentx 作业，同一台机器上按 k50old、u16、k50old、u16 跑四轮，第一轮只当预热不计入（或开跑前先做一轮短预热），用后三轮按 ABA 算；约 8.5 小时** | B：按"新节点第一轮偏慢"的历史规律，把 u16 第一轮判为节点状态异常、不进平均，直接用第二轮 / k50old = 1.008 认定对齐 | C：接受 0.980，按 < 0.99 去查 u16 的 D / P 慢在哪里 |
|---|---|---|---|---|
| 理由 | | 用数据而不是推断来排除"第一轮偏慢"：先跑一轮预热，再让两种配方各占前后位置 | 省时间，但排除第一轮的依据只是历史规律，属于推断 | 第二轮的 D / P 已经不慢于 k50old，查不出东西的可能大 |

**你的决定（12-14 17:55）：★37 → B。** u16 第一轮按"新节点第一轮偏慢"判为节点状态异常，不进平均；u16 第二轮 ÷ k50old = 1.008（整轮）/ 1.002（稳态），**860k 对齐在 crusoe 上确认**。按 HANDOFF 第 2 节进入第 4 项（最终镜像）；最终镜像带哪些 PR，要先看 8 个 PR 的 ABA 结果（`REVIEW-1214-PRs.zh-CN.md`，整理中）。
