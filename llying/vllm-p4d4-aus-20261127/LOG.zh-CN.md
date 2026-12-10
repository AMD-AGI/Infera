# 执行记录（新的在上）

## 11-30

- 16:00 PR #256 ready + Copilot review：4 条（AL 门禁只报告、无 render 组时 worker 退出、串行下发不遵守 prefill guard 模式、串行流丢 SSE 结束跟踪）都修了。第二轮指出 Mooncake 拓扑的 `cuda:<i>` 在 HIP 版本里匹配不上（应为 `hip:<i>`）：
  确认属实（GPU 显存一直走全网卡 + #4540 同名网卡）；但改成 `hip:<i>` 把每张 GPU 钉在最近网卡后 C152 只剩 27,731、decode 182 次 KV 接收失败（ionic_k 只通 ionic_k）。改为拓扑只列主机内存（与已测配置等价），smoke 6/6、0 次接收失败，已在 PR 回复。
- 13:10 PR #256：串行下发改为 `--vllm-mooncake-serial`（Rust、要求 http），去掉空闲连接超时与 Python tokenize（issue #257），补丁文件按内容命名，镜像按 digest 固定；Pareto 图加 #235；CI 全过，转 ready。
- 05:40 **Infera recipe PR 验证**（37087，n06-33，GEM=0）：分支 `llying/vllm-p4d4-glm5.2`（main 3528a242 + #246 / #248 / #251 + tokenize 移出事件循环 + 空闲上游连接 + GEM connector + `Dockerfile.vllm.glm52` + `examples/vllm_p4d4_glm5.2`）。
  CI 同款：pytest 3,100 passed、Rust fmt / clippy / test 全过；镜像 156 s 构建、11 个补丁应用、镜像内单测 124 passed；示例：smoke 6/6、GSM8K C152 0.9704、AL 3.240（0.973，pass）；C152 计分进行中。`holder/KEEP`：跑完不释放节点。
- 04:00 用户决定：(a) 关闭 Infera #250、fork #7，沿用路由选 rank（已关、分支 revert 209a4bd8）；(b) InferenceX 规定 GLM-5.2 只收 SGLang，vLLM 高交互端不做（`MODE=mix`、C2 两次提交已 revert，队列项移到 `holder/parked/withdrawn-1130/`）；
  (c) Pareto 表补 E2E normalized p90（网站默认口径）作参考；(d) n02-21 不处理；(e) recipe 提成单个 Infera PR（镜像 + 示例 + 依赖的 infera 代码，并入 #246 / #248 / #251）。PR review 文档 `patches/REVIEW.zh-CN.md`。
- 00:15 **sweep 完成**：C32 草稿 6 22,619、p90 99.0（草稿 5 22,685 / 99.0、草稿 4 22,500 / 97.5）→ 草稿长度收益在波动附近，沿用草稿 4，不补 eval。
  最终曲线、W 推荐、与 mix 交接写入 `results/pareto/README.zh-CN.md`、`SUMMARY`、`PARETO-PLAN`、`kit/README`。队列已空，37063 空 10 分钟后自动退出释放 n06-25。

## 11-29

- 21:31 **3c 完成**：C48 W=0 / 125k / 1M → 交互性 p90 87.7 / 89.6 / 90.8、各 rank 均衡（p90）1.71 / 1.54 / 1.43，单调；C96 W=1M 对 125k：p90 74.6 对 72.6、均衡 1.20 对 1.33。
  推荐：C128 及以上 W=125,000，C96 及以下 W=1,000,000。接着跑 C32 草稿 5 / 6。
- 16:58 用户：取消 37019，改提单节点作业跑完剩下的 sweep 后释放。37019 已取消；提交 **37063**（1 节点、12 h、排除 n02-21，执行器 `HOLDER_EXIT_WHEN_EMPTY=1`：队列空 10 分钟后退出、作业结束释放节点；单节点模式加规则 b：有 n04-29 时用另一台）。
  发现 n02-21（已被 NHC drain）上的旧执行器还活着，在继续领任务：30（C48 W=1M）、31（C96 W=1M）都在约 70 分钟后部署失败，32 正在跑。
  已放 `STOP-smci355-ccs-aus-n02-21`（跑完手上的就退出），30 / 31 / 32 与草稿长度 40 / 41（C32 草稿 5 / 6，DP4）都放进 q-any 交给 37063；失败目录标 `*-failed-nodehang`。
- 13:45 **n02-21 卡死**：12:55 C32 decode TP4 的 GPU Hang 之后，C16 TP4 启动时旧的 vpd-prefill 容器删不掉（docker 卡住），之后 `srun` 也进不去，Slurm 状态 MIXED+NOT_RESPONDING；
  很可能 GPU 挂起拖垮了驱动、进程停在内核里，需要管理员重启。处理：暂停所有 decode TP4 测试（23 挪到 parked），3c 的 DP4 三轮留在队列；已请用户决定是否报管理员、剩下的 sweep 在哪里跑。
  C16 TP4 结果目录改名 `*-failed-nodehang`。
- 12:55 **C32 decode TP4 正式轮失败**：计分约 30 分钟时 decode 报 "HW Exception by GPU … reason: GPU Hang"，libhsa-runtime abort，worker 退出，错误率 10.09% 超限（fast 1200 s 没碰到）。
  怀疑 TP 的 all-reduce 路径（AITER custom all-reduce + FULL cudagraph，DP4 从未走过；sglang mix 当初也因 AITER custom all-reduce 加了 `--disable-custom-all-reduce`），也可能是偶发硬件挂起。
  C16 TP4 照常跑（也挂则基本确定是 TP4 路径）；之后加一轮 C32 TP4 + `--disable-custom-all-reduce`（23）。结果目录改名 `*-failed-gpuhang`。
- 12:25 C16 DP4：10,581、p90 111.8（每 rank 1.2 个在跑，最忙 / 平均 1.60 / 2.00）；p90 ~112 时 mix（c10）14,780 更好 → DP4 下与 mix 的交接点在 p90 约 105。
- 12:00 拿到 InferenceX 网站 GLM-5.2 的接口数据（`results/infx-dashboard/`）：交互性 p90 ≲ 100 时 P4D4 的吞吐/GPU 是 sglang mix 的 1.5–3 倍、ATOM PD 的约 2 倍；p90 150 以上只有 mix。交接点在 p90 约 110–150 → 在 C32 TP4 正式轮之后插入 C16 TP4（22），排在 3c 之前。
- 03:53 C32 decode TP fast 跑通（都 0 / 1–2 错误）：TP4 18,998 tok/s/GPU、交互性 p90 108.5、ITL p50 8.1 ms；TP2×DP2 18,426、p90 95.7、ITL 9.4 ms → TP4 两个维度都更好（fast，计算类选择可粗筛），撤掉 TP2×DP2 的正式轮；C32 只比 DP4 / TP4 正式轮。
  TP4 在 C32 的交互性 p90 已接近 InferenceX mix 在并发 4 的 110.5。3a 开始（C128）。
- 02:36 用户：用一台节点做 sweep（另一台用户另用），37014 到期没做完就在 37019 上继续用一台。选 n02-21，n04-29 交还用户（我的进程和容器已清空）。
  执行器加单节点模式（`holder/SINGLE_NODE`，37019 的批处理脚本会在两台上都启动执行器，非指定节点立即退出、不碰容器）；kit 加 `D_PARALLEL`（dp4 / tp2dp2 / tp4）。
  队列：fast 跑通 C32 TP4 / TP2×DP2 → 3a C128 / C96 / C64 / C48 / C32 / C16 → 3b C32 TP4 / TP2×DP2 正式轮。
- 02:25 **收尾**（用户：C152 下 W 的影响已经很小，取消 W=62,500，工作收尾）。W=62,500 那一轮停掉（结果目录 `*-cancelled`），两台节点的执行器退出（`holder/STOP`）、容器已清理，节点交还用户。
  最后两点：F-B0 W=125,000 重跑 68,577（偏低全部来自 TTFT 9.41 对 7.78 s）、W=250,000 70,211 → 路由选与引擎选打平，推荐 W=125,000。最终结论见 `SUMMARY.zh-CN.md`。
- 01:20 用户：不要为了占满节点排冗余任务，节点剩余时间另有任务。撤掉 84（F-B0 W=125k 的完整 eval + 计分：数值与 C1 相同，eval 冗余）；只保留 W 扫描的最后一点（W=62.5k）。
- 01:10 C152 已饱和（decode KV 打满 72–78% 的时间、TTFT 均值 8 s 多；C168 吞吐 −11%、TTFT 20.6 s、decode 反而变空 → 瓶颈转到 prefill），最好点就在 C152，C136 不扫（用户），已撤出队列。
- 00:45 **问题（我的失误）**：18:22 监控到期后没有重挂，队列 22:58 跑空后两台节点空闲到 00:42 才发现、补上任务。之后监控加了"队列只剩 ≤ 1 项"的提醒。
- 17:49–22:58 跑完的点（37014 第四次分配，n02-21 + n04-29，这次没被抢占）：
  - F-B1 W=0 69,874；F-B1 W=125k 70,763；**F-B0 W=125k 70,989**；C1 C168 62,839（越过拐点，TTFT 均值 20.6 s）；
  - **按 README 从头复现 C1（eval + 计分）：GSM8K 0.9719，70,122** → kit 复现成功，C1 四次均值 70,412。
  - C136 部署失败：上一轮的显存还没释放（GPU 2 只剩 141 GiB）；`run.sh` 部署前改为等所有 GPU 显存释放（sysfs），C136 重排。
  - 结论见 `results/F/`：加请求数权重后路由选与引擎选持平（+0.8%），输出增长（B1）不需要。新排：F-B0 W=125k 重跑、W=250k / 62.5k、C136。

## 11-28

- 16:45 用户：没有更高优先级的 QOS，继续用现在的作业（37014 / 37019，QOS batch，会被 perf / dcgpu-* 等抢占）。按"一个任务一个点"继续。
- 14:21 **37014 第三次被抢占**（跑了 1 小时 53 分）。抢占前跑完了 **seqB C1（n10-29，不用 GEM）：70,647**；中断的 F-B1 W=0（n04-29）和 F-B1 W=125,000（n10-29）作废。
  C1 三个节点 70,672 / 70,209 / 70,647，最大差 0.7%，节点差异（含 GEM / 非 GEM）在 1% 以内 → 不再强求同节点成对，改成每个任务只跑一个点（被抢占最多损失一个点），
  对照用 C1 的三次均值约 70,500：62 F-B1 W=0、63 F-B1 W=125k、64 F-B0 W=125k、70 / 71 C1 C136 / C168、72 按 README 从头复现 C1。
- 14:04 **seqA C1（n04-29）：70,209 tok/s/GPU**（n04-25 上 70,672，−0.7%，可重复）。第一次有引擎选 rank 时的均衡度：最忙 / 平均在跑数 p50 1.18、p90 1.36；
  KV 最满的 rank p50 0.98、最空的 0.83；73% 的采样里有 rank 的 KV > 95%。n04-29 上：D 69,744、E 70,455、C1 70,209 → E 对 C1 +0.3%（波动内），THP-off 看不出作用；
  GEM 调优表（D 对 E）也看不出收益。
- 11:44 **37014 第二次被抢占**（11:39 收到 SIGTERM，跑了 1 小时 22 分），重新排队，Slurm 估计 14:21 再开始。两个节点上的 C1 都中断（n04-29 还在预热，n02-21 正式计分了 36 分钟），结果目录改名 `*-preempted`。
  另外，n04-29 这一轮的预热用了 70 分钟还没结束（以前约 20 分钟），最后一个请求一直没返回，原因待查。
- 10:21 37014 重新开始：smci355-ccs-aus-n02-21（amdgpu **6.16.13**，有 `ib_peer_mem`，新节点）+ n04-29（6.19.14）。n04-29 跑 60-seqA。
  n02-21 节点检查（150 GiB）：dma-buf 注册后可分配 0（双倍计数），**peer memory 137.5 GiB（正常）**，GEM 137 GiB → GEM=0，KV 用 hipMalloc + peer memory
  （`MOONCAKE_DISABLE_HIP_DMABUF=1`），与用户的规则一致；libionic 用镜像自带的；GPU i ↔ ionic_i。n02-21 先构建 C1 镜像（新节点从头构建），再跑 61-seqB。
  注意：两个节点的 C1 之差同时包含节点差异和 GEM / 非 GEM 的差别。
- 02:05 F-B0 比 C1 低的原因（计分前后 decode 计数器之差）：各 decode rank 的生成 token 数，C1 是 4.13M / 4.14M / 4.22M / 4.14M（最多 / 平均 1.015），
  F-B0 是 4.29M / 4.24M / 3.87M / 4.12M（1.039）；抢占 18 / 16 / 20 / 17 对 18 / 22 / 12 / 23。请求数分得均匀，但输出长度没被记账，rank 间的生成量更不均，
  DP 每一步等最忙的 rank → ITL 变差。F-B1（计入流式输出）正是针对这一点，下一轮先跑。
- 01:58 排程改成"一个任务依次跑完需要同节点比较的几组"（`holder/item_seq.sh`），抢占或换节点也不会拆散一组：
  - 60-seqA：C1 → F-B1（W=0）→ E；
  - 61-seqB：C1 → F-B1（W=125,000）→ F-B0（W=125,000）；
  - 之后：70 在 C1 上扫 C136 / C168；71 按 kit README 从头复现 C1（eval + 计分）。

  原来散排的 4 个任务挪到 `holder/parked/`。v0.34.0 镜像不再需要，构建项也挪走了。用户确认 37019 保持依赖 37014。
- 01:07 **37014 被抢占（PREEMPTED，01:02 收到 SIGTERM）并自动重新排队**，Slurm 估计 09:07 再开始；37019 依赖它（afterany），也要等。
  中断的两轮（n04-25 的 F-B1、n04-29 的同节点 C1）作废，结果目录改名 `*-preempted`；执行器启动时会先清理遗留容器，分到的节点变了就把旧节点队列里的任务挪到 q-any。watcher 重新挂上。
- 00:08（11-28）**E 计分：70,455 tok/s/GPU**，同节点 D 是 69,744：decode GEMM 调优表在 nightly 上没有收益（ITL 相同），去掉不损失；`results/E/`。n04-29 接着跑 C1（看 THP-off）。

## 11-27

- 23:48 **F-B0（路由选 rank，请求权重 0）vs C1（引擎选 rank），同在 n04-25：69,998 对 70,672（−1.0%）**；路由分得很均匀（各 rank 4,575 / 4,638 / 4,374 / 4,431 个请求），但 ITL p50 高 0.3 ms、交互 p50 68.5 对 70.1。只按预约的输入 token 记账不跟踪输出增长和请求结束，与 crusoe 的分析一致。
  kit 加了每 10 s 的引擎指标采样（`kit/tools/metrics_sampler.py`）和 `dp_balance.txt`（最忙 / 平均在跑数、各 rank KV）。n04-25 接着排：F-B1（W=0，已在跑）→ C1 重跑（带采样，均衡度基线）→ F-B1 W=125,000。
- 22:32 **D 计分：69,744 tok/s/GPU**（n04-29），decode 加载了 GEMM 调优表；与 C1（n04-25）不同节点，同节点结论等 E 和 n04-29 上的 C1。`results/D/`。
- 22:12 **C1 计分：70,672 tok/s/GPU**（n04-25，18,105 个请求 17 个失败），延迟与 a49 replay 接近；`results/C-C1/`。为了和 D / E 同节点比较，在 n04-29 加排一轮 C1 计分。
- 20:55 D（C1 + THP-off + decode GEMM 调优表）eval 通过：GSM8K 0.9727（C152），AL 门禁 3.277 / 3.33 = 0.984（pass）。路由 B1 的 fmt / clippy / 测试在 Infera main 上全部通过，配方分支的路由二进制已重编。
- 20:37 **C1（nightly + 12 个上游 / fork PR）eval 通过**：GSM8K 0.9682（C152，真实接受；a49 是 0.9689）；InferenceX AL 门禁实测 3.254 / golden 3.33 = 0.977（0.95–1.05 内，pass），草稿层 FP8 indexer（fork #12）生效。接着 3600 s 计分。
- 20:30 路由 B1 的 `cargo fmt --check` 没过（3 处格式），clippy / 测试因此没跑；按 rustfmt 的输出改好，两个分支 amend 后推送，在 n04-25 上限 16 核重跑检查和编译。下一批排程：E 在 n04-29（与 D 成对），F-B0 / F-B1 在 n04-25（与 C1 成对），都只计分（数值与 C1 相同，C1 的 eval 已覆盖）。
- 20:23 **阶段 B 完成：a49 在 aus 上 69,682 tok/s/GPU（crusoe 71,061，−1.9%，对齐）**，GSM8K 0.9689 通过；详见 `results/B-a49/`。
- 19:47 C1 fast（nightly + 12 个补丁）：5,422 个请求 0 失败，58,804 tok/s/GPU（fast 模式 1200 s，只用于跑通）。修了 AgentX 汇总的两个设置：`KV_OFFLOAD_BACKEND_METADATA`、`IS_MULTINODE=true`（按 PD 分离统计 GPU，与 crusoe 和 Infera+sglang 的 P4D4 一致）。#15–#17 新测试 77 个全过。
- 18:57 测试重跑（各补丁自带的测试改动都打上后）：原版 / C0 / C1 的三个回归文件全部通过（metadata_sync 在 C0 / C1 上 83 个，多出的 12 个是 #11 新增的）。之前 46 个失败确认是测试 checkout 的问题。
- 18:46 C1 fast 第三次：部署成功（nightly + 12 个补丁在真实部署里能起来），AgentX 客户端失败：AIPerf 的 ZMQ ipc 套接字路径在结果目录下超过 ~107 字节。`TMPDIR` 改成挂载进容器的节点本地短路径 `/ax-tmp`（crusoe 脚本也是这样做的），`eval.sh` 的 AL 门禁同样改了。
- 18:43 **a49 在 aus 上的 InferenceX eval**：全量 GSM8K（1,319 题，5-shot）在并发 152、真实接受下，strict-match / flexible-extract 都是 **0.9689**（阈值 0.90，通过）。AL 门禁没跑成：`kit/eval.sh` 传给它的是服务根地址，少了 `/metrics`，已修复；之后 C1 / D 的 eval 会跑 AL 门禁。结果在 `results/a49-gsm8k-c152/`。
- 18:35 单元测试的结论：
  - 原版 nightly：三个回归文件 136 个全过。
  - `test_rocm_paged_mxfp4_indexer.py`：在 C0 和 C1 上单独跑都是 55 个全过；之前的崩溃只在多个文件放在同一个进程里跑时出现。
  - `test_rocm_aiter_mla_sparse_metadata_sync.py` 的 46 个失败：C0 测试 checkout 只打了 `vllm/` 下的改动，测试文件还是 main 的原版，和 #11 改过的代码对不上。已重建两份 checkout（测试改动一起打上），排了重测。
  - #15 新测试失败 1 个：测试伪造的 quant config 缺字段（测试 bug），已修复并推送。
- 18:20 问题：`kit/engine/up.sh` 里把引擎命令写成了多行，`bash -c` 只执行了第一行（prefill 成了 PP1、没有 MTP，加载时 OOM）。改为传一行，C1 fast 重排。
- 18:12 节点检查结论（两个节点相同，amdgpu 6.19.14，有 `ib_peer_mem`），150 GiB 显存注册：
  | 方式 | 注册后可分配显存 | 实际空闲 |
  |---|---|---|
  | hipMalloc + dma-buf | 0 | 137.7 GiB（双倍计数） |
  | hipMalloc + peer memory | 0 | 137.7 GiB（双倍计数） |
  | GEM + dma-buf | 137 GiB | 0.56 GiB（与实际一致） |

  6.19 上 dma-buf 和 peer memory 都有双倍计数，所以用 GEM（与用户的判断一致）；镜像自带的 libionic 能注册，不挂主机的。
- 18:10 问题：
  - C1 fast 的 prefill 启动 OOM，原因是和我重跑的节点检查（GPU 0–2 上各注册 150 GiB）撞在了一起；以后 GPU 测试只在节点空闲时排。
  - 节点检查第二次重跑时报 "Stale file handle"：我提交时 `git pull --rebase` 替换了正在被 bash 读的脚本。改成每个任务先把脚本树复制到节点本地 `/tmp`（`holder/snap.sh`），从副本运行；回放目录 R 改为每个节点一份。
  - C1 单元测试：新增测试 76 过 1 失败；回归文件 `test_rocm_aiter_mla_sparse_metadata_sync.py` 46 个失败，正在用原版 nightly 做对照，确认是不是补丁引入的。
- 17:52 37014 开始，节点 smci355-ccs-aus-n04-25 / n04-29，两台都是 amdgpu 6.19.14，都有 `ib_peer_mem`；GPU i 和 ionic_i 在同一个 PCIe 交换芯片下（与 crusoe 相同），8 块网卡都是 ACTIVE。
- 18:05 nightly 镜像构建的两个问题：(1) Dockerfile 里补丁路径少了 `vllm/` 一层；(2) 补丁都打上后，导入检查失败：#17 在模块顶层用了 `@gluon.jit`，构建时没有 GPU，`vllm.triton_utils` 把 gluon 换成没有 jit 的占位对象，而 `_aiter_ops` 导入时会连带导入它。已在 llying-001/vllm#17 上修复（gluon kernel 放进 `if HAS_TRITON:`，head 14798047），补丁文件已刷新。被连带失败的正式轮先挪到 `holder/parked/`，C1 跑通后再放回。前面各层（Python 3.14 上安装 Infera、重新构建 Mooncake）都成功了。
- 17:58 我的失误：重跑节点检查前把检查结果（含完成标记）挪走了，两个节点构建完 v0.34.0 镜像（有缓存，186 s）后领到的 a49 任务因"no probe"直接退出。已重新排进节点专属队列（a49 fast → n04-25，a49 正式 → n04-29），各节点当前任务（nightly C0 / C1 的构建与 fast）结束后先跑。
- 17:55 问题：节点检查里三个显存注册测试都没跑起来（`docker run --group-add render` 用了组名，镜像里没有 render 组），GEM=1 是失败后的默认值。改成传主机的数字 gid（`test_C1.sh` 也一样），用 `srun --overlap` 在两个节点上重跑节点检查，和正在进行的镜像构建并行。
- 15:34 静态准备进展：
  - 节点检查（`probe/probe_node.sh`）：在 nightly 原版镜像里跑 150 GiB 的 dma-buf / peer memory / GEM 三个用例，镜像自带和主机的 `libionic` 各一轮，按结果自动定 GEM 和 libionic。
  - 阶段 B 回放（`replay/`）：crusoe 脚本原样组装，路径替换用 sed，逻辑改动在 `aus.patch`（9 处）。
  - InferenceX main 版的 eval / AgentX（`kit/`）。
  - 队列：每个节点各构建一次 v0.34.0 镜像，然后由空闲节点领走阶段 B 的 fast 和 full。
  - 核对了在线 FP8 的范围：模型 78 个主干层，NextN 草稿层编号 78，FP8 只作用于 0–77，符合规则。
  - nightly 补丁集、路由侧选 rank 由子 agent 并行准备。
  - 一个小问题：一次提交带进了子 agent 还在生成中的 `patches/meta/` 草稿，等补丁集定下来后整理。
- 15:10 工作目录挪进 Infera 分支 `dev/pd_opt/vllm_glm52_agentx` 的 `llying/vllm-p4d4-aus-20261127/`；原路径 `bench_agentx/vllm-p4d4-aus-20261127` 是指向这里的软链接（37019 的批处理脚本写的是原路径）。
- 14:55 提交 37019（2 节点、24 h、`afterany:37014`），因为 QOS 单作业最长 24 h；用户在问为什么又提交了一个作业，取不取消由用户决定。
- 14:00 核对测试方法：吞吐的计法与 InferenceX 一致（a49 复算 ≈ 71,07x）；eval 不一致（应该是全量 GSM8K 1,319 题、并发等于计分并发、阈值 0.90，外加 AL 门禁），客户端 918524ff 比 main 落后 3 个月。详见 PLAN 第 9 节。
- 13:50 集群信息：aus 节点混有 amdgpu 6.16.13 / 6.19.14；网卡和 crusoe 一样是 ionic_0..7、GID index 1；模型在 `/perf_apps/data/models/GLM-5.2-MXFP4`；docker 以 root 运行，读不了 /home（NFS root-squash），所有挂载路径都放在 /perf_apps 下；节点上没有 /scratch。

### 12-01 19:45 UTC fork #13 上游 draft、各分支单测修复
- 分支单测作业 37182 / 37192：#15 新接线测试的 mock 缺 `moe_config`（修，c7ff0dfd1），#16 rebase（66a220463），#17 ruff 0.17.2 超长行（格式化，77bf3640b），重跑后 #15 38/38、#16 69/69、#17 22/22，lint 全过；四个 fork 分支已推。
- fork #13：上游 draft PR vllm-project/vllm#71125（rebase 到 main 6b013f57，加 Co-Authored-By 与 Signed-off-by）。待重点 review：PR 描述与逐行代码，由你确认后转 ready。
- #15/#16/#17 的性能 A/B（同一镜像同一代码，只差开关；GLM-5.2 DP4 MTP3）：作业 37196（#15/#16）、37197（#17，含 MXFP4 索引路径）；#14 单测作业 37198。
- 脚本：`upstream-validate/feat/validate.sh`；`branches/unit.sh` 加 `ONLY=` 过滤和 fork14 条目。

### 12-01 23:40 UTC #17 性能复核：不符合预期
- 服务 A/B（只差开关）：等长 64K +2.2%/+1.6%，FP8 索引 +1.8%，不等长 3K–125K +0.9%，1k/1k −0.3%~+3.8%（ITL，正值=变慢）。精度两侧都过。
- kernel bench（results/topk-bench-12012318）：Triton 每次约 52 µs 固定成本，只有 400K 长行混在 ≥64 行时才赢。
- 待重点 review：#17 当初 +1.4% 是 AgentX 单次，落在运行间噪声（3.5%）内。已排 AgentX C152 开/关交替 2×2 A/B（作业 37213）；如果仍无收益，建议配方关掉 #17（README 的参考数字需按新配置重测）。

### 12-02 01:10 UTC #15/#16 性能复核：符合预期
- 只差开关的 A/B：decode step p50 #15+#16 −3.1% / −3.8%（两半交换），#15 单独 −2.1%，#16 在 #15 上再 −1.4%；1k/1k c64/c128 ITL −2.6%~−4.6%、吞吐 +1.1%~+3.2%，c16 不在窗口内无变化；精度都过。

### 12-02 06:40 UTC #17 AgentX 2×2 结果
- F-B0 配置，C152，关→开→开→关：关 68,925 / 67,731，开 69,507 / 70,108 tok/s/GPU（开平均 +2.2%），interactivity p50 +4.2%、p90 不变。两次开都高于两次关。
- 结论：#17 是场景相关的优化（AgentX 长且长度差异大的上下文上有收益，合成短 / 等长负载上变慢），配方继续打开，保持默认关。待重点 review：是否按 sglang#47872 的参数降低固定成本后再考虑上游。
- 更正（07:00）：撤回"按 sglang#47872 降低 `_CAND` / `_OVER`"的建议——这两个参数是当初为生产 logits 有意加大的，降回去会丢掉本 case 收益。#17 维持现状，暂不推上游。

### 12-02 07:10 UTC 决定：#256 保持现状
- #256 镜像里的 vLLM 补丁仍是 12-01 review 之前的版本（#13 旧设计、#15 未限定 AITER experts、#17 无 `step_rows`），等这些 PR 都进上游后再统一更新镜像并重测。

### 12-04 06:40 UTC pre-commit
- GitHub 的 pre-commit workflow 对首次贡献者的 fork PR 处于 action_required（需 maintainer 点 Approve and run workflows）；Buildkite 的 "GitHub pre-commit check" 只是等 60 分钟后超时放行，不代表通过。
- 自己用 CPU 作业（8 核 / 24 GB / 0 GPU）跑完整 pre-commit：#71125、#69616 通过；#71277 mypy 1 处、#71278 mypy 2 处 + typos 1 处，已修（42715445、817d3a86，只是类型标注和测试代码），复跑全部通过并已推送。

### 12-10 06:50 UTC 配方依赖 PR 全面调研，写进 REVIEW 11.10
- 12-09：reviewer 两条私下意见的处理（DeepSeek-V3 交叉验证 #71125 / #69616；#71277 / #71278 改为模型 opt-in，修掉 #71278 提前 return，GLM-5.2 实测确认），
  `ty` 修复和 `kernels.yaml` 冲突解决后 push（#71277 `88d55972`、#71278 `eb549d2f`），四个 PR 的描述和两条评论已更新（命令由提交人执行）。
- 12-10 新情况：#71277 reviewer 又合入 main 并 `/ci run`（#109755）；#71125 出现测试文件冲突（待同意后解决）；#61985 再次冲突；#66771 被关闭；
  #58710 有第三方贴 gfx942 数据推动。详见 `patches/REVIEW.zh-CN.md` 11.10。
- 清掉 `results/` 下 20 个旧 eval 缓存（只删 `*/*/cache`），`/perf_apps` 可用空间 21 GB → 575 GB。
- 待重点 review：#71125 冲突的处理方式（两边测试都保留）。

