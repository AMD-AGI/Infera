# GLM-5.2 vLLM PD 优化分支挖掘：哪些提吞吐的方法能用到 DeepSeek-V4.1-Flash 1P1D（2026-11-29，只读分析）

来源：分支 `dev/pd_opt/vllm_glm52_agentx` 的工作树 `glm52/llying/`（`vllm-p4d4-crusoe-20261117`、`vllm-prefill-trackB-20261118`、`vllm-decode-trackA-20261118`、
`vllm-pd-progress-20261117`、`vllm-pd-opt-plan-20261123`、`vllm-pd-opt-20261123`、`upstream-vllm-20261117`、`vllm-p4d4-aus-20261127`）和
`/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/`；我们的文档在 `repo/llying/vllm-1p1d-dsv41-crusoe-20261123/`（下称"DSV4.1 文档"），
vLLM 源码 `vllm-src-9c1d45c2`。本文没有跑任何 GPU 作业；除第 4.1 节一处对仓库里现成逐步日志的小统计外，数字都引自上述文档，GLM 的数字若无说明都是单次运行。

---

## 0. 结论摘要

1. **GLM 的大收益都来自"去掉浪费"和"去掉浪费后加并发"，不是 kernel。** 按幅度排：加并发 C104→C152 +18%（a44→a49）；
   路由 tokenize 瓶颈 +18%（s8→s9）；decode 主机同步 +9.1%（a1）；prefill GPU 前缀缓存放大（GEM 0.88）+10.3%（b1-r1）；
   CPU 层 1.25→1.9 TB（现算 6.66%→3.92%，m6→m10）；decode 抢占重算 +4.2%（a2）；dense 在线 FP8 +3.2%（a34）。
   kernel / 通信小项每项 0.6–1.4%，GEMM 调表、THP-off、Mooncake 参数、PP 调度回移植都是 0 或负。GLM 自己的复盘也是这句话（pd-opt README"复盘"）。
2. **结构差异决定了大部分条目不能直接搬**：GLM 后期是 decode 受限（C152 时才转为 prefill 受限），prefill 是 PP4×TP1（无 MoE 通信）；
   我们从头到尾是 **P 受限**，P 是 DP2 + 跨 DP 的 TP2 MoE（AG/RS 走一条 xGMI）。GLM 的 decode 侧收益（sync skip、decode 前缀缓存、DP 均衡、top-k、
   草稿长度、decode 显存）在我们这里只改 ITL，不改吞吐；而 GLM 的 dense FP8、MXFP4 indexer、FP4 dispatch 我们已有（DSV4.1 recipe 本来就是 mxfp8 dense、
   mxfp4 indexer，FP4 dispatch 已做）。
3. **真正能迁移的是三类**：(a) **缓存容量 → 并发**（GLM m10 / b1-r1 / a46–a49 的链条）；(b) **P 的浪费账本**（GLM a0/a1/a54 的"GPU 空闲按并集算、
   找主机侧原因"，以及 prefill_usage 的逐请求现算分解）；(c) **topk ids/weights 打进 FP4 hidden all-gather**（a42）。
4. **我们文档里有几条"无效 / 暂停"的判断站不住**（第 4 节）：最重要的是"加大 KV 无效（命中已到理论上限）"。
   最新 c768 运行的 P 侧命中约 95.6%，AIPerf 理论 96.6%（summary.txt 每轮都是 0.966；服务端 0.978 含 D 侧，换算 P = 2×0.978−1），
   **现算 4.3–4.4% 里约 1 个百分点（约 23% 的 P 现算量）不是 trace 必算的**；c768→c832 每请求现算 +12%、OffloadingConnector 现算 −8%，
   都是容量效应。GLM 用同样的方法找到"长间隔会话整段丢失占现算 26%"，加容量后现算 6.66%→3.92%（离理论 3.55% 只差 0.37 个百分点）。
5. **我们的方法（找顶层瓶颈 → 修 → 加并发）与 GLM 一致**，但缺两样 GLM 证明最值钱的工具：按并集的 GPU 空闲 / 主机间隙分析（我们的 `trace_cat.py`
   "GPU busy" 是 kernel 时长之和，D 侧经常 >100%，P 的空闲从未真正测过），和逐请求现算分解。另外"容量类改动必须在重新扫出的峰值并发上评估"
   ——R29（offload，现算 −8%）只在 c768 比了 +1.1%，没扫 c832。

排序后的短名单见第 6 节（摘要：① P 关 cudagraph（16k 步，单变量）收回约 10 GiB/rank 给前缀缓存；② UMBP `lazy_offload`；③ topk ids/weights 打进 FP4 AG；
④ P GPU 空闲 / 非满步回收；⑤ 扩大主机层（Engram 表两条 leg 共享或加 `--mem`）；⑥ P 两 rank 按步长代价均衡；⑦ P 的 MoE AG/GEMM/RS 分块重叠；⑧ P 改 PP2）。

---

## 1. 两个场景的结构差异

| | GLM-5.2 P4D4（crusoe a49 / aus C1） | DSV4.1-Flash 1P1D（b4 / b5，c768） |
|---|---|---|
| 卡数 | 8（P 4 + D 4），整节点 | 4（P 2 + D 2），半节点（`--mem 1200G`） |
| prefill 并行 | PP4 × TP1：无 MoE 集合通信，只有级间收发；代价是流水线等待 6–10%、各级 78–95% 忙 | DP2 × TP1，MoE 跨 DP 做 TP2（AG + RS，单条 xGMI ~53 GB/s）；通信占 P GPU 时间 25–36%（含等对端） |
| decode 并行 | DP4（+EP4 权重切分），MTP 草稿 3→4 | DP2，MoE 同样跨 DP TP2；DSpark k=5（合成接受 3.51） |
| 注意力 / KV | DSA 稀疏 MLA（`ROCM_AITER_MLA_SPARSE`），MLA KV 约 44 KB/块/层 | DSV4 压缩 KV + SWA（bounded replay，SWA KV 不进前缀缓存）+ sparse MLA（AITER Triton `_sparse_mla_fp8`）+ Engram（主机表）+ mHC |
| 主机 KV 层 | OffloadingConnector 写穿 1.9 TB（每 PP worker 私有，精确锁页） | UMBP 449 GB 两 rank 共享（或 OffloadingConnector 224 GB/rank 私有） |
| 后期瓶颈 | C104：decode（周期里 decode 59%）；C152：prefill 算力 + decode KV 同时到顶 | 一直是 P：c768 TTFT 77% 是 P 排队，c832 时 91%；D KV 均值 0.7 |
| 吞吐口径对改动的弹性 | decode 步长 ×0.3–0.6；TTFT 每秒约 3% | P 每请求现算量、P 每 token 成本几乎 1:1（P 饱和时）；D 侧改动只影响 ITL |
| 合规 | InferenceX：不允许引擎补丁（覆盖层都要进上游），目标降精度要 eval，草稿不能改 | 同左；我们的 `instr/*.pth` 全是运行时补丁，正式提交前同样要上游化 |

两点推论：(1) GLM 的 prefill 侧经验（PP4 调度、阈值 / 分块）大多建立在"PP 流水线 + decode 受限"上，不能直接套；
(2) GLM 的 decode 侧经验只在我们 D 成为约束时（并发上到 c832 以上、D KV p90 0.92）才有意义。

---

## 2. GLM-5.2 实验目录（改变了吞吐的条目；正 / 负 / 中性）

ID 用于第 3 节对照。"幅度"是同节点成对差值（若无说明）；括号里是运行编号。

### 2.1 起栈与 prefill 缓存容量阶段（crusoe，C104，s / m / b 系列，多为 1800 s；`vllm-p4d4-crusoe-20261117/README`、`vllm-pd-progress`、track B）

| ID | 条目 | 实测 | 机制 / 针对的瓶颈 |
|---|---|---|---|
| G1 | prefill 只有设备缓存 | s1 预热中颠簸，命中 5%，中止 | 会话工作集 1,500 万 token > P 设备 KV 1,315 万；FCFS 下"命中低→算得多→排队长→更多被淘汰"自持 |
| G2 | CPU 层（OffloadingConnector 写穿）1 TB | s4 26,541 | 容量 |
| G3 | ARC 淘汰替 LRU | s6c 23,864（−10%） | 负；保留 LRU |
| G4 | CPU 层 1.25 TB + 路由 nofile 修复 | s7b 30,091 | 容量 + 前端稳定 |
| G5 | P/D 各 4 个 API server | s8 31,384（+4%） | 实际瓶颈不在这里（G6） |
| G6 | Python 路由 kv-aware 同步 tokenize → round-robin | s9 36,923（+18% vs s8） | 路由单核 100%，87% 在 encode（U15）；之后换 Rust 路由（s10 36,265，持平，尾延迟更好） |
| G7 | decode gluon paged MQA logits（sglang #47897，U12） | s13 42,724（+17.8% vs s10，其中含 ±10% 节点波动） | decode indexer logits 2.1 倍快；纯 decode 每步 −2.7–3.9% |
| G8 | prefill GEM、显存目标 0.88（P GPU KV 460 万→1,208 万 token） | b1-r1 33,203（+10.3% vs s7b） | **P 设备前缀缓存放大**；顺带修了 ROCm clr `deviceId` 导致的 offload 访存故障（U2） |
| G9 | renderer 线程 4（P/D）+ AITER AG/RS 进 FULL graph（U13）+ prefill GEM | m6 43,555（1500 s，稳态 48.6k） | prefill 渲染 1.35→0.21 s/请求（Python 分词在 TTFT 关键路径） |
| G10 | **逐请求现算分解** → CPU 层 1.9 TB + 精确锁页（U26） | m10 48,572（3600 s）；现算 6.66%→3.92%（理论 3.55%） | `prefill_usage.py` / `conv_timeline.py`：长上下文会话间隔 5 min 后整段被淘汰，占现算 26%；torch 锁页按 2 的幂取整浪费内存 |
| G11 | decode 用 vLLM 内部 DP 均衡（`INFERA_VLLM_DP_ENGINE_LB=1`，U28） | m14 49,183（1800 s），p90 全面改善 | 路由按登记输入 token 选 decode rank，不跟踪输出增长 |
| G12 | SimpleCPUOffload lazy（写回） | 28,696（现算 14% vs 写穿 5%） | 负：lazy 扫描窗口覆盖缺口（#66708），CPU 层只找到 12% 的 GPU 未命中 |
| G13 | 缓存感知准入（SPF 类重排） | s2b PD 停顿 / 死锁 | 负：Mooncake 并发下发时 P 侧重排不安全（U4），需串行下发 |
| G14 | NVMe FS 二级层 | 34,350（诊断） | InferenceX 不允许 NVMe 层计分 |
| G15 | decode `--max-num-batched-tokens 1024` / 显存 0.93 | m9b 崩溃 / f1 f2 无收益 | decode 显存余量 |
| G16 | P8D8 跨节点 | 未出分 | — |

### 2.2 decode 调度与 kernel 阶段（crusoe，C104，a 系列，3600 s 成对；`vllm-pd-opt-20261123/README`、`ITEMS-STATUS`）

| ID | 条目 | 实测 | 机制 / 针对的瓶颈 |
|---|---|---|---|
| G20 | **sync skip**：ROCm sparse MLA 元数据去掉 `seq_lens.cpu()` 与指纹后的 `synchronize()`（#58710 / #66400） | a1 +9.1%（45,337→49,476） | decode GPU 忙碌 83–92%→99.7%；trace_gaps 按并集找到每步 4–8 ms 空闲 + py-spy 93% 停在 `.cpu()` |
| G21 | **decode 前缀缓存**（被抢占请求命中自己的块） | a2 +4.2% | decode 抢占后本地整段重算占 decode 时间 10.8%→0.2%（U31） |
| G22 | decode DP 引擎均衡 | a3 +1.1% | 最忙/平均 1.28→1.13 |
| G23 | decode BF16 GEMM 调优表 + KV 感知 DP 均衡（W=14） | a5 +1.2% | KV 满的时间 53%→47%、抢占减半；GEMM 表本身约 0 |
| G24 | decode `--max-num-batched-tokens 2048` | a6 +1.0% | 激活预留减少 → KV +6.3% |
| G25 | FP4 dispatch（naive AG 前量化成 MXFP4） | a7 +0.6% | hidden AG 20–29→5–8 µs |
| G26 | vLLM 自带 top-k / Triton top-k v3 | a15 +0.5%（噪声）/ a18 +1.4% | decode indexer top-k 143→70 µs |
| G27 | prefill `--long-prefill-token-threshold 4096` | a19 +1.6% | prefill 准入排队 1.15→0.70 s（超长 prefill 不再饿死小请求） |
| G28 | prefill `--max-num-batched-tokens 4096` | a20 +0.8%；与 G26/G27 合起来 a25 +5.2% | PP4 每级批减半，流水线延迟 0.82→0.58 s |
| G29 | decode 显存 0.97 | a27/a28 +0.2%、a53 +0.36%（噪声） | — |
| G30 | Mooncake `MC_RDMA_SIGNAL_INTERVAL=32 MC_MAX_WR=4096` | a31 发送反复超时，−3.1% | 负 |
| G31 | PP4 prefill 调度回移植（#68560 + #68614） | a32 无收益（去掉停顿窗口 −0.7%） | 负载下 PP 空步本来就少 |
| G32 | MXFP4 indexer K cache（#61985，只目标层） | a33/a35 约 +1.3%（净 +0.4–1.0%） | indexer 字节减半、KV +2.9% |
| G33 | **目标模型 dense 层在线 FP8**（`--quantization-config`） | a34 +3.2%、a38 +3.9% | 权重 −12 GiB/rank → KV +8–9%，步长 −6% |
| G34 | 引擎关 THP | a36 −0.9%（噪声） | 只为防 KFD 撤队列，不提速 |
| G35 | CPU 层 LRU 去 O(n) 重建 + 命中区间合并（#69540 + #68845） | a41 +0.3%（噪声），TTFT 2.26→2.13 s | prefill 准入排队 0.6→0.34 s |
| G36 | **topk ids / weights 打进 FP4 量化缓冲区，每层 MoE 4 次 AG → 1 次** | a42 +0.7%，中位步长 39.0→38.0 ms | 每层省 8.6–8.9 µs（graph 内）；逐位一致 |
| G37 | DP 均衡权重 W 14→5 | a43 作废（撤队列），估 +0.1–0.3% | — |
| G38 | MTP 草稿 4（golden AL 3.33） | a44 +1.2%；草稿 5 判断不做 | 产出 +11.3%、步长 +10.5% |
| G39 | **加并发** C120 / C136 / C152 / C168 | 64,331（+6.9%）/ 68,471 / **71,061** / 61,429（−13.6%） | C104 时 decode KV 64%、prefill 还有余量；C152 prefill 与 decode KV 同时到顶 |
| G40 | prefill 批 8192 / 阈值 4096（C152） | a51 −1.3% | prefill 已在算力上限，大批只拉长单步 |
| G41 | prefill trace（C152） | a54：各 PP 级忙 78–81%（去掉 profiler 停顿后 92–95%） | 主机侧间隙（eager 逐个 launch）、CPU 层 `swap_blocks_batch` 同步拷贝在主线程、gloo 收发 |
| G42 | CPU 层描述符合并 | a55 无作用 | 稳态拷贝只占 0.2–0.4% |
| G43 | FP8 GEMM CK bpreshuffle 调优 | 不比 hipBLASLt 快（约 0.15%） | — |
| G44 | prefill 路径 Triton top-k | 1 卡测试比 aiter 慢 | — |
| G45 | MoE 填充行跳过（#66799） | 判断不做 | 207 行×top-8/256 已激活 99.9% 专家 |
| G46 | 同节点 HIP IPC（XGMI）KV 传输 | 判断不做 | 发送端 GPU 在算时只剩 0.36–0.4 GB/s |
| G47 | decode DCP、HiSparse、P6D2 / P2D6 / prefill TP4 / prefill DP4+EP4 | 纸面判断不做 | DCP 要 TP>1；HiSparse 不支持 DSV4、搬运在关键路径；TP4 通信 +40%、EP4 all-to-all +10–70% |
| G48 | EP / MoRI / DBO（单节点，track A） | 都比默认慢 | MoRI 接入按大 M 选 kernel、多一次量化（U18） |
| G49 | AITER AG/RS 进 FULL graph（U13）+ gluon logits（U12） | 聚合 decode 每步 −6.3% | 原来 aiter AG/RS 是死代码 |

### 2.3 aus 阶段（nightly de7cf7f8 + 12 个上游 / fork PR；`vllm-p4d4-aus-20261127/SUMMARY`）

| ID | 条目 | 实测 | 说明 |
|---|---|---|---|
| G50 | crusoe a49 原样复现 | 69,682（−1.9%） | 跨集群 3% 内 |
| G51 | 只用上游 / fork PR 的 nightly（C1） | 4 次均值 70,412，最大差 0.8% | 与覆盖层版持平；可上游化 |
| G52 | + THP-off + decode GEMM 表 | 69,744 / 去掉 GEMM 表 70,455 | 不能上游的项在 nightly 上无收益 |
| G53 | decode rank 由 Infera 路由选（W=125,000） | 70,989 / 68,577 / 70,211 | 与引擎选持平；只按输入 token（W=0）−0.7% |

---

## 3. 对 DSV4.1 1P1D 的可迁移性

列：**路径**（DSV4.1 的代码路径是否存在：MLA / sparse MLA / Engram / DSpark / 压缩 KV / SWA）；**我们的瓶颈**（P 每 token 成本 / P 现算量 / 缓存容量 / D 步长 / 均衡 / 调度）；
**幅度**（端到端估计，P 饱和、在峰值并发上比较）；**代价**；**我们是否测过**（以及测得是否成立）。

| GLM ID | 路径 | 我们的瓶颈 | 幅度估计 | 代价 | DSV4.1 文档里 |
|---|---|---|---|---|---|
| G1/G2/G4/G10 容量（CPU 层、逐请求分解） | 存在（UMBP / OffloadingConnector；SWA KV 不下放） | **P 现算量 + 并发上限** | 见第 4.1 节：可回收的现算约 0.4–0.6 个百分点（P 现算的 9–14%），在重扫的峰值上约 +3–8% | 测量便宜；扩容见 G8 / 第 6 节 ⑤ | "加大 KV 无效"——**判断有误**（第 4.1 节）；逐请求分解没做过 |
| G3 ARC | 存在 | 容量 | 负 | — | 没测，不必 |
| G5/G6/G9 前端、路由 tokenize、renderer | 已用 Rust 路由 + `VLLM_USE_RUST_FRONTEND=1` | 不是瓶颈（router + 前端约 0.1 s） | ~0 | — | 已排除（成立） |
| G7/G49 decode logits / AG-RS 进 graph | DSV4.1 用自己的 `_pa_mqa_logits_mxfp4` 与 FULL_DECODE_ONLY；P 是 eager，AITER AG/RS 只在图模式 | D 步长（不决定吞吐） | ~0 | — | 静态排查已判（成立） |
| **G8 P 设备前缀缓存放大** | 存在 | **缓存容量** | P 关 cudagraph 收回约 9–11 GiB/rank（约 +12% P KV）：+1–3%，并发可右移 | 只改配置 + 门禁 | **从未单独测**：R22 = 32k 步 + 关 graph 两个变量一起（第 4.3 节） |
| G11/G22/G23/G53 decode DP 均衡 | 已用 `INFERA_VLLM_DP_ENGINE_LB=1` | D（不决定吞吐） | ~0 | — | 已用 |
| G12 Simple lazy | 存在 | 容量 | 负（GLM） | — | 引 GLM 不做（成立）；但 **UMBP `lazy_offload` 是另一实现，没测过**（第 6 节 ②） |
| G13 SPF / 缓存感知准入 | 存在 | P 调度 | P 饱和时只改顺序、不减总功；且 Mooncake 并发下发不安全 | 中 | 没测；不建议 |
| G14 NVMe | — | — | 不允许 | — | — |
| **G20 sync skip（主机同步 → GPU 空闲）** | DSV4.1 的注意力元数据路径不同（`sparse_swa.py`、`amd/rocm.py`），没找到 GLM 那处 `seq_lens.cpu()`；但 P 是 eager，主机侧间隙来源更多（DP gloo 同步、connector 簿记、Engram 哈希、调度） | **P 每步有效时长** | 未知：P 主 stream 忙碌 91–94%（r14/r15 `trace-overlap`），b3 的"89%"是 kernel 时长之和、含 aux stream 重叠，真实空闲可能 10% 以上；能回收一半就是 +3–6% | 测量便宜，修法视原因 | **没测**：`trace_cat.py` 的 "GPU busy" 是时长之和（D 侧 101–110%），从没按并集算过 |
| G21 decode 前缀缓存 | 存在（D 现在 `--no-enable-prefix-caching`） | D 抢占重算（只在 D KV 紧时） | c768 下约 0；c832+（D KV p90 0.92）可能有 | 只改配置 | 没看过 D 的抢占数 |
| G24 decode mnbt | 存在（D 现在跟 P 一样 16384） | D KV（并发上去后） | c768 约 0；作为高并发的使能项 | 只改配置 | 没测 |
| G25 FP4 dispatch | 存在 | P 通信 | 已做（b3 +2.0%） | — | 已采用 |
| G26/G44 top-k | DSV4.1 自己的 top-k（P 上 `radix_topk_one_block_decode_mixed` 约 2%） | P 小项 | ≤0.5% | 中 | GLM 说 prefill Triton 更慢，不做 |
| G27/G28 阈值 / 分块 | 存在 | GLM 的收益机制是 TTFT（decode 受限）；P 饱和时总功不变 | ~0（R22 32k −0.6%） | 只改配置 | 32k 测过（混了变量），16k 下阈值没测；不建议优先 |
| G29 decode 显存 | 存在 | D | ~0 | — | — |
| G30 Mooncake 参数 | 存在 | KV 传输 p90 63–65 ms，不是瓶颈 | 负 | — | 不做（成立） |
| G31 PP 调度 | 只在 PP 下 | — | 0 | — | — |
| G32 MXFP4 indexer | **已在 recipe**（`indexer_kv_dtype: mxfp4`） | — | 已有 | — | — |
| G33 dense FP8 | **已是 mxfp8**（FlyDSL bpreshuffle） | — | 已有 | — | — |
| G34 THP-off | 存在 | 稳定性 | 0 | — | 已用（成立） |
| G35 CPU LRU 补丁 | 只在 OffloadingConnector 路径 | P 准入 / 停顿 | ≤0.3%，若采用 offload 顺手带上 | 小（上游 PR 原样） | 没用 |
| **G36 topk ids/weights 打进 FP4 AG** | 存在（P 每层 MoE 仍是 hidden AG + topk 权重 AG + topk id AG + RS） | **P 通信** | r14 trace（无 shexp）RCCL 1,550 次、中位 0.22 ms，r15 1,040 次、均值 1.77 ms 呈双峰：大调用约 3 ms、小调用约 0.2 ms，小调用约每层 2 次，合计约占 P 时间 2%；合并后 +1–2% | 小–中（我们已有 `p_fp4_dispatch`；GLM 的 `make_fp4dispatch_pack_overlay.py` 可参考，要逐位一致） | 没做 |
| G38 草稿长度 | DSpark k 可改需有 golden AL | D 步长 | P 受限下 ~0 | — | 不建议 |
| **G39 加并发** | — | 被 P 现算量（缓存）卡住 | 容量改动之后才有空间 | 每点一轮 | 已扫（c768 峰值）；**但容量改动后没重扫**（R29） |
| G40 大批 | — | — | R22 −0.6% | — | 测过 |
| G41/G42 prefill 主机间隙 / CPU 层同步拷贝 | OffloadingConnector 路径同样在主线程 `swap_blocks_batch`；UMBP 在独立进程 | P 每步时长 | 见 G20 | 测量便宜 | 没测 |
| G43 GEMM 调表 | gemm2 tile 调优器计时为 0 | P 小项 | ≤1% | 中 | 搁置（成立） |
| G45 填充行 | — | — | 0 | — | — |
| G46 HIP IPC 传输 | — | 不是瓶颈 | — | — | — |
| G47 DCP / HiSparse / TP4 | HiSparse 不支持 DSV4；P TP2 会让 MLA KV 复制、all-reduce 更多 | — | 负 | — | 5.4 节 C 已列为高风险（成立） |
| G48 EP / MoRI / DBO | EP2 + MegaMoE：P 满步慢 35%（R2）；DBO 被配置拒绝 | P 通信 | EP 负（两边一致）；DBO 见第 4.5 节 | — | 部分成立 |
| G50–G53 nightly + 上游 PR | 我们的镜像是 9c1d45c2 nightly + `.pth` | 合规 | 0 | — | 正式提交前同样要上游化 |

**结构项（GLM 的 PP 选择本身）**：GLM 的 STRUCTURAL-OPTIONS 结论是"8 卡内 PP4 是最好结构，TP4 通信 +40%"。对我们，P 现在相当于"MoE 部分 TP2"，通信 25–36%，
正是 GLM 避开的形态；PP2 是 GLM 经验里唯一指向大幅收益的结构改动（第 4.4 节、第 6 节 ⑧）。

---

## 4. 重新审视 DSV4.1 文档里的"无效 / 不做 / 暂停"

### 4.1 "加大 KV 无效（命中已到理论上限 95.8% / 96.0%）"——**在现在的工作点上不成立**

- 依据来自 R1（11-23，P 还慢 15%）计分窗口中段的一次快照。之后每轮 AgentX 的 summary 都给出 "trace's theoretical 0.964–0.967"；
  服务端命中 0.977–0.981 把 D 侧的 `external_kv_transfer` 也算进去了（vs-b300 分析 1.2 节同样指出），换算 P 侧 = 2×0.978−1 ≈ 0.956，
  与 ANALYSIS 第 5 节 c768 的计数器现算 4.34% 一致。**P 侧未命中 4.4% 对 trace 必算 3.4%，多出约 1.0 个百分点，即 P 现算的约 23%。**
- 扣掉结构性部分（vLLM 块 128 的末尾不满块、SWA bounded replay 每次命中要重算的窗口，合计估计 0.1–0.2 个百分点）和"理论值偏乐观"的部分
  （GLM 指出会话从轨迹中途开始回放，之前的块算作已见；sglang 实测离理论 0.57 个百分点，GLM vLLM 离理论 0.37），**可回收的约 0.4–0.6 个百分点，
  即 P 现算的 9–14%**。P 饱和时这几乎 1:1 变成 λ。
- 三个直接的容量信号：c704/c768/c832 现算 4.15% / 4.34% / 4.84%，每请求现算 5,390 / 5,500 / 6,150（+12% c768→c832，ANALYSIS 第 5 节）；
  OffloadingConnector（私有 224 GB/rank）比 UMBP（共享 449 GB）现算 −8%（4.41%→4.05%，R29）；GPU 本地命中随并发 77.9%→67.3%。
- 量级核算：DSV4.1 P 设备 KV 约 2.2 KB/token（77.7 GiB / 3,810 万 token），UMBP 449 GB 约 2 亿 token；c768 每小时新算约 3.4 亿 token，
  所以设备缓存约 13 min、主机层约 40 min 就轮转一遍。AgentX 里间隔几分钟到几十分钟的长会话（GLM 的例子：73–75 万 token 的会话间隔 593 s 时整段丢失）正好落在这个尺度上。
- 所以"命中到顶"不是事实，"加容量收益有限"需要用逐请求分解来回答。**GLM 的完全同类判断（"1.25 TB 写穿已接近理论上限，容量不是瓶颈"，track B / U9）后来被
  m6 的逐请求数据推翻，加到 1.9 TB 后现算 6.66%→3.92%。**

### 4.2 "OffloadingConnector 只 +1.1%"——低估

R29 现算 −8%，按 P 受限应接近 +8%，实测 +1.1%，原因是 c768 正好在拐点（P 满步只占 82%，ANALYSIS 第 6 节），降下来的现算一部分变成了更短的排队
（TTFT p50 3.09→2.89 s）而不是吞吐。容量类改动要像 GLM 那样**在重扫的并发上比峰值对峰值**（GLM 的 a46–a49 就是每次改动后往上扫）。R40（b6m）同理：判定要包含 c832。

### 4.3 "P 每步 32k（R22）无效"——混了两个变量，"P 关 cudagraph"从没单独测

`arms/r16-p32k-nograph.sh` = 32k 步 + `cudagraph_mode: NONE`。32k 让激活预留吃掉约 31% 的 KV（R12），关 graph 收回约 13%，净 −19%（LESSONS 7 的数字正好对上）。
P 的步 99.5% 是 eager（steplog：NONE 9,518 / PIECEWISE 27），PIECEWISE graph 却占 9–11 GiB/rank（R1）。**16k 步 + 关 graph** 是单变量、纯容量的改动，
预期 P 设备 KV +约 12%，没测过。

### 4.4 "P 改 DP1×PP2 暂停"——理由 ⑤ 与主要收益无关

LESSONS 7 ⑤ 说 PP 不省权重显存、KV 容量不增，这是对的，但 PP2 的收益不在容量：(i) 去掉每层 MoE 的 AG/RS（FP4 dispatch + FP8 combine 之后仍占 P 时间约 25%）；
(ii) 一个前缀缓存，不再按 DP rank 拆会话（没有会话绑定 / 负载上限 / 私有 CPU 层崩塌那一整类问题，LESSONS 3）；(iii) 没有 DP 互等（R1 里 rank1 多出的 330 ms / 5.45 s ≈ 6%）和 dummy 步（约 2–3%）。
代价是流水线等待（GLM PP4 6–10%）和切分不均（共享 KV 组只允许在第 8/14/20 层切）。阻碍 ①–③（Mooncake shared-group 不匹配、切分点、bounded replay 起点）是工程问题，④ 已解决。
**它应该写成"最大的结构性候选，工程量大"，而不是因 ⑤ 暂停。**

### 4.5 "P 端 DBO 不可行"——是配置校验，不是物理限制

`vllm/config/vllm.py:1576` 对 Engram 模型直接拒绝 ubatching；另外 naive AgRs 路径本身没有 DBO 的 yield 点。所以真实结论是"现成开关不可用"，
MoE 通信与计算重叠本身（5.4 节方案 A）仍是第二大的 P 侧方向（shared expert 重叠已经证明 aux stream + 高优先级能把 77% 盖住）。

### 4.6 GPU 忙碌度指标

`scripts/trace_cat.py:61` 的 busy = 各类 kernel 时长之和。D 侧经常 101–110%，P 侧 b3 的 89% 在开了 shared expert aux stream 之后会高估真实忙碌度。
r14 / r15 的 `trace-overlap` 按 stream 算：P 主 stream 忙 91% / 94%。**P 的真实空闲是 6–15% 量级，原因没查过**。GLM 的 a1（+9.1%）与 a54 都是从"按并集算空闲 → 看空闲两侧是什么 → py-spy / CPU 事件找主机原因"开始的。
仓库现成的 R9b 逐步日志（c640，`raw/pd1p1d-c640-r4-hipvmm-1124T2015/steplog-p`，后 60% 的步）：满步占 86% 时间、非满步 11%（平均 6.2k token）、dummy 2%；
满步里 `execute_model` 主机耗时 p50 83 ms、p90 188 ms（在 async 调度下大部分应与 GPU 重叠，需要 trace 证实）。

### 4.7 其余判断

| 判断 | 复核 |
|---|---|
| EP2 + MegaMoE 无效（R2） | 成立；GLM 单节点 EP / MoRI 也都更慢 |
| RCCL 通道 / 协议无效 | 成立（单条 xGMI 53 GB/s 顶格） |
| decode 图覆盖到 384（F） | 成立（D 不是瓶颈） |
| SimpleCPUOffload 不做 | 成立（GLM 实测），但不能推广到 UMBP `lazy_offload`（不同实现，`arms/r2-lazy.sh` 从未跑过） |
| gemm2 tile / FP4 往返消除搁置 | 成立（≤1–3%，依赖 aiter） |
| SESSION_AFFINITY=off 替代早期负载均衡（E） | 成立，但"按步长代价均衡"是另一件事（第 6 节 ⑥） |
| D 有余量、P:D 固定 2:2 | 成立 |

---

## 5. 方法论：GLM 是怎么找到瓶颈的，什么样的项给了大收益

1. **先插桩、再拆账，再定实验**：逐步日志（`vpd_steplog`，两边共用）、按并集的 trace 空闲（`trace_gaps.py`）、py-spy、TTFT 按 Little 定律拆段
   （`ttft_analyze.py`、`engine_queue.py`：prefill 排队拆成"等预算"与"等 CPU 层读回"）、逐请求现算对理想值（`prefill_usage.py`、`conv_timeline.py`、`ideal_hit.py`）。
   每个大收益都先在账上看到一块"浪费"（GPU 空等 6 ms/步、重算占 decode 11%、现算多 26%、路由单核 100%）。
2. **大收益 = 回收整块浪费 + 回收之后加并发**；小收益 = kernel / 通信。GLM 复盘明确："a1 +9.1%、a2 +4.2% 不受弹性限制，因为回收的是整块空等 / 重算"；
   kernel 项乘以 0.3–0.6 的弹性后天然只有约 1%。到 C152 时它们又发现 prefill 各级只忙 78–81%，又回到"找空闲"。
3. **事前估上限、低于 0.5–1% 不单独占作业**；单变量、同节点成对；比较前先排除停顿 / 撤队列 / 长会话没跑完（约 3.4% 分数）等干扰。
4. **上线前用接近生产的输入验证**（Triton top-k 第一版在不相关的合成分布上通过、线上连续失败两轮）。
5. **结构性选项先做纸面账**（STRUCTURAL-OPTIONS、HISPARSE、MOE-KERNEL、DCP），很多大项在纸面上就被否掉，节省了节点时间。
6. **教训也有**：GLM 曾两次过早下"容量不是瓶颈"、"prefill 不是瓶颈"的结论，后来都被数据推翻（ITEMS-STATUS 第 4 节标题原话："这个判断错了"）。

**与我们的对照**：我们"在饱和并发找顶层瓶颈 → 修 → A/B → 再扫并发"的框架与 GLM 相同，同节点成对、事先写判据、组件指标优先也都做到了；
我们做对的大项（a4w4、FP4 dispatch、FP8 combine、shared expert 重叠）恰好是 P 每 token 成本这一块，与"P 受限"相符。差别在：
(a) 我们一直把瓶颈表述为"P 每 token 计算"，没有像 GLM 那样把 P 的时间按"有效计算 / 通信 / 互等 / 空闲 / 非满步 / dummy"记一本账，也没有逐请求现算账；
(b) "命中到顶"的判断在 P 提速 15%、并发从 c640 上到 c768 之后没有复核；
(c) 容量类改动在固定并发上比较（R29）；
(d) 指标口径（busy 是时长之和）掩盖了 P 空闲。

---

## 6. 短名单（按"期望收益 × 把握 / 代价"排序）与测试方案

通用规则：同节点成对（`run_pair5.sbatch` / `pipeline18.sh`），一次一个变量；基线 = 当前最好（b5 或 R40 判定后的 b6m）；
每轮报告 `kfd-evictions.txt`、UMBP 可用率、长会话完整性；主证据是分量指标，端到端为确认；**容量类条目在 c768 与 c832（必要时 c896）各跑一点，比峰值对峰值**。

### 0. 前置测量（不改行为，下一轮任意计分作业里顺带做；决定 ②⑤④ 的取舍）

- **0a 逐请求现算分解**：router 打开逐请求 prefill 用量日志（GLM 用 `INFERA_LOG_PREFILL_USAGE=1`，P 加 `--enable-prompt-tokens-details`），
  移植 `glm52/llying/vllm-pd-tools-20261117/scripts/prefill_usage.py`、`conv_timeline.py`（按 AIPerf `profile_export.jsonl` 对齐，GPU 数改 4）。
  输出：现算 = 冷启动 + 理想增量 + **超出理想的部分**，超出部分按"上一轮间隔"分桶（<2 min / 2–13 min / 13–40 min / >40 min），对应设备缓存、主机层的轮转时间。
  判据：超出理想的部分 ≥ 现算的 10% → 容量方向（①②⑤）值得做；集中在 >40 min → 主机层容量；集中在 2–13 min 且有 UMBP 命中失败 → UMBP 效率问题。
- **0b P 空闲按并集**：把 `glm52/llying/vllm-pd-opt-20261123/scripts/trace_gaps.py` 改成 P 版（`--step-kernel` 换成每步一次的 P kernel，例如 lm_head 或 `fusedDeepseekV4FullCacheKernel` 的首层调用），
  对计分窗口 3300 s 的 P trace 跑：每步 GPU 空闲、≥5 ms 大间隙两侧的 kernel、RCCL 里"等对端"（两 rank 同一集合通信的起点差）。同时开 `VPD_STEPLOG_BEGIN=1`，对比 `dt_ms` 与 `cpu_ms`。
- **0c P 排队构成与非满步原因**：用 `engine_queue.py` 的写法拆 P 的 Waiting（等预算 / 等 UMBP 或 CPU 层读回 / 其他），并统计非满步时 Waiting 中可调度的请求数。

### ① P 关 cudagraph（16k 步，单变量）→ P 设备 KV +约 12%

- 改动：`P_ARGS_X+=(--compilation-config '{"cudagraph_mode":"NONE"}')`（保留 torch.compile；与 r1-capacity 里 `decode_cudagraph_capture_request_sizes: []` 合并成一个 JSON），
  其余同基线。graph 模式改变，第一轮 `GATE=1`。
- 预期：`up.log` 里 P "KV tokens/rank" 从约 3,810 万升到约 4,300 万；GPU 本地命中 +1–2 个百分点，UMBP 加载量下降；P 满步时长不变（99.5% 本来就是 eager；要核对那 0.3% 的小步变慢是否可忽略）。
- 判据：c768 现算占比 / 每请求现算下降、P 满步 dt 不变；c832 的每请求现算增幅小于基线的 +12%。端到端 +1–3%；若 c832 反超 c768，按新峰值计。
- 代价：只改配置，1 对成对 + 1 个 c832 点。

### ② UMBP `lazy_offload`（写回式主机层）

- 改动：`UMBP_EXTRA_JSON='"lazy_offload":true'`（`arms/r2-lazy.sh` 的做法，叠在 b5 上；vLLM #61797 在镜像里）。
- 机制：写穿时 GPU 里的块在主机层也有一份，有效容量约等于主机层；写回只写将被逐出的块，有效容量约等于 GPU + 主机（约 +38%），同时 D2H 写入量（5.95 TB/h，约新算的 8–14 倍）大幅下降。
- 风险：GLM 的 Simple lazy 因扫描窗口覆盖不全，CPU 层只找到 12% 的 GPU 未命中（G12）。必须看 "UMBP 命中 / GPU 未命中"（基线 0.83）。
- 判据：该比值 ≥ 基线且现算下降 → 采用；比值明显下降 → 停。顺带记录主机写入 TB/h、P 处理时间。端到端 −1%…+3%（取决于覆盖率）。
- 代价：只改配置；先跑 `umbp_datapath_check` + 门禁。

### ③ topk ids / weights 打进 FP4 hidden all-gather（GLM a42 的 P 版）

- 改动：在 `instr/p_fp4_dispatch.py` 的量化缓冲区每行末尾追加 topk id（int32×6）与权重（fp32×6），一次 AG 后 split；参考
  `glm52/llying/vllm-pd-opt-20261123/scripts/make_fp4dispatch_pack_overlay.py`（GLM 第一版 Triton 量化不逐位一致、aiter 不接受跨距视图，第二版用 HIP 量化 + 打包才逐位一致）。
- 预期：每层 MoE 少 2 次 RCCL；小调用（约 0.2 ms/次）合计约占 P 时间 2%；P 满步 −1–2%，端到端 +1–2%。payload 只多约 1.8%。
- 判据：单卡 / 双卡测试逐位一致（eager）；trace 里每层 RCCL 调用 4→2；P 满步 dt（按 ctx 拟合在 0.5 Mtok 处）下降 ≥ 3 ms。
- 代价：小–中（1–2 天）；数值不变，不需要大门禁。

### ④ P GPU 空闲 / 非满步回收（取决于 0b / 0c）

- 候选原因与对应修法：每步 DP 同步走 gloo（`disable_nccl_for_dp_synchronization` 在 async + DP + MoE 下为真）→ 看能否改用设备侧同步或与上一步重叠；
  connector 簿记（UMBP / Mooncake 的 `start_load_kv`、`wait_for_save`）在主线程 → 移到后台线程；非满步时 Waiting 里的请求都在等主机层读回 → 读回提前
  （路由在请求到达时就触发预取，或按层流式加载），对应 GLM 发现的"读回完成按步发现"的延迟。
- 判据：P 主 stream 并集忙碌度 +X%，P 满步 dt 同比下降，非满步时间占比下降。幅度视 0b：空闲 ≥8% 且一半可回收 → +3–6%。
- 代价：测量便宜；修法从配置到中等代码不等。

### ⑤ 扩大主机层：Engram 表两条 leg 共享，或加 `--mem`

- 现状：P、D 各有一份 Engram 主机表（每条 leg 189 GiB，HIP VMM），UMBP 449 GB，作业内存 1200 GB。两条 leg 是同一模型、同一张表。
- 改动 A（代码）：让 D leg 导入 P leg 的 HIP VMM 主机表（`vllm/models/deepseek_v41/amd/ops/engram_host_table.py` 的 `share_host_table` 已能在一个 DP 组内用 fd 共享；
  要把它扩到跨 leg，两个容器挂同一个 socket 路径）→ 省 189 GiB → UMBP 449→约 640 GB（+40%）。
  改动 B（不改代码）：向用户 / 管理员确认能否申请更大的 `--mem`（GLM 整节点用了 1.9 TB 主机层；InferenceX 规则每台 ≤ 3 TB）。
- 前提：0a 显示超出理想的现算集中在 >40 min 的间隔。
- 判据：UMBP 命中 / GPU 未命中 0.83→≥0.88，c832 现算 ≤ c768 基线；端到端 +2–6%（在新峰值并发上）。
- 代价：A 中（Engram 共享的生命周期、门禁）；B 低（行政）。

### ⑥ P 两 rank 按步长代价均衡（router）

- 依据：DP 锁步下每步时长取两 rank 的最大值，dt ≈ a + b·ctx_sum（b ≈ 75–85 ms/Mtok）；R1 里 rank1 等 rank0 约 6%；关会话绑定只把长等待从 607/370 降到 129/216 ms。
  GLM 在 decode 上做的"KV 感知 DP 选 rank"（G23）就是这一类。
- 改动：Rust router 选 P rank 时，除前缀命中外加一项"该 rank 已排队的预计现算 token + b×上下文"的代价（b6 / b6m 的负载上限是按块数，不是按步长代价）。
  前提是 R40 证明私有 CPU 层 + 媒介感知不会崩塌（或继续用共享的 UMBP）。
- 判据：P 两 rank RCCL 时间差、dummy 步比例下降；P 满步互等（两 rank 同一集合通信起点差）下降。端到端 +1–2%。
- 代价：中（router 已有开发环境与单测）。

### ⑦ P 的 MoE AG / GEMM / RS 分块重叠（GLM 无对应数据，我们自己的最大非结构项）

- 现状：FP4 dispatch + FP8 combine 之后通信仍约占 P 时间 25%；shared expert 已用高优先级 aux stream 盖住 77%。
- 改动：把 16k 步的 MoE 按 token 切 2–4 块：块 i 的 GEMM 与块 i+1 的 AG、块 i−1 的 RS 并行（aux stream + 事件，类 AsyncTP）；或者解锁 DBO（去掉 Engram 的 ubatch 拒绝并给 naive AgRs 加 yield 点，工作量更大）。
- 风险：FlyDSL a4w4 在更小的 M 上效率下降（GLM MOE-KERNEL：aiter 表里 4096→16384 每 token −34%）；RCCL 与 GEMM 抢 CU。
- 判据：先双卡微基准（`scripts/rccl_overlap_test.py` / `stream_cost_test.py` 的写法）测分块后 MoE 段总时长；P 满步 −8% 以上才上计分。端到端 +5–12%。
- 代价：高。

### ⑧ P 改 PP2（GLM 的结构）

- 收益：去掉每层 AG/RS（约 25%）+ DP 互等（约 5%）+ dummy（约 2%），扣掉流水线等待与 20/23 层切分不均（约 8–15%），P 吞吐约 +15–25%；外加单一前缀缓存（不再拆会话）。
- 阻碍（LESSONS 7）：Mooncake `shared-group set mismatch`（DSV4.1 跨层共享 KV 组）、只允许在第 8/14/20 层切、bounded replay 起点导致 stage1 residual 为空、UMBP 不支持 PP（要用 OffloadingConnector，已有 VMM 版）；DSpark 辅助隐状态跨 PP 已由 `instr/dsv41_pp_aux2.py` 解决。
- 判据：先 burst 上无 DSpark 的 PP2 起服务 + P→D 传输正确；聚合 P 满步（每级）与 DP2 对比；再上门禁和成对计分。
- 代价：很高（多周）。是天花板最高的一项，建议与 ⑦ 二选一投入。

### 低优先（只在并发上到 c832+、D 成为约束时）

- D 打开前缀缓存（去掉 `--no-enable-prefix-caching`，GLM a2 +4.2% 的机制是抢占重算）：先看 D 的 `vllm:num_preemptions` 与逐步日志里大块 prefill 步；没有抢占就不做。
- D `--max-num-batched-tokens` 16384→4096（GLM a6 +1.0%，激活预留减少 → D KV +x%；不能低于 1728 + 新请求尾块，GLM 1024 曾崩）。
- CPU LRU 补丁 #69540 + #68845：若采用 OffloadingConnector 路径，原样带上（≤0.3%）。

### 不建议

长 prefill 阈值 / 分块（GLM 收益来自 TTFT，P 饱和时不减总功）、Mooncake 参数、SPF / 缓存感知准入、prefill Triton top-k、GEMM 调表、HIP IPC、DCP、HiSparse、P TP2、EP / MoRI、草稿长度。

### 其他想法（未排序，需先验证可行性）

- **把一部分 P 的功移到 D**（5.4 节方案 D）：AgentX 回放的下一轮输入是 trace 里录好的回复，不是模型的实际输出，所以 D 上生成的 KV 不能复用（#63425 `hold_kv` 对 AgentX 无用）；
  能做的只有"D 持有上一轮 prompt KV 时由 D 算增量"，但 D KV（2×4,070 万 token）装不下 768 个会话的上下文（约 9,400 万 token），命中率会像 GLM decode 那样只有约 10%。收益不确定、代价高。
- **DSpark 草稿在 P 上的 prefill**：草稿是 3 个完整 DeepseekV4 层（`mtp.{0,1,2}`），P 要为每个新 token 算草稿 KV，按层数估约占 P 计算的 5–7%（需 profile 核实）。
  移到 D 需要传目标辅助隐状态，代价高，只记录。

---

## 附：引用位置

- GLM：`glm52/llying/vllm-pd-opt-20261123/{README,SUMMARY-20261125,ITEMS-STATUS,HANDOFF,STRUCTURAL-OPTIONS,MOE-KERNEL-FEASIBILITY,HISPARSE-FEASIBILITY}.zh-CN.md`；
  `vllm-p4d4-crusoe-20261117/README.zh-CN.md`（1a–1t）；`vllm-pd-progress-20261117/PROGRESS.zh-CN.md`（D1–D47）；`vllm-prefill-trackB-20261118/README.zh-CN.md`；
  `upstream-vllm-20261117/CANDIDATES.zh-CN.md`（U1–U33）、`PR-U17-…md`；`/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/{SUMMARY,PARETO-PLAN}.zh-CN.md`、`patches/PATCHES.md`。
- DSV4.1：`repo/llying/vllm-1p1d-dsv41-crusoe-20261123/{HANDOFF,ANALYSIS,LESSONS,REPRODUCE,EXPERIMENT}.zh-CN.md`、`summary.txt`、`arms/`、
  `raw/*/analysis/{trace-*.txt,steplog.txt,compare.txt}`、`raw/pd1p1d-c704-r15-shexp-1125T1810/trace-overlap-vs-r14.txt`、`raw/pd1p1d-c640-r4-hipvmm-1124T2015/steplog-p/`；
  `repo/llying/vllm-1p1d-dsv41-20261120/vs-b300-dynamo-828k/ANALYSIS.zh-CN.md`。
- 源码：`vllm-src-9c1d45c2/vllm/config/vllm.py:1559-1580`（Engram 拒绝 ubatching）、`vllm/config/cache.py:381`（`swa_bounded_replay`）、
  `vllm/models/deepseek_v41/common/engram.py:1844-1900`（ROCm 上 Engram 查表走后台 stream 预取）、`vllm/models/deepseek_v41/amd/ops/engram_host_table.py`（HIP VMM 主机表共享）、
  `vllm/models/deepseek_v41/amd/dspark.py`（草稿 = 3 个目标结构层）。
