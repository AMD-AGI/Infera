# B300 Dynamo-vLLM 828k 配方：逐项复查（DSv4.1-Flash 1P1D，MI355X）

日期 2026-11-29。只读分析：没有跑 GPU，也没有跑重任务。
被复查的是 `../repo/llying/vllm-1p1d-dsv41-20261120/vs-b300-dynamo-828k/ANALYSIS.zh-CN.md`（下称"旧分析"），复查依据是之后 crusoe 上的数据（`../repo/llying/vllm-1p1d-dsv41-crusoe-20261123/` 下的 ANALYSIS、LESSONS、HANDOFF、REPRODUCE，以及 `arms/`）。
代码引用：vLLM 写作 `vllm/...:行号`，指 `vllm-src-9c1d45c2`；Dynamo 写作 `dyn/...`，指 `dynamo-source-ff3ac59e`。
B300 配方是 `InferenceX/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/dsv41flash/vllm/b300-fp4/agentx/disagg-variants.yaml`，与 `InferenceX-main-d490919c` 中的同名文件一致；GB300 版本只在差异处提到。

---

## 0. 结论先行

### 0.1 吞吐模型要改：AgentX 是闭环压测，decode 时间本身决定吞吐

- AgentX 的 trace 采用 weka 格式。每个请求只记录 `in`、`out`、`hash_ids` 和 `think_time`（`w/InferenceX/inferencex-e2e/infx/datasets/proxy_to_weka.py:146-190`）。AIPerf 按固定并发 c 运行：每条 lane 上一个请求完成、再经过 think_time，才发下一个。
- 因此 λ = c / (T_think + TTFT + T_decode)。代入 b3 c768 的数据（crusoe ANALYSIS 第 2、4 节）：
  - λ = 17.24 req/s，单个请求的周期为 768 / 17.24 = 44.5 s；
  - 其中 TTFT 均值 6.9 s，D 上 decode 均值 29.7 s，剩下约 7.9 s 是 think time 和其他开销；
  - **decode 时间约占周期的 2/3**。
- 由此得到两个推论：
  1. **D 每步耗时（ITL）是一阶吞吐杠杆，不是"有余力再顾"的次要指标。** 并发固定时，D 每步快 10%，λ 粗算 +6.7%；扣掉 P 排队随之上升的部分，约 +4–5%。B300 那一行的 ITL p50 是 11.5 ms，我们是约 30 ms。在每卡并发差不多（199 vs 192）的情况下，它的周期短得多，这才是它每卡 λ 高的主要原因。旧分析把差距归为"每卡算得快"，没有点出闭环机制。
  2. **TTFT 均值也直接转化为吞吐。** 所以排序、公平性这类"只影响 TTFT"的设置，在这里同样影响吞吐。旧分析以"只影响 TTFT"为由给 `long-prefill-token-threshold` 定了低优先级，这一判断不成立。
- 这也解释了 b3 到 b4 的结果：P 满步快了 9.4%，端到端只涨 3.0%。P 变快只缩短了 TTFT，而 TTFT 只占周期的约 15%。

### 0.2 现在 P 和 D 的负载大致相当

- **P**：
  - b5 c768 时 λ ≈ 17.65。每个请求现算约 5.5k token，即每 rank 约 47k tok/s。
  - 满步 16,384 token 约 281 ms，100% 满步时上限约 58k tok/s/rank，所以利用率约 0.8。
  - 但服务时间方差极大（p50 约 1.8k token，冷启动的 prompt 十几万 token），所以已经明显排队。
- **D**：
  - 拿同一配置跨并发的数据看（c704 / c768 / c832 时 D 批大小分别为 236 / 257 / 235，decode 时间 28.8 / 29.7 / 28.7 s），步长约为 62 ms + 0.18 ms × 条数。斜率比单次运行内拟合的 0.34 小，且两点很近，误差较大。
  - 这意味着 D 的 KV 和吞吐上限都还有余量，但每步的**固定部分**（约 60 ms，含权重读取和集合通信延迟）占了大头。D 每步一变慢，所有在跑的 257 条请求都一起变慢。
- **用户说"D 有余量，可以把 P 的工作挪给 D"，这只在 KV 意义上成立。** 在闭环下，D 每多算 1 个 prefill token，所有在跑请求都要多等。按 20 µs/token 计，每 rank 每秒多算 4.75k token，D 步长就变长约 9.5%，λ 约 −6%；而 P 少算 10%，λ 只换回约 +3%。所以条件式 disagg（让 D 自己做增量 prefill）**只对增量很小的轮次是正收益**，盈亏平衡点约 500–800 个新 token（第 2.1 节）。

### 0.3 想法 (b) 不可行，删除

上一轮 decode 生成的输出不能复用：weka trace 按 `hash_ids` 合成 prompt，下一轮 prompt 中的"上一轮回答"是 trace 里记录的 token，与我们 D 实际生成的不同，D 的 KV 永远对不上。如果只看数量，上一轮输出至多占 P 现算的约 940 / 5,500 ≈ 17%，但它不可复用，收益为 0。

### 0.4 与旧分析的主要分歧

| 旧分析的结论 | 复查结论 |
|---|---|
| D 已接近上限，只改 P 最多 +5–9%，要 >500k 必须改 D | 前半句不成立（跨并发拟合下 D 余量较大）。后半句方向对，但理由要换成闭环：降 D 步长本身就是吞吐项。另外 P 侧已从 459k 做到 547k |
| `long-prefill-token-threshold` 只影响 TTFT 公平性，低优先 | 闭环下 TTFT 均值就是吞吐，而且能缓解 FCFS 下冷启动长 prompt 的队头阻塞。值得测（S5） |
| Dynamo router 原理与我们相同，1P1D 下不是杠杆 | 不对。关会话绑定已实测 +1.3%（DP 锁步互等）。Dynamo 的代价函数按"待算 token"平衡、主机层命中按 0.75 计入；我们的 router 是 `-20 × 命中块数 + 在途块数`，后者把已缓存的块也算作负载，口径不同。可调（S7） |
| `prefix-cache-retention-interval`：bounded replay 下 SWA 组不参与前缀缓存，所以无效 | 理由不全对：DSpark 草稿层的 DFlash SWA 组**参与**前缀缓存（`vllm/model_executor/layers/attention/attention.py:715-728`）。但草稿层只需要 `[L−window+1, h)` 内的块，增量轮次里这个区间为空（`vllm/v1/core/single_type_kv_cache_manager.py:1420-1435`），所以结论"基本无效"仍然成立 |
| P 侧 `prefill-schedule-interval`、`max-num-seqs 64` 无效 | 成立。`defer_prefills` 要求有正在 decode 的请求（`vllm/v1/core/sched/scheduler.py:761-763`），P 上没有 |
| `VLLM_MAX_ASYNC_KV_ADMITS_PER_STEP` 是空设置 | 成立（源码里 0 处引用）。真正对应的是 `--max-async-kv-loads-per-step`，P 侧的主机层异步加载也受它管，但收益不明，低优先 |
| UMBP `lazy_offload`（A4）、显式 NUMA 绑定（A6）、top-k 后端（B2） | 三项都**从未实测**。NUMA 绑定和我们的大块 VMM 主机内存（NUMA 交替）有冲突风险（第 1 节） |
| GB300 的 `disable_eagle_block_drop` | （旧分析未提）对 DSpark 是空操作：`needs_eagle_block_drop()` 对 dflash / dspark 返回 False（`vllm/config/speculative.py:2137-2148`） |

### 0.5 排序后的短名单

细节见第 3 节。

| # | 项 | 改动 | 预期（c768 端到端） | 成本 |
|---|---|---|---|---|
| S1 | D 上的 shared expert 走辅助流重叠 | D 设 `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY=1` | D 步长 −2–4%，端到端 +1–2.5% | 只改 env |
| S2 | D 的 top-k 后端 A/B（对标 B300 的 `deep_select`） | D 加 `--kernel-config '{"sparse_indexer_topk_backend":"aiter"}'` / `persistent` | D 步长 0 到 −5% | 只改参数 |
| S3 | D 的 MoE 改 a4w4 | D 设 `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1` | D 步长 −8% 到 +5%（不确定） | env + 精度门禁 |
| S4 | D 的 MoE 通信改用 FP8（把 P 的 FP4 dispatch / FP8 combine 搬到 D 的 FULL graph 路径；对标 B300 MegaMoE 的 FP8 dispatch） | 新 instr 模块 | D 通信约 21% → 约 11%，D 步长 −8–10%，端到端 +4–6% | 中等代码量 |
| S5 | P 改为近似"最短作业优先"的准入（闭环下降低 TTFT 均值） | ① `--cache-aware-admission-window 64 --cache-aware-admission-threshold 0`；② B300 的 `--long-prefill-token-threshold 8192`；③ router 把"未命中块数"写成 `priority` + `--scheduling-policy priority` | 端到端 +1–4% | ①② 只改参数；③ 小改 router |
| S6 | UMBP `lazy_offload`（对标 B300 的 lazy 主机层）配合关会话绑定 | `UMBP_EXTRA_JSON='"lazy_offload":true'` + `SESSION_AFFINITY=off` | +0.5–1.5%（想把 offload 的 −0.3 pp 现算与关绑定的 +1.3% 叠加） | 只改配置 |
| S7 | router 按"待算量"平衡（对标 Dynamo 的代价函数） | `KV_PREFILL_W` 20 → 4 / 1；可选：把负载改为只计未命中块 | +0–1.5% | 只改参数 / 小改 router |
| S8 | D 的 `prefill-schedule-interval` 2 → 1 | `D_PSI=1` | D 排队加首步约 0.72 s，最多降到约 0.4 s，端到端 +0–1% | 只改参数 |

每一项见效后都要重新扫并发，在 c704–c896 范围找新的峰值。闭环下，P、D 一起变快时峰值会右移。

---

## 1. B300 配方逐项表

每项一行，各列为：作用（代码位置）、ROCm 上本镜像能否用、作用于哪些瓶颈分量、对我们的方向与幅度、怎么测。
"旧"列标注旧分析的处理：✗ 排除、○ 已采纳、△ 建议过但未测，"—" 表示旧分析未提；斜杠后是这次的判定。

瓶颈分量的缩写：
- Pc：P 每 token 成本
- Pr：P 现算量
- Cap：前缀缓存容量
- Dt：D 每步耗时
- Sch：调度与均衡
- Xfer：传输

### 1.1 Prefill worker 参数

| 项（B300 值） | 我们现在 | 作用与代码 | ROCm / 本镜像 | 分量 | 对我们的方向与幅度 | 测法 | 旧 / 现 |
|---|---|---|---|---|---|---|---|
| DEP2：`enable-expert-parallel` + `moe_backend: deep_gemm_mega_moe` | TP-MoE（AgRs），aiter a4w4 | MegaMoE 把 dispatch、GEMM、combine 融合，并用 FP8 dispatch | `aiter_mega_moe`：EP + MoRI，gfx950 | Pc | R2 实测 P 满步 487 vs 361 ms（**−35%**）。2 rank、top-6 时 dispatch 字节数不变，MoRI 也更慢 | 不再测 | △ / ✗ 成立 |
| `attention backend FLASHMLA_MEGA_ATTN_DSV41` | `ROCM_FLASHMLA_SPARSE_DSV41`（AITER Triton） | Q RoPE、sparse attention、逆 RoPE、FP8 量化融成一个 kernel | SM100 专属 | Pc（sparse MLA 约占 5%）/ Dt | 融合收益主要在 D，属于 kernel 工作 | — | ✗ / ✗（kernel 项，不在配置范围） |
| `sparse_indexer_topk_backend: deep_select` | ROCm 默认 `per_row`（`vllm/config/kernel.py:386-405`） | 选择 decode 时 indexer top-k 的 kernel | 可选 `aiter`（gfx950）、`persistent`；显式指定的后端约束不满足时会报错 | **Dt** | 在闭环下这是吞吐项。D 的"其他"类约占 26%，含 indexer top-k。预期 D 步长 0 到 −5% | 见 S2 | △ / **提升为 S2** |
| `enable_flashinfer_autotune` | — | — | CUDA | — | — | — | ✗ / ✗ |
| `prefill-schedule-interval 2` | 不设 | `defer_prefills` 只在有正在 decode 的请求时推迟 prefill（`vllm/v1/core/sched/scheduler.py:761-763, 811`），且只在每 N 步中的非准入步生效（`vllm/config/scheduler.py:239-245`） | 可用 | — | P 上没有 decode 请求（P 为 `max_tokens=1`，DSpark 起草在 P 上会被跳过，`vllm/v1/core/sched/scheduler.py:338`），**没有作用** | 不测 | ✗ / ✗ 成立 |
| `max-num-seqs 64` | 默认 1024 | 每 rank 同时运行的请求上限 | 可用 | — | P 每 rank 只运行约 3.6 个，没有作用 | 不测 | ✗ / ✗ 成立 |
| `max-num-batched-tokens 16384`（GB300 用 32768） | 16384 | 每步的 token 预算 | 可用 | Pc / Cap | R22 实测 32k：P 现算只 +1.3%，P KV −19%，单请求 prefill +72%，端到端 −0.6%。闭环下单请求变慢更伤 | 不再测 | △ / ✗ 成立 |
| `long-prefill-token-threshold 8192` | 0 | 有多个请求时，单个请求每步最多算 N 个 token（`vllm/v1/core/sched/scheduler.py:765-779, 833`）；只剩一个请求时不受限 | 可用；另有 `long_prefill_token_threshold_adaptive`（`vllm/config/scheduler.py:112-116`） | **Sch → TTFT → λ** | FCFS 下冷启动长 prompt（十几万 token）每 rank 连续占满 8 步以上（约 2.2 s），后面的短请求只能等。限到 8192 后，每步留一半预算给队列。总工作量不变，TTFT 均值下降。闭环下端到端约 +0.5–2%。代价是长请求自己更慢，bounded replay 每多切一块多 128 行，可忽略 | 见 S5② | ✗（"只影响 TTFT"）/ **值得测** |
| `prefix-cache-retention-interval 32768` | 0 | 只作用于 SWA / Mamba 组的稀疏检查点（`vllm/v1/core/kv_cache_coordinator.py:30-58`；offload 侧见 `offloading/state.py:174, 285`） | 可用 | Pr | 目标模型的 SWA 组开了 bounded replay（`vllm/models/deepseek_v41/attention.py:627-666`，CDNA4 上开启），不参与前缀缓存（`vllm/v1/core/single_type_kv_cache_manager.py:1123-1125`）。DSpark 草稿层的 DFlash SWA 组参与，但命中位置 h 只需要 `[L−w+1, h)` 内的块（同文件 1420-1435），增量轮次中这个区间为空。预期 ≈0 | 不测，最多顺带做一次 | ✗（理由不准）/ ✗ 结论成立 |
| `gpu-memory-utilization 0.95` | 0.95 | — | — | Cap | 已采纳（r1-capacity） | — | ○ |
| `kv-cache-dtype fp8`（`fp8_ds_mla`） | `fp8_e4m3` | ROCm 的 sparse MLA 要求逐张量 fp8 | — | — | 保持 | — | ✗ / ✗ |
| `compilation-config FULL_AND_PIECEWISE`，最大 2046；`decoder_replay_cudagraph_capture_sizes` 最大 2048 | breakable PIECEWISE，最大 1024；P 不建 decode graph | replay 层（最后一个 KV 源层之后的层）在 eager prefill 步中只算每个请求最后 128 行（`vllm/models/deepseek_v41/amd/model.py:714-751`），这一段可以单独进 graph（`vllm/config/compilation.py:684-697`） | 可用；默认的 replay graph 覆盖到 `min(1024, max_num_seqs × 128)`，即 8 个请求 | Pc（小） | P 每步约 3.6 个请求、p90 为 8 个，replay 段大多已在 graph 内。把 PIECEWISE 加到 2048 只影响约 18% 的非满步。≤1% | 低优先：P 加 `--max-cudagraph-capture-size 2048` | ○（部分）/ 低 |
| `mode VLLM_COMPILE` | NONE | DSv4.1 模型没有 `@support_torch_compile` | — | — | 无 | — | ✗ / ✗ |
| `speculative-config dspark`（P 上为 block） | 同 | P 要写草稿层的 context KV；起草步会被跳过 | — | — | 相同 | — | — |
| `engram-config embedding_across_dp: true, use_thp: false` | `cpu_offload` + `dp_shared_memory`，HIP VMM | `vllm/config/engram.py:52-90` | 可用 | — | 单节点 DP2 用共享内存等价，而且没有每步的集合通信；THP 我们已经整体关闭 | 不测 | ✗ / ✗ |
| `enable-ep-weight-filter` | — | 只在开 EP 时加快加载（`vllm/config/parallel.py:310`） | — | — | 无 | — | ✗ / ✗ |
| `enable-cumem-allocator false` | GEM 分配器 | CUDA 专属 | — | — | — | — | ✗ / ✗ |
| `numa-bind: true` | 自动绑定失败，未绑定 | `numa_bind_nodes` / `numa_bind_cpus` 一旦设置就是严格 `--membind`（`vllm/config/parallel.py:469-512`） | 需要显式给出节点 | Dt（主机侧） | D 的 CPU 不是瓶颈（R25），预期 ≤1%。**风险**：严格 membind 会和我们放在 NUMA 交替 HIP VMM 主机内存里的 Engram 表 / Offload 层冲突。LESSONS 2 记过单个 NUMA 节点被挤满导致的规整风暴 | 低优先；只在 D 上做 CPU 绑定，并核对 VMM 分配仍是交替的 | △ / 低（有风险） |
| `cpu-distributed-timeout-seconds`、`VLLM_RPC_TIMEOUT`、`VLLM_ENGINE_READY_TIMEOUT_S` | 部分设了 | 超时 | — | — | 与性能无关 | — | — |
| `kv-transfer-config`：NIXL push（LIBFABRIC）+ `SimpleCPUOffloadConnector`（每 rank 70 GiB，`lazy_offload`） | Mooncake + UMBP（共享 449 GB，eager）或 OffloadingConnector（每 rank 224 GB，写穿，HIP VMM） | NIXL 是传输层；Simple 是私有池、lazy | Simple 在本镜像里存在（`kv_connector/v1/simple_cpu_offload_connector.py`），但私有池 + 关会话绑定会崩塌（LESSONS 3）。GLM 实测 Simple 比写穿 Offloading 差 16–20% | Cap / Pr | 直接照搬不划算。**可以借的是 lazy 语义**：UMBP 本身支持 `lazy_offload`（`kv_connector/v1/umbp/scheduler.py:285`），保留共享池，也就能和关会话绑定叠加 | 见 S6 | △ 未测 / **S6** |
| `kv_load_failure_policy fail` | recompute | — | — | — | 保持 recompute | — | — |

### 1.2 Decode worker 参数

| 项（B300 值） | 我们现在 | 作用与代码 | ROCm / 本镜像 | 分量 | 方向与幅度 | 测法 | 旧 / 现 |
|---|---|---|---|---|---|---|---|
| DEP8 + EPLB（16 个冗余专家，symm_mem） | DP2，TP-MoE | 每卡只放 1/8 专家；读权重的固定成本降到 1/4 | 需要 8 卡 | Dt | 2+2 里做不到 | — | ✗ / ✗ |
| `max-num-seqs 168` | 1024（实际约 257/rank） | 按交互性给 D 封顶 | 可用 | Dt ↔ λ | 闭环下 D 封顶会让请求堆在 D 队列里，周期不变或变长，吞吐下降 | 不测 | ✗ / ✗ |
| `FULL_DECODE_ONLY`，覆盖到 6 × max-num-seqs | `FULL_DECODE_ONLY`，最大 1728（288 条） | — | — | Dt | 已采纳；R25 把覆盖扩到 384 条无变化 | — | ○ |
| `prefill-schedule-interval 2` | `D_PSI=2` | 在 D 上控制"KV 已到达的请求"每 N 步收一次 | 可用 | TTFT → λ | 已采纳。再降到 1，最多省 1 步（约 108 ms）的平均等待；混合步变多但都在 graph 内（R1：99% 的步走 FULL graph） | 见 S8 | ○ / 可再降 |
| `moe_backend deep_gemm_mega_moe`（含 FP8 dispatch） | aiter a8w4 + AITER custom AG/RS（bf16，只在 FULL graph 的均匀批上启用，`vllm/distributed/device_communicators/cuda_communicator.py:169-190, 883-905`） | — | ROCm 上没有 TP-MoE 的融合 kernel | **Dt** | R1 的 profile 中 D 通信约占 21%：每步约 1,542 token × 10 KB × 2 方向 × 40 层，约 24 ms。按 P 的做法改为 FP8（或 FP4）交换，可以省约一半 | 见 S4（新 instr） | — / **S4** |
| `VLLM_MAX_ASYNC_KV_ADMITS_PER_STEP=4` | — | 源码里 0 处引用，是空设置 | — | — | 空设置。对应的真参数 `--max-async-kv-loads-per-step`（`vllm/config/scheduler.py:90-99`，`vllm/v1/core/sched/scheduler.py:1068-1071`）限制每步开始的异步 KV 加载数 | 低优先：如果 D 的步长 p99 有毛刺，再试 `4` | ✗ / ✗ 成立 |
| `no-enable-prefix-caching` | 同 | — | — | — | 相同。打开它是条件式 disagg 的前提（第 2.1 节） | — | — |
| `numa-bind-nodes [0,0,0,0,1,1,1,1]` | 未绑定 | 见上 | — | — | 见上 | — | △ / 低 |

### 1.3 环境变量

| 变量（B300） | 代码 / 作用 | 判定 |
|---|---|---|
| `VLLM_USE_V2_MODEL_RUNNER=1` | V1 已删除，设了只打印 "redundant"（`vllm/platforms/interface.py:1672-1679`） | 无作用，旧分析成立 |
| `VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1` | DP 中空闲 rank 的 dummy 批改用随机输入（`vllm/envs.py:1639`，`vllm/v1/worker/gpu_worker.py:1647`）。在 TP-MoE 下每个专家都被切到两卡，不会出现热点专家 | 无作用 |
| `VLLM_LOG_STATS_INTERVAL=1` | 只影响日志频率 | 无作用 |
| `VLLM_ALLREDUCE_USE_SYMM_MEM=0`、`NCCL_CUMEM_ENABLE`、UCX / FI / EFA 变量 | CUDA / EFA 专属 | 不适用 |
| 我们自己的 `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`（B300 未设） | 本地 token 数 ≤ 阈值才放到辅助流（`vllm/model_executor/layers/fused_moe/runner/shared_experts.py:128-138`，默认 256，`vllm/envs.py:2308`）。D 每 rank 每步约 1,542 token，所以 **D 的 shared expert 现在是串行的** | 只在 P 上开过（b2：+2.1%），D 从未开过，见 S1 |

### 1.4 Router / frontend（Dynamo 1.6）

| 项 | Dynamo 代码与语义 | 我们（Infera Rust router） | 对我们 |
|---|---|---|---|
| `router-mode kv`，默认权重 | 代价 = `prefill_load_scale × max(0, 在途 prefill token + 本请求 isl − 命中额度) / block + …`；命中额度 = 设备命中块 × 1.0 + 主机层命中块 × **0.75** + 磁盘 × 0.25（`dyn/lib/kv-router/src/scheduling/selector/reference.rs:300-375`，`dyn/.../scheduling/config.rs:79-92`）。本质是"把请求放到它最早能开始算的 rank" | `cost = −20 × GPU 命中块 + 在途块数 + 近期未命中块数（衰减）`（router-r234 快照中的 `rust/router/src/policy.rs:220-275`）。在途块数把已缓存的块也算进去：排队 47 个、每个约 1,000 块，负载项就是约 47k 块，而命中项一次只差约 960 × 20 = 19k，其实只是在比"队列长度" | **旧分析说"原理相同"不对**。DP2 锁步时，两 rank 每步的工作量越平均越好；关会话绑定 +1.3% 已经证明 1P1D 里路由是杠杆。见 S7 |
| `router-session-affinity-ttl-secs 14400`（GB300 另设 `SESSION_AFFINITY_MODE: soft`） | 会话绑定 | b5 关掉了绑定。UMBP 共享池下关绑定是安全的；私有池下会崩塌 | GB300 的 soft 模式与我们的 b6m（负载上限 + 介质感知）思路一致 |
| `DYN_ROUTER_TEMPERATURE=0`、`QUEUE_THRESHOLD=None`、active 阈值都为 None | argmin，不在 router 侧排队 | 相同 | 无差异 |
| `DYN_TOKENIZER fastokens` + 8 GB 缓存 | 分词更快 | router 自己渲染并分词，约 0.1 s | 闭环下 0.1 / 43.5 s ≈ 0.2%，忽略 |
| 条件式 disagg（B300 没开，Dynamo 有：`dyn/lib/kv-router/src/conditional_disagg.rs:16-20`，默认 eff_isl < 2048 且 eff_isl / isl < 0.7 时就地 prefill；要求 decode 侧的 KV 事件） | — | 无 | 第 2.1 节：只在阈值约 512 时为正 |

### 1.5 拓扑

| 项 | 判定 |
|---|---|
| 5P1D、P 按并发增加 | 2+2 固定，不适用 |
| P:D = 10:8 | 我们是 2:2。D 合并到 1 卡放不下 KV（每 rank 约 257 条 × 12.5 万 token），3:1 不可行（LESSONS 7） |
| frontend 绑 NUMA、放在 decode 节点 | 无对应 |

### 1.6 对照：MI355X 上的 InferenceX DSv4.1 vLLM 配方

`single_node/.../dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml` 中的 `override_dp2_umbp_c384`（agg DP2）是我们 kit 的来源：
- 用 CK a8w4 MoE、`prefill-schedule-interval 11`（在 agg 里平衡混合步）、UMBP eager；
- router 是 vllm-router 的 `consistent_hash`（会话粘性）；
- 没有 long-prefill，没有 lazy。

可以借鉴的只有 D 侧的 a8w4（我们 D 现在正是 a8w4）。S3 就是检验 D 换 a4w4 是否比这个默认更快。

---

## 2. 不是 B300 开关、但对比后值得考虑的想法

### 2.1 (a) 让 D 自己做小增量的 prefill（条件式 disagg）

- **前提**：D 必须还留着这个会话的前缀。现在 D 设了 `--no-enable-prefix-caching`，每轮都从 P 收完整 KV。
- **D 能留多少会话**：
  - 每 rank 约 384 个会话，其中约 257 个正在 decode，约 127 个在 think 或 P 队列里；
  - D 空闲 KV 约 28%（约 12M token/rank），约合 100 个会话；
  - 但 D 每 rank 每秒要新分配约 1.1M token（8.8 req/s × 12.5 万），空闲块按 LRU 只能存活约 11 s；think time 均值约 8 s。
  - 粗估约 50–60% 的会话下一轮到来时前缀还在。
- **闭环下的账**：把一个有 k 个新 token 的请求放到 D 上，
  - 它自己省掉 P 排队 + P 处理 + 传输，约 4–5 s；
  - D 上所有约 257 条在跑请求各多等 k × ~20 µs，合计约 k × 5 ms。
  - 盈亏平衡点约 **k ≈ 800**。阈值取 512 左右才是净正。
  - 粗估约 20–25% 的请求低于 512（每请求现算的 p50 约 1.8k），按前缀存活率打折后，**端到端约 +1%**。阈值取 Dynamo 默认的 2048 会变成**负收益**，因为 D 的步长被拉长。
- **可行性**：
  - 需要改 Infera router：D 侧 KV 事件、D rank 级会话绑定、"直接发 D 的 agg 请求"这条路径；
  - D 打开前缀缓存（vLLM 原生支持，但 DSpark 的 DFlash 组、HIP VMM、GEM KV 都要回归测试）；
  - 风险是 D 步长抖动（混合步走 eager）。
- **结论**：排在短名单之后，作为第二梯队的代码项。

### 2.2 (b) 复用上一轮 decode 的输出 KV

已删除：trace 按 `hash_ids` 合成 prompt（`w/InferenceX/.../proxy_to_weka.py:146-190`），D 生成的内容与下一轮的 prompt token 不一致。

### 2.3 (c) P:D 分工

- 卡数固定 2:2，不能调配比。
- 能调的是"每请求的工作量在两侧怎么分"：
  - P 现在算 N−1 个 token，D 重算最后 1 个（`kv_connector/v1/mooncake/mooncake_connector.py:1108-1114`），已经是最小分工；
  - 条件式 disagg 见 2.1。
- **反向把 D 的工作挪到 P 没有可挪的东西。**
- 真正的"分工"杠杆在闭环模型里：P 和 D 的利用率都约 0.8。改进哪一侧都会被另一侧打折，所以短名单在两侧交替安排（S1–S4 是 D，S5–S7 是 P）。

### 2.4 (d) 调度、批大小、图模式

| 项 | 本镜像 | 判定 |
|---|---|---|
| `--cache-aware-admission-window N`（`vllm/config/scheduler.py:247-268`；`vllm/v1/core/sched/scheduler.py:2800-2838`） | 在窗口内把"GPU 前缀命中最深的请求"排到前面，接近短作业优先，还能避免冷请求把热块挤掉。阈值按 KV 使用率判断，而 P 的使用率只有约 0.04，**必须设 threshold 0**。只看 GPU 命中，主机层命中的请求会被误判为"冷"请求 | S5① |
| `--scheduling-policy priority` + 请求带 `priority`（`vllm/v1/core/sched/request_queue.py:131-138`；`entrypoints/openai/chat_completion/protocol.py:405`） | router 已经算出所选 rank 的未命中块数（policy.rs 的 `record_dispatch`），直接写成 priority 就是 SJF。P 的 KV 使用率低，不会触发抢占 | S5③（小改 router） |
| `long-prefill-token-threshold` | 见 1.1 | S5② |
| `max-num-batched-tokens` 32k | R22 无效 | ✗ |
| async scheduling | 默认开启（`vllm/config/vllm.py:1768-1795`） | 已开 |
| P 的 cudagraph | 满步全是 eager；非满步约 18%，PIECEWISE 只覆盖 ≤1024 token | 加到 2048：≤1%，低优先 |
| D 的 cudagraph | FULL_DECODE_ONLY 覆盖 288 条，R25 扩到 384 无变化 | 完成 |
| `stream_interval` | D 的 CPU 不是瓶颈 | 不测 |
| D 的 shared expert 辅助流、a4w4、FP8 通信 | 见 S1、S3、S4 | 新增 |

---

## 3. 短名单与测试方案

公共条件：
- 同节点 A/B（`run_pair5.sbatch`），A = b5（`arms/b5.sh` + `SESSION_AFFINITY=off`，UMBP），c768；
- `PROFILE_AT=3300 STEPLOG=1`；改数值路径的项用 `GATE=1`；
- 每次只改一个变量。

分量指标：
- P 满步（`scripts/pfull_run.sh`）；
- P 现算占比（`vllm:prompt_tokens_by_source`）；
- TTFT 分解（router TTFT = P 排队 + P 处理 + D 排队与首步）；
- D 每步耗时与条数（steplog-d，按条数分桶）；
- λ、端到端。

判据：
- **D 侧项**：D 每步在同条数分桶下的耗时 ↓（主证据），decode 时间均值 ↓，λ ↑。
- **P 侧项**：TTFT 均值 ↓（主证据），P 满步不变（S5、S7 不改每 token 成本），λ ↑。

### S1：D 上的 shared expert 走辅助流重叠
- **改动**：新 arm `b5-dshexp.sh`，内容为 `source b5.sh; D_ENV_X+=(VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY=1)`，运行时带 `AUX_PRIO=1`（aux_prio.pth 已挂进容器）。
- **依据**：D 每 rank 约 1,542 token，超过默认阈值 256，shared expert 串行执行（`shared_experts.py:128-138`）。P 侧同一改动使满步 −3.5%。
- **预期**：D 步长 −2–4%，端到端 +1–2.5%。
- **核对**：
  - D 的 profile 中 shared expert GEMM 落在另一个 HW queue（`scripts/shexp_overlap.py trace-d/*`）；
  - D 的 graph 捕获正常（多流 fork / join）；
  - 经典 HIP 图执行器下无新的死锁。
- **风险**：在 FULL graph 中，辅助流和 AITER custom AG/RS 抢 CU；如果重叠为 0，就判"没测到"。

### S2：D 的 top-k 后端 A/B
- **改动**：D 加 `--kernel-config '{"sparse_indexer_topk_backend":"aiter"}'`，另一组用 `persistent`。注意它和已有的 `--compilation-config` 互不冲突。
- **方法**：先在 burst 上用单卡微基准测 257 条 × 12.5 万上下文的 decode 步，选出较快的一个，再跑同节点 A/B。
- **预期**：D 步长 0 到 −5%。
- **门禁**：GATE=1（needle 128k 必须全对）。

### S3：D 的 MoE 改 a4w4
- **改动**：`D_ENV_X+=(VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1)`。该开关同时改变权重 shuffle 布局，只对 deepseek_v41 验证过（`fused_moe/config.py:1331-1334`）。P、D 是两个引擎，各自独立。
- **依据**：D 的 MoE GEMM 约占 37%。P 上 a4w4 满步 −10%。D 每专家只有约 24 个 token，偏读权重受限，收益不确定。
- **方法**：先用 smoke 后的 D steplog 看同条数分桶的步长，有收益再跑 AgentX。
- **门禁**：GATE=1，gsm8k 不低于 0.965。

### S4：D 的 MoE 通信改用 FP8
- **改动**：新 instr `d_fp8_agrs.py`，要能在 FULL graph 下工作。
  - dispatch：AG 前量化成 FP8（或 MXFP4），按字节 view 成 bf16 后走 AITER custom AG，AG 之后反量化；
  - combine：2 rank 时 reduce-scatter 等价于交换对方那一半，用 FP8 加每行 scale 交换，再本地 dequant-add（与 `instr/p_fp8_combine.py` 相同，但要能被 graph 捕获）。
- **预期**：D 通信 21% → 约 11%，D 步长 −8–10%，端到端 +4–6%。
- **前置验证**：
  - 微基准 1,542 token 下的 AG / RS 时间，FP8 vs bf16 AITER custom；
  - D 的 profile 确认通信占比，R1 之后还没有在 b5 上重测过。
- **风险**：
  - 数值误差（P 侧实测 1.7%，D 每个生成 token 都受影响，必须过门禁）；
  - graph 捕获时的 workspace 管理；
  - D 死锁回归。

### S5：P 的近似 SJF 准入
三个子项分开测，按成本从低到高：

1. `P_ARGS_X+=(--cache-aware-admission-window 64 --cache-aware-admission-threshold 0)`；
2. `P_ARGS_X+=(--long-prefill-token-threshold 8192)`；
3. router 设 `priority = 未命中块数`，P 加 `--scheduling-policy priority`。注意 ③ 和 ① 互斥，① 要求 fcfs。

- **主证据**：TTFT 均值与 p50 ↓，P 排队时间均值 ↓。
- **副作用**：TTFT p99 ↑（长冷请求更晚），P 满步不变，P 现算占比不变或略降。
- **预期**：端到端 +1–4%；峰值可能右移，要补跑 c832。
- **风险**：② 让单个长请求的完成时间变长，它所在的 lane 闭环周期也变长，影响有限。

### S6：UMBP lazy_offload + 关会话绑定
- **改动**：新 arm `source b5.sh; UMBP_EXTRA_JSON='"lazy_offload":true'`（同 `arms/r2-lazy.sh`），运行时 `SESSION_AFFINITY=off`。
- **依据**：
  - UMBP eager 写入量约为新算 KV 的 14 倍；
  - OffloadingConnector 只写新块，现算从 4.41% 降到 4.05%（+1.1%），但它是私有池，不能关绑定；
  - UMBP 的共享池可以关绑定（+1.3%）。
  - lazy 有可能让两者叠加。
- **核对**：
  - `umbp_datapath_check`；
  - 计分窗口内 UMBP 的写入字节数 ↓；
  - 现算占比回到约 4.05%；
  - 主机层命中占比不降。
- **风险**：lazy 只在块被逐出前才写出。P 队列长时，可能来不及写出就被逐出，命中反而下降。看 `lazy_offload_max_blocks` 的默认值（`umbp/scheduler.py:414`）。

### S7：router 按待算量平衡
- **改动**：`KV_PREFILL_W=4`，另一组 `KV_PREFILL_W=1`（kit 的 `common.sh` 已暴露这个参数）。
- **主证据**：两 rank 的长等待（R31 口径：607/370 → 129/216 ms）进一步下降，两 rank 新算 tok/s 更接近，GPU 本地命中下降不超过 2 pp。
- **进阶**：把 policy.rs 的负载项从"在途全部块"改为"在途未命中块"，与 Dynamo 口径一致。
- **预期**：+0–1.5%。

### S8：D_PSI=1
- **改动**：`export D_PSI=1`（kit 读 `D_PSI`）。
- **主证据**：TTFT 中"D 排队加首步"从 0.72 s 下降；同条数分桶下 D 每步耗时不升。
- **预期**：+0–1%。

### 不建议做 / 推迟

| 项 | 理由 |
|---|---|
| 条件式 disagg（2.1） | 代码量大；阈值 ≤512 时约 +1%，阈值大了是负收益 |
| P 侧 PIECEWISE 加到 2048 | ≤1% |
| NUMA 绑定 | 和 VMM 主机内存的 NUMA 交替有冲突风险 |
| `max-async-kv-loads-per-step` | 没有观察到对应症状 |
| `prefix-cache-retention-interval` | 增量轮次的命中不受 SWA 检查点限制 |
| 32k 步、EP2 MegaMoE、DBO、D graph 扩到 384、Simple lazy | 已实测无效或不可行（LESSONS 7） |

---

## 4. 数据与假设的边界

1. 闭环模型中的 T_think ≈ 7.9 s 是倒推出来的：周期 − TTFT 均值 − decode 均值。b5 的 TTFT 均值在现有文档里没有列出（REPRODUCE 只给了 p50 / p90），需要从 R31 的 `server_metrics_export.csv` 补算。
2. D 的跨并发斜率（0.18 ms/条）只来自 c704 / c768 / c832 三个点，而且其中两个点的条数几乎一样。单次运行内拟合的 0.34 ms/条混入了上下文长度的变化。建议从 b5 的 steplog-d 按"条数 × 平均上下文"做二元回归，再定 S1–S4 的预期。
3. D 的通信 21%、MoE 37% 来自 R1（11-23）的 profile，之后 HIP VMM、经典 HIP 图执行器等改动都没有重测 D 的 profile。**S4 之前必须先抓一次 b5 的 D profile。**
4. "约 20–25% 的请求新 token < 512" 是从 AUS 的 p50 约 1.8k 推出来的，需要用 router.log 中每个请求的 missed blocks 直方图核实。
