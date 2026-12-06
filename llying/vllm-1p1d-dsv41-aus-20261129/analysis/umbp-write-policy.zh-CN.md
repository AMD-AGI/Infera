# UMBP 主机 KV 层的写策略与高并发下的存取通路（DSV4.1-Flash 1P1D，MI355X）

12-05，只读分析：读代码、已有日志和 aiperf 导出，没有在登录节点跑任何引擎或 GPU 作业。

部署：P = DP2（2 GPU），D = DP2（2 GPU）；UMBP 是一个 MORI `umbp_standalone_server`，持有约 800 GB 的共享池，两 P rank 共用；P→D 走 Mooncake。当前最好配置 k39 @ c1152（AUS f05 820,846 / crusoe F/060 827,487、H/030 828,090 tok/s/GPU）。

路径前缀：`V=vllm-src-9c1d45c2/vllm`，`U=$V/distributed/kv_transfer/kv_connector/v1/umbp`，`S=upstream/sglang-main/python/sglang/srt`，`L=dsv41-opt-20261129/w/logs`。

**题目的两层含义**

1. 原题：write-back / lazy（UMBP `lazy_offload`、vLLM SimpleCPUOffload lazy、SGLang HiCache `write_back`）能不能给 P 腾出能力？
2. 用户补充的重点：c1152 的命中率已经约 0.98，目标不是在 c1152 再挤收益，而是给更高并发（c1216 / c1280 / c1344+）打基础：
   - 工作集超过 GPU 前缀缓存和主机层时，命中率不能塌；
   - 主机层的 store / load 不能拖慢 P 的前向和调度。

---

## 0. 结论

### 0.1 write-back / lazy 开不出 P 的能力

理由有三条：

1. **写穿几乎不占 P 的计算。**
   - store 是异步的：P 计算流上只记一个 event（`U/runtime/embedded.py:609`），由传输线程等这个 event（`:629`）后发 gRPC put；worker 侧 `wait_for_save` 不等完成（`U/worker.py:192-199`）。
   - 真正的拷贝由服务器进程的 gather kernel 完成。新数据只有约 93 MB/s/rank（c1152：63.8k tok/s 现算 × 1,456 B/token），折成 GPU 时间约 0.2–0.3%。
   - 写穿的问题在别处：93.6% 的 put 是重复写（见 §2.2），占服务器独占写锁、占传输线程池。这是"对 load 和查询的干扰"，不是"占 P 的计算"。
2. **lazy 的实现会丢命中。** c31（lazy）把吞吐打到 195,655（−70%）。代码上有两个缺口，见 §1：
   - 扫描窗口按"每步现算 token"定大小，但每步分配的块是"现算 + 外部命中加载"，窗口在 c896 只覆盖约 35% 的驱逐量，在 c1152 约 23%；
   - lazy 下新算的块要等 GPU 驱逐才进共享池，在此之前另一个 DP rank 看不到它（c31 关了会话亲和）。
3. **write-back 只会更占 GPU 显存。** 写穿的块只在 store 在途期间被 pin（`U/scheduler.py:931`，约一个步长）。write-back 要求脏块在刷写完成前不能驱逐，pin 的块只会更多。主机写通路本身不占 P 的 KV 显存，所以没有"省下显存给前缀缓存或更大步长"这回事。

### 0.2 c1152 的 P 侧余量

| 项 | 数值 | 能否靠写策略回收 |
|---|---|---|
| P 现算 | 3.91% 的 prompt token，即 4,857 token/请求 | 其中 3.4 个百分点是 trace 的冷启动下限，不能回收 |
| 现算超出下限 | 约 0.5 个百分点，约占 P 现算的 13% | 大部分是"理论值偏乐观"和块对齐；c1152 逐分钟没有随池驱逐上升（§4.3）。写策略能回收的很少 |
| SWA bounded replay | 每次命中重算 128 token；steplog 调度 token 比 `local_compute` 多约 120–160 token/请求，约占 P 调度 token 的 2.4–3.1% | 与写策略无关 |
| 稳态 P 步未满 | 实际 66.6k tok/s，满步能力 68.7k，利用率约 97%，即约 3% 的能力损失 | 部分与 KV 加载流水有关（§3.3） |

### 0.3 高并发下真正会变化的量

- **GPU 前缀缓存驻留时间很短。** 每 rank 33.4M token，按"外部加载 + 现算"的分配速率 626k tok/s 算，约 53 s 轮转一遍（c960 k24 约 164 s）。
  - 并发越高，TTFT 越长，同一会话下一轮更容易已被 GPU 驱逐。外部命中占比 22% → 34%（c960 → c1152），之后还会升。
  - 结果是 load 变多，停在 `WAITING_FOR_REMOTE_KVS` 的请求变多：c1152 每 rank 平均 5.3 个在加载，加载耗时（W）0.40 s，约等于一个 32k 步长。
- **主机池的驻留时间与并发基本无关。**
  - 驻留时间 ≈ 有效容量 ÷ 新写入速率。新写入 = P 现算速率，P 饱和后它封顶，约 128k tok/s（两 rank 合计）。
  - 有效容量约 3.8–4.9 亿 token（池占用在水位 0.7–0.9 之间摆动），对应驻留约 50–65 min。
  - 所以 P 受限时，从 c1152 推到 c1344，主机命中率预计不会因容量而塌。**真正的风险在 P 变快之后**：P 每快 10%，主机驻留就短 10%。
  - 历史上的悬崖可以作证：449 GB 池时 c768 → c832 现算 4.2–4.4% → 4.83%；换成 800 GB 后 c832 回到 3.73%。
- **主机池周期性批量驱逐会让服务器卡顿。**
  - f05 中 `batch_exists got no reply within 1s` 每 13.6–13.9 min 在两个 rank 上同时出现。
  - 这个周期与"按当前写入速率把 20% 的池（水位 0.9 → 0.7）重新写满"的时间（14.3 min）吻合，f03 也吻合（16.9 min 对实测 14.1 / 16.6 min）。
  - 每次卡顿期间，查询返回"不可用"，被当作未命中处理（`U/scheduler.py:528`）。c1152 逐分钟看现算占比没有可见尖峰，影响目前很小。但卡顿随池写入速率变频繁，是高并发和 P 变快之后的隐患。

### 0.4 候选排序（目标：c1216+ 命中不塌，存取不拖慢 P）

| # | 候选 | 改动 | 主要作用 | c1152 预期 | 风险 |
|---|---|---|---|---|---|
| 0 | **先补测量**：传输计时、查询计时、主机驱逐计数、服务器调试开关 | 新 instr（只读包装） | 把 §6 的未知量变成数字 | 0 | 无 |
| 1 | **存前去重**：worker 线程上先 `batch_exists`，只 put 不在池里的对象 | 约 30 行 instr，包装 worker client | put 和独占锁 −93%，传输线程空出来给 load | 吞吐 0…+0.5%，load W 下降 | 若重复 put 本来在刷新池的 LRU，会失去这个副作用 → 看池饱和后的现算 |
| 2 | **load 与 store 分开线程池**；先试纯配置 `num_workers` | 配置 / 约 15 行 instr | load 不排在 store 后面 | 同上，与 #1 部分重叠 | 低 |
| 3 | **池驱逐水位**：调高低水位，变成小批、频繁的驱逐 | 服务器环境变量（名字需在镜像里核实） | 缩短周期性 1 s 卡顿；有效容量 +约 9% | ≈0（c1152 未受限） | 驱逐更频繁，看锁争用 |
| 4 | **提前加载**（`VPD_UMBP_EARLY=1` + `--max-num-inflight-kv-loads N`），放在 #1–#3 之后、c1216+ 上测 | 已有 arm 机制（c29） | 把每请求约 1 个步长的加载等待与前一步重叠 | c832 时 −3.8%（c29）；c1216+ 未知 | 提前占 GPU 块，挤掉本地命中 |
| 5 | 加大池（UMBP_GB） | 配置 | 主机驻留时间 ∝ 容量 | ≈0（现在未受限），P 提速后才有用 | 主机内存上限（TTM 约 1.5 TB，Engram 2 × 189 GiB） |
| ✗ | UMBP `lazy_offload`、SimpleCPUOffload lazy、HiCache 式 write-back、write_through_selective | — | — | c31 −70%；GLM −16–20% | 丢命中，且 write-back 会把写入放到分配 / 驱逐的关键路径上 |
| ↗ | 范围外但量级更大：让 UMBP 加载带上 SWA 窗口状态（`get_loaded_kv_cache_group_ids`），外部命中免掉 bounded replay | 连接器为主（核心已有"加载带窗口就不 replay"的通路），需要设计，见 `swa-replay-host-tier.zh-CN.md` 方案 B | 单独做（只覆盖命中终点在外部段、且新 token > 128 的请求）：P 产能 +0.8…+1.5%（外部命中请求占比 0.35–0.5）。"−1.5…−2.5%"是方案 B 加方案 C（GPU 侧保留窗口、覆盖本地命中）合计的量级，合计上限约 2.2–2.9%（12-06 更正） | 中 | 正确性 |

---

## 1. c31（UMBP lazy_offload）为什么丢命中

### 1.1 现象（crusoe v3-059，同节点，c896，c30 基础，`SESSION_AFFINITY=off`）

| 轮 | 配置 | tok/s/GPU | 服务端命中 | 折算 P 侧命中（≈2h−1） | P 在跑 / 排队（每 rank） | P 每步请求数 |
|---|---|---|---|---|---|---|
| A/010 | c30 基线 | 627,252 | 0.981 | ≈0.962 | 4.2 / 93 | 4.1 |
| A/030 | **c31 = c30 + `"lazy_offload":true`** | **195,655** | **0.918** | **≈0.836** | 1.8 / 536 | 1.8 |
| A/040 | c30 基线重跑 | 686,536 | 0.982 | ≈0.964 | 3.3 / 34 | 3.2 |

- 来源：`repo/llying/vllm-1p1d-dsv41-crusoe-20261202/raw/cr-A-0{10,30,40}*/summary.txt`、`compare.txt`；queue 文件 `w/queue/A/done/030-c31-lazy-c896.sh` 和 `_c30.inc`（`SESSION_AFFINITY=off`）。
- "服务端命中"把 D 的外部命中也算了进去，所以 P 侧 ≈ 2h − 1（见 `glm52-mining.zh-CN.md` §4.1）。
- 按此折算，P 现算从约 3.7% 涨到约 16.4%，是原来的 4.4 倍。P 已饱和时，吞吐上限约降到 1/4.4 ≈ 0.23。实测 195,655 / 686,536 = 0.285，量级一致。

**c31 的 raw 目录里没有逐来源 token、UMBP 计数或 lazy 扫描的调试行**，所以下面两条机理是从代码推出来的，再用量级核对，不是直接计数。

### 1.2 机理 A：扫描窗口远小于每步的驱逐量（代码缺口）

**lazy 的工作方式**（`U/scheduler.py`）：

- 每步在 `build_connector_meta` 里，从 GPU free queue 的驱逐端（头部）往后扫，最多扫 `_lazy_target_blocks` 个块（`:1007-1009`）。
- 对窗口内的块同步调用 `runtime.lookup`（`:1093-1106`），不在池里的就生成 store 计划，并把块 pin 住（`:918-951` 的 `touch`）。
- store 完成后，用 `_free_to_cached_front` 把这些块放回驱逐端（`:1768-1806`）。
- 写穿时那部分 store 计划被 `or self.lazy_offload` 跳过（`:777`、`:806`）。

**窗口大小**：没设 `lazy_offload_max_blocks` 时由 `_estimate_lazy_target_blocks` 估算（`:414-454`）：

- 对每个**可前缀缓存**的 group，全注意力 group 加 `cdiv(max_num_batched_tokens, block_size)`，SWA group 加 `cdiv(window, bs) + 1`，最后整体 ×2；
- 也就是"两步现算 token 所需的块数"；
- 不可前缀缓存的 group 直接跳过（`:443`）。

**问题 1：没算外部命中加载要分配的块。**

- 每步从 free queue 头部拿走的块 = 现算 token 的块 + **异步加载请求在准入时为整段外部命中分配的块**。
- 后者不受 token 预算约束：准入异步加载不消耗 token 预算（vLLM `v1/core/sched/scheduler.py:1060-1100`；UMBP 侧注释 `U/scheduler.py:860-863`）。
- 两个工作点的量级：
  - c896 c30 基线（e06b，每 rank）：外部 22.4% + 现算 3.69%，乘 1.365M tok/s = 356k tok/s 新分配；按约 260 ms/步，约 93k token/步。窗口 = 2 × 16,384 = 32.8k token 当量，**只覆盖每步驱逐量的约 35%**。
  - c1152 k39（f05）：626k tok/s × 0.446 s ≈ 279k token/步；窗口 2 × 32,768 = 65.5k，**约 23%**。
- 这一步 `schedule()` 里，超出窗口的那部分块在扫描之前就已经被分配走（即被驱逐）。lazy 下这些块从没写进池里，于是直接丢失。

**问题 2：漏了 bounded-replay 的 SWA group。** vLLM 自己的 SimpleCPUOffload 在估窗口时专门把这类 group 计入（`V/v1/simple_kv_offload/manager.py:341-362`，注释 "Bounded-replay SWA (DSV4.1) is never offloaded, but its blocks for each scheduled token come from the same free queue"）。UMBP 的估算跳过了它们，窗口更小。

**问题 3：查询失败时会整段退避。** 窗口查询是在调度线程上同步做的，超时 1 s（`U/runtime/standalone.py:237-266`）。失败后按 0.1 s → 5 s 指数退避（`U/scheduler.py:1204-1216`），退避期间完全不做 lazy store。而 c1152 写穿下每约 14 min 就有一次 1 s 卡顿（§4.4）。

这和 GLM-5.2 上 SimpleCPUOffload lazy 的"扫描窗口覆盖缺口"是同一类问题：`glm52-mining.zh-CN.md` G12，现算 14% 对写穿 5%，CPU 层只找回 12% 的 GPU 未命中，#66708。

### 1.3 机理 B：新块在 GPU 驱逐前进不了共享池，DP2 之间互相看不到

- 写穿下，一个块算完后约一个步长就进了共享池，另一个 DP rank 的查询立刻能命中。
- lazy 下，这个块要等它在 GPU 上被驱逐时才写（c896 时 GPU 驻留约 2–3 min）。在此之前它只存在于本 rank 的 GPU，相当于一个私有层。
- c31 关了会话亲和。router 的 kv-aware 打分只看得到 GPU 层：UMBP 的 BlockStored 事件在起栈约 3 min 后就因 `kv_event_max_objects=65536` 被抑制（f05 `prefill.log` 11:37 "UMBP KV event tracking limit reached"）。f05 中按 router 视角命中为 0 的 prefill 选择占 32.5%。
- 会话因负载换到另一个 rank 时，lazy 下那边池里没有这段前缀，只能重算。这就是 crusoe LESSONS 第 3 条（私有 CPU 层 + 关亲和 → 重算正反馈崩塌，R33/R34：245–258k，现算 10.7%）的同一种机理。
- 更正：`b300-reanalysis.zh-CN.md` 第 107 行说"UMBP lazy 保留共享池，可以和关会话绑定叠加"。这个判断不成立：lazy 推迟了写入，共享在 GPU 驻留期间等于不存在。

### 1.4 两个机理各占多少

- c896 基线时外部命中约占 prompt 的 22%。c31 的 P 侧命中少了约 12.6 个百分点，相当于外部命中份额的约 57% 没了。
- 这与机理 A 的"窗口只覆盖约 35%"量级一致；机理 B 叠加在上面。
- 没有逐来源计数，无法精确拆开。**c31 不需要重跑**：两个机理在代码上都成立，任何一个单独都足以让 lazy 不可用。

### 1.5 如果非要 lazy

- `lazy_offload_max_blocks` 设到"外部加载 + 现算 + SWA group"每步分配量的 2 倍以上（c1152 约为默认值的 4–5 倍），再开会话亲和；
- 但调度线程上的同步查询会随窗口线性变大（`:1093`）；
- 换来的只是去掉重复 put，这一点 §2.3 的方案 1 用更低的风险就能做到。**不建议。**

---

## 2. 写穿今天在 P 上的代价

### 2.1 store 的数据流与同步点

| 步骤 | 在哪儿 | 是否阻塞 P | 代码 |
|---|---|---|---|
| 规划 store（每个被调度请求从 tracker 起点到当前 token 的满块，算 key） | 调度线程 `build_connector_meta` | 在调度线程上。P 开了异步调度（f05 `prefill.log` "async scheduling"），与上一步 GPU 执行重叠 | `U/scheduler.py:757-797`、`:806-862`、`:1381-1480` |
| pin 源块，到 store 完成为止 | 调度线程 | 只占块，约一个步长 | `:918-951`、`:1768-1806` |
| 在当前计算流上记录 ready event | worker 主线程 | 否（只是 event record） | `embedded.py:605-612` |
| 等 event，然后 `batch_put_ranges_from_ptr` + `flush`（gRPC） | 传输线程池（`num_workers` 默认 4，**load 和 store 共用一个池**） | 否，但会让排在后面的 load 等 | `embedded.py:336`、`:532`、`:611`、`:618-670` |
| 服务器拷贝：GPU KV → 主机池 | 服务器进程的 `GatherFragmentsKernel`，同一块 GPU，**独立的流** | 与 P 的 kernel 并发，抢 CU / HBM；key 已存在时不拷贝（kAlreadyExists） | 见 `host-kv-tier-vs-hicache.zh-CN.md` §1.1 |
| Put 拿服务器**独占写锁**；Get / 查询拿共享锁 | 服务器 | 阻塞两个 rank 的 load 和查询 | 同上 |
| store 完成检测 | worker `get_finished`，每步一次，非阻塞 | 否 | `U/worker.py:340-361` |

### 2.2 c1152 的量级（f05，每 rank，3,640 s 计分窗口）

数据来自 `L/f05-k39-c1152/agentx-c1152/result/conc_1152/aiperf_artifacts/server_metrics_export.csv`（端口 31300）。

| 量 | 值 | 说明 |
|---|---|---|
| store 对象 | 7,743 /s | 1 对象 = 128 token × 186.4 KB（1,456 B/token，load 字节 ÷ 对象数得出） |
| 真正需要存的对象 | 约 498 /s | 现算 63.8k tok/s ÷ 128 |
| **重复 put 占比** | **93.6%** | 本地 GPU 命中的块每轮都再 put 一次；只有从 UMBP 恢复的块会先查驻留（`:1482-1543`） |
| store 字节（计数口径） | 1.45 GB/s | 服务器去重时真实拷贝约 93 MB/s |
| load | 4,389 对象/s，0.81 GB/s | 外部命中 34.3% |
| P full-step 节奏 | 463 ms（32k 满步 p50） | steplog |
| 服务器拷贝的 GPU 时间（估算） | 只算新数据：约 2–3 ms/s，0.2–0.3%；加上 load 的 0.81 GB/s：约 16–27 ms/s，1.6–2.7% | 按 gather kernel 有效带宽 30–50 GB/s 估，**未实测**；与 P 并发，不串行 |

### 2.3 结论

- 写穿的 store 在 P 前向上的直接代价约为 0（新数据很小）。
- 若服务器对重复 put 也真的拷贝，最坏约 +3%。服务器侧没有计数，这一点要用 `UMBP_HBM_COPY_DEBUG`（若 v1.2.3.post1 有）或服务器进程的 rocprofv3 确认。
- 对 P 有意义的间接代价有三项：
  1. 传输线程池被 store 占着时，load 要排队；
  2. 服务器独占锁让查询 / load 排队；
  3. 调度线程上的同步查询（`lookup_async=False` 为默认，`U/scheduler.py:280`、`:527-537`）会被 2 拖长。
- 这三项**都没有计时数据**，见 §6。
- 已知的旁证：load 的在途时间 W 与 P 步长成正比，c960 16k 步时约 0.6 步（0.14–0.18 s），c1152 32k 步时约 0.9 步（0.40 s）。这说明 W 的主体是"按步检测完成"的量化延迟，见 §3.3，不是锁。但锁和线程池排队的份额还要实测才能确定。

---

## 3. 混合策略：保住写穿的命中，降低它的代价

### 3.1 各家策略对照

| 策略 | 实现 | 有没有现成开关 | 对我们 |
|---|---|---|---|
| UMBP eager 写穿（现状） | 新请求从 tracker 起点存，GPU 命中块重复 put | 默认 | 命中最好；重复 put 93.6% |
| UMBP `lazy_offload` | 在驱逐端窗口扫描，先查后存 | `"lazy_offload":true`、`"lazy_offload_max_blocks":N` | §1：丢命中，不用 |
| vLLM OffloadingConnector | on_compute 写穿，调度器内按 key 去重（`V/v1/kv_offload/cpu/manager.py:68-100`），可选 `store_threshold` | 有 | f04 −4.9%（拷贝在 P 进程内占 P 步，每 rank 私有池） |
| vLLM SimpleCPUOffload lazy | 与 UMBP lazy 同类窗口（`manager.py:341-362`、`:642-670`） | `lazy_offload` | GLM G12 −16–20% |
| SGLang HiCache `write_through` / `write_through_selective` | 命中次数 ≥ 1 / ≥ 2 才备份（`S/mem_cache/unified_radix_cache.py:706-712`，`S/mem_cache/unified_cache/unified_tree_core.py:1284-1302`） | `--hicache-write-policy` | selective 会丢"第一次复用"，而 agent 会话的块基本都在下一轮被复用 → 不做 |
| SGLang HiCache `write_back` | GPU 驱逐受害节点时先备份，**拷贝落地后才 demote / 释放**（`unified_tree_core.py:2090-2125` `evict_device_leaf` 返回 `backup_kv`；`unified_radix_cache.py:1440-1470` 执行并提交后才排队 demote） | `write_back` | 驱逐时刷写，没有窗口缺口；代价是写入落在分配 / 驱逐路径上，而且每进程私有 |

### 3.2 每个方案对我们的判断

**① 存前去重。推荐，排第 1。**

- **改法**：不动调度器，在 worker 的 store 线程里先查再存：把 `_MoriWorkerHandle.client` 包一层，`batch_put_ranges_from_ptr(keys, ...)` 先调 `self.client.batch_exists(keys)`（共享锁，`embedded.py:60-61` 的 Protocol 里就有），只把不在池里的对象交给真正的 put，在池里的直接返回 True。这与服务器 kAlreadyExists 返回 true 的语义一致，结果列表长度不变，所以 `_store_sync` 的 `zip(plans, results, strict=True)`（`embedded.py:666`）不受影响。
- **改动量**：约 30 行 instr（`VPD_UMBP_STORE_DEDUP=1`），不改 vLLM 源码，P 进程内生效。
- **作用**：独占锁持有 −93%；每个 store job 从"put N 个对象"变成"查 N 个 + put 约 0.06N 个"，传输线程占用大幅下降；不改变命中语义，不在的照样存。
- **不做调度器侧去重的原因**：调度器侧"从命中末尾开始存"更省 RPC，但 GPU 命中块若已被池驱逐就再也不会补写，正确性依赖池的 LRU。
- **风险**：
  - 若 v1.2.3.post1 的"对已存在 key 的 put"本来会刷新池 LRU，去重后热点前缀在池里的新鲜度只能靠 load（Get）和 `batch_exists` 刷新。若后两者也不刷新（mori#1110 之后查询无副作用，v1.2.3.post1 行为未知），GPU 上很热的前缀会在池里老化，GPU 一驱逐就重算。
  - c1152 的 GPU 驻留只有约 53 s，大多数续轮本来就走 load，风险有限。
  - 判定方法：池开始驱逐（第一次 `batch_exists ... 1s` 告警）之后，逐分钟现算占比不能上升。

**② load / store 分开线程池。推荐，排第 2。**

- **改法**：
  - 先试纯配置：`UMBP_EXTRA_JSON='"num_workers":8'`（`standalone.py:148-151`、`:542` 接受这个键）；
  - 再试 instr：`_submit_load` 改用独立的 `_DaemonTransferPool`（`standalone.py:52-104`），store 留在原池。
- **作用**：load 不再排在 store 后面。与 ① 部分重叠，① 之后 store job 本身就短了。

**③ write-back + 驱逐前刷写（HiCache 语义）。不推荐。**

- 要在 vLLM 核心 `BlockPool` 的分配 / 驱逐路径上加钩子：被驱逐的块在 host 写入完成前不能复用，分配就要等主机写。这正是"存取不能拖慢 P 调度"要避免的。
- 能省下的只有重复 put（① 已经省了）和新数据写入（约 93 MB/s，本来就可以忽略）。
- 写入推迟到驱逐时，DP2 共享池的时效性也没了（§1.3）。
- 改动量：核心调度 + 连接器，数百行。

**④ selective（命中 ≥N 才写）。不推荐。** 新数据写入本来就小。AgentX 会话的每个块基本都会在下一轮复用，第一次复用若不在池里，GPU 驻留又只有约 53 s，就会变成重算。

**⑤ store 移出计算流。现状已经是这样**（event + 独立线程 + 独立服务器进程）。剩下的问题是服务器的 gather kernel 与 P 抢 CU，load 和 store 都有这个问题。改用 SDMA 需要 MORI 的 copy_mode（ROCm/mori#986），镜像里没有。见 `host-kv-tier-vs-hicache.zh-CN.md` ④。

---

## 4. P 的"容量"、重算从哪儿来、并发上去会怎样

### 4.1 AUS 各并发点（每 rank 均值，计分窗口，`server_metrics_export.csv`）

| 轮 | 配置 | c | 池 | P GPU KV（token） | 本地 % | 外部 % | **现算 %** | 现算/请求 | store 对象/s | load 对象/s | 加载 W（s） | 加载完等待 W（s） |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a07 | c8 | 768 | 449 GB | 37.3M | 70.4 | 25.3 | 4.24 | 5,304 | 6,152 | 2,291 | 0.170 | 0.225 |
| b03 | c10 | 800 | 449 GB | — | 63.7 | 31.8 | 4.45 | 5,603 | 5,316 | 2,722 | 0.236 | 0.369 |
| a08 | c8 | 832 | 449 GB | 37.3M | 61.6 | 33.6 | **4.83** | 6,015 | 5,264 | 2,912 | 0.224 | 0.376 |
| b04 | c11 | 832 | 800 GB | 43.6M | 74.5 | 21.8 | 3.73 | 4,647 | 6,812 | 2,077 | 0.144 | 0.139 |
| e02 | c22 | 832 | 800 GB | — | 76.3 | 20.1 | 3.67 | 4,631 | 7,467 | 2,055 | 0.143 | 0.143 |
| e06b | c30 | 896 | 800 GB | — | 73.9 | 22.4 | 3.69 | 4,672 | 7,525 | 2,392 | 0.157 | 0.157 |
| f02 | k24 关亲和 | 960 | 800 GB | 50.4M | 74.6 | 21.7 | 3.71 | 4,702 | 8,101 | 2,473 | 0.180 | 0.139 |
| f03 | k24 开亲和 | 960 | 800 GB | 50.4M | 78.9 | 17.4 | 3.72 | 4,714 | 9,261 | 1,981 | 0.084 | 0.060 |
| f05 | **k39** | 1152 | 800 GB | 33.4M | 61.8 | 34.3 | **3.91** | 4,857 | 7,743 | 4,389 | **0.404** | 0.274 |
| f06 | a02（k39 重复） | 1152 | 800 GB | 33.4M | 61.9 | 34.2 | 3.90 | 4,850 | 7,744 | 4,362 | 0.385 | 0.270 |

- W = Little 定律：`num_requests_kv_fetch_by_stage` 均值 ÷ 请求速率。
- 生成脚本见附录 A。同配置重复的噪声：f05 / f06 现算差 0.01 个百分点，e02 / e03 差 0.01。

读表：

1. **容量悬崖确实存在过。** 449 GB 池时，c768 → c832 现算 4.24% → 4.83%，每请求 5.3k → 6.0k。换成 800 GB 池（同时 P KV 37.3M → 43.6M）后，c832 降到 3.73%。之后 c832 → c1152 现算只从 3.67–3.73% 升到 3.91%，每请求 4.63k → 4.86k（+5%，其中还有 k39 把 P GMU 降到 0.93、P KV 降到 33.4M 的影响）。
2. **并发上去后变化最大的是"本地 → 外部"的迁移**：外部命中 17–22% → 34%，load 对象数翻倍，加载 W 从 0.14–0.18 s 变成 0.40 s（P 步长也从约 250 ms 变成 446–463 ms）。
3. **开会话亲和的 f03** 本地命中更高（78.9% 对 74.6%），加载 W 减半。但 c960 时吞吐相同（f02 / f03 差 −0.14%）。

### 4.2 GPU 前缀缓存的驻留时间（每 rank）

驻留时间 = GPU KV token ÷ (外部 + 现算) tok/s。

| 轮 | GPU KV | 新分配 tok/s | **驻留** |
|---|---|---|---|
| b04 c832 | 43.6M | 312k | 140 s |
| f03 c960 | 50.4M | 308k | 164 s |
| f05 c1152 | 33.4M | 626k | **53 s** |

- P GPU 前缀缓存只决定"命中从本地取还是从池里加载"，不决定"算不算"。只要池里有，现算就不变。
- 所以 **P GPU 前缀缓存不是计算杠杆，是加载延迟杠杆。**
- 旁证：
  - c29（提前加载占 GPU 块，本地命中 76.3% → 73.9%）−3.8%；
  - k42（P GMU 0.90 + 48k 步）在 c1216 吞吐持平、TTFT 变差。
- 写回 / lazy 不会多出 GPU 空间（§0.1 第 3 条），所以这个方向上它也没有作用。

### 4.3 c1152 剩余的重算从哪儿来（f05）

| 来源 | 估计 | 依据 |
|---|---|---|
| trace 冷启动下限 | 3.4% 的 prompt（1 − 0.966） | summary "trace's theoretical 0.966" |
| 超出下限 | 约 0.5 个百分点，约 8.2k tok/s/rank，约占 P 现算的 13% | 3.91 − 3.4 |
| ├ 块对齐（末尾不满块、外部命中向下取整到 128） | 约 0.05 个百分点（约 64 token/请求 ÷ 123k 平均 prompt） | 核心 `scheduler.py:1190` |
| ├ 主机池驱逐（LRU） | 目前很小：池在 12:23 左右开始驱逐，之后逐分钟现算占比在 2.9–4.7% 之间波动，**没有上升趋势** | 附录 A 的逐分钟切片 |
| ├ 查询不可用（每约 14 min 一次、约 1 s 的服务器卡顿） | 很小：对应那几分钟的现算占比（3.41–3.89%）不高于平均 | 同上 |
| ├ GPU 已驱逐但尚未进池 | 写穿下约 0：store 约一个步长内完成，期间源块被 pin（`:918-951`），store 失败数为 0（`umbp_transfer_failed`） | f05 计数器 |
| └ 理论值偏乐观（会话从轨迹中途开始回放，之前的块算作已见） | 余下的大部分 | GLM 同类分析：vLLM 0.37、SGLang 0.57 个百分点（`glm52-mining.zh-CN.md` §4.1） |
| SWA bounded replay（不在 `local_compute` 里） | 约 120–160 token/请求，约 1.6–2.1k tok/s/rank，约占 P 调度 token 的 2.4–3.1% | steplog 调度 token 65.9k / 65.8k 对 `local_compute` 63.8k / 64.2k；`scheduler.py:3611-3629`、`single_type_kv_cache_manager.py:1128-1131`；`sliding_window=128` |

- replay 的计算量（12-06 更正，见 `swa-replay-host-tier.zh-CN.md` §1.3）：replay 行只经过第 0–19 层（加第 20 层写 KV），但**普通 prefill 行也一样**：第 21–39 层只跑每个请求最后 128 行（decoder replay layers）。所以一个 replay token 的成本约等于一个普通 token，份额**不减半**，约为 P GPU 时间的 **2.2–2.9%**。原先"约减半为 1.2–1.6%"的说法不对。
- **结论**：在 c1152，任何写策略能回收的 P 计算都不超过约 1–2%。比写策略更大的一项是 replay（2.4–3.1% 的 P token），它需要让 UMBP 加载带上 SWA 窗口状态（`_load_restores_replay_window`，`scheduler.py:3602-3609`；UMBP 用的是基类的 `get_loaded_kv_cache_group_ids`），这是另一项设计。

### 4.4 主机池：周期性批量驱逐和卡顿

- `umbp.log`："`[PageBackend] local eviction ON tier=2 high=0.9 low=0.7`"。
- 告警时刻（两 rank 同时出现，可见是服务器侧卡顿）：
  - f05：12:23:39（仅 r1）、12:35:11、12:49:03、13:02:38、13:16:20，间隔 11.5 / 13.9 / 13.6 / 13.7 min；
  - f03：08:40:38、08:54:45、09:11:24，间隔 14.1 / 16.6 min。
- **推断：每次是"占用到 0.9 → 一次驱逐到 0.7"的批量驱逐。** 20% × 800 GB ÷ 1,456 B/token = 1.10 亿 token：
  - f05 新写入 127.6k tok/s（两 rank 现算之和）→ 860 s = 14.3 min；
  - f03 108.4k tok/s → 16.9 min；
  - 两者都与实测间隔吻合。
- 第一次驱逐在开跑约 49.5 min 后，量级上与写满 720 GB 的时间一致（偏早约 20%，可能是 64 KiB 页取整或预热阶段写入更多）。
- **没有服务器侧计数**，以上是推断，需按 §7 验证。
- 影响：
  - 卡顿 ≥1 s 时，调度线程上的同步查询超时，并且在那次未答复的调用返回之前，后续调用立即失败（`standalone.py:210-251`）。这段时间里准入的请求全部按未命中处理（`U/scheduler.py:528`），外部部分要重算。
  - c1152 每 14 min 一次，影响不可见。但卡顿频率 ∝ 池写入速率 ∝ P 现算速率。P 变快或现算占比上升时，次数会线性增加。
  - 有效容量是池的 70–90%（平均约 80%）。

### 4.5 推到 c1216 / c1280 / c1344 时的预期

依据：P 已饱和，现算速率封顶在约 128k tok/s（两 rank）；GPU 驻留约 53 s，随外部占比上升还会再缩短；池驻留约 50–65 min。

| 量 | 预期变化 | 原因 |
|---|---|---|
| 现算占比 | 小幅上升（约 +0.1…+0.3 个百分点），**不会悬崖式塌** | 池驻留与并发无关，远大于轮间隔（TTFT 从 5 s 升到 7–14 s，crusoe H/020、I/015） |
| 外部 / 本地 | 外部继续上升（> 34%） | GPU 驻留约 53 s，并且会再变短 |
| load 对象/s、在加载的请求数 L | 上升（L = λ × W，W ≈ 1 个 P 步长） | 同上 |
| 服务器锁争用 | 上升：load 增多，而 store 对象数基本不变（本地命中占比下降，重复 put 反而减少） | — |
| 池卡顿频率 | 基本不变（P 饱和） | — |
| **破坏条件** | P 提速 X% → 池驻留 −X%、卡顿频率 +X%；或者 AgentX 轨迹里轮间隔 > 约 50 min 的会话变多 | — |

crusoe 的 c1216（H/020、I/015）没有逐来源数据（raw 摘要里没有），所以上表是推断，要按 §7 实测。

---

## 5. 加载和 P 调度的交互（高并发的主要风险）

### 5.1 一个外部命中请求在 P 上的时间线

`--max-num-inflight-kv-loads` 未设，k39 默认如此：

1. 准入循环轮到它，且有空的运行槽和 token 预算 → 同步查询（`U/scheduler.py:527-537`；或由 p_spf 的前瞻查询代劳，见 `instr/p_spf.py`）→ 为整段外部命中分配 GPU 块 → 进入 `WAITING_FOR_REMOTE_KVS`。
   - 它这一步不占 token 预算，所以这一步如果没有别的可算请求，就会不满。
2. 下一步 worker 的 `start_load_kv` 提交 load（`U/worker.py:110-119`）。load 在传输线程池里排队，然后 gRPC + 服务器 gather + `hipStreamSynchronize`。
3. 完成情况只在每步 `get_finished` 时 poll 一次（`:340-361`）。异步调度下，调度器最早在下一个可调度点看到。
   - 所以 in_progress 的 W ≈ 0.6–0.9 个步长：c960 是 0.14–0.18 s / 250 ms，c1152 是 0.40 s / 446 ms。
4. 加载完成后还要等运行槽和预算：completed_waiting 的 W 是 0.27 s（c1152）。

### 5.2 实测：c1152 稳态（12:22–13:16，f05 steplog-p × aiperf 1 s 时间切片）

| | r0 | r1 |
|---|---|---|
| 实际 tok/s | 66,739 | 66,548 |
| 满步能力（32,768 ÷ 满步节奏） | 68,740 | 68,759 |
| 利用率 | 97.1% | 96.8% |
| 满步时间占比 | 93.4% | 92.8% |
| 未满步中，当秒 `waiting{capacity}` > 0 的比例（按丢失的 token 槽加权） | 90.7% | 87.9% |
| 未满步中，无排队、只有在途 load 的比例 | 6.2% | 7.4% |

- 计分窗口开头 12:17–12:21 是一次瞬态：未满步丢失的槽有 55% 集中在这 5 分钟，同时外部命中在 12:22 突然冲到 85%。这段已从稳态里剔除。
- 稳态损失约 3%，与 crusoe 的"两 rank 都满 91.4% 时间，损失 1.2% + 2.5%"一致。
- 未满步时队列基本都不空，所以不是没活干，是"准入 / 加载流水"没把活送进来。可能的原因有：
  - 请求在等前瞻查询完成：`pending.future` 未完成时返回 None、请求被跳过（`U/scheduler.py:515-516`）；p_spf 统计 `la_wait` 约 5.4k 次；
  - 刚准入就进了 load；
  - DP 预填平衡推迟（核心 `scheduler.py:812`、`:1337`）。
- 现有日志分不出这几项，需要 §6 的调度计数。

### 5.3 对高并发的含义

- 外部占比越高，每个准入请求越可能带一次约一个步长的加载。P 要靠"已加载完、等槽位"的请求队列来填满步长。
- 当 completed_waiting 队列短于一步所需时，就会出现未满步。所以缩短 W、或者让加载提前一步开始（候选 4），都是"高并发下保住 P 利用率"的手段。
- 但在 c1152 这块最多只有约 3%。

---

## 6. 缺的测量

1. **传输线程池里 load / store 的排队时间与服务时间**（p50 / p99，每分钟一行）。这决定 ①② 值不值。
2. **调度线程上 `lookup` 的耗时、超时次数、返回 None 的 key 数。**
3. **主机池驱逐**：
   - 客户端：包装 `_MoriWorkerHandle.take_evicted_keys`（`embedded.py:749`），计数；kv events 是开着的，worker 会调它（`U/worker.py:374`）；
   - 服务器：占用、驱逐批次、每批耗时。
4. **服务器拷贝的 GPU 忙碌时间**，以及重复 put 是否真的拷贝：`UMBP_HBM_COPY_DEBUG=1`（若有），或服务器进程的 rocprofv3。
5. **P 调度每步计数**：被跳过的 waiting 请求按原因分（前瞻查询未完成 / 刚开始 load / 预算 / DP 推迟）。
6. **c1216 / c1280 的逐来源 token**：crusoe raw 没存；AUS 的 aiperf 导出里一直有（附录 A），只是没汇总。
7. MORI v1.2.3.post1 的两个语义：对已存在 key 的 put 是否刷新 LRU；`batch_exists` 是否刷新 LRU。决定 ① 的风险。

---

## 7. AUS 测试计划（用户执行）

### 7.1 通用约定

- 节点：AUS 同一节点同一作业。先 node_prime；第一轮当热身，不作头（见 G/010、H/010、I/010 的教训）。
- 命令模板（与 f05 相同）：

  ```bash
  cd /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
  EX="p_fp4_passthrough mxfp4_quant_rt p_fp8_combine fp8_combine_g d_fp8_dispatch p_moe_chunk2"
  ARM=arms/<arm>.sh CONC=<c> GATE=<0|1> UMBP_GB=800 SESSION_AFFINITY=off \
  PREFILL_GPUS=0,1 DECODE_GPUS=4,5 EXTRA_INSTR="$EX <新模块>" AUX_PRIO=1 PROFILE_AT=0 STEPLOG=1 \
  DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0 RUN=<name> bash scripts/run_aus.sh
  ```

- **服务器环境变量的坑**：`scripts/pipeline_aus.sh:105` 在 `UMBP_POOL=vmm` 时用 `export UMBP_ENV_EXTRA="UMBP_VMM_NUMA=..."` **覆盖**外部传入的 `UMBP_ENV_EXTRA`。要给服务器加环境变量，先把这一行改成追加：`${UMBP_ENV_EXTRA:+$UMBP_ENV_EXTRA }UMBP_VMM_NUMA=...`。
- **先在计算节点的容器里核实开关名**（登录节点上没有 MORI 源码和二进制）：

  ```bash
  P=$(python3 -c 'import mori,os;print(os.path.dirname(mori.__file__))')
  strings $P/umbp_standalone_server | grep -E 'UMBP_[A-Z_]*(WATERMARK|EVICT|COPY_DEBUG|HBM)' | sort -u
  ```

  客户端方法：`python3 -c "from mori.cpp import UMBPClient as C; print([m for m in dir(C) if 'exist' in m or 'touch' in m])"`。

### 7.2 新 instr 模块（要先写，env 门控，挂在 P 上）

**A. `umbp_xfer_timing`（`VPD_UMBP_TIMING=1`，只读计时）**

- 包装 `_MoriWorkerHandle._create_executor` 返回的执行器：`submit` 时打时间戳，把 fn 包一层，记录排队时间，按 `fn.__name__`（`_load_sync` / `_store_sync`）分类。
- 包装 `_load_sync`、`_store_sync`：记录服务时间。store 再细分 `event.synchronize`、put、flush（包装 `self.client` 的 `batch_put_ranges_from_ptr` / `flush`）。
- 包装 `_StandaloneSchedulerHandle.lookup`：记录耗时、key 数、None 的个数。
- 包装 `take_evicted_keys`：计数。
- 每 60 s 打一行 `[umbp_timing] pid .. load q p50/p99 svc p50/p99 | store q/svc | lookup p50/p99 timeouts | evicted keys`。

**B. `umbp_store_dedup`（`VPD_UMBP_STORE_DEDUP=1`）**

- 在 `_MoriWorkerHandle.__init__` 之后把 `self.client` 换成一个代理。
- 代理的 `batch_put_ranges_from_ptr(keys, sizes_obj, ptrs, sizes, offs)` 先调 `batch_exists(keys)`：
  - 存在的位置直接返回 True；
  - 不存在的那部分子列表交给原始 put，结果按原位置回填。
- `batch_exists` 抛异常时退回全量 put（不能把"不可用"当成"存在"）。
- 每 60 s 打印 `put / skipped / exists_ms`。
- 可选 `VPD_UMBP_LOAD_POOL=N`：`_submit_load` 改用独立的 N 线程 `_DaemonTransferPool`（`standalone.py:52`）。

**C. 可选 `p_sched_why`**：在 vLLM 核心调度器 `skip_request` 处按原因计数，每 60 s 打印一行。用来回答 §5.2 的未满步成因。

### 7.3 轮次

每格是一轮正式 3,600 s。

| 顺序 | 轮 | arm / 改动 | c | 目的 |
|---|---|---|---|---|
| 1 | T0a | k39 + A | 1152 | 头：确认计时模块无副作用（对 f05 吞吐 ±0.4%） |
| 2 | T0b | k39 + A | 1216 | 命中和加载随并发的变化 |
| 3 | T0c | k39 + A | 1280 | 同上；吞吐会低于 c1152，**看的是现算 / 外部占比 / 加载 W / 卡顿，不是 tok/s** |
| 4 | T1 | k39 + A + `UMBP_EXTRA_JSON='"num_workers":8'` | 1216 | 纯配置：load 排队 |
| 5 | T2 | k39 + A + B（去重） | 1216 | 去重 |
| 6 | T3 | T2 + `VPD_UMBP_LOAD_POOL=4` | 1216 | load 独立线程池 |
| 7 | T4 | T3 + 服务器低水位调高（变量名以 7.1 的 strings 结果为准；在 0.7 和 0.85 两点上比较） | 1216 | 卡顿时长与频率 |
| 8 | T5 | 最好的 T1–T4 + `VPD_UMBP_EARLY=1`、`P_ARGS_X+=(--max-num-inflight-kv-loads N)`，N ∈ {2, 4} | 1216、1280 | 加载与前一步重叠；看本地命中损失 |
| 9 | T6 | 最好的组合 | 1152、1216 | 正式确认；尾部再跑一次 T0a 夹心 |
| — | 不跑 | lazy_offload、write-back、selective | — | §1、§3 |

- 新 arm 的写法照抄 `arms/c29-umbpearly-np.sh` / `c31-lazy-np.sh`：先 source k39，再追加 `P_ENV_X+=(VPD_...=1)`、`UMBP_EXTRA_JSON=...`。新模块名写进 EXTRA_INSTR。
- 若可选的 crusoe 也有节点：A/B 只认同节点对照（crusoe LOG 12-02 的规则）。

### 7.4 每轮收集

1. **逐来源 token**（P 端口 31300）：`vllm:prompt_tokens_by_source{local_cache_hit, external_kv_transfer, local_compute}`、`vllm:prompt_tokens`、`vllm:request_success`。
   - 整窗：附录 A 的脚本 1；
   - 逐分钟：附录 A 的脚本 2，从 `server_metrics_export.json` 的 1 s 时间切片聚合。
2. **UMBP**：`vllm:umbp_transfer_{completed,bytes,failed}{load,store}`；`prefill.log` 中的 `batch_exists got no reply`（时刻、间隔）、`UMBP lazy`、`[umbp_timing]`、`[umbp_store_dedup]` 行；`umbp.log` 中的服务器调试汇总（若开）。
3. **调度 / 加载**：`num_requests_kv_fetch_by_stage{in_progress, completed_waiting, waiting_to_start}`、`num_requests_waiting_by_reason{capacity, deferred}` 的均值和 W；`[p_spf] stats` 的 `la_wait / la_expired`。
4. **P 步**：steplog-p 稳态窗口的满步节奏、实际 tok/s 对满步能力（附录 A 脚本 3）、未满步按原因分（脚本 4）。
5. **端到端**：tok/s/GPU、TTFT p50/p90、交互 p50、D 在跑 / KV 使用率（D 在 c1216 起会封顶，要和 P 侧变化分开看）。

### 7.5 通过 / 失败判据

同节点噪声参考：吞吐 ±0.4%（f05 / f06）；现算 ±0.02 个百分点（f05 / f06、e02 / e03）。

| 项 | 通过 | 失败 / 回退 |
|---|---|---|
| 现算占比（整窗） | ≤ 头 + 0.05 个百分点 | > 头 + 0.15 个百分点 |
| 现算占比（池开始驱逐之后，逐分钟） | 没有上升趋势（后半窗均值 − 前半窗均值 ≤ 0.1 个百分点） | 有持续上升：去重导致池中热前缀老化 → 撤掉 B，或改用"去重 + touch" |
| store 对象 RPC（去重轮） | ≤ 头的 15% | — |
| load 服务时间 p99 / 加载 in_progress W | 下降 ≥10% | 上升 |
| 查询超时次数 / 时长 | 不增加 | 增加 |
| P 满步节奏 | 不变（±1%）。若下降，说明服务器原先对重复 put 也做了拷贝 | 上升 >1% |
| P 稳态利用率 | ≥ 头 | 下降 >0.5 个百分点 |
| 端到端 tok/s | ≥ 头 − 0.3%，并且 TTFT p50 或加载 W 有改善 → 采纳 | < 头 − 0.5% → 不采纳 |
| T5 提前加载 | 本地命中下降 ≤1 个百分点，且 completed_waiting 增加、未满步减少 | 本地命中下降 >2 个百分点（c29 模式） |
| T0b / T0c 的命中曲线 | 现算占比相对 c1152 增量 ≤0.3 个百分点，说明主机层撑得住 | 增量 >0.5 个百分点 → 回头查主机驱逐计数和卡顿，考虑加大池或水位 |

---

## 附录 A：数据提取（只读，可在登录节点上跑）

**脚本 1：整窗逐来源 / UMBP / 加载等待**

- 读 `L/<run>/agentx-*/result/conc_*/aiperf_artifacts/server_metrics_export.csv`。
- 文件里有三段，各有自己的表头：gauge、counter（表头含 `total,rate`）、histogram。逐行按 `Endpoint` 开头切换表头即可。
- 取 `:31300` 的行：
  - counter：`prompt_tokens_by_source` 按 `source`，`umbp_transfer_completed` 按 `operation`；
  - gauge 的 `avg`：`num_requests_kv_fetch_by_stage` 按 `stage`，`num_requests_waiting_by_reason` 按 `reason`。
- W = gauge 均值之和 ÷ `request_success` 速率之和。
- 本文 §4.1 的表就是这样得到的。

**脚本 2：逐分钟逐来源**

- 在 `server_metrics_export.json` 里找到 `"vllm:prompt_tokens_by_source"` 的起始行（f05 是第 6,498,062 行），截到下一个 `    "vllm:` 为止，约 26 万行。
- 逐行状态机读 `endpoint_url` / `"source"` / `"start_ns"` / `"total"`，按 `start_ns // 60e9` 聚合。
- **不要整体 `json.load` 这个 765 MB 的文件。**

**脚本 3：steplog 稳态利用率**

- `steps-r*.csv` 中的 `S` 行。
- 窗口内实际 tok/s = Σ toks ÷ Σ dt_ms；满步能力 = 32,768 × 满步数 ÷ Σ 满步 dt_ms。

**脚本 4：未满步按原因分**

- 把 `S` 行的墙钟秒，对齐到 gauge 时间切片（`num_requests_kv_fetch_by_stage`、`num_requests_waiting_by_reason` 的 `"avg"`）。
- 按"capacity > 0 / 只有在途 load / 加载完等待 / 空闲"分类，按 32,768 − toks 加权。

本次分析的临时脚本放在登录节点的 /tmp/uwp/，没有写入仓库。

## 附录 B：主要出处

- UMBP lazy：
  - `U/scheduler.py:285-287`（开关）、`:414-454`（窗口估算，`:443` 跳过不可前缀缓存的 group）；
  - `:777`、`:806`（lazy 下跳过写穿）、`:892-951`（扫描触发与 pin）、`:953-1114`（扫描、同步查询）；
  - `:1204-1237`（退避）、`:1584-1597`（请求结束登记前缀链）、`:1768-1806`（完成后放回驱逐端）。
- 写穿：`U/scheduler.py:757-862`、`:1381-1480`、`:1482-1543`；`U/worker.py:192-199`、`:340-361`；`U/runtime/embedded.py:336`、`:524-535`、`:597-670`。
- 查询 / 超时：`U/runtime/standalone.py:210-266`、`:141-170`、`:541-545`；`U/scheduler.py:280`、`:515-537`。
- 核心调度：`V/v1/core/sched/scheduler.py:1060-1100`（加载只在有空槽时开始，除非设了 `max_num_inflight_kv_loads`）、`:1179-1191`、`:1247-1265`、`:3602-3629`（replay）；`V/config/scheduler.py:77-99`。
- SimpleCPUOffload lazy：`V/v1/simple_kv_offload/manager.py:341-362`、`:642-670`。
- SGLang HiCache：`S/mem_cache/unified_radix_cache.py:706-712`、`:1440-1470`；`S/mem_cache/unified_cache/unified_tree_core.py:1284-1302`、`:2090-2125`。
- 服务器启动环境：`kit/examples/vllm_1p1d_dsv41_flash/common.sh:91-106`；`w/scripts/pipeline_aus.sh:105`。
- MORI v1.2.3.post1 源码不在 `/perf_apps/liyingli/bench_agentx` 下（只有 `w/instr/mori-v1.2.3.post1-umbp-pinned-dram.patch`）。服务器行为沿用 `host-kv-tier-vs-hicache.zh-CN.md` 中基于 MORI main 的推断。
- 日志：
  - `L/{a07,a08,b03,b04,e02,e06b,f02,f03,f04,f05,f06}*`；
  - crusoe `repo/llying/vllm-1p1d-dsv41-crusoe-20261202/raw/cr-A-0{10,30,40}*`；
  - `repo/llying/vllm-1p1d-dsv41-aus-20261129/LOG.zh-CN.md` 第 384–404 行、第 920–1005 行；
  - `LOG-AUS-1202.zh-CN.md` 第 40–75 行。
