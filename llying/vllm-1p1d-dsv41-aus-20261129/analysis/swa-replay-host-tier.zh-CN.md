# DSV4.1 SWA bounded replay：用 UMBP 主机层存 SWA 窗口、免掉 P 侧重算的可行性（2026-12-06）

只读分析（登录节点，没有跑 GPU）。源码 `V` = `/perf_apps/liyingli/bench_agentx/vllm-src-9c1d45c2`（nightly 9c1d45c2）。
部署参数取自 `kit/examples/vllm_1p1d_dsv41_flash/engine/leg.sh` 和 arm 链 `w/arms/k39-k38-k27p.sh`。
运行时证据取自 `w/logs/f12-u05-c1280/prefill.log`（k39 系列，AUS MI355X）。

## 0. 结论

| 问题 | 结论 |
|---|---|
| 一键 A/B `--swa-bounded-replay false` | **No-go，不写 arm。** 这个开关同时关掉了"解码侧 replay 层"：现在第 21–39 层在 eager prefill 里只算每个请求最后 128 行。关掉后，这 19 层要对全部 token 计算。P 满步估计从约 450 ms 涨到约 850 ms，**P 产能约 −45%**，而能省下的 replay 只有约 2.5%。另外，P/D 两条腿必须一起翻这个开关，否则 Mooncake 的 N−1 截断会对不上（§2.3）。 |
| `prefix-cache-retention-interval` | 开着 bounded replay 时**没有作用**：它只稀疏化可前缀缓存的 SWA / Mamba group，而 bounded replay 下 SWA group 不可缓存（§2.4）。 |
| 主机层方案（方案 B：UMBP 存 / 取每个请求在 128 对齐边界处的 SWA 窗口） | **Go，但有前提。** 核心调度器已经有"加载带窗口就不 replay"的完整通路（Mooncake P→D 就在用），UMBP worker 的布局也已经覆盖 SWA group。所以主要改动在 UMBP 调度侧：约 300–450 行实现，外加约 300 行测试。D 侧不受影响。前提是 §5 的第 0 步测出外部命中请求占比 `f_ext ≥ 0.3`。 |
| 预期收益 | replay 约占 **P GPU 时间的 2.2–2.9%**（不是之前估的"减半到 1.2–1.6%"，见 §1.3）。方案 B 只覆盖命中终点落在外部（UMBP）段的请求：**P 产能 +0.8…+1.5%**（f_ext 取 0.35–0.5）。本地命中的那部分要靠方案 C（GPU 侧保留窗口），再多 +1.2…+2.0%，改核心，风险更高。 |
| 数值 | 方案 B 还原的是上一轮算出的原始窗口 KV，而现在的 replay 本身是近似：replay 行在 `replay_start` 以下看不到窗口 KV（`V/v1/attention/backends/mla/sparse_swa.py:386-388`）。所以 B 比现状**更接近无缓存参考**，数值风险低，但输出会有可见差异，必须 GATE=1。 |

## 1. 问题 1：命中后 replay 到底重算什么

### 1.1 触发和长度

- 开关：`V/config/cache.py:381-386`，`swa_bounded_replay=True`（默认），对应 CLI `--swa-bounded-replay`（`V/engine/arg_utils.py:1437`）。
- 它进入每层的 SWA cache：`V/models/deepseek_v41/attention.py:627-666`。
  - ROCm 上只在 CDNA 3/4 打开（`:639-648`）。MI355X 是 CDNA4，所以是开着的。
  - 日志确认：`Decoder SWA bounded replay: in eager prefill steps, layer 20 writes its KV for every token, and the rest of it and layers 21-39 run on each request's last 128 tokens only.`
- 打开后，SWA group 用 `SlidingWindowManager(bounded_replay=True)`：
  - `prefix_cacheable()` 返回 False；
  - `prefix_replay_tokens()` 返回 `sliding_window` = **128**（`V/v1/core/single_type_kv_cache_manager.py:1113-1131`）。
- 调度器把所有声明了 replay 窗口的 group 收集起来，要求窗口一致（`V/v1/core/sched/scheduler.py:318-333`）。
- 命中处理：
  - 外部命中向下取整到 scheduler 块（128）（`:1179-1191`）。本地命中本来就按 128 块对齐（`kv lcm block sizes 128`）。所以命中终点 H 总是 128 的倍数。
  - 命中 ≤ 128 token 时整段丢弃、全部现算（`:1250-1266`）。
  - 否则 `_mark_prefix_replay`：`replay_start = H − 128`，回退 128 个 token（`:3611-3629`、`:1340-1347`；异步加载完成后走 `:3667-3679`）。
- **结论：每个命中 > 128 的请求恰好重算 128 个 token**，即 `[H−128, H)`。不会是"对齐后最多 255"：H 和 H−128 都是 128 对齐的，窗口正好落在 4 个 32-token 的 SWA 块里（SWA 块大小 32：`attention.py:657`；日志 `kv cache group sizes (32, 32, 32, 32, 128, 8)`）。
- 实测 120–160 token/请求，比 128 多出的部分来自别的重算源（例如整段命中时最后 1 个 token 的重算、加载失败按 `recompute` 策略重算等）。可回收的上限是 128 × 命中请求数。
  - 交叉验证：P 现算约 64k tok/s/rank ÷ 4,857 token/请求 ≈ 13.2 请求/s/rank；× 128 ≈ 1.69k tok/s/rank。umbp-write-policy §4.3 的实测差值是 1.6–2.1k，吻合。

### 1.2 重算经过哪些层

- `[H−128, H)` 这些行作为普通 query 行加进本步（`num_new_tokens = N − (H − 128)`）。
- 它们**完整经过第 0–19 层**（attention + MoE + mHC + Engram），再经过第 20 层的 `write_kv`。
- 同时，它们不重写已缓存的压缩 KV / indexer KV：prefix-cacheable group 的 slot 会被 pad 掉（`V/models/deepseek_v41/nvidia/model_state.py:220-227`）。
- 第 20 层的其余部分和第 21–39 层只跑"replay batch"，即每个 prefill 的最后 `window` 行：
  - `V/models/deepseek_v41/decoder_replay_layers.py:1-14`；
  - `kv_floor = seq_len − window`（`model_state.py:571-590`）；
  - AMD 路径同样如此（`V/models/deepseek_v41/amd/model.py:713-751`）。
  - 新 token 数 > 128 时，replay 行不在最后 128 行里，所以**不经过第 21–39 层**。新 token < 128 时，部分 replay 行会落进最后 128 行。
- P 是 eager 模式（arm 链 `c11-cap.sh`：P `cudagraph_mode: NONE`），所以 replay batch 每步都生效。

### 1.3 每个 replay token 的成本，以及 2.4–3.1% 的修正

- k39 满步（32,768 token/rank，约 450 ms）：第 0–19 层 421 ms，第 20–39 层 29 ms。
  - 第 0–19 层：421 / 32,768 ≈ **12.9 µs/token**。
  - 第 20–39 层只算窗口行：每步约 6–7 个请求 × 128 行，约 34 µs/行。
- **普通 prefill token 也只经过第 0–19 层**，只有每个请求的最后 128 行额外走第 20–39 层。所以一个 replay token 的成本约等于一个普通 token 的成本（约 12.9 µs），不是"一半"。
- 按请求算：
  - 普通部分：(4,857 + 128) × 12.9 µs + 128 × 34 µs ≈ 68.6 ms；
  - replay：128 × 12.9 µs ≈ 1.65 ms，约 **2.4%**；
  - 按实测 token 份额 2.4–3.1% 折算，约 **2.2–2.9% 的 P GPU 时间**。
  - 第 0–19 层里 sparse MLA / indexer 的成本随上下文增长，而 replay 行和新行的上下文相当，所以这个比例基本不变。
- umbp-write-policy §4.3 里"replay 行只走一部分层，份额约减半为 1.2–1.6%"这句应该更正：**正确的数是约 2.2–2.9%**。

## 2. 问题 2：为什么把 SWA KV 排除在前缀缓存之外，现有替代方案

### 2.1 根本原因：bounded replay 是"解码侧 replay 层"的前提

- `amd/model.py:719-722`（以及 `nvidia/model.py:1071-1077`）只在 `swa_bounded_replay` 打开时才建 `DecoderReplayLayers`。
- 第 21–39 层不是 KV source（`kv_source_layer_ids [2, 8, 14, 20]`），只拥有 SWA KV，读的是第 20 层发布的压缩 KV。
- 只要以后不需要它们在任意位置的 SWA KV，就可以只算最后 128 行。前缀缓存 SWA 恰恰要求任意已缓存块的 SWA KV 都是真的。所以"不缓存 SWA、命中时重建"换来的是 **第 21–39 层不用对全部 token 计算**。这省下的大约是 P 的一半算力，replay 的代价只是 2–3%。
- 显存：
  - KV dtype 是 `fp8_e4m3` 普通行（`leg.sh:74`；`attention.py:264-266`），SWA 每层每 token = 512 B（head_dim 512 × 1 B）；
  - 40 层合计 **20 KiB/token**；
  - P 的前缀状态是 90.62 GiB / 33,371,114 token ≈ **2.9 KB/token**（f12 日志）。
  - 稠密缓存 SWA 会让每个缓存 token 的成本约 ×8。
- 跨块边界的正确性：
  - 窗口跨块本身不是问题（SWA 管理器按块保留 `window−1+extra` 个 token）；
  - 压缩 KV 也没有耦合：ratio-2 压缩器只在 chunk 首行位置为奇数时才需要前一行状态（`V/models/deepseek_v41/compressor.py:224-233`），而 H 是 128 对齐的；
  - Engram 的 n-gram 哈希是无状态的，由 runner 提供回看 token（`V/models/deepseek_v41/common/engram.py:375-379`）。

### 2.2 每请求的"尾窗口"有多大

| 项 | 数值 |
|---|---|
| 每层每 token（fp8_e4m3，SWA 块 32） | 512 B；一个 SWA 块 = 32 × 512 = 16 KiB/层 |
| 窗口 128 token × 40 层 | **2.62 MB（2.5 MiB）** |
| 按 Mooncake 的保守口径（每 SWA group `cdiv(128,32)+1 = 5` 块，`mooncake_connector.py:1076-1086`） | 3.28 MB |
| 相当于前缀状态的 token 数 | 约 900 token（2.62 MB ÷ 2.9 KB） |
| 相对平均每轮新增前缀数据（4,857 × 2.9 KB ≈ 14.2 MB） | **+18–23%** 的新写入字节 |
| 相对平均 prompt 的前缀状态（123k × 2.9 KB ≈ 357 MB） | +0.7–0.9% |

注：如果 DSpark drafter 也有 SWA cache，再加约 7%（43 / 40）。

### 2.3 `--swa-bounded-replay false`

- **算力**：第 21–39 层要对全部 token 计算。按第 2–19 层的平均约 21 ms/层（32k）估，多出约 19 × 21 ≈ 400 ms/满步，P 满步 450 → 约 850 ms，**P 产能约 −45%**。这也是 k39-step-breakdown §6 写"满 token 计算集中在第 0–20 层"的原因。
- **显存**：SWA group 变成可前缀缓存。
  - 不设 retention interval 时，SWA 块会稠密地留在 free queue 里，按 LRU 驱逐，每缓存 token 多占约 20 KiB，GPU 前缀驻留时间会明显缩短；
  - 设 `--prefix-cache-retention-interval 0` 时，只保留可达边界的尾窗口，每请求约 3 MB，可以忽略。
  - 但算力损失已经决定了结论。
- **连接器兼容性**：
  - UMBP：SWA group 进入 `prefix_cacheable_group_ids`，走它已有的 SWA 可达掩码存储（`U/scheduler.py:1550-1577`）和 lookup coordinator（`:293-346`）。代码上是支持的，但没有在本部署验证过。
  - Mooncake：`_bounded_replay` 决定 P 是否把最后一个 token 截掉（`mooncake_connector.py:1055-1057`、`:1105-1114`、`:1150-1157`），D 也按它决定是否只收 N−1 个 token。**P_ARGS_X 和 D_ARGS_X 必须同时改**，否则 P 算 N 个、D 收 N−1 个，对不上。
  - DSpark：`_decoder_replay_supported` 的 drafter 窗口检查只和 replay 层有关。
  - FULL graph：P 是 eager，不涉及；D 的 FULL 图本来就整批跑。
- **结论**：一键 A/B 不值得占节点（预期 −40% 量级）。**不写 `a05-k39-noreplay.sh`。**

### 2.4 `prefix-cache-retention-interval`

- 它只稀疏化可前缀缓存的 SWA / Mamba checkpoint（`V/v1/core/kv_cache_coordinator.py:30-58`；`offloading/state.py:174`、`:285`）。
- bounded replay 下 SWA group 不可缓存，设了也通过校验，但**没有作用**。
- 只有在 §2.3 的 false 模式下才有意义。

## 3. 问题 3：主机层方案（方案 B）

### 3.1 已经存在的通路（这是可行的关键）

- 调度器在两处问连接器"这次加载是否带了所有 replay group"：
  - 同步命中：`scheduler.py:1179-1191`、`:1247-1249`；
  - 异步完成：`:3667-3679`。
  - 判定函数 `_load_restores_replay_window`（`:3602-3609`）：`prefix_replay_group_ids ⊆ connector.get_loaded_kv_cache_group_ids(request)`。
- 带了窗口时：
  - 不做 128 对齐截断；
  - 不回退 replay；
  - `replay_start = 0`（`:3622-3626`）；
  - `skip_zeroing_group_ids` 也按这个 group 集合跳过清零（`:1501-1505`）。
- 加载失败时自动回到 replay（`:3673-3676`）。
- Mooncake 在 D 上就是这么用的：`get_loaded_kv_cache_group_ids` 返回全部 `transfer_group_ids`（`mooncake_connector.py:869-870`）。MultiConnector 按请求转发给实际负责加载的那个连接器（`multi_connector.py:501-503`）。
- UMBP 现在用的是基类默认实现，只返回 prefix-cacheable group（`base.py:549-557`），所以 UMBP 外部命中总会 replay。
- UMBP worker 侧的 KV 布局覆盖所有 `enable_kv_transfer` 的 group，包括 SWA（`umbp/data.py:440-447`），和 Mooncake 用的是同一批张量。所以 **worker 侧传 SWA 块不需要改**，改动集中在 UMBP 调度侧。

### 3.2 正确性约束：只还原第 0–20 层就够，但要求新 token > 128

- 上一轮 P 请求在算到边界 H 时，第 0–19 层和第 20 层的 SWA KV 对每一行都写过，所以 `[H−128, H)` 是真值。
- 第 21–39 层只算了上一轮最后 128 行 `[N_prev−129, N_prev−1)`。除非 `H = N_prev − 1`，否则这些层在 `[H−128, H)` 的 SWA slot 是垃圾。
- 新请求跳过 replay、从 H 开始时，如果新 token 数 `N − 1 − H > 128`，replay 层的 `kv_floor = seq − 128 > H`（`model_state.py:571-590`），第 21–39 层不会读 H 以下的窗口，垃圾不会被用到。
- **规则**：只在 `num_tokens − H > window`（> 128）时声明"带窗口"，否则照旧 replay。AgentX 平均每轮新 token 4,857，绝大多数请求满足这个条件。
- D 侧不受影响：Mooncake 发的是 P 本步最后 5 个 SWA 块（`get_sw_clipped_blocks`），由本步新算的最后 128 行写成，与命中是怎么得到的无关。
- 压缩器和 Engram 不需要额外状态（§2.1）。

### 3.3 设计

- **哪些边界存**：用 `replay_boundaries(num_prompt_tokens, 128, use_eagle, lookahead)`（`kv_cache_coordinator.py:62-90`，UMBP 已经 import），向下取整到 128 得到 H_b。下一轮的命中终点就是上一轮 P prompt（截掉最后一个 token 后）最后一个完整 128 块的边界。
- **对象和 key**：每个 SWA group 存 `cdiv(128,32)+1 = 5` 个块，覆盖 `[H_b−160, H_b)`，同时覆盖 `extra_retained_tokens`。key = `codec.key(128 块 hash@H_b, group_id)` 加上窗口内块序号。每请求约 4 group × 5 块 = 20 个对象，约 3.3 MB。
- **存的时机**：请求算完 prompt 的那一步（或 `request_finished`），沿用现有的"store 在途期间 pin 源块"机制（umbp-write-policy §4.3：`:918-951`）。SWA 块在请求释放前都还在 `req_to_blocks` 里。
- **lookup**：
  - 先按现在的逻辑得到外部命中终点 H_ext；
  - 再对 H_ext 处的 20 个窗口 key 做一次 `batch_exists`，要多一次 RPC，约 0.1 ms，在调度线程上；
  - 全部存在且 `num_tokens − H_ext > 128` 时，把请求标记为 `window_planned`。
- **`get_loaded_kv_cache_group_ids(request)`**：标记了 `window_planned` 的请求返回 prefix-cacheable group 加上 SWA group，否则维持原样。
- **加载**：
  - 在 `update_state_after_alloc` 里，SWA group 的块表里位于窗口内的块是 `[H/32−4, H/32)`，再加 extra。SWA 管理器已经为这些位置分配了真实块，下面的位置是 null 块。
  - 把它们加进加载计划。worker 侧沿用现有的按 group 读写。
  - 任一对象失败就按请求级失败上报（UMBP 多 group 时已经是请求级：`connector.py:183`）→ 核心回到 replay。
- **怎么交付**：和 `umbp_early_load.py`、`umbp_store_dedup.py` 一样，做成 env 门控的 instr 模块 `instr/umbp_swa_window.py`（monkeypatch UMBP 调度器），镜像不动。

### 3.4 改动量估计

| 位置 | 内容 | 行数 |
|---|---|---|
| UMBP 调度：窗口 group 集合、边界计算、store 计划 | `prefix_replay_tokens > 0` 的 group；`replay_boundaries` → H_b → 5 块 → 计划 | 100–150 |
| UMBP 调度：两段 lookup 和 `window_planned` | `batch_exists`、新 token > 128 判定、清理 | 60–90 |
| UMBP 调度：加载计划加 SWA 块、`get_loaded_kv_cache_group_ids` 覆写 | 块下标映射、失败上报 | 60–100 |
| codec / key | 窗口对象 key（hash@H_b, group, 块序号） | 20–40 |
| 计数器 / 日志 | window_loaded 与 replay 的请求数和 token 数、窗口 store/load 字节 | 30–50 |
| **合计** | | **约 300–450 行**，另加测试约 300 行。开发 3–5 天，节点验证 1–2 天 |

### 3.5 风险

| 风险 | 说明 | 缓解 |
|---|---|---|
| 第 21–39 层的垃圾窗口被读到 | 新 token ≤ 128 时会读到 | 严格的 > 128 判定，加单测 T3 |
| 块下标或 extra_retained 映射错误 | 窗口少一块，或者写到 null 块 | 存 / 取都按 5 块；单测 T4；数值测试 T6 |
| 池容量 | 每轮新增写入 +18–23%，旧轮窗口只对重发或分支有用 | c1152 时池不是瓶颈（umbp-write-policy §0.3）。c1280+ 看驱逐后的现算占比；需要时只保留最新一轮的窗口 |
| lookup 多一次 RPC | 调度线程延迟；池卡顿期间按未命中处理 | 只对外部命中请求做；失败按"不带窗口"处理，正确性不受影响 |
| 数值变化 | 还原的 KV 比 replay 更精确，但输出会变 | GATE=1：gsm8k ≥ 0.95，needle 通过 |
| 只覆盖外部命中 | 本地命中照旧 replay | 第 0 步先测 f_ext；方案 C 补本地 |

## 4. 问题 4：最简单的实验

- `--swa-bounded-replay false` **不是一个可以直接跑的 1-flag A/B**：
  - P 产能约 −45%（§2.3）；
  - 必须两条腿一起改；
  - 预期结果是大幅退步，不提供决策信息。
- 如果仍想做一次"上界验证"，期望看到的现象是：
  - steplog-p 每步耗时约 ×1.9，P 调度 token 只少约 2.5%；
  - 日志里没有 "Decoder SWA bounded replay"；
  - `GPU KV cache size` 基本不变，但 SWA 块进入前缀缓存后前缀驻留会缩短。
  - 不建议占节点。
- **真正的"最简单的第一步"是只读测量**（§5 第 0 步）：
  - 用 instr 包装 `Scheduler._mark_prefix_replay`（`scheduler.py:3611`），统计每个调用的 `window_loaded`、回退 token 数，以及当时请求的外部命中 token 数是否 > 0（`prefill_stats.num_external_cached_tokens`）。
  - 这样直接得到 f_ext 和精确的 replay 份额，决定 B 值不值得做。

## 5. 问题 5：排序和 A/B 计划

### 5.1 选项排序（收益 / 工作量）

| # | 选项 | 收益（P 产能） | 工作量 | 风险 | 结论 |
|---|---|---|---|---|---|
| 0 | 测量 replay：instr `p_replay_count` 统计 f_ext、命中 ≤128 被丢弃的请求、replay token/s | 0（决策用） | 约 0.5 天，约 40 行 | 无 | **先做** |
| B | UMBP 主机层窗口（外部命中免 replay） | +0.8…+1.5%（f_ext 0.35–0.5）；= 2.2–2.9% × f_ext | 3–5 天，约 300–450 行加测试 | 中 | **f_ext ≥ 0.3 时做** |
| C | GPU 侧保留尾窗口（本地命中免 replay）：bounded-replay SWA group 只在可达边界缓存 5 个块；coordinator 先按 prefix-cacheable group 求 H，再探测窗口，探测不到就 replay，不缩短 H；同样有 > 128 判定 | 再 +1.2…+2.0%（覆盖 1 − f_ext）；B+C 合计接近 2.2–2.9% | 5–8 天，核心 KV 管理器 / coordinator 约 200–350 行加测试 | 中高：hit 计算、free queue 驱逐顺序、准入预留、KV 事件不能把 SWA 块报给 router | B 验证后再做；窗口对象的概念可以和 B 共用 |
| B2 | 本地命中也从主机取窗口（把最后一块改成外部加载） | 理论同 C | 核心约 20 行 | 高：原本同步的请求变成异步加载，TTFT +1 步，占 inflight 槽（c29 提前加载 −3.8% 是前车之鉴） | 不推荐 |
| ✗ | `--swa-bounded-replay false` | 约 −45% | 1 flag（两条腿都要改） | — | No-go |
| ✗ | `prefix-cache-retention-interval` | 0 | — | — | 在 bounded replay 下没有作用 |

### 5.2 单元测试计划（方案 B，CPU 上可跑的部分在镜像内用 Slurm 跑，不在登录节点跑）

- **T1 边界和 key**：
  - 输入 `num_prompt_tokens` ∈ {128k, 128k+1, 128k−1, 129, 130}，在 use_eagle 开 / 关、lookahead 为 0 / 1 时检查 H_b；
  - 检查 H_b < 256 时不存（命中 ≤ 128 本来就会被丢弃，`scheduler.py:1256`）；
  - 检查 key 与 rank topology、TP 去重一致。
- **T2 lookup 判定**：
  - 窗口齐全且新 token 为 129 → 返回带 SWA 的 group 集合；
  - 新 token 为 128 或 1 → 不带；
  - 窗口缺任一对象 → 不带；
  - 池不可用 → 不带。
- **T3 核心集成**：用 mock 连接器跑真实 `Scheduler`（参照上游 tests/v1/core 的 replay 用例写法）：
  - 带窗口：`replay_start == 0`，调度 token = N − H；
  - 不带窗口：回退 128；
  - 异步加载失败：回到 replay（`:3673-3676`）；
  - 断言 `skip_zeroing_group_ids` 里包含 SWA group。
- **T4 块映射**：
  - SWA 块表（null 头 + 5 个真实块）映射到加载计划，下标是 `[H/32−5, H/32)`；
  - null 块不进计划；
  - extra_retained_tokens > 0 时块数正确。
- **T5 store 时机**：
  - 只在 prompt 算完那一步生成窗口计划；
  - 源块在 store 完成前被 pin；
  - 请求中途 abort 时不泄漏 pin。
- **T6 数值（节点上，小规模，单 P 实例）**：P1 为随机 16k token，P2 = P1 + 1k 新 token。三种情况：
  - (a) 关前缀缓存，作为参考；
  - (b) 现状 replay；
  - (c) 窗口还原。
  - 比较 P2 最后 128 行的第 0–20 层 SWA KV、最终 logits，以及 Mooncake 发给 D 的 5 个 SWA 块。
  - 判据：(c) 的 `[H−128, H)` 窗口与 (a) 逐字节相同；logits 的 KL(c‖a) ≤ KL(b‖a)；D 侧接收的块内容 (c) 与 (a) 一致。

### 5.3 节点 A/B 计划（arm 都 source `k39-k38-k27p.sh`，CONC=1152，同节点）

1. **测量轮 M0**：arm `a05-k39-replaycount.sh`（本次没有写；写法是 `EXTRA_INSTR+=" p_replay_count"`、`P_ENV_X+=(VPD_P_REPLAY_COUNT=1)`），GATE=0。
   - 产出：每分钟的 replay 请求数和 token 数，按外部命中 / 纯本地拆分，得到 f_ext。
   - 判据：f_ext ≥ 0.3，且 replay ≈ 128 × 命中请求数（偏差 > 10% 时先查清楚多出来的重算从哪来）。
2. **实现轮 B1**：arm `a06-k39-umbpswa.sh`：`EXTRA_INSTR+=" umbp_swa_window"`、`P_ENV_X+=(VPD_UMBP_SWA_WINDOW=1)`，**GATE=1**（数值有变化）。
   - 顺序：基线 → B1 → 基线 → B1（交替，各 2 次）；如果节点时间紧，至少各 1 次，并且同一节点背靠背。
3. **通过 / 失败判据**：
   - **吞吐**：B1 均值 − 基线均值 > +0.4%（同节点噪声）。目标是 +0.8…+1.5%。小于噪声就看 P 侧指标是否达到预期再决定。
   - **P 侧（噪声小，主判据）**：steplog-p 的调度 token − `local_compute` 的差值下降 ≈ 128 × f_ext × 请求率；instr 计数器显示 window_loaded / 外部命中请求 ≥ 90%。
   - **正确性**：gsm8k ≥ 0.95；needle 全部通过；kv-aware 两轮检查通过；UMBP `transfer_failed` = 0；无引擎错误。
   - **副作用**：TTFT p50 / p90 不比基线差 2% 以上；P 满步 dt 不变（±1%）；UMBP 写入字节增幅 ≈ +18–23%（与 §2.2 的估算一致），池驱逐后的现算占比没有上升趋势（`umbp-avail.txt`、逐分钟切片）。
   - **失败信号**：gsm8k < 0.95 或 needle 失败 → 回退，并用 T6 定位；window_loaded 比例 < 50% → 查 key 或边界；`transfer_failed` > 0 → 查块映射。
4. **B 通过之后**再立项方案 C，用同样的 M0 计数器验证本地命中部分。

## 6. 文件

- 本文：`/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/analysis/swa-replay-host-tier.zh-CN.md`
- 没有写 `w/arms/a05-k39-noreplay.sh`：1-flag 方案判定为 No-go（§2.3）。
- 需要更正的旧结论：`analysis/umbp-write-policy.zh-CN.md` §4.3 "replay 计算份额约减半（1.2–1.6%）"应为约 2.2–2.9% 的 P GPU 时间；§0.4 "↗" 一行的 "−1.5…−2.5%" 是 B+C 的合计量级，单独 B 约为 0.8–1.5%。

## 7. A/B 结果复盘（12-06，AUS n10-29，c1152，三明治：g01 a05 → g02 a06 → g03 a05）

结果：吞吐 812,870 → **799,930** → 818,490，B 比基线均值 −1.9%，TTFT p90 +32%。机制本身生效了：

- 窗口查到 36,964 / 41,712，迟到 1,733，加载 36,703 个请求，store 1.71M 个窗口对象，`unmarked_null`、`*_err` 均为 0；
- replay 份额 2.21% → 1.27%。

但 P 每个请求算得更多，抵消了收益。

### 7.1 多出来的 token 在哪

用 Prometheus 计数器（P 两个 rank 合计，按来源，与 p_replay_count 无关）：

| | g01 | g02（B） | g03 |
|---|---|---|---|
| 每请求 prompt | 124.0k | 124.1k | 124.1k |
| 本地 GPU 命中 | 62.2% | **60.8%** | 62.0% |
| 外部（UMBP）命中 | 33.9% | 35.1% | 34.1% |
| 现算（`local_compute`，不含 replay） | 3.91% | **4.12%** | 3.91% |
| 每请求现算 token | 4,854 | **5,109（+5.3%）** | 4,853 |
| 外部查询命中率 | 89.7% | 89.6% | 89.8% |

- 现算 token 正好等于"外部查询未命中"的 token，三轮都满足。
- B 每请求多现算约 255 token，而 replay 每请求只省下约 45–50 token。净增约 +3%，与协调方统计的 P token/请求 +3.2% 一致。
- p_replay_count 在稳态（50–100 min，每桶 10 分钟）的拆分：
  - 多出来的 token 几乎全在**零命中准入**（local = 0 且 ext = 0）上。
  - 零命中准入的个数相同（每 10 分钟约 1.5–2.1k）。
  - 但每个零命中准入的 token 数：基线约 14.1–14.2k，B 约 16.3k，**+15%**，B 的每个 10 分钟桶都更高。
  - 有命中的请求，命中后的新 token 只多约 1%。
- 也就是说，B 中有更多"本该有命中、却整段重算长 prompt"的请求，而不是命中变短。

### 7.2 根因（按证据强度排序）

1. **窗口对象挤占主机池，池驱逐提前、变多。**
   - 窗口对象每轮都是新的唯一数据，不会像前缀对象那样被重复 put（重复 put 会刷新 LRU）。
   - 按 store GB 差值估算约 0.1–0.3 TB；相对每轮唯一新写入（store 中 93.6% 是重复 put），约 **+16–40%**。
   - `umbp_xfer_timing` 的 `evict_seen`：B 186k，基线 142k / 145k，**+30%**。
   - 池开始驱逐的时间：B 在 50 min 档就出现驱逐（34.8k），两个基线在 60 min 档才开始，**早了约 10 分钟**。
   - 被驱逐的旧会话前缀到下一轮时查不到，整段重算，对应 7.1 中零命中准入变长。
2. **查询通道拥塞，"不可用"变多。**
   - 每个外部命中多一次窗口查询，总查询数 +23%（234.6k 对 190k）。
   - standalone 句柄把所有服务器调用串在一个线程上，超时后后续调用立即失败（`standalone.py:210-250`）。
   - 服务器"无应答"告警 13 次，基线 8 次；稳态"不可用"调用 237 次，基线 80 / 104 次（约 ×2.6）。
   - 主查询不可用会按未命中处理；若 GPU 也已驱逐，就整段重算。这与原因 1 叠加，服务器卡顿本身也可能来自更大的写入和驱逐量。
3. **反馈：P 变忙，本地命中下降。**
   - P 每步 token 30.4k，基线 29.5k / 28.7k；排队平均 5.8 s，基线 4.2 / 3.9 s。
   - 本地命中 −1.3 个百分点，基本都转成外部加载（+1.1 个百分点），又增加了 GPU 分配和加载量。这是结果，不是起因。

**排除：**

| 候选 | 排除依据 |
|---|---|
| (1) 命中终点或对齐变化 | 代码路径不变（外部命中本来就 128 对齐）；有命中请求的新 token 只多 1% |
| (3) 窗口加载失败或迟到导致整段重算 | 迟到和查不到只回退为 replay 128（T3-real 的 F 用例）；`dropped_le128` 三轮都是 13；`unmarked_null` = 0 |
| (4) 抢占 | 三轮 `num_preemptions` 都是 0 |
| (5) p_replay_count 口径 | Prometheus 计数器独立给出同样的 +5.3% |
| GPU 侧窗口块 pin | 每请求 16 块，只 pin store 的时长（q p50 约 0.5 s），约占 GPU 块池 0.25% |

### 7.3 结论和下一步

- **方案 B 原样 No-go。** 它能省的上限是 P token 的 2.0–2.6%，但它给主机池带来约 1/6 到 2/5 的额外唯一写入，还加重了单线程查询通道。在 c1152 池已接近满的情况下，代价大于收益。
- **方案 C（GPU 侧保留窗口）也不值得做。** g01 稳态约 97% 的命中终点落在外部段，C 只能覆盖剩下的约 3%。
- **如果还要试，只值得做一次很便宜的诊断，再决定是否做 B′：**
  1. **诊断**：B 只存不取（窗口照存，不查询、不加载）。如果它单独重现约 −2% 和"零命中准入变长"，根因 1 就坐实了。
  2. **B′**，三项改动一起做：
     - 只存第 0–20 层的窗口行（第 21–39 层是垃圾、也不会被读），窗口字节约减半；
     - 每请求只存一个边界（extension），当前 1.12 个 / 请求；
     - 窗口查询不再单独发 RPC，并进 lookahead 的主查询批次（例如每个可达边界只加一个 marker key）。
  - B′ 估计让唯一写入增量降到 +5–15%，查询调用基本不增加。但净收益仍可能在 ±1% 以内。**在主机池扩容之前（池容量与 TTM / Engram 有冲突），不建议再占节点做完整 A/B。**
