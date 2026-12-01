# 上游 PR 回移植评估：vllm#57523 / #66705 / #65597 + #70776 + #70360（DSV4.1-Flash 1P1D，MI355X，2026-12-01，只读分析 + 新文件）

快照：`vllm-src-9c1d45c2`（nightly 2026-11-19），aiter `aiter-src-9c1d45c2`，镜像 MORI v1.2.3.post1（`w/scripts/build_umbp_inner.sh` 的注释：镜像按 vLLM `Dockerfile.rocm_base` 构建 MORI）。
PR 信息来自 `gh pr view / gh pr diff`（12-01 拉取，原始 diff 在 `/tmp/bp/`，#57523 的另存于 `w/instr/ovl57523/upstream-pr57523.diff`）。冲突检查：只取 `vllm/` 下的文件，对快照做 `patch --dry-run`。
本轮没有跑 GPU：kernel 正确性、性能、KV 容量都要到计算节点上验证（第 5 节）。

## 0. 结论

| PR | 状态 | 能否套到快照 | 交付方式 | 对我们的价值 | 产物 |
|---|---|---|---|---|---|
| #57523 V4.1 自带 KV 记录 | open（11-20） | 5 个文件，9 个 hunk 冲突，已手工合入 | **文件覆盖**（Python/Triton，不重编镜像，不需要新 aiter） | `fp8`（528 B）**不适用**：我们的 `fp8_e4m3` 每 token 每行已经只有 512 B。`nvfp4_ds_mla`（288 B 压缩记录）：KV token 数估计 **+~30%**。代价是放弃 aiter sparse MLA，FP4 KV 还要先确认规则 | `w/instr/ovl57523/`、`arms/c27-nvfp4kv.sh` |
| #66705 shortest_prefill_first | open（11-25） | 能干净套上，但它只给 MooncakeStore 读外部命中 | **instr 模块已就绪**，外部命中改成从 UMBP 读，另加 lookahead 和防饿死 | P 排队 / TTFT 均值 | `instr/p_spf.py`、CPU 单测、`c23` / `c24` |
| #65597 UMBP 在途加载 | open（11-12） | 2 个 hunk 冲突 | **只移植核心部分**（`may_load_async`）：instr 模块已就绪；低优先级拷贝要 MORI#986，没有移植 | P 的 UMBP 恢复和计算重叠 | `instr/umbp_early_load.py`、`c25` |
| #70776 touch_gpu_hits | open（11-30） | 干净套上 | **instr 模块已就绪**。要 MORI `batch_touch`，镜像大概率没有，没有时自动关闭 | 现算 3.7%（只在 MORI 支持时有效） | `instr/umbp_touch_gpu_hits.py`、CPU 单测、`c26` |
| #70360 查找到加载之间被逐出 | open（11-30） | 1 个 hunk 冲突 | **不移植** | P 用 `recompute` 策略；b07、d04、d06 三轮里 "Recovered from KV load failure" 都是 0 次 | — |

两处纠正 `vllm-feature-survey.zh-CN.md`：
1. **#3 的"528 B 记录让 KV +9%"不适用于我们。**
   - +9% 是相对 gfx950 上 584 B 的 `fp8_ds_mla`（V4 记录）算的。
   - 我们跑的是 `--kv-cache-dtype fp8_e4m3`，即逐张量 fp8 的普通行：`DeepseekV4SWACache` 和压缩缓存的 dtype 都是 `float8_e4m3fn`、head 512，每 token 每行 512 B，没有 scale 字节（`attention.py` 的 `_resolve_dsv4_kv_cache_dtype`、`get_compressed_kv_cache_spec`；`sparse_swa.py:112-136`）。
   - 换成 528 B 反而会多 3%，还会关掉 aiter。真正能拿到收益的只有 `nvfp4_ds_mla`。
2. **#7 的"快照里 UMBP 是同步加载"不对。**
   - 快照里 `load_async` 默认 True；DSV4.1 有多个 KV 组，强制为 True（`umbp/scheduler.py:259-278`）。
   - 实际缺的是"批次满时也能**开始**加载"：`may_load_async` 加上 `--max-num-inflight-kv-loads`（见 3.1）。

InferenceX 规则（全部候选都适用）：`PR_REVIEW_CHECKLIST.md:79` 规定镜像必须原样运行，monkey-patch、覆盖容器文件都算引擎补丁，要在 `docs/waiver/<PR>.md` 填豁免（写明补丁内容、原因、上游 PR、移除计划）。以下 5 个候选都属于这一类，正式提交前需要豁免，或者等上游合并进被 pin 的镜像。

---

## 1. vllm#57523：在 gfx950 上读 V4.1 的 MXFP8 / NVFP4 KV 记录

### (a) 改了什么

- DSV4.1 有两种自己的记录：
  - 528 B MXFP8：512 维全部是 e4m3（RoPE 也量化），加 16 个 UE8M0 scale（每 32 维一个）。
  - 288 B NVFP4 压缩记录：256 B e2m1 对，加 32 个 e4m3 scale（每 16 维一个）。
  - 两者都是 token 交错布局（#61371，快照里已有，CUDA 侧已经能用）。
- PR 让 gfx950 也用这两种记录：
  1. vLLM 自己的 gfx950 Triton sparse decode tile 按缓存发布的宽度（584 / 528 / 288）分支读取，新增 MXFP8 分支和 NVFP4 分支（`v_cvt_scalef32_pk_f32_fp4`）。宽度不认识时 assert 失败，不会悄悄走 V4 分支。
  2. `_fp32x2_to_fp4x2` 增加 gfx950 分支（`v_cvt_scalef32_pk_fp4_f32`）；原来是 PTX，ROCm 上一编译就失败。压缩器写 NVFP4 记录时用它。
  3. `nvfp4_ds_mla` 固定配 528 B 的 SWA 记录，避免和 584 B 的页混放导致打包拆组。
  4. aiter 真正负责 attention 时，gfx950 仍然写 584 B；`nvfp4_ds_mla` 下 aiter 一律关闭（`_aiter_sparse_mla_enabled(..., "nvfp4_ds_mla") → False`）。
  5. ROCm 上 MXFP8 prefill gather 的网格按长度确定（131,072 行：778 → 114 µs）。
- 共 10 个文件，445 / 69 行，其中 5 个是 vLLM 源文件。只动 Python / Triton，不需要 aiter PR。

### (b) 能否套到快照

- 干净套上的：`rocm_aiter_mla_sparse.py`（13 个 hunk）、`cache_utils.py`、`fused_indexer_q.py`。
- 冲突的：`amd/rocm.py`（5 个 hunk）、`attention.py`（4 个 hunk）。原因是快照和 PR 基线有差异：
  - 快照里 aiter 的开关按"连接器是否会加载非规范 KV"（`kv_connector_may_load_foreign_kv`）判断；上游是"只要有连接器就关"。
  - 快照的后端已经支持 `fp8_e4m3`。
  - 快照的 `_use_v41_mxfp8_kv_record()` 还有 Ampere 分支。
  - indexer 的方法名是 `get_kv_cache_config`（PR 里是 `get_kv_cache_spec`）。
- 手工合入的结果在 `w/instr/ovl57523/vllm/...`，`backport.diff` 是它相对快照的完整差异（474 行），5 个文件都能 `py_compile`。
- 合入时的取舍：
  - `_rocm_v41_mxfp8_kv_record` 改用 `kv_connector_may_load_foreign_kv` 判断 aiter，保持我们 canonical_kv 的语义。
  - `_use_v41_mxfp8_kv_record(vllm_config=None)` 兼容无参调用。
  - 后端的 `supported_kv_cache_dtypes` 在快照列表（含 `fp8_e4m3`）上追加 `nvfp4_ds_mla`。
- `fp8_e4m3` 不受影响：aiter 保持开启，`kv_mxfp8=False`，普通行本来也不用打包记录。所以覆盖文件挂上后，只要不改 dtype，现有配置行为不变。

### (c) 能否用运行时补丁交付

- 可以，用**文件覆盖**，不用 import hook：几千行的 Triton 模块逐函数打补丁不现实。
- `c27` 用 `EXTRA_MOUNTS` 把 5 个文件只读挂到容器的 `site-packages/vllm/...`，再在 P、D 两条腿都加 `--kv-cache-dtype nvfp4_ds_mla`。
- 不重编镜像，不换 aiter。

### 在 ROCm 上谁读这些记录，能否继续走 AITER Triton sparse MLA

- **不能。** aiter 的 sparse MLA 缓存分类器只认 584 B 的 V4 记录和我们的 `fp8_e4m3` 普通行；PR 在 `nvfp4_ds_mla` 下强制关掉 aiter（metadata 和 attention 两处都关）。所以这不只是换 dtype，而是换了一条 attention 路径：

| 环节 | 现在（`fp8_e4m3` + aiter） | `nvfp4_ds_mla`（覆盖后） |
|---|---|---|
| D sparse MLA decode | aiter Triton sparse MLA 直接读 512 B fp8 行 | vLLM `_sparse_attn_decode_gfx950_partial_kernel` 按记录宽度分支：SWA 用 528 B MXFP8，压缩缓存用 288 B NVFP4，不信任缓存无 NaN 时额外清洗 |
| P sparse prefill | aiter sparse MLA prefill（`fp8_e4m3`） | 先把记录 gather 成 bf16（`dequantize_and_gather_k_cache_triton`：NVFP4 用 `_dequantize_and_gather_k_nvfp4_kernel`，MXFP8 用按长度定网格的 `_mxfp8_kernel`），再进 `rocm_sparse_attn_prefill`（aiter opus 或 Triton） |
| indexer | 独立的 mxfp4 缓存（`indexer_kv_dtype: mxfp4`），aiter 分页 MXFP4 kernel | 不变 |
| 写入 | `fused_..._full_cache_fp8_insert` 写 fp8 行 | SWA 写 MXFP8 记录，压缩器写 NVFP4（gfx950 e2m1 打包） |
| DSpark 草稿（3 个 MTP 层，`compress_ratios` 末尾 3 个 0，纯 SWA） | fp8 行 | 528 B MXFP8 SWA 记录，仍然是 fp8 |

- 冲突项：#68996（FlyDSL fp8 decode）和 #67800 + aiter#7997（prefill 里融合 RoPE / fp8）都只在 `fp8_e4m3` + aiter 路径上生效，和 `nvfp4_ds_mla` 二选一。

### 端到端改动清单

1. P、D 都加 `--kv-cache-dtype nvfp4_ds_mla`，两边挂同一份覆盖文件（同一个容器，`EXTRA_MOUNTS` 对两条腿都生效）。
2. Mooncake（canonical_kv）：按块搬字节，不依赖记录宽度；P、D 记录一致就成立。块的字节数变了，但两端由同一份 KV 规格算出。
3. UMBP：connector、runtime 里没有写死记录宽度（`grep 584|576|528` 没有命中），按页字节存取。必须用新池：`up` 步骤会重启 standalone 服务。
4. DSpark：草稿层是 SWA，跟随 528 B 记录。CONTRIBUTING 允许"在 target 和 draft 上一致使用上游支持的 KV dtype"，前提是上游合并。
5. Engram、我们的 MoE 类补丁（`p_fp4_passthrough`、`fp8_combine_g`、`d_fp8_dispatch` 等）不碰 KV，不受影响。
6. 不需要的东西：aiter 环境变量保持不变（`VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True` 在 nvfp4 下会被忽略，并打一条 warning）。

### KV 容量估算（我们的拓扑）

- 模型结构：40 层；`kv_source_layer_ids [2, 8, 14, 20]`，前 3 个压缩比 2，第 4 个压缩比 1（整长压缩）；8 个 indexer 源层；窗口 128。
- 每 token 压缩缓存：`fp8_e4m3` 为 3×256 + 512 = 1280 B；`nvfp4_ds_mla` 为 3×144 + 288 = 720 B，**少 560 B**。
- SWA 每 token 512 → 528 B，按每请求窗口摊开后可以忽略。
- 起栈实测（c11 decode，`gpu_memory_utilization` 0.95，`max_model_len` 1M）：82.14 GiB → 4,031 万 token，约 2,188 B/token（含 indexer 和 SWA 最坏情况的摊分）。
- 换算：2188 / (2188 − 560 + ~11) ≈ **+33%** 的 "GPU KV cache size"。实际运行中（上下文约 12 万）SWA 占比更小，比例只会更高。PR 自己的 +15–26% 是在 SWA 摊分大得多的设置下测的（`max_model_len` 16K–128K），不能直接套用。
- 必须用起栈日志核对。D、P 的 GPU 前缀缓存和 UMBP 每 GB 能装的 token 数都按同一比例变化。

### (d) 规则

- `MODELS.md` 里唯一一条写明的 KV 精度规则是 Kimi K3.1 week-1 的："FP8 allowed. FP4 only if the native checkpoint ships an FP4 KV cache"。没有原生支持的 FP4 KV 不能进官方 AgentX 结果。
- 对 DSV4.1 没有专门条款。有利的证据有两条：
  - NVFP4 压缩记录是 DeepSeek-V4.1 自己定义的 KV 格式（PR："DeepSeek-V4.1 has two KV records of its own"）。
  - InferenceX 仓库里 TileRT GB300 的 DSV4.1 disagg recipe 用的就是 `kv-cache-dtype: nvfp4_ds_mla`（`multi_node/srt-slurm-recipes/dsv41flash/tilert/gb300-fp4/agentx/disagg-tp-variants.yaml:50`）。
- **计分前要拿到 InferenceX 对 DSV4.1 FP4 KV 的书面确认**，同时需要引擎补丁豁免（或等 #57523 进入被 pin 的镜像）。

### (e) 风险与验证

1. kernel 级（计算节点上几分钟）：
   - 在覆盖文件下跑 PR 的 `tests/kernels/attention/test_rocm_triton_attn_dsv4.py -k "v41_records or rejects_unknown"` 和 `tests/kernels/test_compressor_kv_cache.py -k "nvfp4_record or mxfp8_record or grid_width"`（测试文件从 `upstream-pr57523.diff` 里取）。
   - D decode 形状（每 rank 约 1.8k 行 × topk 512）：对比 nvfp4 tile 和 aiter fp8_e4m3 的耗时。
   - P prefill（16k token/rank）：对比 gather + prefill 和 aiter prefill 的耗时。
2. 起栈：
   - decode.log / prefill.log 要出现 "Using DeepSeek's nvfp4_ds_mla KV cache format" 和 aiter 被忽略的 warning。
   - 看 "GPU KV cache size" 和 "kv cache group sizes"，确认打包没有拆组。
3. 精度：
   - GATE=1（gsm8k、needle）。
   - FP4 压缩 KV 主要影响长上下文，needle 要覆盖 100k+。
   - 规则要求时补 KVV。
4. 吞吐：先在 c832 对比 c20 的 D 步拟合（固定部分和斜率，attention 是否变慢）；再扫 c896 / c928，看 KV 余量能否转成更高并发。
5. 风险点：
   - 快照里其他用到记录宽度的地方没被 PR 覆盖，起栈可能报错（如 SWA 后端的 dtype 校验）。
   - nvfp4 decode tile 的 NaN 清洗带来额外开销。
   - P 的 bf16 gather 增加显存流量。

### (f) 预期收益

- 只针对"c832 之后 D 的 KV 容量"这个瓶颈：D 和 P 的 KV +~30%，UMBP 有效容量和 P GPU 缓存同比例增加（现算也会下降）。
- k=4 之后 D 的 KV 均值 0.75、p90 0.91，c832 时还不是硬约束，所以收益体现在更高并发（c896+）。
- 端到端 +2–5%，减去 attention 变慢的部分。是否值得取决于第 1 步的 kernel 对比和规则答复。

---

## 2. vllm#66705：shortest_prefill_first

### (a) 改了什么

- `--scheduling-policy shortest_prefill_first`：每步之前，在 `running`（prefill chunk）、`kv_holding_waiting`、`waiting` / `async_kv_waiting` 的前 64 个里，把"剩余 prefill 已知"的请求按剩余 token 数稳定排序。
- 未知的请求原位不动，已知的只在它们自己占的位置之间互换，所以不会越过未知请求。
- 外部命中通过新 hook `get_known_num_matched_tokens` 读取，只有 MooncakeStore 实现了（`peek` 已完成的查找）。
- 没有防饿死。预算、chunk、查找、加载、抢占都不变，抢占的对象变成剩余最长的请求。
- 412 行，不依赖其他 PR。

### (b) 能否套到快照

- 9 个 hunk 全部能套上。
- 但对我们没用：我们的外部层是 UMBP，不是 MooncakeStore；MultiConnector 里 Mooncake P2P（producer）和 UMBP 都返回 None，所以 waiting 队列永远不会被排序。

### (c) 交付：`w/instr/p_spf.py`（已就绪，`VPD_P_SPF=1`）

1. 不改配置：policy 保持 `fcfs`，包一层 `Scheduler.schedule`，在原函数前做排序。排序规则与 PR 相同（`sorted_slots` 逐行对应），窗口 64。
2. UMBP 命中来源：包一层 `UMBPStoreConnectorScheduler.get_num_new_matched_tokens`，记录每次返回的命中（本地 + UMBP）。记录按 `(num_tokens, len(block_hashes))` 校验，请求变了就不认；`request_finished` 时清除。
3. Lookahead（`VPD_P_SPF_LOOKAHEAD=1`，c24）：
   - 快照里 UMBP 只在 admission 循环轮到某个请求时才查找。没有 lookahead 时，waiting 只能在"被轮到但没被接纳"的少数请求之间排序。
   - 开启后，每步对窗口内最多 `VPD_P_SPF_LA_PER_STEP` 个未知请求提前提交查找。用的是连接器自己的 `_lookup_executor` 和 `_pending_lookups`，上下文和 `lookup_async` 完全一样；本地命中用 `get_num_cached_tokens` 探测，只读不改。
   - 真正 admission 时消费这个 pending，不额外发 RPC；同步查找模式下会等它完成。
   - 已完成的 lookahead 先跑一遍真正的匹配器求出命中，再把 pending 和 LoadSpec 放回去。
   - 超过 `VPD_P_SPF_LA_TTL_S` 的结果丢弃重查，避免加载过期的命中。
4. 防饿死：已知请求自到达起等待（或运行）超过 `VPD_P_SPF_MAX_WAIT_S` 后，key 设为 −1，排到已知请求最前面；0 表示关闭。未知请求本来就不会被越过。
5. `VPD_P_SPF_RUNNING=0` 时只排 waiting 一侧。
6. 每 60 s 输出一行 `[p_spf] ... stats`：三类队列的重排次数、known / unknown 次数、la_submit / la_peek / la_expired / la_wait。

CPU 单测 `w/scripts/p_spf_test.py`（`python3 -I`，不需要 vLLM 和 GPU，14 项全部通过）：
- 覆盖 PR 的用例：running 排序、decode 原位；holding 排序；已知 / 未知 / skip；整段命中仍要算最后一个 token；平局保持原顺序；无连接器时不动 waiting；64 窗口。
- 另外覆盖：防饿死；UMBP 命中记录与签名校验；lookahead 提交 → peek → admission 复用（0 次同步 RPC）；TTL 丢弃；同步模式等待；本地整段命中。

### (d) 与我们栈的交互

1. P 引擎：
   - 每个 DP rank 一个 scheduler，各自排序；DP 锁步、`dp_never_pause` 不受影响。
   - d04 日志（RustFrontend log_stats）：Running 2–18，Waiting 10–174（预热时 500+），"KV fetch completed waiting" 1–6。可见 waiting 很长，holding 队列里也有请求在等运行槽位。
2. 局限：scheduler 先服务 `running`。一个 12 万 token 的 prefill 正在跑时，每步都会占满 16384 的预算，SPF 不会抢占它，短请求要等预算空出来才能受益。每步强制留出预算的是 `--long-prefill-token-threshold`（另开 arm 扫，本文不给取值）。
3. 连接器：
   - Mooncake P2P 在 P 上不产生命中。
   - UMBP 的同步查找跑在 scheduler 线程上，单条 gRPC 调用线程；d04 的 prefill.log 里有 4 次 "batch_exists got no reply within 1s"。lookahead 会把查找提前，可能和 admission 的查找排队。
4. 其他组件：
   - DSpark：prefill 的 lookahead 边界（`_reserve_prefill_lookahead`）不变。
   - Engram：不涉及。
   - Mooncake：只改变 P 的完成顺序。
   - router kv-aware：不受影响。
   - 和 `umbp_touch_gpu_hits`、`umbp_early_load` 能叠加：同一个函数被多个 hook 包装时，按 guard 依次串联。

### (e) 风险与验证

1. 数值不变（只改顺序），首轮仍按惯例 GATE=1。
2. 对比 c20 同节点：
   - TTFT 均值 / p50 / p90，P 排队时间，tok/s/GPU。
   - P 满步 token 数（不能下降）。
   - `[p_spf]` stats：waiting 重排占比太低时，开 c24 lookahead。
3. 长请求的 TTFT 尾部会变差，不计分，但要确认 AgentX 没有超时（防饿死设了上限）。
4. c24 额外看：查找超时 warning、P scheduler 每步耗时、load failure / recompute。

### (f) 预期收益

- 针对 P 排队和 TTFT 均值。TTFT 均值 −10–25%（c24 好于 c23），端到端 +0.5–2%。
- 在 #1（DSpark k=4）让 D 变快以后，P 更接近瓶颈，这项的权重会上升。

---

## 3. UMBP 三个 PR

### 3.1 vllm#65597：在途加载 + 向 DRAM 提升

**(a) 内容**
- `UMBPStoreConnector.may_load_async`（`enable_lookup and load_async and early_restore`）。配合核心已有的 `--max-num-inflight-kv-loads`，批次满时 UMBP 命中也能从 `async_kv_waiting` 开始恢复。
- `set_load_priority` / `on_load_blocked` 两个核心 hook，加上 `BlockLoadBatch.is_background` → `batch_get_ranges_into_ptr(..., copy_mode="low_priority")`，需要 ROCm/mori#986。
- SSD → DRAM 的 `batch_prefetch`。
- Kimi-K3 实测 TTFT 均值 −8–13%。

**(b) 冲突**：`standalone.py`、`scheduler.py` 各 1 个 hunk。

**(c) 交付**
- 只移植核心部分：`w/instr/umbp_early_load.py`（`VPD_UMBP_EARLY=1`）只补 `may_load_async`。
- `c25` 同时在 P 上加 `--max-num-inflight-kv-loads ${UMBP_INFLIGHT}`。不加这个参数，scheduler 根本不会调用 `may_load_async`；首次调用时会打一行 "consulted (max_num_inflight_kv_loads=N)"。
- 没有移植的：
  - 低优先级拷贝：要 MORI#986 加两个核心 hook，镜像的 MORI 大概率没有。
  - SSD 提升：我们没有 SSD 层。

**(d) 交互**
- 所有新请求都会进 `async_kv_waiting`（上游的 `may_load_async` 也是按连接器整体判断）。接纳顺序仍按到达时间。
- loads_only 步里，队首必须是 UMBP 命中才能开始加载。队首是未命中，或命中全在 GPU 上，这一步的提前加载就停了（队首阻塞，与核心 P/D 路径相同）。
- 提前加载的请求会先占住 GPU 块。不过 d04 P 的 "GPU KV cache used" 只有 2–6%（前缀缓存块不计入占用），这块代价不大；`UMBP_INFLIGHT` 是唯一的权衡参数。

**(e) 验证**：P 的 "KV fetch: waiting to start / in progress / completed waiting"、TTFT 均值、P 排队时间、P 前缀命中率、P 满步 token 数。

**(f) 预期**：TTFT −5–10%，端到端 +0.3–1%。

### 3.2 vllm#70776：touch_gpu_hits

**(a) 内容**
- 被 GPU 前缀缓存命中的块，在 UMBP 池里刷新热度（尾部先刷，5 s 去重，同时只有一个调用在途，每批 16384 key）。
- 需要 MORI `UMBPClient.batch_touch`；没有时打一条 warning 并自动关闭。
- PR 的 A/B（MiniMax，池几乎不逐出）吞吐持平、TTFT p90 −5%；作者说明它针对有逐出压力的池。

**(b)** 能干净套上。

**(c) 交付**
- `w/instr/umbp_touch_gpu_hits.py`（`VPD_UMBP_TOUCH=1`，或上游同名 extra 配置 `touch_gpu_hits`），是 PR 的逐行移植。
- 首次起栈打印 MORI 能力：`batch_touch`、`batch_touch_and_check`、`batch_prefetch`、`copy_mode`。
- 非上游的回退：`VPD_UMBP_TOUCH_VIA_LOOKUP=1` 用 `batch_exists` 代替 touch。只有当这个 MORI 的 lookup 会刷新命中对象的热度（ROCm/mori#791 的行为）时才有效，要先用池的计数器验证。
- CPU 单测 `w/scripts/umbp_touch_test.py`（3 项通过）。

**(d) 交互**
- 只在存储侧（P）开启。
- 与 c16 lazy_offload 不冲突。
- 和 p_spf 都包装了 `get_num_new_matched_tokens`，能串联。

**(e) 验证**：`prompt_tokens_by_source` 里的现算占比（目标从 3.7% 往约 3.3% 的下限靠）、UMBP 命中占比、`[umbp_touch]` sent / moved。

**(f) 预期**：只在 MORI 有 `batch_touch`（或 #791 行为成立）时生效。现算 −0.1–0.3 个百分点，端到端 +0.2–0.8%。

### 3.3 vllm#70360：只 touch 实际加载的对象，丢失时截短命中

- 解决的是查找和加载之间对象被逐出、在 `kv_load_failure_policy=fail` 下请求失败的问题。需要 mori#1110（`batch_touch_and_check`，同时让 lookup 不再有副作用）；没有时会"再查一次"。
- 不移植，原因：
  1. P 用的是 `recompute`，失败只会导致现算。
  2. b07、d04、d06 三轮的 prefill.log 中 "Recovered from KV load failure" / "block-level load failures" 都是 0 次。
  3. scheduler 要改 187 / 78 行，还有 1 个 hunk 冲突。
- 它在 Kimi 上 +30% 的收益，来自 MORI 的 lookup 会刷新所有找到的对象（#791）造成的副作用，和我们的 MORI 版本不是一回事。
- 什么时候重新考虑：c24 lookahead 或 c25 让 P 日志里出现 load failure，或者镜像升级到带 #1110 的 MORI。

### 3.4 MORI 能力（镜像 v1.2.3.post1）

- ROCm/mori 的 GitHub 被 SAML 拦截，本机也没有镜像解包（28 GB 的 tar 不在登录节点上扫）。
- 按上游 PR 的描述，`batch_touch`（#70776，11-30）、`batch_touch_and_check`（mori#1110）、`copy_mode`（mori#986）都是 2026-11 下旬的 MORI main（1.2.6.dev）才有，v1.2.3.post1 **大概率都没有**。
- 在节点上一条命令确认（起栈前，`$CTR` 为引擎容器）：
  ```bash
  docker exec $CTR python3 -c "import mori; from mori.cpp import UMBPClient as C; print(mori.__version__, [n for n in ('batch_touch','batch_touch_and_check','batch_prefetch') if hasattr(C,n)], 'copy_mode' in (C.batch_get_ranges_into_ptr.__doc__ or ''))"
  ```
- 都没有的话：c26 只能用 lookup 回退，或者等 MORI 升级。真正的修法是用我们自己构建 standalone server 的流程（`build_umbp.sbatch`）把 python 绑定一起换成带 BatchTouch 的 MORI，但这等于重建镜像里的 MORI，不在本轮范围内。

---

## 4. 文件

- `w/instr/p_spf.py` + `.pth`：#66705，`VPD_P_SPF=1`；可选 `VPD_P_SPF_LOOKAHEAD`、`_LA_PER_STEP`、`_LA_TTL_S`、`_MAX_WAIT_S`、`_WINDOW`、`_RUNNING`、`_LOG_S`。
- `w/instr/umbp_early_load.py` + `.pth`：#65597 的核心部分，`VPD_UMBP_EARLY=1`，需配合 `--max-num-inflight-kv-loads`。
- `w/instr/umbp_touch_gpu_hits.py` + `.pth`：#70776，`VPD_UMBP_TOUCH=1`；可选 `VPD_UMBP_TOUCH_VIA_LOOKUP=1`。
- `w/instr/ovl57523/`：#57523 的覆盖文件（5 个），`backport.diff`、`upstream-pr57523.diff`。
- `w/scripts/p_spf_test.py`、`w/scripts/umbp_touch_test.py`：CPU 单测。
- `w/arms/`：
  - `c23-pspf.sh`（SPF）
  - `c24-pspf-la.sh`（SPF + lookahead）
  - `c25-umbpearly.sh`（早加载，`UMBP_INFLIGHT`）
  - `c26-umbptouch.sh`（touch，`TOUCH_VIA_LOOKUP=1` 可选）
  - `c27-nvfp4kv.sh`（nvfp4_ds_mla 覆盖）
- 这几个 arm 都 source `c20-dfix.sh`，并自己把模块名追加进 `EXTRA_INSTR`（已存在则不重复追加）；c27 追加 `EXTRA_MOUNTS`。调用方照常传 c15 那串 `EXTRA_INSTR` 即可。

## 5. 建议测试顺序（37103 重新运行后，在 c20 基线之上逐项单变量，同节点对照）

0. 起栈前在节点上执行 3.4 的 MORI 能力检查（几秒），结果决定 c26 怎么跑、c25 能否加低优先级拷贝。
1. **c23**（SPF，风险最低，只改顺序）@ c832，GATE=1。看 `[p_spf]` stats 里 waiting 重排的占比。
2. **c24**（lookahead）：c23 里 waiting 重排很少时做。注意查找超时和 load failure。
3. **c25**（UMBP 早加载）：独立于 SPF；有效的话与 c23/c24 叠加再测一轮。
4. **c26**（touch）：MORI 有 `batch_touch` 才值得跑整轮。没有的话，要么先在小规模上验证 #791 行为再用 `TOUCH_VIA_LOOKUP=1`，要么跳过。
5. **c27**（nvfp4_ds_mla）放最后，前提有三：
   - (i) 计算节点上 kernel 测试通过；
   - (ii) D decode / P prefill 的 kernel 对比可以接受；
   - (iii) InferenceX 给出 DSV4.1 FP4 KV 的书面确认。
   然后 GATE=1（needle 覆盖长上下文），c832 → c896 / c928 扫并发。
6. P 侧（1–4）和 D 侧的 KV 项（5）互相独立；按 survey 的顺序，D 的 KV 价值在 k=4 之后才上升，所以 P 侧先做。
