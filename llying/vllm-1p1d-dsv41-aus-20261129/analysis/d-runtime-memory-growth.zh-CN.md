# D 侧运行时显存增长：k18 / k20 为什么在 AgentX 第 45–47 分钟崩溃

日期 12-03。只读分析：日志 + 源码快照 `/home/liyingli/bench_agentx/baseline/src-snapshots/vllm-9c1d45c2/`（下文源码路径相对 `vllm/`）。
没有上机。日志目录都在 `/shared_nfs/liyingli/vllm-pd-dpsk/w/logs/`。

## 0. 结论

- **崩溃本质是 D 卡显存被 torch 缓存分配器吃满（free = 0 MB），第一个拿不到显存的是 ROCr 给 RCCL kernel 懒分配的 scratch。**
  - 失败的 dispatch 是 `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)`。
  - ROCr 报错原文是 `HSA_STATUS_ERROR_OUT_OF_RESOURCES ... Available Free mem : 0 MB ... kernel: ncclDevKernel_Generic_1`，见 k20 `ax-try1/decode.log:3310`。
  - 四次崩溃（k18 c960 ×2、k18 c992 ×2，k20 ×1，共 6 个 rank 实例）都是同一个 kernel、同样 0 MB。
  - grid 7936 = 31 个 workgroup × 256 线程，对应 RCCL 的 channel 数；1 KiB private segment 是 RCCL 设备代码的栈。这些都与 S / T / 上下文长度无关，这个 kernel 只是"倒霉的第一个"。
- **增长的不是 workspace，也不是常驻分配，而是缓存里"空闲但不还"的块。**
  - 整个运行期间 `allocated` 一直是 267.58 GiB（k20），一点没变。
  - `reserved` 在约 20 秒内涨了 8–12 GiB。host-telemetry 显示两张 D 卡 VRAM 从 278 平滑涨到 287 GiB（总共 288 GiB），时间是 15:13:06 → 15:13:24。
  - WorkspaceManager 在 profiling 后已锁定，不会再 "Resized workspace"，日志里也没有。崩溃那一步是纯 4-token decode，没有抢占，也没有大块重算。
  - 所以 k20 arm 注释里"重算按 T=4096 分块导致 workspace 运行时增长"的假设不成立。
- **根因（中高置信）：vLLM 在图捕获之后做一次 sampler 预热，用来"留住"最大批次的缓存块；但预热的行数按 `min(S, T)` 个请求、每请求 1 行来算，而带 DSpark 的真实 verify 步要采样 `reqs × (k+1)` 行。**
  - 预热代码在 `v1/worker/gpu_worker.py:1237-1252`，原注释写的是 "keep its max-batch buffers cached ... so later steps reuse them instead of reserving a new, larger block at each new batch size"。
  - k11（S=1024）预热 1024 行，启动后留下 **6.02 GiB** 的缓存空闲块，足够覆盖运行时最多约 1,700 行，所以几小时都不涨。
  - S=512 只预热 512 行，缓存只剩 **3.2–4.5 GiB**。
  - AgentX ramp 把每个 rank 推到 1,100–1,700 行以上之后，logits / sampler 的 eager 临时块装不进旧缓存块，分配器就在每个新的行数最大值处 hipMalloc 一个更大的新段，旧段继续留在缓存里。reserved 阶梯式上涨，直到设备 0 MB。
  - torch 自己不会 OOM：hipMalloc 失败时它会先释放缓存再重试。但 ROCr 的 scratch 分配在 torch 之外，先失败，于是触发 abort。
- **修复**：保留 S=512 带来的约 +10 GiB KV，同时在 warm-up 之后预留**一个 6 GiB 的单块**缓存，让所有更大的临时块都从这一块里切，也就是复刻 k11 的行为。
  - 已准备 `arms/k23-k11-dmns512-cushion.sh` 和 `instr/d_alloc_cushion.py`。
  - 预期每 rank KV ≈ 104.8 GiB / 68.5 M token，比 k11 多 9%，运行时 free 约 3.7 GiB。
  - 不改代码的方案（只调 GMU 或 `--kv-cache-memory-bytes`）要多留出 8–12 GiB 余量，基本把收益吃光。见第 5 节。

## 1. 证据

### 1.1 各 run 的启动缓存余量与增长点

数据来源是 steplog-d 的 `M` 行（每 500 步一次）和 `S` 行。R 是该 rank 一步的采样行数 = reqs × (k+1)。

| run | S / T / k | 启动 KV | 启动 free | 启动 reserved − allocated（缓存空闲） | 不涨的最大 R（ctx_sum） | 开始涨的 R（ctx_sum） | 结果 |
|---|---|---|---|---|---|---|---|
| k11 A/150 c960 | 1024/4096/3 | 95.91 GiB, 62.7 M tok | 4.76 | **6.02** | ≈1,700（69.7 M），77 分钟不涨 | — | 稳定 |
| k15 E/040 c960 | 512/4096/4 | 103.33, 67.6 M | 6.99 | 4.48 | 1,670（56.3 M，47.37m） | 2,125（67.6 M，48.22m），r1 在 49.2m 涨到 +9.05 后停住 | 存活，free 2.41 |
| k18 E/060 c960 | 512/4096/3 | 106.22, 69.5 M | 8.22 | 3.18 | ≈600（16 M） | ≤1,250（37.8 M，45.8m） | 崩 |
| k20 E/070 c960 | 512/2048/3 | 106.72, 73.9 M | 7.88 | 3.19 | ≈600（16 M） | ≤1,160（38.7 M，47.3m）；r1 在 R≈1,370 时 +8.2 | 崩，r0 free 0 MB |

- **`allocated` 在所有 run 里全程不变**（k20 267.58、k18 267.24、k15 266.87、k11 267.5），说明没有随请求数或上下文长度增长的常驻分配。
- **k15 在 R 达到上限（S=512 × 5 = 2,560，实际最大 2,145）之后就不再涨**，是"高水位 + 碎片"的形态，不是泄漏。
- **启动缓存余量的差异和预热行数一致。**
  - steplog 启动阶段有一步 `dummy=1`：k11 是 `reqs=1024 toks=1024`，k15 / k20 是 `reqs=512 toks=512`。这就是 `gpu_worker.py:1243` 的 `_dummy_run(num_tokens=min(S,T))` 加 `_dummy_sampler_run`。
  - 1024 行比 512 行多出约 2.8 GiB 缓存（6.02 − 3.19），折合约 5.7 MB/行。预热用 `SamplingParams.for_sampler_warmup()`（`sampling_params.py:1442`），开了 fp32 / logprobs / penalty / top-k / top-p 全套，所以每行比运行时重。
- **运行时每行需求的估算**（单块、无碎片假设下）：
  - k15：4.48 GiB 装得下 1,670 行；k20：3.19 GiB 装不下 1,160 行。
  - 由此每行约 2.7 MB，约等于每个 vocab 元素 10 B（vocab 129,280）。这个量级和 logits bf16 + fp32 拷贝 + 概率中间量吻合。
  - S=512、k=3 时 R 最大 2,048，峰值约 5.4 GiB。
  - 第 3 节和第 6 节说明为什么"按上下文长度增长"的解释不成立。

### 1.2 k20 崩溃时间线（r0 = Worker_DP0 pid 480，GPU index 0）

| 时间（UTC） | 事件 |
|---|---|
| 15:12:5x 之前 | 每 rank ≤ 150 请求，ctx_sum ≤ 16 M。reserved 270.79，free 7.85，从启动起一直不变 |
| 15:13:06–15:13:24 | AgentX ramp：每 rank 请求数 150 → 340，ctx_sum 16 M → 60 M。两卡 VRAM 278 → 287 GiB，平滑上升，约 0.5 GiB/s。所有步都是 `FULL`、maxq = 4，`n_preempted = 0`，没有 prefill / 重算步 |
| 47.29m 的 M 行 | r0：reserved 274.00，allocated 267.58，free 4.64 |
| 47.69m 的 M 行 | r1：reserved 278.98，free 0.56 |
| 15:13:46 | r0 的 HSA 回调报 `OUT_OF_RESOURCES ... Free mem 0 MB ... ncclDevKernel_Generic_1` |

- 15:13:46 之后，Python 侧在下一个同步点抛出 `hipErrorLaunchOutOfResources`：`async_utils.py:193 copy_event.synchronize()`，以及 `states.py:118 draft_tokens[req_idx].zero_()`。
- abrt-480 只是退出时的 abort 栈（`Py_FinalizeEx → SetDevice` 抛异常），没有额外信息。
- 崩溃前的 decode.log 还有大量 `[aiter] shape is M:1324..1408, N:129280, K:5120 ... using torch solution:0`。这是 eager 的 lm_head GEMM，M 等于真实采样行数（每个新 M 打印一次）。
  - 这直接说明 logits 是在 CUDA 图外、按真实行数逐步变大地分配的。

## 2. 机制（源码）

1. **profiling 和 KV 大小。** 在 `gpu_worker.py:767-783` 里，`profile_run` 的 dummy 用 `skip_attn=True`，sampler 只跑 `num_reqs` 行（`model_runner.py:1063-1086, 1094-1121`）。
   - k20 的 dummy 是 `reqs=409, toks=2045`（409 = 2048 // (1+4 draft slots)），也就是 409 行。KV 按这个峰值来定。
2. **图捕获。** `capture_model()` 里会 `empty_cache()`（`gpu/model_runner.py:1185/1224/1229`），profiling 和 warm-up 留下的缓存块都还给了设备。
3. **图后预热。** `gpu_worker.py:1237-1252` 用 `max_num_reqs = min(S, T)` 跑一次 `_dummy_run` 加 `_dummy_sampler_run`，目的是把"最大批次"的 sampler 块留在缓存里。
   - 这个"最大批次"是每请求 1 行。DSpark 的 verify 步却是每请求 k+1 行（`model_runner.py:1733-1800` 的 `sample()` → `compute_sample_logits` → `RejectionSampler`；rejection sampler 的单个 chunk 上限是 1 GiB fp32，约 2,076 行，见 `spec_decode/rejection_sampler.py:32,42`）。
   - 所以预热覆盖的行数只有运行时最大值的 1/(k+1) 量级。
4. **k11 为什么没事。** 1024 行的"重参数"预热留下约 6 GiB 缓存。运行时的"轻参数"块（每行约 2.7 MB）在 1,700 行时约 4.5 GiB，能从这些块里切出来，所以 reserved 不涨。
5. **S=512 为什么出事。** 缓存只有约 3.2 GiB。R 每创一次新高，就有一个临时块（logits、fp32 拷贝等）比所有缓存块都大，caching allocator 只能 hipMalloc 一个新段，旧的小段继续留在缓存里。
   - ramp 期间 R 在 20 秒内从约 600 连续涨到约 1,450，于是缓存段越积越多：r0 至少 +12 GiB，r1 约 +12 GiB（以 telemetry 287/288 计）。
   - torch 本身只有在 hipMalloc 失败时才 `release_cached_blocks` 重试，所以 torch 不会报 OOM。
   - 但 RCCL kernel 在自己的 HSA 队列上需要懒分配（或回收后重新分配）scratch，这个分配发生在 torch 之外，拿到 0 MB → queue abort。
6. **k15 为什么活下来。** 它的 R 上限 2,145 碰到了 S=512 的天花板，增长在 +4.6 GiB 处停住，free 还剩 2.41 GiB，够 scratch 用。k18 / k20 的增长（受分配顺序和碎片的路径影响）超过了 free + 缓存余量（约 11 GiB），所以崩了。

## 3. 排除的候选

| 候选 | 结论 | 依据 |
|---|---|---|
| WorkspaceManager 运行时增长（indexer decode logits） | 否 | profiling 后锁定（`v1/worker/workspace.py`），超限会 assert 而不是增长；日志里没有 "Resized workspace"。decode 的 `_dense_decode` / `_gather_decode` 都从已锁定的 workspace 取（`v1/attention/ops/rocm_paged_mxfp4_indexer.py:526-660`） |
| 按上下文长度（ctx_sum / ctx_max）增长的缓冲 | 否（作为主因） | k11 在 ctx_sum 69.7 M 时不涨，k15 在 56 M 时不涨，k20 在 38.7 M 时就涨了，用 ctx 无法统一。FULL 图里的 indexer / sparse MLA 都在图池或 workspace 里，图池在捕获后固定。ctx 只是和 R 一起在 ramp 中上升 |
| 抢占后的本地重算 / mixed step | 否 | 增长窗口和崩溃步都是 FULL、maxq = 4、n_preempted = 0 |
| 每请求常驻状态（token history、DraftLogits、penalties 等） | 否 | `allocated` 全程不变。all_token_ids 和 staged writes 都在 UVA / host（`gpu/states.py:37-42`，`buffer_utils.py:257-283`） |
| CUDA 图池 / 惰性捕获 | 否 | 145 个尺寸在启动时一次捕获完，运行时没有 capture 日志；图池不随 replay 增长 |
| Mooncake 接收路径 | 否 | upstream connector 和 `gem_mooncake.py` 运行时都不分配 GPU tensor；KV 是 RDMA 直写进分页缓存 |
| kernel 变体切换（top-k / indexer 选到带 scratch 的变体） | 否 | 失败的是 RCCL kernel。indexer 的 `_topk` 只按形状选择变体（`rocm_paged_mxfp4_indexer.py:297-330`），而且在图内 |

## 4. 失败的 kernel

- `ncclDevKernel_Generic_1`：RCCL 的通用集合通信 kernel。
  - 31 个 WG × 256 线程（grid 7936），LDS 19,552 B，private 1,024 B/lane。
  - D 侧 DP2 每步都有 RCCL 集合通信：MoE dispatch 的 all-gather 在图内，DP 同步在图外。
  - 它的 grid 只由 RCCL 的 channel 数决定，与 max_num_seqs、max_num_batched_tokens、上下文长度都无关。
- 它会第一个失败，是因为它是少数需要 scratch 的 kernel，而 scratch 由 ROCr 按队列懒分配，或者在内存压力下被回收后要重新分配。torch 把设备吃满之后，这一步必然失败。
- 换个时刻失败的也可能是任何别的非 torch 分配（hipBLASLt workspace、Mooncake 等）。

## 5. 修复方案（按推荐顺序）

### 5.1 k23：S=512 + 6 GiB 单块 cushion + D GMU 0.945（已准备，推荐）

- **机制**：`instr/d_alloc_cushion.py`（通过 `.pth` 加载，只有设置了 `VPD_D_CUSHION_GIB` 才生效）。
  - 它包装 `v1/worker/gpu_worker.py:1069` 的 `Worker.compile_or_warm_up_model`。返回时 KV 已分配、图已捕获、最后一次 `empty_cache` 也已执行（`gpu_worker.py:1158`，sampler 预热在 `:1252`）。
  - 此时在当前流上 `torch.empty(6 GiB, uint8)` 再释放。当前流就是 runner 的 `main_stream`（`gpu/model_runner.py:661-664`），运行时的 logits 和 sampler 也在这个流上。
  - 这样缓存里多出**一个**可切分的 6 GiB 空闲块（默认 max_split_size 不限，可以切）。之后任何比旧缓存块大的临时分配都从它切出，释放后再合并回去，和 k11 的 6 GiB 余量行为相同。
  - 如果 free 不够 cushion + 2 GiB，cushion 会自动缩小并在日志里说明。
- **KV**：GMU 0.95 → 0.945，KV 约 −1.44 GiB，k18 的 106.22 变成约 **104.8 GiB**，约 **68.5 M token/rank**。
  - 相比 k11 的 95.91 GiB / 62.7 M，**多 8.9 GiB，+9%**。
- **为什么不会 OOM**：
  - 运行时最大需求按每行约 2.7 MB × 2,048 行估算为 5.4 GiB，小于 6 GiB 的单块；另有约 3.2 GiB 旧缓存块可以承接小分配。
  - cushion 之后设备 free ≈ 8.22 + 1.44 − 6 ≈ 3.7 GiB。k11 运行时一直有 4.6 GiB，k15 在 2.4 GiB 下也跑了 20 分钟以上，所以 RCCL scratch 等非 torch 分配有余量。
  - 运行期间 allocated 恒定，没有长寿命的小分配会钉住 cushion 导致碎片（k11 已经跑了 77 分钟验证这一点）。
- **检查项**：
  - 两个 rank 的 decode.log 都有 `[d_alloc_cushion] ... cushion 6.00 GiB; reserved A -> A+6`。
  - steplog-d 的 M 行 reserved 全程不变（约 275 GiB），free ≥ 3 GiB。
  - host-telemetry 里 D 卡 VRAM 是平的。
  - 失败信号：AgentX ramp 开始约 2 分钟后 reserved 还在涨，应立即停掉，回到 k11。
- **风险**：
  - 如果运行时的大临时块不在 main_stream 上（目前没发现），cushion 不起作用，表现为 reserved 照涨，可以从 M 行看出来。
  - 如果真实峰值大于 6 GiB（估算是线性外推），可以调 `VPD_D_CUSHION_GIB=7` 并相应把 GMU 降到 0.94。
- **是否适合 c1024 以上**：S=512 时每 rank 运行请求硬上限是 512。c960 每 rank 实测峰值约 430；到 c1024 以上要重新评估。

### 5.2 只改环境变量：`PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`（只在 D 上，需要先在 burst 上起栈）

- **机制**：每个流只有一个可扩展段，按页映射。请求变大时只追加映射差额，不会"每次新高都开一个新段"，正好对症。
- **收益**：保留 k18 / k20 的全部 KV（106.2–106.7 GiB，+11%），不需要 cushion。
- **风险**：
  - 和 `LD_PRELOAD=libhip_gem_alloc.so`、`VLLM_UVA_VMM=1`（两者都会拦截 HIP 的 VMM / 地址查询）以及镜像里 torch 版本对 ROCm 的支持程度都没有验证过。
  - 启动阶段的显存形态会变，profiling 出来的数字也会变。
  - 适合作为 k23 之后的第二个 arm，先在 burst 上做 bring-up，看 startup 和 M 行。

### 5.3 上游式修复（PR 方向，暂不排轮次）

- 把 `gpu_worker.py:1237-1252` 的预热行数改成 `min(T, S × (1 + num_spec_tokens))`，并且用接近运行时的采样参数（不是 `for_sampler_warmup` 的全套重参数）。
  - 不能直接把 hidden_states 扩到超过 S 行，因为 `_dummy_sampler_run` 会按行号 `add_request`，超过 max_num_reqs 会越界。需要按请求复制 (k+1) 行，构造 verify 形状的 input batch。
- 也可以在 profile 阶段补跑一次 verify 形状的 sampler，让 KV 自动扣掉这部分。
- 这样做语义最干净，但改动比 instr 大，等 k23 验证机制以后再做。

### 5.4 不改代码的退路（不推荐）

- **S=512 + GMU 0.92，或 `--kv-cache-memory-bytes` 约 97 GiB**：要多留 8–12 GiB 才能扛住碎片增长，而这个上限没有被观测到封顶（k20 崩溃时还在涨）。KV 收益相对 k11 不到 +2%。
- **S=768**：预热 768 行，缓存约 4.6 GiB；但 R 最多 3,072（受 T=4096 限制），c960 时实际约 1,900，不保证装得下。workspace 收益也只剩一半左右。不推荐。
- **结论**：不改代码就拿不到稳定的 KV 收益（除非 5.2 的 env 方案能起来）。

## 6. 置信度与未确证点

- **高置信**：
  - 崩溃是 D 卡被 torch 缓存吃满后 RCCL scratch 分配失败（日志原文 + telemetry）。
  - 增长部分是空闲缓存而不是常驻分配（allocated 恒定）。
  - 增长发生在 AgentX ramp、每 rank 请求数从约 150 涨到 300+ 的时候。
  - k11 和 S=512 的启动缓存余量是 6.0 vs 3.2–4.5 GiB。
- **中高置信**：增长的临时块是 eager 的 logits / sampler 块，大小按 R = reqs × (k+1) 缩放，S=512 的预热覆盖不到。
  - 支持证据：每个新 M 都有 eager lm_head 日志；vLLM 源码注释描述的正是这种失败模式；k11 / k15 / k18 / k20 的阈值都可以用"每行约 2.7 MB + 启动余量"统一解释，而用 ctx_sum 解释不通。
  - 没有逐块证据（没有 memory snapshot）。
- **待验证**：
  - 6 GiB cushion 是否充足（每行 2.7 MB 是从两个阈值点推出来的）。
  - 也可以在 k23 的第一轮把 `VPD_STEPLOG_MEM_EVERY` 调到 50，更细地观察 reserved。
  - 如果需要逐块确认，可以在 burst 上对 D 加 `torch.cuda.memory._record_memory_history()`，在 ramp 中 dump 一次 snapshot。

## 7. 新建文件

- `w/instr/d_alloc_cushion.py`、`w/instr/d_alloc_cushion.pth`：env 门控，`VPD_D_CUSHION_GIB`、`VPD_D_CUSHION_MIN_FREE_GIB`。py_compile 已通过。
- `w/arms/k23-k11-dmns512-cushion.sh`：= k11 + D `--max-num-seqs 512` + `EXTRA_INSTR d_alloc_cushion` + `VPD_D_CUSHION_GIB=6` + `DECODE_GMU=0.945`。`bash -n` 已通过。
