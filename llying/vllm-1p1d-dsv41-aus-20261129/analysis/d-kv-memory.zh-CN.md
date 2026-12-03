# D 侧 KV 显存：还能从哪里挖（k10 @ c960，镜像 9c1d45c2，不改 max-model-len）

日期 12-03。只读分析：日志 + 源码快照 `/home/liyingli/bench_agentx/baseline/src-snapshots/vllm-9c1d45c2/`（下文路径都相对 `vllm/`）。
没有上机。GMU 0.96（k13）已经在队列里，本文不再重复。

## 0. 结论

- **之前以为 D 有约 16 GiB "加载时的非 torch 显存"，这个判断是错的。**
  - DEBUG 起栈（cr-burst2-003）显示：profiling 期间 torch 峰值增加了 20.11 GiB，但瞬时余量只有 1.59 GiB。也就是说，profiling run 之后有 **18.5 GiB 是 torch 常驻分配**。
  - 其中 **18.0 GiB 是同一块 buffer**：lane 0 的 WorkspaceManager 里，mxfp4 indexer 的 decode logits 工作区。
  - 真正的非 torch 部分（RCCL、aiter AR、Mooncake、HIP），在 HIP 初始化之后最多只增长约 1.9 GiB。调 RCCL / aiter 的环境变量几乎拿不回什么。
- **这块工作区的行数是 `rows = min(max_num_batched_tokens, max_num_seqs × (k+1))`**，现在是 `min(4096, 1024×5) = 4096` 行。
  - 宽度由 max_model_len 决定：layer 20 是 ratio=1 的候选源层，每行 1,048,576 个 fp32，再加 1/8 的块分数。
  - 所以每行 4.5 MiB，4096 行就是 18.0 GiB。
  - 实际运行时一步最多只有 424 个请求 × 5 = 2120 行。**大约 7–8 GiB 是白占的。**
- **只改一个参数就能回收约 8 GiB**，D KV 从 95.2 GiB 增加到约 103 GiB（+8%）：
  1. **k15：D `--max-num-seqs 512`**（推荐）。
  2. **k16：D `--max-num-batched-tokens 2304`**。
  - 两者机制相同，选其中一个即可，叠加几乎没有额外收益。
  - 这两项不改变运行时的物理余量（见第 3 节），所以和 GMU 0.96 是两个独立的收益，可以叠加。
- **历史数据完全吻合这个公式**（AUS 和 crusoe 的 decode.log，见第 1 节）：
  - k=5→4（T=16384）：省 4.9 GiB，公式预测 4.5 GiB。
  - T=16384→4096（k=4）：省 4.2 GiB，公式预测 4.5 GiB。
  - k=4→3（T=4096）：省 0.3 GiB，公式预测 0。

## 1. 账本

### k10 每个 decode rank 的显存

来源：A/130 decode.log:1003-1161。

| 项 | GiB | 说明 |
|---|---|---|
| HIP 初始化（baseline 之前） | 4.19 | worker init 快照里 non_torch 3.97 |
| 权重（"Model loading took"） | 150.15 | 含约 0.4 GiB 与 T 成正比的加载期 buffer |
| profiling 后常驻（consumed − 权重） | 20.91 | 其中 18.0 是 indexer 工作区，0.27 是 lane-1 草稿 prefill 预留，约 2 GiB 是 DraftLogitsCache 和 penalties 等 runner buffer |
| 瞬时峰值余量 | 约 1.6 | 7.3 − 5.71（图内存估计） |
| CUDA 图 | 6.2 | 实测，估计值是 5.71 |
| KV | 95.22 | 62,279,420 token |

### 运行时物理余量

- 来源：steplog-d 里的 `#M` 记录，torch.cuda.mem_get_info。
- 两个 rank 整个运行期间的空闲显存最小值是 4.90 / 4.96 GiB。
- host-telemetry 显示 decode 卡的 VRAM 用量是 281 GiB。
- GMU 0.96 会再占掉 2.88 GiB，剩下约 2 GiB。k13 需要盯住 OOM。

### 不同配置的实测

| 配置 | T | k | consumed | 权重 | KV |
|---|---|---|---|---|---|
| AUS a/b 系列 | 16384 | 5 | 180.5 | 150.82 | 82.1–82.9 |
| AUS d04–e05 | 16384 | 4 | 175.63 | 150.58 | 87.57 |
| c30 / k10 | 4096 | 4 | 170.6–171.1 | 150.15 | 96.47 / 95.22 |
| k11 | 4096 | 3 | 170.2–170.7 | — | 95.91 |

- 行数从 6144（16384, k5）→ 5120（16384, k4）→ 4096（4096, k4 / k3）。每少 1024 行省 4.5 GiB，和上表的变化一致。
- 这也说明 c30 当时把 T 从 16384 降到 4096 带来的 KV 收益，有一半来自这个工作区，另一半来自瞬时激活。

## 2. 机制（源码）

### 工作区怎么分配

- `v1/worker/workspace.py:256-315`：每个 (ubatch, lane) 只有一块 uint8 buffer，大小取所有 `get_simultaneous` 请求里的最大值（高水位，不是求和）。
- profiling 结束后 buffer 被锁定，之后只能复用，不能再增长。
- dspark 使用独立的 lane 1（`spec_decode/dspark/config.py:37`，`gpu_worker.py:157-161`），但草稿层没有 indexer，所以 lane 1 很小。

### indexer 的预留

- `v1/attention/ops/rocm_paged_mxfp4_indexer.py:260-290` 的 `reserve_rocm_mxfp4_indexer_workspace` 预留 `((rows, logits_width), fp32)`。候选源层还要加 `(rows, width/8)` 的块分数。
- `rows` 由 `_max_decode_logits_rows` 计算（`v1/attention/ops/rocm_aiter_mla_sparse.py:1324-1347`），等于 `min(T, S·(1+k))`。
- 宽度是 `max_model_len // compress_ratio`（`models/deepseek_v41/attention.py:1509`）。
- V4.1 的 compress_ratios 是：layer 2–19 为 2，layer 20–39 为 1，草稿层为 0。
- 所以最大的请求来自 layer 20：4096 × 1M × 4 B × 1.125 = 18.0 GiB。

### 为什么降行数是安全的

- 运行时 decode logits 需要的行数等于这一步的 decode token 数，不会超过 S×(k+1)，也不会超过 T。
- 代码本身就是按这个上界来预留的，降低 S 或 T 不会让运行时请求超出已锁定的 buffer。

### 其他和 S 相关的 buffer（顺带变小）

| buffer | 位置 | 大小（S=1024） |
|---|---|---|
| DraftLogitsCache | `v1/worker/gpu/spec_decode/draft_logits.py:135` | S×k×V fp32 = 1.97 GiB（我们用 `draft_sample_method=probabilistic`，所以确实会分配） |
| penalties | `sample/penalties.py:47` | S×V int32 = 0.5 GiB |
| structured-output bitmask | — | 约 80 MiB |
| block tables | `gpu/block_table.py:83` | S×L/128×4 B×2 |

### 不可调或不值得调的项

- **L 宽度**：没有环境变量或 CLI 参数能改。`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` 只影响瞬时的 prefill logits（约 576 MiB）。`indexer_sparse_logits` 不影响这里的预留。
  - 运行时 FULL 图里的消费层其实只需要 rows×16384，但要缩小这部分得改代码。可以作为后续 .pth 补丁的方向：让 layer 20 以外的预留按 16384 宽，不过高水位仍然由 layer 20 决定，收益有限。
- **`sparse_mla_prefill_workspace_factor`**：max_model_len 为 1M 时已经是最小值 2（`config/attention.py:182-189`），而且 mxfp4 indexer 路径不用它。
- **UvaBuffer**（S×L int32 = 4 GiB）：已经被 `VLLM_UVA_VMM` 放到主机内存，不占 GPU。

## 3. 选项排序

| # | 选项 | 每 rank 收益 | 风险 | 验证 |
|---|---|---|---|---|
| 1 | **D `--max-num-seqs 512`**（k15） | 约 −8 GiB 非 KV：工作区 −6.75，DraftLogits −0.99，penalties −0.25，其余约 −0.2。KV +8% | 单 rank 运行请求硬上限 512。A/130 峰值 424，c960 时每 rank 理论最多 480，不会触顶；以后把并发扫到 c1024 以上时要重新评估。图上限 458 < 512，不受影响 | "Available KV cache memory" 约 103 GiB；"GPU KV cache size" 约 67–68M token；"Actual usage is" consumed 约 163 GiB；steplog reqs 不卡在 512；没有 workspace locked 的断言 |
| 2 | **D `--max-num-batched-tokens 2304`**（k16） | 约 −8 GiB：工作区 −7.9，lane 1 和加载期 buffer −0.2 | 每步最多 460 个请求；本地重算的分块被压到约 400–500 token（A/130 rank1 有一次约 240k token 的重算用了 104 个 4096 步，改后约 500 步，都是 eager 步）。T 必须 ≥ 2304，否则 458 请求的图会被裁掉（`config/vllm.py:2631`） | 同上，再看 steplog 中 big_toks > 0 的步 |
| 3 | 两者都改，或 S=464 | 比单改再多约 1 GiB（行数 2320，DraftLogits 再降） | 违反一次只改一个变量的原则；S 太贴近图上限 | 等 1 或 2 落地后再决定 |
| 4 | `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` 或显式 `--kv-cache-memory` | +5.7 GiB 或任意值 | **本质上就是调 GMU**：等效 GMU 约 0.97。运行时物理余量只有 4.9 GiB，和 GMU 0.96 一起用会吃光余量，b06 的 0.97 就在约 70 分钟后崩了。不推荐单独做。如果 k15 之后还想挤，用 `--kv-cache-memory` 精确给定比改 GMU 更可控 | — |
| 5 | RCCL `NCCL_BUFFSIZE`、aiter 自定义 AR、Mooncake、HIP 队列 | ≤ 1.9 GiB 上限，实际可能 < 0.5 | 低收益 | 不建议排轮次 |
| 6 | prefix caching / block size | D 不开 prefix cache 是对的（KV 都来自 P）；block 128 的尾块浪费约 64 token/请求，占比 < 0.1% | — | 不做 |
| 7 | 降 k（k11, k=3） | T=4096 时工作区行数不变，只省约 0.3 GiB；k=3 和 S=512 叠加的话行数是 2048 | 另一个变量，已经在测 | — |

## 4. 注意事项和尚未解决的风险

- **两个 arm 只在 D 侧改参数，P 不动。** S=512 会让 dspark 的 `max_num_active_seqs` 上限变成 min(512, T//k=1024) = 512，草稿 pass 不受影响。
- **Mooncake 和 sparse MLA 路径的分歧。** 子 agent 的阅读认为，如果 MooncakeConnector 没有声明 canonical，`VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA` 会被忽略，并多出一个 4.27 GiB 的 prefill gather 预留。
  - 但 A/130 decode.log 里没有出现 "is ignored" 警告，而且 infera 的 gem_mooncake 设了 `canonical_kv:true`。
  - 无论哪种情况，这个预留都被 18 GiB 的高水位吸收了。降到 11.25 GiB 以后仍然被吸收，所以不影响结论。
  - 只有在把行数降到约 950 以下时才需要再核对。
- **扩大 KV 之后，Mooncake 注册的显存也会变大。** 现在是 97 个 1 GiB 的块，改后约 104 个，问题不大。
- **扩大 KV 之后，D 的运行请求数会上升。** 每步 decode 时间按 21.9 ms + 0.225 ms × 请求数增长。+8% KV 大约对应 +25 个请求，每步多约 6 ms。这是 c960 下我们想要的方向，但需要看端到端结果。
- **如果想先单独确认 18 GiB 这个数，** 可以在 burst 上起一次栈、加 `VLLM_DEBUG_WORKSPACE=1`，日志会打印 "Resized workspace ... MB"。不过公式已经被 4 组历史数据交叉验证过，可以直接跑 k15，不必为此单独排一轮。
