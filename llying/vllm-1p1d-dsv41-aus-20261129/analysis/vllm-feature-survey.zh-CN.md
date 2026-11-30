# vLLM / aiter / MoRI 上游特性调研：能否再提 AgentX 吞吐（DSV4.1-Flash 1P1D，MI355X，2026-11-30，只读分析）

基线：b07/b08（c14 + UMBP 800 GB，c832–c864，约 625k tok/s/GPU）。镜像 vLLM 快照 `vllm-src-9c1d45c2`（nightly 2026-11-19），aiter 0.1.29（`aiter-src-9c1d45c2`）。
上游查询：`gh search prs` / `gh pr view`（vllm-project/vllm，10-15 之后新建或 11-15 之后合并）。**ROCm/aiter、ROCm/mori 的 GitHub API 被 ROCm 组织的 SAML 拦截**，aiter 信息只来自网页搜索和 vLLM PR 里写明的依赖。

## 0. 结论

### 0.1 两个以前没算对的地方

1. **草稿长度 k 可以改，规则只固定"每个 k 对应的 AL"。**
   - InferenceX `docs/PR_REVIEW_CHECKLIST.md:69` 原文："A submission may choose any supported draft length, but it may not substitute a different acceptance target."
   - DSV4.1 golden 曲线（`deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml`，thinking_on）：k=1..5 的 AL 分别为 1.81 / 2.43 / 2.90 / 3.26 / 3.51。GLM 那边用户也确认过可以改（GLM a44 把 MTP 3 改成 4，+1.2%）。
   - 以前没做的理由是"草稿长度只影响 ITL"（glm52-mining G38），那是 P 受限时的结论。现在 D 是限制，结论不再成立。
   - D 步长拟合为 dt = 20.3 + 0.287·n ms，n 为每 rank 请求数，每请求 6 个 token；斜率部分占步长约 80%。
   - 斜率里大部分随"每请求 token 数（k+1）"线性变化：MoE token、mHC、Engram、稠密 GEMM、sparse MLA / indexer 的 query 行、RCCL 字节、DSpark 并行草稿都是。所以每个 verify token 的产出 AL/(k+1) 是关键：k=5 为 0.585，k=4 为 0.652，k=3 为 0.725。
2. **D 的 KV 只是次要杠杆。**
   - D 每 rank 吞吐 ∝ n·AL/(20.3 + 0.287n)。n 增加 20%（280 → 336），D 吞吐只增加约 3.4%。
   - 原因是步长的固定部分只占约 20%，而且每多一个请求，所有请求都要多等一份。
   - 把每请求成本压下来（第 1 名）以后，固定部分的占比变大，KV 的价值随之上升。所以 1、2、3 名要按这个顺序叠加。

### 0.2 排序后的前 10 名

| # | 项目 | 来源 / 状态 | 针对的瓶颈 | 预期（端到端，tok/s/GPU） | 代价 / 风险 |
|---|---|---|---|---|---|
| 1 | DSpark k=5 → 4 / 3（AL 取 golden 3.26 / 2.90） | 只改配置，规则允许 | D 每请求成本（0.287 ms/请求） | D 吞吐 +5–11%，端到端 +3–8%；交互性同时变好 | 低：只改参数；要过接受长度门禁 |
| 2 | D 显存回收：`--max-num-batched-tokens` 16384→4096、给 29.7 GiB"非 torch"显存拆账、`--max-model-len` 按 trace 上限收紧 | 快照已有参数 | D KV 容量 | D KV +4–10%，端到端 +0.5–2%（第 1 项之后更多） | 低：只改配置 + 一次 DEBUG 起栈 |
| 3 | V4.1 自带 KV 记录：528 B MXFP8 SWA 记录 + 288 B NVFP4 压缩记录（`nvfp4_ds_mla`） | vllm#57523（open，445 行），需回移植 | D KV、P GPU 前缀缓存、UMBP 有效容量、P→D 传输字节 | `fp8` 528 B：KV +9%；`nvfp4_ds_mla`：128K 上下文时 +26%；端到端 +2–5% | 中高：要放弃 aiter Triton sparse MLA + fp8_e4m3 这条路径；FP4 KV 要先确认规则 |
| 4 | P 改为"最短剩余 prefill 优先"（SJF）调度 | vllm#66705（open，412 行） | P 排队 → TTFT 均值（闭环吞吐） | +1–2% | 低中：Python 回移植 |
| 5 | D kernel 合集：`dsv4_topk` 用在 gfx950（已合并）、FlyDSL fp8 sparse MLA decode、FlyDSL mHC | vllm#65742（11-25 合并，不在快照）/ #68996（需 aiter#8366）/ #69017（需 aiter#8373） | D 的 other / sparse MLA / 路由 top-k | D 步长 −1–2%，端到端 +0.7–1.5% | 低（#65742 只改 Python）到中（aiter 依赖） |
| 6 | Q 的 RoPE + fp8 转换融进 sparse MLA prefill kernel | vllm#67800（open）+ aiter#7997（Triton，可直接覆盖） | P 的 sparse MLA / FullCache 段 | P 满步 −2–3%，端到端 +0.3–1%（第 1 项之后 P 更关键） | 中 |
| 7 | UMBP：命中 GPU 的块回写热度（`touch_gpu_hits`）、在途恢复与计算重叠 | vllm#70776 / #65597 / #70360（open），需要 MoRI `batch_touch` | P 现算（3.7%，trace 下限约 3.3%）、P 步内同步加载 | 现算 −0.1–0.2 个百分点，TTFT −5–8%，端到端 +0.5–1.5% | 中：依赖 MoRI 版本 |
| 8 | P 改 PP2：上游已有逐项修复 | vllm#64051 + #63617、#64642、#69577、#68559，加我们自己的 `dsv41_pp_aux2` | P 的 RCCL（21–28%）、DP 锁步 | P 吞吐 +15–25%，端到端 +3–8%（D 改好以后） | 很高：多周，多个 open PR 叠加 |
| 9 | aiter A4W4 stage-2 新 epilogue（`_ldspa`）/ FP8 stage-2 规约 | aiter#7769、#7940（日期未知） | P 的 gemm2（约 12%） | P −0.3–0.6% | 中：要换 aiter，收益小 |
| 10 | Engram：eager prefill 预取主机行；跨实例共享主机表 → UMBP 扩容 | vllm#64500（只支持 CUDA，要移植）/ #64082（open） | P Engram 查表（约 3%）/ 主机层容量 | +0.3–1% | 中 |

建议顺序：**1 → 2 → 3（先做 `fp8` 528 B，再做 nvfp4）→ 4/7（P 侧，第 1 项让 D 变快以后 P 会重新变成限制）→ 5/6 → 8**。每做完一项，都要在 c832–c928 重新扫并发找峰值。

---

## 1. 前 10 名详情

### #1 DSpark 草稿长度 k=5 → 4 / 3

- **是什么**：`--speculative-config` 里 `num_speculative_tokens` 改成 4 或 3，`synthetic_acceptance_length` 用 golden 曲线 thinking_on 那一行的值（k=4 用 3.26，k=3 用 2.90）。
  - 规则：`PR_REVIEW_CHECKLIST.md:69` 允许任选草稿长度；`AGENTS.md:90` 要求 AL 取 golden 曲线、不能写死别的值，并要过接受长度门禁（`infx/evals/EVALS.md` "speculative acceptance gate"）。
  - 所有 DSV4.1 recipe 都用 5，但那些多是交互性优先或 decode 不吃紧的点。
- **为什么有效**：
  - 设斜率中随 token 数变化的比例为 f，则 slope(k) = 0.287·[(1−f) + f·(k+1)/6]，D 每 rank 吞吐 T = n·AL/dt。
  - 按 n=280 计算，相对 k=5 的 D 吞吐：

    | f | k=4 | k=3 | k=2 |
    |---|---|---|---|
    | 1.0 | +7.3% | +12.7% | +15% |
    | 0.85 | +4.7% | +6.8% | — |
    | 0.7 | +2.4% | +1.6% | — |

  - f 越大，收益越大。按 D 的 profile 估计 f ≈ 0.85–0.95：路由 / 共享专家 / MoE GEMM 的 token 部分、mHC、Engram、sparse MLA 和 indexer 的 query 行、RCCL 字节、DSpark 并行草稿，都和 token 数成正比；只有元数据和采样里的逐请求开销例外。
  - 同时每 token 时延下降，例如 k=3 时 dt/AL 为 25.4 ms，k=5 为 28.7 ms，交互性约 +12%。
  - FULL 图上限按 token 算（1728），k=3 时可以覆盖 432 个请求。p90 340+ 请求时走 eager 的步会自然消失，不用再单独"把图加到 384"。
- **怎么测**（分两步，先测 f 再计分）：
  1. 同节点、同配置，只改 D 和 P 的 `num_speculative_tokens`（两边保持一致，DSpark 上下文 KV 走 Mooncake 传输）和 `GOLDEN_AL`。
     - leg.sh 里 SPEC 是写死的，可以在 arm 里往 D_ARGS_X / P_ARGS_X 再追加一个 `--speculative-config`，argparse 取最后一个。
     - 看 steplog-d 的 decode-only 拟合（固定部分、斜率），反推 f。
  2. f ≥ 0.8 时用 k=3 在 c864 / c928 计分；否则用 k=4。GATE=1，门禁看 gsm8k、needle 和接受长度门禁。
  - 显式设置 `max_decode_cudagraph_capture_requests`，避免图内存超出预期。
- **风险**：P 侧不受影响（草稿上下文 KV 与 k 无关）。k 太小时固定部分占比上升，所以要看实测斜率；k=2 只在 f ≈ 1 时才值得试。

### #2 D 显存回收（只改配置 + 拆账）

d02 的 decode.log：

```
Model loading took 150.82 GiB
Actual usage is 180.5 GiB for consumed memory (weights + non-torch), 10.22 GiB for peak activation, and 4.95 GiB for CUDAGraph memory ... Current kv cache memory in use is 82.87 GiB.
```

- 10.22 GiB 的"峰值激活"里包含图内存估计 5.31 GiB（`gpu_worker.py`：`peak_activation_memory = transient_peak_headroom + cudagraph_memory_estimate`），真正的激活约 4.9 GiB。P 在同样 16384 预算下是 5.16 GiB，两者一致。
- **(a) D `--max-num-batched-tokens 4096`**（GLM a6：+1.0%，1024 时崩过）。
  - D 实际每步最多约 340×6 ≈ 2k token。只有抢占重算会用到 16k 的分块。
  - 预期激活 4.9 → 约 1.5 GiB，KV 增加约 3.4 GiB（+4%）。
  - 同时把运行时峰值也降下来了。GMU 0.97 失败的原因正是运行时余量不够（16k 重算分块的激活加上 HIP scratch 增长），所以这一项比提高 GMU 安全。
  - 下限要大于 1728（FULL 图 token 上限）加上新请求的尾块。
- **(b) 给 29.7 GiB 的"非 torch"拆账**（P 和 D 都约 29 GiB，两边都没有 Engram 设备表）。
  - 用 `VLLM_LOGGING_LEVEL=DEBUG` 起一次栈（只起栈，不计分），打印 `profile_result` 的 non_torch / torch_peak 分项；加上分阶段的 `rocm-smi --showmeminfo vram`。
  - 嫌疑：RCCL 各通信组的缓冲区、aiter 自定义 AR / IPC 缓冲区、FlyDSL / MoE workspace（aiter#7363：16K 时每次约 2 GiB）、HIP 每个硬件队列的 scratch（`GPU_MAX_HW_QUEUES`，与 aux stream、Engram 后台 stream 的数量相乘）、`uva_vmm` 补丁。
  - 每回收 1 GiB，D KV +1.2%。
- **(c) `--max-model-len`**：现在是 1M。indexer / sparse MLA 的 prefill workspace（`get_max_prefill_buffer_size` = max_model_len × 8 × factor × 132 B，再除以压缩比）以及 decode logits 的宽度都按它来定。
  - 抽样的 702 个请求里 ISL 最大 495,702、p99 约 41 万、中位 11.6 万。
  - 必须先用整份 trace 确认最大值，才能收紧到 524288。若 trace 里有超过 512K 的请求，就不能做。
- **不做**：在 ROCm + Mooncake 上用 extensible KV（`vllm/config/vllm.py:3436`：ROCm 上 RDMA 不能注册驱动映射内存；#68357 只放开了 NVIDIA peermem）。GMU 0.97（已失败）。
- **预期**：KV +4–10%。按 0.1.2 节的模型，端到端 +0.5–2%；第 1 项做完后更多。

### #3 V4.1 自带 KV 记录（vllm#57523，open，11-20 更新）

- **内容**：gfx950 改写 V4.1 的 528 B MXFP8 记录（原来是 584 B 的 V4 记录）；`--kv-cache-dtype nvfp4_ds_mla` 把压缩缓存存成 288 B 的 NVFP4，SWA 保持 528 B。
  - PR 实测（MI355X，TP4）：KV token 数在 8K–32K 上下文时 +9.1% / +19.7%，128K 时 +9.1% / +25.7%，256K 时 +31.7%。
  - GSM8K：fp8 528 B 为 −0.10 pt，nvfp4 为 −0.34 pt，置信区间都包含 0。
  - TPOT：fp8 528 B 持平，nvfp4 +1–3%。
- **为什么对我们特别有利**：
  - 一次改动同时扩大 D KV、P GPU 前缀缓存、UMBP 有效容量（同样 800 GB 能装下约 +20% 的 token），并减少 Mooncake / UMBP 的传输字节。
  - 我们的中位上下文约 12 万 token，正好在收益大的区间。
- **冲突**：
  - PR 规定"aiter 真正负责 attention 时 gfx950 保持 584 B 记录"，`nvfp4_ds_mla` 也会关掉 aiter。
  - 而我们现在用的是 `VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True` + `fp8_e4m3`（vllm#66036 的逐张量 fp8 行）。
  - 所以要换回 vLLM 自己的 gfx950 Triton sparse decode tile 和 prefill gather。要先单独测 D 的 sparse MLA（约占 4%）和 P 的 prefill attention（约占 6%）会不会变慢。
- **规则**：
  - fp8 528 B 没有问题。
  - FP4 KV：InferenceX MODELS.md（Kimi K3.1 的 week-1 精度规则）写的是"FP4 only if the native checkpoint ships an FP4 KV cache"。NVFP4 压缩记录是 DeepSeek-V4.1 自己的 KV 格式，并且 InferenceX 里 TileRT GB300 的 DSV4.1 disagg recipe 就用了 `kv-cache-dtype: nvfp4_ds_mla`（`multi_node/srt-slurm-recipes/dsv41flash/tilert/gb300-fp4/agentx/disagg-tp-variants.yaml:50`）。
  - 但仍需向 InferenceX 确认 DSV4.1 适用这条规则后才能计分。
- **怎么测**：
  1. 回移植到快照（10 个文件，ROCm 分支 + Triton kernel，都不需要重编 C++）。
  2. 单元测试 `test_rocm_triton_attn_dsv4.py`，再做 D 的 sparse MLA kernel 对比（528 B / 288 B 记录对 aiter fp8_e4m3）。
  3. 起栈看 "GPU KV cache size"。
  4. GATE=1，逐项计分：先 `fp8`（528 B）再 `nvfp4_ds_mla`，P 和 D 必须一致。
- **预期**：KV +9–26%，UMBP 和 P 缓存同步受益。端到端 +2–5%，扣掉 attention kernel 可能的退化。

### #4 P 改为 shortest_prefill_first（vllm#66705，open）

- **内容**：`--scheduling-policy shortest_prefill_first`。在 KV connector 查找完成的请求里（包括外部命中为 0 的），按剩余未命中 token 从少到多排序；只在已知长度的请求之间换位置，不会越过未知的请求。作者明确针对"多轮 + 外部 KV 层的 agentic 编码"。
- **为什么**：
  - 闭环下 TTFT 均值直接进入吞吐。c832–c864 时 P 排队 p90 为 50–130，现算量是重尾分布（p50 约 1.8k，冷启动十几万）。
  - FCFS 下少数长 prefill 决定了大批短请求的 TTFT。SJF 降低平均等待（长请求的尾部变差，但不影响计分）。
  - 和已有 `--cache-aware-admission-window` 的区别：那个只看 GPU 命中；#66558 让它也计入 connector 命中，可以作为备选。
- **怎么测**：
  - 回移植（412 行，scheduler 一个文件加测试）。
  - P 加 `--scheduling-policy shortest_prefill_first`。需要 MultiConnector 下 UMBP 的查找先完成，否则请求保持原位，要看日志里实际被排序的比例。
  - 判据：TTFT 均值 / p50 下降，P 每步 token 数不变。
- **预期**：TTFT 均值 −15–30%，端到端 +1–2%。

### #5 D kernel 合集

- **vllm#65742**（11-25 合并，不在快照；快照里 `dsv4_topk.py:23` 仍要求 `is_cuda()`）：
  - DSV4 路由 top-k 在 gfx950 上改走单 kernel 的 Triton `dsv4_topk`。只改 Python（107 行）。
  - 每次调用 8.6–10 µs → 3.2–3.7 µs；PR 实测 DP8 decode 步 −0.5–0.8 ms（0.7–1.7%）。
  - 专家 id 只在 2 ulp 以内的近似并列时不同。
  - 测法：直接覆盖文件，看 D 步拟合的固定部分。
- **vllm#68996**（open，需 aiter#8366）：
  - fp8_e4m3 的 sparse MLA decode 改走 FlyDSL kernel，6–2048 行快 1.08–1.26 倍。我们正好在这条路径上，D 每 rank 每步约 1.8k 行，收益约 0.4–0.7 ms/步。
  - 开关 `VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA_FP8_DECODE=1`。FlyDSL 是 Python DSL，aiter 那部分可以覆盖安装，但要核对镜像里的 FlyDSL 版本。
  - 注意：如果做了 #3 的 nvfp4，这一项就用不上。
- **vllm#69017**（open，需 aiter#8373）：
  - mHC 的 seam 和步末尾段改走 FlyDSL。seam 只在 160–256 行时快 1.15 倍；DSpark 辅助层在 384–1024 行时快 1.5–1.8 倍；步末尾段快 2–2.4 倍（≤1024 行）。
  - 我们 D 每 rank 约 1.5–2k 行，已超出它测过的范围，收益不确定，排在本组最后。做了 #1 之后行数会下降，更接近它的有效区间。
- **合计**：D 步长 −1–2%（约 1–2 ms）。

### #6 Q 的 RoPE + fp8 转换融进 sparse MLA prefill kernel（vllm#67800 + aiter#7997）

- **内容**：fp8_e4m3 路径上，≥2048 token 的步由 aiter `sparse_mla_fwd` 自己做 Q 的旋转和 fp8 转换，去掉 `fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert` 里那一遍完整的 Q 处理。
  - DEP8 实测：每个 attention 块 7473 → 6968 µs；32K token/rank 时每层省 355–422 µs。
- **我们**：P 每步 16k token 分给两个 rank，估计每层省约 0.18–0.2 ms，43 层合计约 8 ms，P 满步约 −3%（250–270 ms）。
  - 快照的 `sparse_mla_fwd` 还没有 `q_rope_positions` 参数。aiter 这部分是 Triton（`aiter/ops/triton/attention/sparse_mla.py`），可以作为 Python 覆盖，不用重编。
- **怎么测**：覆盖 aiter#7997 的 Triton 文件和 vLLM 的 363 行；只开 P；比较 P 满步拟合（@0.5 Mtok）；GATE 看 gsm8k。
- **注意**：与 #3 冲突（#3 关掉了 aiter sparse MLA），二选一或者先做 #6。

### #7 UMBP：热度回写与在途恢复

- **vllm#70776 `touch_gpu_hits`**（11-30，open）：
  - 写穿模式下，GPU 一直命中的前缀在 UMBP 池里得不到访问，会老化并比更冷的块先被逐出；等 GPU 也逐出它时只能现算。这正是"现算 3.7% 对 trace 下限约 3.3%"里那 0.4 个百分点的主要嫌疑之一。
  - 选项 `kv_connector_extra_config.touch_gpu_hits=true`，需要 MoRI 支持 `batch_touch`。
- **vllm#70360**：在查找和加载之间被逐出的块会让请求失败（默认 `kv_load_failure_policy=fail`），这个 PR 只 touch 实际加载的对象，并把命中截到丢失之前（需要 ROCm/mori#1110）。主要是稳定性修复。
- **vllm#65597**：快照里 UMBP 的 `get_num_new_matched_tokens` 返回 `(n, False)`，也就是同步加载。这个 PR 让恢复直接写进已分配的 HBM 块、与当前批次并行；Kimi-K3 实测 TTFT 均值 −8–13%。
  - 我们约 21.8% 的 prompt token 来自 UMBP。LOG 里 a07 记录过"P 排队时间多半在等 UMBP 加载，待查"。
- **怎么测**：
  1. 先查镜像里 MoRI 有没有 `batch_touch`（UMBP standalone 服务端）。
  2. 两个开关分别做单变量。
  3. 判据：`prompt_tokens_by_source` 里现算比例下降、"UMBP 命中 / GPU 未命中"比例上升、P 排队时间下降。
- **预期**：端到端 +0.5–1.5%。与正在测的 lazy_offload 不冲突，但要分开测。

### #8 P 改 PP2（上游修复已基本覆盖 LESSONS 7 里的阻碍）

| LESSONS 里的阻碍 | 上游对应 |
|---|---|
| ③ stage 1 从 bounded replay 切点开始时 residual 为空 | #64051（ROCm，依赖 #63617 / #63615 的 allocate_kv_cache 修复） |
| Engram 层位于 stage 起点 | #64642（`VLLM_PP_LAYER_PARTITION=14,26` 在 MI355X 上能起栈） |
| ① Mooncake `shared-group set mismatch`（14/26 切分） | #69577（P 是 PP、D 是 TP 时按层名对齐 SWA 视图） |
| UMBP 不支持 PP | #68559（standalone 模式；某个 stage 完全没有某个缓存组的布局仍不支持，要核对 DSV4.1 的 indexer 组分布） |
| ④ DSpark 辅助隐状态 | 我们已有 `instr/dsv41_pp_aux2.py`；上游 #63321 只做了 NVIDIA |

- **收益**：沿用 glm52-mining ⑧ 的估计，P 吞吐 +15–25%（去掉每层 AG/RS 和 DP 互等，前缀缓存不再按会话拆成两份）。在 #1–#3 让 D 变快以后，P 会重新成为限制，端到端 +3–8%。
- **代价**：多周，要叠 5 个以上 open PR。PP 不节省权重显存（LESSONS ⑤）。建议在 #1–#7 之后、并且 P 重新饱和时再投入。

### #9 aiter A4W4 stage-2 epilogue 更新

- aiter#7769：为 FlyDSL A4W4 stage-2 加 `_ldspa` scatter epilogue（经 LDS 暂存，16 B 非时序写），输出逐位相同；在 M3.1 的形状（inter 768）上 stage-2 快 4–5.5%。
- aiter#7940：大规模 FP8 stage-2 规约改用流式加载。
- 我们在 gemm2-variants 里测过：scatter bf16 t128x256 为 x0.99（20k 时 x0.95）。加上 `_ldspa` 后大约 x1.03，只比现用的 atomic 略好；gemm2 占 P 约 12%，所以 P 只 −0.3–0.6%。
- 测法：只换 aiter 的 FlyDSL kernel，复用 `instr/p_gemm2_variant.py` 改 kernel 名做微基准；在引擎里收益可能更小（b03 的教训）。

### #10 Engram

- **vllm#64500**：用后台线程为 eager prefill 预取主机表行，`--engram-config.host_prefetch_threads N`。
  - 目前只支持 CUDA，要求 `dp_shared_memory=True`（我们满足）。P 关图以后是 eager，正好匹配。
  - P Engram 查表约 3%（d01 慢节点上 4.8 倍），预取最多藏掉一大半，P −1–2%。需要移植到 ROCm（UVA 读主机内存的路径相同，Numba worker 与平台无关）。
- **vllm#64082**：让 P 和 D 两条 leg 共用一份 Engram 主机表，省 189 GiB 主机内存，UMBP 可以从 800 扩到约 1.0 TB。
  - InferenceX 规则允许 4/8 GPU 的配置用 1.5 TB；TTM 上限约 1.62 TB。
  - 现算离下限只剩约 0.4 个百分点，收益有限，与 #7 合在一起看。

---

## 2. 看过但不建议 / 不适用

| 项 | 结论 | 理由 |
|---|---|---|
| vllm#70191（DP 同步后补满 DSpark 验证预算） | 不适用 | 我们 D 每请求已经验证全部 5 个草稿（6 token），没有空余预算可补 |
| vllm#70461（Mooncake 发送端队头阻塞） | 不适用 | Rust router 串行下发（`INFERA_VLLM_MOONCAKE_SERIAL=1`），拉取时 prefill 已完成，`ready.wait()` 不阻塞 |
| vllm#66842（DSV4.1 eager PCP，已合并） | 不可用 | 启动时拒绝 spec decode、KV transfer、前缀缓存 |
| vllm#66671（`--independent-data-parallel`） | 不可行 | 整模型约 290 GiB，单卡装不下 |
| vllm#64428（DP MoE combine 改走 QuickReduce INT4） | 规则风险 | InferenceX 禁止新模型用整数量化 all-reduce（DSV4.1 是否在豁免名单里没有确认）；我们的 FP8 combine 已经拿到大部分收益 |
| vllm#68357 extensible KV | 不适用 | 只放开 NVIDIA peermem；ROCm + Mooncake 仍被 `vllm/config/vllm.py:3436` 拒绝 |
| vllm#69511（WO_A cos/sin 缓存共享，单卡省 5 GiB） | 不适用 | 只在 DeepSeek-V4 且 `VLLM_ROCM_USE_AITER_FP8BMM=1` 时生效；我们是 V4.1，也没开 FP8BMM |
| vllm#63326 / #66726（Engram WKV 链重叠 / 查表直接写 MXFP8） | 不适用 | 前者要求 TP>1；后者走 FlashInfer MXFP8（NVIDIA） |
| vllm#65655（跨 DP 的 prefill 延迟器，`--prefill-schedule-policy delayer`） | 低优先 | 面向聚合式 DEP8；我们的 D 只准入 KV 已到的请求，D_PSI 的节奏在两个 rank 上本来就对齐 |
| vllm#63079（KV 紧张时跳过草稿而不是抢占） / D 开前缀缓存 / `--watermark` | 低 | c864 每小时 8–9 次抢占，重算约占 D 时间 0.7%；GLM a2 的 +4.2% 来自远高于此的抢占率 |
| vllm#70647 / #69881 / #67547（块内前缀命中 `--prefix-match-unit`） | 低 | block 128 时每轮边界损失约 64 token，约占每请求现算 5.5k 的 1%；DSpark 草稿窗口在合入 #70647 之前会拒绝显式设置 |
| vllm#69441 / #65613（Mooncake 传输压缩 / 逐层传输） | 低 | P→D 传输不是瓶颈；TTFT 的大头是 P 排队 |
| decode 图扩到 384 | 被 #1 覆盖 | k=3 时图上限 1728 token 能覆盖 432 个请求，不额外占显存 |
| `--max-num-inflight-kv-loads` | 不适用 | D 的限制是 KV 块数，不是 `max_num_seqs` |
| MegaMoE / EPLB（#70258、#69097、#68998） | 不适用 | EP2 MegaMoE 已测 −35%；静态 EPLB 被规则禁止 |

---

## 3. 可信度与边界

- #1 的收益取决于斜率里随 token 变化的比例 f，必须先做一次 D steplog 对照，不能只凭本文的估计。
- #2(b) 的 29.7 GiB 构成未知，回收量从 0 到十几 GiB 都有可能。
- #3 的 KV 增幅来自 PR 作者的 TP4 测量；我们是 DP2 + MoE TP2，组打包可能不同，以起栈日志的 "GPU KV cache size" 为准。
- aiter / MoRI PR 的合并状态和日期无法用 gh 查询（SAML）。aiter#8366、#8373、#7997、#7769、#7940 以 vLLM PR 描述和网页搜索结果为准。
- 用到的快照位置：`vllm/config/scheduler.py`（准入相关参数）、`vllm/config/cache.py:205`（`prefix_match_unit`）、`:397`（extensible KV）、`vllm/models/deepseek_v41/attention.py:203-227, 600-625`（KV 记录宽度）、`vllm/v1/attention/backends/mla/indexer.py:894`（按 max_model_len 定大小的 workspace）、`vllm/distributed/kv_transfer/kv_connector/v1/umbp/scheduler.py:285-289, 480-516`（lazy_offload / partial hash / 同步加载）、`vllm/model_executor/layers/fused_moe/router/dsv4_topk.py:23`。
- 数据：`w/logs/d02-c14-dseg-c832-n06/{decode,prefill}.log`（显存账）、`agentx-c832/result/conc_832/aiperf_artifacts/profile_export.jsonl`（ISL 抽样）、InferenceX `golden_al_distribution/`、`docs/MODELS.md`、`docs/PR_REVIEW_CHECKLIST.md`。

## 来源

- vLLM PR：[#57523](https://github.com/vllm-project/vllm/pull/57523)、[#66705](https://github.com/vllm-project/vllm/pull/66705)、[#65742](https://github.com/vllm-project/vllm/pull/65742)、[#68996](https://github.com/vllm-project/vllm/pull/68996)、[#69017](https://github.com/vllm-project/vllm/pull/69017)、[#67800](https://github.com/vllm-project/vllm/pull/67800)、[#70776](https://github.com/vllm-project/vllm/pull/70776)、[#70360](https://github.com/vllm-project/vllm/pull/70360)、[#65597](https://github.com/vllm-project/vllm/pull/65597)、[#64051](https://github.com/vllm-project/vllm/pull/64051)、[#64642](https://github.com/vllm-project/vllm/pull/64642)、[#69577](https://github.com/vllm-project/vllm/pull/69577)、[#68559](https://github.com/vllm-project/vllm/pull/68559)、[#63321](https://github.com/vllm-project/vllm/pull/63321)、[#64500](https://github.com/vllm-project/vllm/pull/64500)、[#64082](https://github.com/vllm-project/vllm/pull/64082)、[#66558](https://github.com/vllm-project/vllm/pull/66558)、[#70191](https://github.com/vllm-project/vllm/pull/70191)、[#70461](https://github.com/vllm-project/vllm/pull/70461)、[#66842](https://github.com/vllm-project/vllm/pull/66842)、[#64428](https://github.com/vllm-project/vllm/pull/64428)、[#68357](https://github.com/vllm-project/vllm/pull/68357)、[#69511](https://github.com/vllm-project/vllm/pull/69511)、[#65655](https://github.com/vllm-project/vllm/pull/65655)、[#69752](https://github.com/vllm-project/vllm/pull/69752)
- aiter PR（网页搜索）：[#7769](https://github.com/ROCm/aiter/pull/7769)、[#7940](https://github.com/ROCm/aiter/pull/7940)、[#7363](https://github.com/ROCm/aiter/pull/7363)、[#7706](https://github.com/ROCm/aiter/pull/7706)
