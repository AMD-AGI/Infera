# vLLM 补丁 review 文档（GLM-5.2 P4D4 recipe，nightly de7cf7f8）

recipe 镜像（Infera `deploy/docker/Dockerfile.vllm.glm52`，即本目录的 `series-C1.txt` 去掉 #7）里的 11 个 vLLM 补丁，
每个都是对应 PR 的 `gh pr diff` 原样（11-30 重新比对过）。本文给 review 用：每个 PR 解决什么、改了什么、怎么验证的、收益、风险和 review 要点、转上游前还缺什么。
fork PR 指 llying-001/vllm 上的 draft PR，base 是 de7cf7f8（或它所叠加的补丁）。

## 0. 总表

| # | PR | 作者 | 内容 | 改数值？ | 单项收益（实测） | 改动量 | 建议 review 顺序 | 转上游方式 |
|---|---|---|---|---|---|---|---|---|
| 1 | [vllm#61985](https://github.com/vllm-project/vllm/pull/61985) | whx-sjtu | MXFP4 indexer K cache | **改**（indexer 量化） | v0.34 上成对约 +0.4–1.0%（扣除真实接受影响），KV +2.9% | +883 行 diff | 不需要我们 review（他人 PR） | 等作者合入 |
| 2 | [fork#12](https://github.com/llying-001/vllm/pull/12) | 我们 | 叠在 #61985 上：MTP 草稿层保持 FP8 indexer cache | 让草稿回到原精度 | —（规则要求） | +17 / −1 | **1（最小）** | 给 #61985 作者提建议，或 #61985 合入后开 follow-up |
| 3 | [fork#11](https://github.com/llying-001/vllm/pull/11) | NickLucche（#58710），我们 rebase | 去掉 AITER sparse-MLA 元数据里 `seq_lens` 的 D2H 同步 | 不改 | v0.34 上 sync skip 整项 +9.1%（GPU 忙碌 83–92% → 99.7%；当时含另一半同步，main 已去掉） | +131 / −3 | 3 | 请 #58710 作者 rebase（我们只解决了测试冲突） |
| 4 | [vllm#69540](https://github.com/vllm-project/vllm/pull/69540) | dorado269 | CPU KV LRU 去掉 O(n) 堆重建 | 不改 | 与 #68845 合计 +0.3%（波动内），TTFT p90 4.07 → 3.73 s；1 TiB 层每小时 54 次共 110 s 的停顿消失 | +918 行 diff | 不需要 | 等作者；**注意 head 已从 `f4966668` 变到 `fc0d568a`**，镜像固定在前者 |
| 5 | [vllm#68845](https://github.com/vllm-project/vllm/pull/68845) | Alex-ai-future | CPU 层命中区间合并 | 不改 | 见上（140k 命中准入 25 → 16 ms） | +58 行 diff | 不需要 | 等作者 |
| 6 | [vllm#69616](https://github.com/vllm-project/vllm/pull/69616) | 我们（已在上游） | DP + EP + AITER 融合共享专家时共享专家每 token 只算一次 | 修正确性 | 正确性：GSM8K 0/200 → 196/200（DP4 + EP） | +90 / −2 | 已提交上游，等 reviewer | 已是上游 PR（REVIEW_REQUIRED） |
| 7 | [fork#13](https://github.com/llying-001/vllm/pull/13) | 我们 | 恢复 #48247 的判断：AITER DP AG/RS 只用于"为 uniform batch 捕获的 FULL graph"，判断依据改成捕获时的 descriptor，覆盖所有 graph manager（主模型、草稿、DBO）和所有 cudagraph 模式（12-01 重写；镜像里是旧版） | 不改 | GLM-5.2 聚合 decode（DP4 MTP3，64K 入）单项 A/B：每步 −2.0% 至 −3.1%（main），−2.7%（v0.34）；P4D4 里没有单独对照 | +43 / −6（另加测试 2 个） | **2** | 直接开上游 PR（取代 fork#1） |
| 8 | [fork#14](https://github.com/llying-001/vllm/pull/14) | lobo235（#60909 第一个提交），我们 cherry-pick | 长期锁页的主机缓冲按精确大小分配，含 CPU KV 层 | 不改 | 1.9 TB CPU 层的每块锁页内存不再被向上取整到 2 的幂；吞吐未单独测 | +427 / −26 | 4 | 和 #60909 作者商量：他最新 head 去掉了 KV offload 那一半，改走 #69254（注册内存）；我们需要这一半 |
| 9 | [fork#15](https://github.com/llying-001/vllm/pull/15) | 我们 | MoE 分发前先量化成 MXFP4 再 all-gather | 不改（量化前后逐字节相同） | v0.34 +0.6%（hidden all-gather 20–29 → 5–8 µs） | +361 / −8 | **5（新路径，细看）** | 开上游 PR；先补 nightly 上的单项 A/B |
| 10 | [fork#16](https://github.com/llying-001/vllm/pull/16) | 我们 | 叠在 #15 上：每层 MoE 的 4 次 all-gather 打包成 1 次 | 不改（逐位一致） | v0.34 +0.7%（中位步长 39.0 → 38.0 ms） | +564 | **6（新 kernel，细看）** | #15 合入后开 |
| 11 | [fork#17](https://github.com/llying-001/vllm/pull/17) | 我们 | DSA indexer decode 的精确 Triton top-k | 不改选中的值（并列时选哪个可能不同） | v0.34 +1.4%（每次 105–186 → 约 70 µs）；716 万行生产数据逐行精确 | +709 / −9 | **7（新 kernel，最大，细看）** | 开上游 PR；先补 nightly 单项 A/B |

不在镜像里：fork#7（vLLM 内部 DP 均衡的 KV 权重）11-30 已关闭，decode 的 DP rank 由 Infera 路由选。

### 共同的验证（11 个补丁一起，C1 系列 = 本表 + 不生效的 #7）

- 单测（C1 镜像，1 × MI355X）：#15–#17 的三个新测试文件 77 个通过；`test_naive_dp_ep_dbo.py` 10、`test_rocm_paged_mxfp4_indexer.py` 55、
  `test_rocm_aiter_mla_sparse_metadata_sync.py` 83 个通过（原版 nightly 同样的文件也全过）。
- 端到端：GLM-5.2-MXFP4 P4D4（prefill TP1 × PP4，decode DP4，MTP 4），InferenceX AgentX C152、3600 s，四次 70,672 / 70,209 / 70,647 / 70,122 tok/s/GPU，
  最大差 0.8%，与 crusoe 上 v0.34 + 覆盖层的最好配置（71,061）持平。
- 精度（InferenceX eval，真实接受，C152）：GSM8K 全量 0.9682 / 0.9719（阈值 0.90）；AL 门禁 3.254 / golden 3.33（0.977，通过）。
- 11-30 Infera PR 的镜像（去掉 #7）：11 个补丁都能应用，镜像内相关单测通过；端到端复验见该 PR。

**缺口（转上游前要补）**：#15 / #16 / #17 的单项收益是在 v0.34 覆盖层版本上测的，nightly 上只测了合起来的效果，没有逐项 A/B；
上游 reviewer 多半会要单项数据（一个 PR 一组 on / off，同一节点、同一镜像，C152 各一轮即可）。

## 1. #61985 + fork#12：MXFP4 indexer K cache，草稿层保持 FP8

**问题**：GLM-5 / DSV3.2 的 DSA indexer K cache 用 FP8 时每 token 132 B；#61985 在 gfx950 上改成 MXFP4（68 B），decode KV 多约 2.9%，传输字节少约 2.8%。
但 #61985 对 MTP 草稿层也生效：`DeepseekV32MTPModel` 在 `_ROCM_MXFP4_V32_ARCHS` 里，`DeepseekV32ROCmIndexerCache` 只看全局的
`dsa_indexer_uses_fp4(vllm_config)`，没有配置能排除草稿。InferenceX 要求草稿保持发布时的精度。

**fork#12 改了什么**（`models/deepseek_v32/amd/rocm.py`，17 行）：`mxfp4 = dsa_indexer_uses_fp4(...) and not is_draft`，
`is_draft` = 正在构建的是 MTP 架构，或层号 ≥ 目标模型的 `num_hidden_layers`（GLM-5.2 是 `model.layers.78`）。下游已经按层的 `mxfp4` 标志走：
`SparseAttnIndexer` / `RocmSparseAttnIndexer` 的选择、`fused_q`、`fused_norm_rope`、KV spec 的 head size。prefill 和 decode 用同一规则，所以 Mooncake 握手时比较的每层 KV spec 仍一致。

**review 要点**：
- 唯一剩下的全局判断是 `DeepseekV32IndexerMetadataBuilder.indexer_uses_fp4`（indexer.py:1059），ROCm 上只影响 prefill chunk 规划和一行日志，对 FP8 草稿组无害。请确认。
- `is_draft` 的两种判断方式：用架构名还是层号，哪个更符合上游习惯。可以改成 attention config 里的开关（如 `indexer_kv_dtype_draft`，默认跟随 #61985），保留 #61985 现在的行为。

**风险**：50–80 万 token 上下文下 MXFP4 打分的精度，#61985 只测到 128K；我们的 GSM8K / 8.6 万 token needle（32 / 32）通过，更长的没有专门测。

## 2. fork#11（#58710 rebase）：去掉 `seq_lens` 的 D2H 同步

**问题**：`rocm_aiter_mla_sparse.py:914-915` 在 `gpu_sync_allowed()` 下做 `seq_lens[:num_reqs].cpu()`，每步一次主机同步；异步调度被打断，GPU 忙碌只有 83–92%。

**改了什么**：#58710 原作者的源码不变，用 `seq_lens_cpu_upper_bound` 作元数据的 key（余量 `2 × num_spec × max_concurrent_batches`）。
我们只解决了测试冲突：main 新加的 `test_build_skips_metadata_aiter_ignores` 断言 persistent 元数据构建会读设备上的 `seq_lens`，有了精确的主机上界后不再成立，改成断言不读设备。

**review 要点**：上界余量在 MTP + 异步调度下是否总够（不够会怎样：元数据按偏小的长度构建）。这是作者的逻辑，我们只验证了端到端结果。

**转上游**：不是我们的 PR，建议在 #58710 下留言附 rebase 和 MI355X 数据，请作者更新。

## 3. #69616：DP + EP 下融合共享专家只算一次

**归类更正（12-03）：当前 recipe 不依赖 #69616。** recipe 的 decode 是 DP4、不开 EP（引擎日志："Detected DP deployment with no --enable-expert-parallel. Falling back to AllGather+ReduceScatter dispatch/combine"），不开 EP 时本补丁直接返回、不起作用。它是 11-18（v0.34 阶段，`vllm-decode-trackA-20261118`）试 decode 开 `--enable-expert-parallel` 时发现的真 bug（GSM8K 1/200），修好后 EP 并不比非 EP 快，recipe 因此没用 EP；修复作为独立 bugfix 提到上游，也留在了补丁序列里（#15 / #16 的旧版本叠在它上面）。

已在上游（我们开的），描述里有完整的单测 / 端到端 / 根因。要点：AITER 融合共享专家时，共享专家列的标记按源 rank 的行号写，
naive DP 的 all-gather 之后标记错位，导致一个 token 的共享专家在所有 rank 上都算或都不算（GSM8K 0/200）。修法是 dispatch 之后按本 rank 重新标记。
**与 #16 的交互**：#16 的打包路径提前 return，必须同样调用 `_localize_shared_expert_ids`，#16 已处理且有测试。现在只等上游 reviewer。

## 4. fork#13：恢复 AITER DP AG/RS 的 uniform decode 判断（12-01 重写）

**来历**：[vllm#48247](https://github.com/vllm-project/vllm/pull/48247)（9-11 合入）给 DP 组加了 AITER 自定义 all-gather / reduce-scatter，
PR 描述写明 *"Only activated under uniform batches and on the DP process group"*：只在 **uniform decode 的 FULL CUDA graph** 里用，混合 batch 仍走 NCCL/RCCL
（作者的 trace 截图对比了这两种情况；为什么只限 decode，PR 和 review 里没有讨论，推测是 decode 的小消息受延迟限制、自定义 AG/RS 收益最大，1k/1k TPOT −3%）。
判断条件是 `_can_use_aiter_ag_rs` 里的 `cudagraph_runtime_mode == FULL and batch_descriptor.uniform`。

**问题**：当时 Model Runner V1 的 `CudagraphDispatcher` 在 FULL 模式下遇到 uniform decode batch 会设 `BatchDescriptor.uniform=True`
（MTP 草稿器 dispatch 时不传 uniform，所以草稿前向一直走 RCCL）。11-07 [#63373](https://github.com/vllm-project/vllm/pull/63373) 删掉 V1 后，
Model Runner V2 把 uniform 记在自己的 `BatchExecutionDescriptor.uniform_token_count`，树里没有任何地方再设 `BatchDescriptor.uniform`，
而且捕获 FULL graph 时 forward context 里的 `batch_descriptor` 是 None（`cudagraph_utils.py` 只给 PIECEWISE 建）。
collective 的判断只在捕获时执行一次（回放不跑 Python），所以这个快速路径在 main 上从来没被捕获进 graph：重构造成的退化。

**旧版 fork#13（11-27，镜像里用的版本）**：直接删掉 uniform 检查。在 `FULL_DECODE_ONLY` 下（GLM-5.2 在 ROCm 上就是，日志
"Overriding to FULL_DECODE_ONLY"）主模型效果相同，但在纯 `FULL` 模式下会把混合 batch 的 FULL graph 也放进来，比 #48247 的设计范围大；
草稿前向（speculator 传的 `BatchDescriptor` 不带 uniform）也会用上 AITER AG/RS。

**新版（12-01，`51253780`）**：恢复原意，不放宽条件，而且对所有模式成立。
- 判断只在捕获 FULL graph 时做一次（回放不跑 Python），所以直接看"正在捕获的是什么 graph"：
  `CudaGraphManager.capture`（所有 graph manager 的基类：主模型、各 speculator、DBO 微批、DFlash / DSV4.1 replay 等）在每次 FULL 捕获外面
  标记它是否为 uniform batch（`desc.uniform_token_count is not None`，即 decode 或带 spec token 的 decode），`_can_use_aiter_ag_rs` 读这个标记。
  - `vllm/forward_context.py`（+26）：`full_cudagraph_capture(uniform)` 上下文和 `capturing_uniform_full_cudagraph()`；用模块全局变量而不是 ContextVar，因为 DBO 微批线程也在同一次捕获里。
  - `vllm/v1/worker/gpu/cudagraph_utils.py`（+9）：FULL 捕获时进入这个上下文。
  - `cuda_communicator.py`：`cudagraph_runtime_mode == FULL` 之外，原来的 `batch_descriptor.uniform` 换成这个标记。
- 结果：
  - uniform decode 的 FULL graph（主模型、草稿的 decode 步）用 AITER AG/RS；混合 batch 和变长（varlen）decode 的 FULL graph 仍走 NCCL/RCCL，与 #48247 一致；eager / PIECEWISE 不变。
  - 不依赖 `batch_descriptor`，所以不需要改主模型和 5 个 speculator 各自建 descriptor 的地方，也不改 graph 的 key 和 forward context 里的 descriptor。
  - 各 DP rank 捕获的 descriptor 相同，所以选的 collective 一致（AG/RS 是集合通信，ranks 不一致会卡死）。
  - 不经过 `CudaGraphManager` 的 FULL 捕获（旧的 `CUDAGraphWrapper`）不会被标记，保守地走 RCCL。
- 测试：
  - `tests/v1/cudagraph/test_cudagraph_manager.py::test_full_capture_marks_uniform_batches`：uniform（1 token）、带 spec token 的 uniform（5 token）、混合，各自的标记；warmup 不标记；捕获完复位。
  - `tests/distributed/test_aiter_ag_rs_gate.py`：FULL / PIECEWISE / NONE，各 rank token 数相同 / 不同，AITER 未启用。

（12-01 的第一个重写版 `5d1e5979` 在主模型 FULL 捕获时传 `BatchDescriptor(uniform=...)`，但 speculator 各自建 descriptor 不带 uniform，草稿会退回 RCCL，
要逐个改 5 个 speculator 才能覆盖，容易漏，所以换成上面的做法。）

**对 CUDA 和其他模型的影响**：`_can_use_aiter_ag_rs` 只在 ROCm + AITER custom all-reduce + DP 组（world size 2 / 4 / 8）时可能为真，CUDA 不受影响；
其他 ROCm 模型只要用 DP 组的 AG/RS，在 uniform decode 的 FULL graph 里都会走 AITER（这正是 #48247 的设计，main 上因退化没生效）。

**review 要点**：
- 用"捕获上下文"做判断，还是让各处在 forward context 里正确设置 `batch_descriptor.uniform`：前者一处改动覆盖所有 manager，后者语义上更"标准"但要改很多处。
- 模块全局变量的线程安全：捕获在每个进程里串行进行，DBO 线程只读。

**对 recipe 的影响**：Infera #256 的镜像用的是旧版（head `741a4cab`，状态表已记录）。我们跑的是 `FULL_DECODE_ONLY`，FULL graph 都是 uniform decode，
新旧两版选的 collective 应相同（主模型和草稿的 decode 步都走 AITER）；换镜像时跑一轮 smoke + C152 确认。

**已有的单项数据**（11-18/19，A 线，`upstream-vllm-20261117/PR-U13-aiter-agrs-full-capture.md`）：GLM-5.2-MXFP4 聚合 decode，DP4 TP1 MTP3，104 请求 × 64K 入 / 4K 出，纯 decode 每步 p50：main + U13 51.76 / 51.21 ms 对 main 52.83 / 52.76 ms（−2.0% 至 −3.1%，同时跑两对），v0.34 上 −2.7%；trace 每步通信 6.10 对 7.8–10.2 ms，每次 hidden AG / RS 约 34 µs 替代 50–65 µs 的 RCCL（每步 156 次）。P4D4（Infera PD）里只确认生效，没有单独对照。

**缺口**：上面的数据是旧版（删检查）在 11-18 的 main 上测的，新版要在最新 nightly 上重测；新版单测待在计算节点上跑（12-01 37087 被抢占，已排队）。

## 5. fork#14（#60909 第一个提交）：锁页主机缓冲按精确大小分配

**问题**：torch 的 caching host allocator 把每个锁页块向上取整到 2 的幂；ROCm 上 CPU KV 层用每个 tensor 私有的锁页缓冲（#57160），
1.9 TB 的层按 2 的幂取整后会多占大量主机内存。#60909 的第一个提交（`15b5108c4`）连 KV offload 一起改成精确大小；作者最新 head（`eafac2f2`）去掉了 KV offload 那一半，改由 #69254（共享注册内存）解决。

**改了什么**：原样 cherry-pick `15b5108c4` 到 de7cf7f8（无冲突）：新增 `utils/pinned_memory.py` 精确大小分配，`gpu_worker.py` 用 `empty_pinned(shape, torch.int8).zero_()`。

**review 要点 / 取舍**：
- 我们不用 #69254 的原因（12-18 更正）：recipe 基线上 ROCm 本来就不走共享区域，精确大小的 hipHostMalloc 是改动最小的方案（v0.34 recipe 的 U26，验证过）；PP4 的共享行布局撞到过注册失败（#69617）。原先写的"注册内存会被 KFD evict"不能作为区分理由：按 #72384 的探针，hipHostMalloc 同样是 userptr。详见 `patches/CPU-KV-HOST-MEMORY.zh-CN.md`。
- 两条路不要同时用在同一层。

**转上游**：和 #60909 作者讨论保留 KV offload 那一半，或者 #60909 合入后单独开 follow-up。

## 6. fork#15：MoE 分发前量化成 MXFP4

**问题**：naive DP 分发（all-gather / reduce-scatter，不用 EP all2all kernel）时，AITER MXFP4 W4A4 MoE 先 gather BF16 再量化；每 token 传 2K 字节。

**改了什么**：
- `naive_dp_ep.py`：`MoEPrepareAndFinalizeNaiveDPEPModular.prepare` 在 gather 前用 AITER 的 per-1x32 量化（`shuffle=False`），把 FP4 值和 e8m0 scale 以 BF16 视图 gather 后再转回；融合共享专家的 id 本地化照旧在 gather 后做。
- `rocm_aiter_moe.py`：`use_mxfp4_dispatch` / `quantize_mxfp4_for_dispatch`；`AiterExperts.workspace_shapes` 按打包后的输入宽度定输出（同 MoRI）。
- `_aiter_ops.py` / `envs.py`：`VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH`（默认关），仅 AITER MoE + gfx950。

**为什么不改数值**：量化按行进行，gather 前后量化结果逐字节相同；AITER 对已量化的 FP4 输入跳过再量化（MoRI 的 FP4 dispatch 已在用这个分支）。
K = 6144 时每 token 3,264 B 对 12,288 B。

**review 要点**：
- 只在 128 < gather 后 token 数 ≤ 2048 时启用：AITER 按 token 数的下一个 2 的幂选 kernel，≤ 128 时用 block_m 16 的 kernel，只吃 BF16。这个窗口是否和 AITER 版本绑死，升级 AITER 时怎么办。
- 判断只用各 DP rank 共享的值（DP chunk 大小之和、形状），保证所有 rank 走同一条路；请确认没有 rank 本地的判断混进来。
- 其他前提：输入量化延迟（专家自己量化）、BF16 2-D 输入、hidden % 64 == 0、无 LoRA。

**测试**：`tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py`（CPU：mock 集合通信 / 量化下的 prepare、回退、token 窗口、workspace 宽度；gfx950：gather 前量化与 gather 后量化逐字节一致）。

## 7. fork#16：每层 MoE 一次打包 all-gather

**问题**：decode 批量小，每次 all-gather 受延迟限制；FP4 分发后每层 MoE 仍有 4 次 gather（FP4 值、scale、topk ids、topk weights）。

**改了什么**：
- 新文件 `prepare_finalize/mxfp4_dispatch_pack.py`：每 token 一行 uint8（`[FP4 K/2 | scales K/32 | ids 4T | weights 4T]`，ids 4 字节对齐，行补齐到 16 字节以满足 AITER custom all-gather），
  一个 Triton pack kernel、一个 Triton unpack kernel（AITER 融合 MoE 不接受行的跨距视图，所以要拆回连续）。
- `naive_dp_ep.py`：MXFP4 路径里加 `_dispatch_packed_mxfp4`，提前 return 前仍调用 `_localize_shared_expert_ids`（#69616）。
- `all2all.py`：`AgRsAll2AllManager.dispatch_packed` 用分发的 group 和 sizes gather 一个 tensor。
- `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH_PACK`（默认关，要求 FP4 dispatch 开）。

**review 要点**：
- 行布局和 16 字节对齐是否对所有 hidden size / topk 成立（回退条件：EP group 必须用 AG/RS manager、ids int32、weights fp32、hidden % 256 == 0）。
- pack / unpack 都是逐位拷贝，专家看到的输入与 4 次 gather 时相同；v0.34 上 4 卡 eager 与 graph 回放都逐位一致。
- CUDA graph 下的行为（v0.34 版本测过 graph 回放）。

**测试**：`tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch_pack.py`（CPU：布局、拒绝条件、打包与不打包的 prepare 在 torch 参考实现上逐位一致、共享专家本地化仍被调用、无 AgRs manager 时回退；GPU：Triton pack / unpack 对参考实现，4 个 rank 不同大小）。

**风险**：第一版（v0.34 上）用 Triton 量化不逐位一致、AITER 不接受跨距视图、4 卡卡住，修正版才通过；所以这个 PR 的 GPU 测试要重点跑。

## 8. fork#17：DSA indexer decode 的精确 Triton top-k

**问题**：AITER 的 decode top-k 每行一个 workgroup，一步的时间等于最长那行；几十万 token 的上下文下它主导 indexer 时间（每次 105–186 µs）。

**改了什么**：新模块 `ops/rocm_triton_indexer_topk.py`（`use_triton_decode_top_k` 守卫 + `triton_decode_top_k`），接到两条 decode 路径：
FP8 indexer cache（`ops/rocm_aiter_mla_sparse.py`，如 MTP 草稿层）和 MXFP4 indexer cache（`ops/rocm_paged_mxfp4_indexer.py::_dense_decode`，#61985）。开关 `VLLM_ROCM_USE_TRITON_INDEXER_DECODE_TOPK`（默认关）。
四次 launch，形状只取决于行数（CUDA graph 安全）：
1. est：每行 2048 个探针、每个 4 个 logit，二分出一个约留 4k 候选的阈值（向下取整，只会多留）；
2. collect（Gluon）：持久网格扫一遍所有行，把 ≥ 阈值的 key 追加到每行的候选缓冲；
3. select：在候选里精确找第 k 个；候选不够或溢出的行对整行做 4 轮 radix，所以结果永远是精确 top-k；
4. sort：升序、-1 补齐，与 in-tree / AITER kernel 的顺序相同（sparse MLA kernel 的 KV 读取依赖这个顺序）。
并列保护：生产 indexer logit 在长行上大量正好为 0，阈值落在这个值上时 est 只收大于它的，select 按行顺序补齐并列元素，避免溢出走慢路径。

**review 要点**：
- 守卫条件很多（未压缩层、无候选块、FP8 路径无 DCP、fp32 logits 单位列跨距且行跨距 / 宽度是 4 的倍数、logits < 2 GiB、≤ 128 行、每行一个 int32 长度、k 是 ≤ 2048 的 2 的幂、int32 输出单位跨距），不满足就走原来的 top-k；请确认守卫覆盖了所有调用场景。
- 第 k 个值有并列时，选中哪几个并列元素可能和其他 kernel 不同（选中的值相同）；是否可接受。
- 适配自 sglang 的 `triton_topk_transform.py`，许可证 / 署名是否需要说明。
- 与 #61985 的 ShardQ decode-row 分片（`_decode_rank_rows`、`step_rows`）的配合。

**测试**：`tests/kernels/attention/test_rocm_triton_indexer_topk.py`（CPU：守卫；gfx950：长行到 70 万、大部分为 0 的并列行上精确，最多 128 行的随机形状，CUDA graph 回放）。
v0.34 上用影子比较对 716 万行生产 decode 数据逐行核对，没有不精确的行。

**风险**：kernel 最大（688 行），Gluon 依赖 Triton 版本；nightly 上曾因模块顶层的 `@gluon.jit` 在无 GPU 时 import 失败，已改为 `if HAS_TRITON` 包起来。

## 9. 建议的上游顺序

1. 立即可做、改动小：fork#13（12-01 重写版，单测通过后）开上游 PR；fork#12 在 #61985 下给作者提建议。
2. 留言请作者处理：#58710（附 rebase 与数据）、#60909（保留 KV offload 那一半）。
3. 补 nightly 单项 A/B 后开上游：#15 → #16（叠加）、#17。
4. 跟进 reviewer：#69616。

## 10. 12-01 深度 review（逐个 PR：逻辑、实现、改动覆盖到的其他路径、单测、性能）

进行中；每项的结论、发现的问题和处理放在这里，验证结果出来后补数据。

| PR | 结论 | 发现的问题 / 处理 |
|---|---|---|
| fork#13 | 重写为"捕获 uniform FULL graph 时才走 AITER AG/RS"（第 4 节） | **上游式验证通过**（12-01，nightly 217c2e30 对 nightly + PR，只差本 PR 的 3 个文件，GLM-5.2 DP4 MTP3，同一节点两半同时跑）：日志只有 PR 一侧出现 AITER AG/RS；GSM8K 0.9697 / 0.9651（±0.0047），AL 门禁 2.916 / 2.939 都通过；长上下文 decode（104 × 64K / 4K）每步 p50 53.31 → 52.05 ms（−2.4%）、换边后 53.36 → 51.59 ms（−3.3%）；1k/1k 并发 4–128 ITL −3.2% 至 −6.8%、吞吐 +2.9% 至 +6.4%。单测：217c2e30 上新测试的调用签名已按 main 改过，结果待作业 37182 已开上游 draft PR vllm-project/vllm#71125（rebase 到 main 6b013f57，代码与验证用的 217c2e30 版本逐行相同）；单测在 217c2e30 nightly 上：不带 PR 47 过 / 10 挂（9 个新用例 + `test_capture_default_model_state_clears_input_ids`），带 PR 56 过 / 1 挂（同一个用例，测试环境推断不出设备类型，与本 PR 无关）；ruff 0.17.2 通过。fork #13 分支同步为同一设计并留言。 |
| fork#12（#61985 的补充） | 运行时正确：草稿层判定（MTP 架构名，或层号 ≥ 目标 `num_hidden_layers`）对 GLM-5.x / DeepSeek-V3.2 的 MTP 层成立；草稿层走 `SparseAttnIndexer`（`use_fp4_cache` 默认 False），只有 metadata builder 的 `indexer_uses_fp4` 是全局的，它只影响 `fused_mqa_topk` 的 prefill 分块资格（FP4 时不用 fused，对 FP8 草稿组是保守的），ROCm 上无害 | **没有单测** → 要补；已在 #61985 建议作者做成可选项（默认跟随目标层），等回复后按作者的方向改 |
| fork#11（#58710 rebase） | 逻辑成立：key 只看 clamp 到 topk 的 seq / context；当所有 live 请求 `上界 context − slack ≥ topk` 时真实值也 ≥ topk，clamp 后与精确值相同；无 spec 时上界精确 | 作者的 PR，测试充分；已留言请作者 rebase。12-01 单测：de7cf7f8 nightly 不带补丁 74 过 / 9 挂（新用例），带补丁 83/83 过，ruff 0.17.2 通过；只少一次 D2H 同步，不单独做性能 A/B（AgentX 端到端已含）。 |
| fork#15（MXFP4 dispatch） | **发现一个真问题**：是否走 MXFP4 dispatch 只看 quant config 和 AITER 开关，没看实际的 experts。gfx950 上开了 AITER MoE 时，如果某层的 MXFP4 W4A4 experts 不是 AITER（例如 `--moe-backend emulation` 或 Quark 方案回退到的 OCP-MX emulation experts，它们也是 modular、延迟量化），会收到被当成 BF16 读的打包 FP4 → 结果错误 | 已修（fork 分支本地提交 `ac6c5df5`）：modular kernel 在 experts 是 `AiterExperts` 时给 prepare 打标记（与现有 `defer_globalize` 同样的接线方式），prepare 必须有标记才走 MXFP4 dispatch；加测试（其他 experts 走 BF16；modular kernel 只对 AiterExperts 打标记）。另：token 窗口（129–2048）绑定 AITER 的 kernel 选择，GPU 上补"预量化输入与 BF16 输入的 fused MoE 输出逐位一致"的测试（待做） 12-01 单测：新加的 modular-kernel 接线测试用 `MagicMock(spec=...)` 拿不到实例属性 `moe_config`，2 个用例挂；改为给一个真的 `moe_config` 后 38/38 过，ruff 0.17.2 通过（提交 c7ff0dfd1，已推）。性能：同一镜像同一代码只差开关的 A/B 在跑（作业 37196）。 **性能复核（12-01/02，符合预期）**：同一镜像同一代码只差开关（de7cf7f8 nightly + 分支文件，GLM-5.2 DP4 MTP3），长上下文 decode（104×64K/4K）step p50 只开 #15：51.02 → 49.97 ms（−2.1%）；精度 #15+#16 一侧 GSM8K 0.9659、AL 2.94，关闭一侧 0.9704 / 2.93，都过。结果目录 results/feat-ab-fork16-resumable。 |
| fork#16（打包 dispatch） | 打包路径与不打包路径语义一致（LoRA 时不走、非 AgRs manager 回退、仍做共享专家本地化、`is_sequence_parallel` 透传） | 继承 #15 的 experts 判定问题，#15 修好后 rebase 已 rebase 到修好的 #15（66a220463，已推）；单测 69/69 过，ruff 通过。A/B 与 #15 同一作业（off / #15 / #15+#16 三档）。 **性能复核（符合预期）**：#15+#16 对全关：decode step p50 −3.1% / −3.8%（两半交换）；1k/1k ITL c16 +0.7% / −0.8%（每步派发约 64 token，低于 129 的窗口，不生效，属噪声）、c64 −3.2% / −2.6%（吞吐 +1.1% / +1.1%）、c128 −4.1% / −4.6%（吞吐 +3.2% / +2.5%）；#15+#16 对只开 #15：49.32 vs 50.03 ms（#16 再 −1.4%）。 |
| fork#17（Triton top-k） | 两处接入点的守卫正确 | **发现一处不一致**：ShardQ decode 行分片时各 TP rank 的本地行数不同，守卫按本地行数判断，步长超过 128 行时可能有的 rank 走 Triton、有的走原 kernel；两者都精确，但第 k 个值并列时可能选不同元素，同一步的 ranks 结果不一致。已修（本地提交 `642acf0e`）：守卫也按整步行数（`step_rows`，与 `_topk` 选 kernel 的方式一致）；加测试 ruff 0.17.2 查出 Gluon kernel 里 6 行超长（我们自己的提交 147980475 引入），用 0.17.2 格式化后通过（77bf3640b，已推）；单测 22/22 过。A/B 作业 37197：MXFP4 索引 K cache（配方路径）和默认 FP8 路径各测。 **性能复核（12-01，不符合预期）**：同一镜像同一代码只差开关的 A/B（GLM-5.2 DP4 MTP3）：等长 64K decode step p50 +2.2% / +1.6%（两半交换）、FP8 索引路径 +1.8%；输入 3K–125K 不等长 +0.9% / +2.8%（两半交换，MXFP4 索引）、+1.5%（FP8 索引）；1k/1k ITL c16 +3.8%、c64 +2.9%、c128 −0.3%；精度两侧都过（GSM8K 0.9659 / 0.9704，AL 2.92 / 2.96）。kernel 单测（HIP graph 回放，k=2048，结果值全一致）找到原因：Triton 版每次调用有约 52 µs 的固定成本（4 次 launch），现有 top-k 在 2K 行只要 5 µs、64K 行 26 µs、3K–125K 行 36–43 µs、1/16 行 200K 时 39–57 µs；只有"一行 400K、其余 8K、≥64 行"时 Triton 更快（88 → 64–70 µs）。原来的 +1.4%（AgentX 单次）在单次运行噪声内（同配置两次 AgentX 相差 3.5%）。**AgentX C152 场景（配方目标）开/关交替 2×2（作业 37214，F-B0 配置，同一节点，关→开→开→关）**：关 68,925 / 67,731，开 69,507 / 70,108 tok/s/GPU，开平均 +2.2%（69,808 vs 68,328），两次开都高于两次关；interactivity p50 +4.2%（68.45 vs 65.7），p90 不变（58.7）；错误率 ≤0.006%。样本只有 2×2，差别在单次噪声量级，但方向一致，与原来的 +1.4% 相符。结论：#17 在合成负载（等长或 ≤125K）上慢 1–3%，在 AgentX（长上下文、长度差异大）上快约 2%，属于场景相关的优化：保留为默认关的开关，配方继续打开；参数（`_CAND` 16384、`_OVER` 4×k、并列保护、排序）是 v0.34 阶段按生产 logits 有意加大的（照 sglang#47872 的 8192 / 2×k 会频繁走整行慢路径，a11 吞吐减半），不能为降固定成本改回去，否则会丢掉本 case 的收益；暂不推上游，以后若推，需先用生产 logits 评估并给短行加快速路径（kernel 开发，按天计）。 |
| fork#14（#60909 第一个提交） | 待细看 | — 读完：`empty_pinned` 用 hipHostMalloc 精确分配、最后一个视图回收时释放；三处调用（CPU KV tier、prefetch offloader、device_loading_context 恢复 CPU 参数）的语义与原来一致，失败时直接报错不再退回 2 的幂取整（取整只会要更多内存）。小问题：`register` / `fallback` 两个参数在这个提交里没有调用方；回收时若还有异步拷贝在读写会出错（文档已写明，调用方都是进程级常驻 buffer）。这是上游作者的代码，我们只 cherry-pick，单测：de7cf7f8 nightly + 本提交 67/67 过（不带补丁时测试文件导入 `vllm.utils.pinned_memory` 失败，符合预期），ruff 0.17.2 通过；不需要性能数据（只影响 pinned 内存大小）。 |
| #69616（我们的上游 PR） | 已有完整验证 | — |

格式：本地 ruff 是 0.15，vLLM 用 0.17.2（格式结果不同），各分支提交前在计算节点上跑 vLLM 的 pre-commit。

## 11. 12-02 / 12-03 上游 PR 进展（上游式验证、描述、CI）

### 11.1 我们提到 vLLM 的 PR

| 上游 PR | 对应 | recipe 是否用到 | 依赖 | 状态（12-03） |
|---|---|---|---|---|
| [#71125](https://github.com/vllm-project/vllm/pull/71125) | fork#13 | 是（DP decode 的 AG/RS） | 无 | ready + `ready` label；CI 见 11.4 |
| [#71277](https://github.com/vllm-project/vllm/pull/71277) | fork#15 | 是（naive DP dispatch） | 无（与 #69616 改同一 `prepare`，后合入者补上对方的调用） | draft，等 review |
| [#71278](https://github.com/vllm-project/vllm/pull/71278) | fork#16 | 是（同上） | #71277；收益可能还依赖 #71125 | draft，"Pending revalidation" |
| [#69616](https://github.com/vllm-project/vllm/pull/69616) | （11-24 已提） | **否**（DP+EP 才生效，见第 3 节） | 无 | open，12-02 已 rebase 并按模板重写描述，可以跑 CI |

上游式验证 = 最新 ROCm nightly（其中被改文件与 PR 基点逐字节一致）只挂载 PR 的文件，GLM-5.2 DP4 MTP3，同一节点两半同时跑、后一轮交换。
描述都按 vLLM 模板（Motivation / Modifications / Result / Details）写，带测试的 commit、命令、pytest 汇总和耗时。

### 11.2 #71277 / #71278：干净底座（nightly 1b7ddf0e）上的结果

- **数值**：镜像自带 AITER 0.1.29.post1，GLM-5.2 形状（hidden 6144，topk 8 + 1 融合共享专家），M = 129–2048、block_m 32 / 64 / 128：
  预量化路径与 AITER 自己量化 BF16 输入，送进 stage 1 的 MXFP4 激活逐字节一致；排序后的 scale 在所有真实 token 行上一致，
  只在 AITER fused-quant 分界（M ≤ 227）以下的 padding 行填充值不同（不属于任何 token）。（`upstream-validate/f1516/quant_equiv.py`）
- **精度**：GSM8K 0.9719（关）/ 0.9712（#15 + #16 开），AL 2.952 / 2.933，都过。
- **长上下文 decode step p50**：#15 + #16 对全关 −2.1% / −1.9%（两轮交换）；#15 单独对全关 −3.1%；#15 + #16 对 #15 单独 +0.4%。
- **1k/1k**（#15 + #16 对全关）：c16 不变（每步约 64 token，不在 129–2048 窗口）；c64 ITL −1.7% / −2.8% 但吞吐 −1.9% / −2.1%（随机 prompt 下 MTP 接受率波动）；c128 ITL −3.8% / −3.2%、吞吐 +2.1% / +1.4%。
- **对比 12-01 配方栈上的数字**（#15 + #16 −3.1% / −3.8%，#16 再 −1.4%）：配方栈带旧版 #13，FULL graph 里 DP all-gather 走 AITER custom AG；
  干净 main 没有 #71125，走 RCCL。推测打包 4 次 gather 只在 gather 本身很便宜时划算，待作业 37341（main + #71125 + #15 上 #16 开 / 关）验证。
- **为什么 #71277 / #71278 分两个 PR**：两者证据强弱不同（#71278 在干净 main 上无收益），合并会让弱的拖住强的；合起来约 480 行主代码属"高复杂度"，
  #71277 单独约 150 行；#71277 不依赖 #71278，可独立合入，叠加 PR 是 vLLM 常见做法。37341 若仍无收益，建议关掉 #71278（由提交人决定）。
- **#15 单独的补充轮次（作业 37342）**：非必须。#16 在干净 main 上影响约 0，#15 + #16 的数据基本等价于 #15 单独；建议取消，描述改为说明 1k/1k 是 #15 + #16 一起测的。

### 11.3 #69616：12-02 复测（nightly 1b7ddf0e，rebase 到 main 8752b289）

- 单测：新用例 main 上 2 挂 / PR 上过；`test_fused_shared_expert` 171 过 3 跳、`test_naive_dp_ep_dbo` 10 过、`test_online_shared_expert_fusion` 48 过 2 跳，两侧相同。
- 端到端（DP4 + `--enable-expert-parallel` + 融合共享专家，main 与 PR 同节点两半）：main smoke 0/5（乱码），GSM8K 90 分钟内跑不完（失控）；
  PR smoke 5/5，GSM8K 0.9682，AL 2.952。（第一次 PR 侧 GSM8K 因 main 超时残留的评测容器占名失败，脚本已修，作业 37359 补跑。）

### 11.4 CI

- #71125 第一次 `/ci run`（build #107589，bot 先把 main 合进分支）：3 项失败。
  - (CPU) Multimodal + Config：`test_check_test_tethering` 报 `tests/distributed/test_aiter_ag_rs_gate.py is not run by any Buildkite job`——**我们的问题**：
    新测试文件没挂到任何 Buildkite job。已修：加到 `.buildkite/test_areas/distributed.yaml` 的 Distributed Comm Ops（NVIDIA 与 AMD mirror），
    `tools/pre_commit/check_test_tethering.py` 修前 rc=1、修后通过（提交 752f53ac）。
  - (H200 MIG) / (MI355 DPX) V1 Executor + Worker：`test_gpu_input_batch_v2::test_dummy_profile_context_preserves_padded_rows`，main 自身的问题，
    已由 [#71473](https://github.com/vllm-project/vllm/pull/71473) 修复（12-03 05:37 合入）。
- 12-03 06:19 第二次 `/ci run`（build #107622，分支已合入含 #71473 的 main），运行中。
- 其他三个 PR 的新测试都已被 Buildkite job 覆盖（tethering 检查通过），ruff 0.17.2 通过；完整 pre-commit（含 mypy）尚未跑，下次拿到节点补。
- CI 规则：`ready` label 或 approve 之后作者可自己 `/ci run`、`/amd-ci run`；新提交不会自动触发；label 需有 triage 权限的人加；
  合入还需要有 write 权限的 reviewer approve（`ready` 不能代替）。

### 11.5 依赖的他人 PR

| PR | 状态（12-03） |
|---|---|
| #68845（CPU 层命中区间合并） | **12-03 已合入** |
| #69540（CPU LRU 去掉堆重建） | **11-30 已合入** |
| #61985（MXFP4 indexer K cache） | open，12-01 留言未回 |
| #58710（`seq_lens` D2H 同步） | open，12-01 留言请 rebase 未回 |
| #60909（锁页精确大小） | open |
| 相关但不重复：#66771（DP dispatch 前量化成 MXFP8，A8）、#68648（TP-SP 路径前量化成 MXFP4） | open draft；reviewer 可能要求与 #71277 统一入口 |

#256 镜像的补丁按决定保持现状，等这些 PR 都进上游后统一更新并重测。

### 11.6 #71278（fork#16）依赖什么：已查清并实测（12-03）

- **机理**：MoE dispatch 把 4 个张量以列表交给 `CudaCommunicator.all_gatherv`。走 RCCL 时 4 个 gather 包在一个 `group_start()/group_end()` 里，
  本来就是一次合并的集合通信，打包没有可省的；走 AITER custom AG 时（uniform FULL graph，需要 #71125，调优时是旧版 #13）是
  `[custom_all_gather(inp) for inp in input_]`，4 个 kernel、4 次跨卡同步，打包成 1 次才有收益。
- **实测**（nightly 1b7ddf0e + #71125 + #71277 + #71278 的文件，两侧都打印 `Using AITER custom AG/RS`，只差 PACK 开关，长上下文 decode）：
  step p50 50.65 → 50.03 ms（−1.2%）、50.78 → 50.22 ms（−1.1%，两半交换）；没有 #71125 时 +0.4%。与调优时的 −1.4% 一致。
- **处理**：#71278 描述已改为写明依赖 #71277 和 #71125、只在 AITER custom AG 路径上有收益，去掉 "Pending revalidation"。
- 过程中发现续跑逻辑的 bug：作业被抢占时 bench 客户端仍写出 104 个请求全部失败的 bench.json，被当成已完成跳过；已改为只接受 completed > 0 且 failed = 0，
  该轮重跑（作业 37434），无效结果改名保留（`s2-decode-preempted-allfailed`）。核对过以前所有"沿用上次结果"的轮次，只有 #17 第 2 轮一次，当时已确认 104 / 0 有效。

### 11.7 状态更新（12-07）

**依赖的他人 PR**

| PR | 作者 | 内容 | 状态（12-07） | 对我们的影响 / 待办 |
|---|---|---|---|---|
| [#69540](https://github.com/vllm-project/vllm/pull/69540) | dorado269 | CPU LRU 去掉 O(n) 堆重建 | **已合入（11-30）** | 下次重建镜像时去掉这个补丁 |
| [#68845](https://github.com/vllm-project/vllm/pull/68845) | Alex-ai-future | CPU 层命中区间合并 | **已合入（12-03）** | 同上 |
| [#61985](https://github.com/vllm-project/vllm/pull/61985) | whx-sjtu | MXFP4 indexer K cache | open，无冲突（12-04 作者合入 main 解决冲突，head `02d029f41`），等 ROCm reviewer（作者已 @AndreasKaratzas @tjtanaa 请求 review 和授权 MI355 CI）；目前仍标为 draft（12-04 14:21 转 draft）。作者说明合并后的提交没有重跑 GPU 验证，"Fresh GPU validation is still needed" | **作者 12-04 回复了我们 12-01 的留言**：本 PR 保持草稿层跟随目标精度，请我们把"草稿层保持 FP8"的补丁（fork#12）分享出来作为单独的 follow-up。**待办（需提交人决定）**：回复作者并给出 fork#12 的链接 / 另开上游 PR；也可以帮他在新 head 上补一轮 GPU 验证 |
| [#58710](https://github.com/vllm-project/vllm/pull/58710) | NickLucche | 去掉 `seq_lens` 的 D2H 同步 | open，**有冲突**（`needs-rebase`），最后一次提交 10-25；12-01 留言请作者 rebase，未回复 | 没有进展。作者长期不动的话，可考虑征得同意后由我们另开 PR（fork#11 就是 rebase 后的版本，单测 83/83） |
| [#60909](https://github.com/vllm-project/vllm/pull/60909) | lobo235 | 锁页主机缓冲按精确大小分配 | open，无冲突（12-07 作者 rebase，head `554da3f0e`），等 review。**仍不含 CPU KV 层那一半**（11-25 已拆出，改由 #69254 处理） | 我们镜像用的是含 KV 层的第一个提交（fork#14）。这个 PR 合入后只覆盖模型加载 / offloader，CPU KV 层的精确分配还要看 #69254 |
| [#69254](https://github.com/vllm-project/vllm/pull/69254) | yuzhouo7 | ROCm CPU offload 区域（共享注册内存）相关修复 | open（12-04 更新） | #60909 把 KV 层交给它；它走的是注册内存路线。按推算，它合入后我们的 PP4 配置放得下，会自动改走每个 worker 一块的注册区域（没有取整，但仍是 userptr）；配方目前仍用精确锁页分配。详见 `patches/CPU-KV-HOST-MEMORY.zh-CN.md` |

**相关但不重复的 PR**

| PR | 状态（12-07） |
|---|---|
| [#66771](https://github.com/vllm-project/vllm/pull/66771)（DP dispatch 前量化成 MXFP8，A8） | open draft，`needs-rebase`，11-15 后无更新 |
| [#68648](https://github.com/vllm-project/vllm/pull/68648)（TP-SP 路径前量化成 MXFP4） | open draft，`needs-rebase`，12-04 有更新 |

**我们自己的 PR**（都带 `ready` + `verified`，pre-commit / pre-run-check 已由 maintainer 批准并通过；都还没有人工 review，落后 main 约 160 个提交但无冲突）

| PR | Buildkite CI | 剩余失败 | 处理 |
|---|---|---|---|
| #71125 | 271 过 / 3 挂（build #107677） | (B200) FusedMoE Layer Kernels（当时 main 同样失败）、连带的 Check every test ran | `/ci retry`（B200 这项在 #71277 / #71278 的新 build 里已通过） |
| #71277 | 307 过 / 4 挂（build #108034） | (H100) V1 Attention（CI 的 HF 缓存代理返回无效响应 / 超时，下载 all-MiniLM-L6-v2 失败）、(H100) Fusion E2E TP2 Quick（加载 Llama-4-Scout tokenizer 失败，同一时段，原因未完全确认）、Check every test ran（第一次运行 Quantization 拉镜像失败留下的记录缺口） | `/ci retry`；main 最近 6 个提交的 (H100) V1 Attention 都通过 |
| #71278 | **319 过 / 0 挂**（build #108031） | 无 | — |
| #69616 | 110 过 / 3 挂（build #107670） | 同 #71125 | `/ci retry`；12-04 已在 PR 下留言说明 |

### 11.8 fork#12 作为可选项提到上游（12-07）：[#72480](https://github.com/vllm-project/vllm/pull/72480)（draft）

- 叠在 #61985 当前 head `02d029f4` 上：`AttentionConfig.draft_indexer_kv_dtype`（"auto" | "fp8"，默认 "auto" = 跟随 `indexer_kv_dtype`，即 #61985 现在的行为）；
  "fp8" 时目标层用 MXFP4、MTP 草稿层保持 FP8。recipe 用 `--attention-config '{"indexer_kv_dtype":"mxfp4","draft_indexer_kv_dtype":"fp8"}'`。
- 上游式验证（nightly f8d35134 + #61985 + 本提交，GLM-5.2 DP4 MTP3，只差这个选项）：KV cache 3,207,616 → 3,189,376 tokens（草稿层 FP8 indexer 更大，说明生效）；
  GSM8K 0.9697 两侧相同；AL 2.931 / 2.939；decode step +0.9% / +1.7%（两轮交换）。单测 89 过 / 61 跳；对照组（不带补丁）#61985 自己的新用例 19 个失败，符合预期。
- 提交前修的：新测试原放在 `tests/models/deepseek_v32/` 未挂 Buildkite job → 移到 `tests/v1/attention/`（V1 Attention job 整目录跑，非 ROCm 跳过）；
  pre-commit 查出 `import re`（vLLM 要求 `import regex as re`）和 docstring 双反引号，已修；完整 pre-commit 18 项通过。
- 待办：在 #61985 下回复作者并附 #72480（回复内容需提交人确认后发）。

### 11.9 #71277 第一条人工 review（12-08，shen-shanshan："Overall LGTM. Left one minor suggestion."）

- 意见：现有 GPU 测试只比较 `quantize_mxfp4_for_dispatch` 自己（拼接前 / 后），只证明逐行独立，没有验证 PR 的核心主张（预量化字节 = AITER 内部
  `fused_dynamic_mxfp4_quant_moe_sort` 的结果）；而且 AMD CI 没有跑这个文件。要求加 gfx950 端到端测试（BF16 输入 vs 预量化 FP4 + scale 调
  `rocm_aiter_fused_experts`，窗口内形状，断言输出相等），并把文件挂到 MI355 "FP4 and INT4 MoE Kernels" step。评估：两点都成立。
- 处理（提交 4409008a，待 GPU 单测通过后推送）：新增 `test_fused_experts_same_output_for_pre_quantized_input`（M = 160 / 256 / 512，覆盖 AITER fused-quant
  分界两侧；E = 257、topk 9、hidden 6144，严格相等）；`.buildkite/test_areas/kernels.yaml` 和 `test-amd.yaml` 的 MI355 FP4 and INT4 MoE Kernels step 加上该文件。


### 11.10 状态更新（12-10）：配方依赖的全部 PR，以及 12-09 的 review 处理

配方镜像（Infera #256，已于 12-07 合入 main）按 `deploy/docker/patches/vllm_glm52/series.txt` 在 nightly de7cf7f8 上打 11 个补丁，
Mooncake 用 v0.3.14 加 3 个补丁。镜像按既定决定保持现状，等补丁都进上游后统一更新并重测。

**镜像里的 vLLM 补丁 → 上游状态（12-14 更新）**

| 补丁 | 对应上游 PR | 作者 | 状态（12-14） | 变化 / 待办 |
|---|---|---|---|---|
| `61985-mxfp4-indexer-kcache-glm5` | [#61985](https://github.com/vllm-project/vllm/pull/61985) | whx-sjtu | open，**draft**，有冲突（`needs-rebase`，12-09 起）；head 仍是 `02d029f4`（12-04），没有 reviewer 回应 | 12-04 作者请 ROCm reviewer（AndreasKaratzas、tjtanaa）review 并授权 MI355 CI，至今没有回应；12-09 我们在 PR 下回复并附 #72480。待办：跟进作者 rebase |
| `61985-followup-mtp-draft-fp8-indexer-cache` | [#72480](https://github.com/vllm-project/vllm/pull/72480)（我们） | llying-001 | open，draft，叠在 #61985 `02d029f4` 上，随 #61985 一起冲突（`needs-rebase`） | 等 #61985 rebase / 合入后再 rebase 并转 ready |
| `58710-rebased-seq-lens-sync-skip` | [#58710](https://github.com/vllm-project/vllm/pull/58710) | NickLucche | open，`needs-rebase`，最后一次提交 10-25 | 12-10 yuzhouo7 贴了 gfx942 数据（长上下文 decode 里 95% 的同步可以跳过）帮助推动；作者仍未 rebase。若长期不动，可征得作者同意后用 fork#11 另开 PR |
| `69540-cpu-lru-no-heap-compaction` | [#69540](https://github.com/vllm-project/vllm/pull/69540) | dorado269 | **已合入**（11-30） | 下次重建镜像时去掉 |
| `68845-coalesce-adjacent-hit-ranges` | [#68845](https://github.com/vllm-project/vllm/pull/68845) | Alex-ai-future | **已合入**（12-03） | 下次重建镜像时去掉 |
| `69616-rocm-fused-shared-experts-once-per-token-dp` | [#69616](https://github.com/vllm-project/vllm/pull/69616)（我们） | llying-001 | **已合入**（12-14 02:33，shen-shanshan；合入前 Fangzhou-Ai 12-11 合入 main 并 `/ci run`） | 下次重建镜像时去掉；它合入后 #71277 / #71278 出现冲突 |
| `aiter-agrs-full-graph` | [#71125](https://github.com/vllm-project/vllm/pull/71125)（我们，取代 fork#13 旧设计） | llying-001 | open，`ready` + `verified`，没有人工 review；12-10 冲突已解决（head `2d59f835`，单测 68 过、pre-commit 过），描述已更新 | 需要 reviewer 和 `/ci run` |
| `60909-exact-size-pinned-host-buffers` | [#60909](https://github.com/vllm-project/vllm/pull/60909) | lobo235 | open，**reviewer 要求修改（CHANGES_REQUESTED）**，有冲突（`needs-rebase`），12-14 有更新；仍不含 CPU KV 层那一半 | KV 层交给 [#69254](https://github.com/vllm-project/vllm/pull/69254)（yuzhouo7，open，12-14 有更新）。配方仍用 fork#14 的精确锁页分配；上游目前没有 PR 覆盖私有 KV 层的取整，后续走统一分配器（12-18 已在 #53042 回复）。详见 `patches/CPU-KV-HOST-MEMORY.zh-CN.md` |
| `moe-mxfp4-dispatch` | [#71277](https://github.com/vllm-project/vllm/pull/71277)（我们） | llying-001 | open，`ready` + `verified`，shen-shanshan 12-09 已 approve；12-11 Fangzhou-Ai 合入 main 并 `/ci run`（head `4c0326a6`）；**12-14 #69616 合入后出现冲突**（`needs-rebase`） | 待办：解决冲突（保留 #69616 在 `prepare` 末尾的 localize），重跑单测和 pre-commit 后 push（需提交人同意） |
| `moe-mxfp4-dispatch-pack` | [#71278](https://github.com/vllm-project/vllm/pull/71278)（我们） | llying-001 | open，`ready` + `verified`；12-10 shen-shanshan 第二轮 review 两条意见；12-14 她合入 main 并 `/ci run`（head `59ed15c1`）；**随后出现冲突** | 第二轮 review 的改动在本地，12-17 已合入 #71277 / main 并解决冲突（head `26d8ae0e`，未 push）；按 reviewer 意见只在 AITER 路径打包；待 crusoe 跑 `fork16/run_71278_tests.sh` 后 push（收益复核见 11.11 更正） |
| `dsa-triton-decode-topk` | 不提上游（fork#17） | — | — | 只在 AgentX 这类长且长度差异大的上下文上有收益，配方打开、默认关 |

**Mooncake（`patches/mooncake_v0314/`）**

| 补丁 | 上游 | 状态 |
|---|---|---|
| `mooncake-pr4540-dest-nic` | [kvcache-ai/Mooncake#4540](https://github.com/kvcache-ai/Mooncake/pull/4540)（我们） | **已合入**（11-19），在 0.3.14 之后 |
| `mooncake-pr4541-ib-timeout` | [kvcache-ai/Mooncake#4541](https://github.com/kvcache-ai/Mooncake/pull/4541)（我们） | **已合入**（11-26） |
| `mooncake-zz-v0314-gpu-prefix-include` | — | 只是 #4540 在 v0.3.14 上编译需要的 include，换到含 #4540 的 Mooncake 版本后去掉 |

**相关但不重复的 PR**

| PR | 状态（12-10） |
|---|---|
| [#66771](https://github.com/vllm-project/vllm/pull/66771)（DP dispatch 前量化成 MXFP8，A8） | **12-09 被关闭**（未合入） |
| [#68648](https://github.com/vllm-project/vllm/pull/68648)（TP-SP 路径前量化成 MXFP4） | open draft，`needs-rebase`，最后一次提交 11-21 |

**12-09 收到的两条私下 review 意见（reviewer 发给提交人，PR 上没有记录）及处理**

1. "四个 PR 只在 GLM-5.2 上测过，改的却是公共文件；要么放进模型目录，要么换别的模型交叉验证。"
   - #71125、#69616 改的是公共机制（CUDA graph 捕获和通信层；AITER 融合共享专家的标记和 naive DP dispatch），模型代码走不到，放不进模型目录。
     做法：在 DeepSeek-V3-0324 上交叉验证（选它是因为 vLLM 官方 recipe 有 MI355X 的 DPA+TP 和 DP+EP 部署，而且它走 `deepseek_v2.py`，
     和 GLM-5.2 的 `deepseek_v32/amd` 是不同的模型代码）。DSV4.1 不合适：它的模型代码在 EP、DP≠1 或 TP≠8 时会关掉融合共享专家，
     #69616 的路径根本走不到；它的部署也用不到 #71125 的路径。
   - #71277、#71278 是可选优化，按提交人和 reviewer 同意的方案 2 改成：代码留在公共层，由模型声明启用；环境变量保留、默认关（方案 A）。
2. "#71278 的打包路径直接 return，跳过了 #69616 的 localize；#69616 先合、之后开 pack，共享专家又会算错。" 评估成立，已修（见下）。

**DeepSeek-V3-0324 交叉验证（12-09，nightly c0e35334；PR 的提交 cherry-pick 到 c0e35334 后挂载，镜像里对应文件经 md5 核对与 c0e35334 一致）**

- #69616：DP8 + `--enable-expert-parallel` + `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`（参照 vLLM 的 DeepSeek-R1 MI355X recipe）。
  main：smoke 0/5（乱码），GSM8K 0.0023 / 0.0000；PR：smoke 5/5，GSM8K 0.9386 / 0.9371（flexible / strict）。
- #71125：DP8 × TP1（recipe 的 "8xMI355X (DPA+TP)"），两台节点各一对（main→PR，PR→main），1k/1k c128，1,280 请求，0 失败。
  TPOT p50 30.96 / 31.31 ms → 28.13 / 27.51 ms（平均 −10.6%），吞吐 3,848 / 3,792 → 4,170 / 4,175 tok/s（+9.2%）。
  同一组两次的差异 0.5–2.2%，远小于组间差距；TTFT 同组两次就差 14–31%，不作比较（PR 只影响 decode 的 FULL graph）。
  GSM8K main 0.9439 / 0.9439，PR 0.9469 / 0.9462。PR 侧日志都有 `Using AITER custom AG/RS`，main 侧没有。

**#71277 / #71278 的改动（12-09，push 后 head：#71277 `88d55972`，之后 reviewer 合入 main 为 `b675fe89`；#71278 `eb549d2f`）**

- #71277：新增 `FusedMoEConfig.allow_mxfp4_dispatch`（默认 False）。modular kernel 和 `AiterExperts.workspace_shapes` 都要求模型声明了它；
  `deepseek_v32/amd/model.py` 只在 target 的 `model_type == "glm_moe_dsa"` 时设置（DeepSeek-V3.2 共用这份代码但不会打开；
  用 target 的 config，因为 MTP draft 的 config 会被改名为 `deepseek_mtp`）。环境变量保留、默认关。
  先例：`VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS` 同样是"环境变量默认关 + 模型代码再限制"；MoRI 的 #59596 / #61962 不需要开关，
  因为 `--all2all-backend mori` 本身就是开关，而 naive DP dispatch 是默认路径。
- #71278：打包 gather 改为在原来 EP 组 dispatch 的位置执行，返回格式与 dispatch 相同，之后的步骤（包括 #69616 的 localize）两条路径共用，
  与合入顺序无关。新测试 `test_packed_prepare_returns_through_the_common_tail`。
- GLM-5.2 实测（nightly c0e35334 + 两个 PR，两个文件加了只用于本次检查的日志）：每个 DP rank 76 个 MoE kernel 都声明允许
  （75 个 MXFP4 层 + 1 个 MTP 层，MTP 层 experts 是 BF16，自动走 BF16）；开关打开时 300/300 层走 MXFP4（R1 同时 300/300 走打包），关时 0；
  decode step p50 −1.9%（两者都开）/ −3.0%（只开 #71277，两半交换）；GSM8K 0.9659（关）/ 0.9712（开）。
  AL gate 没跑成：`/perf_apps` 满，下载 SPEED-Bench 需要 25 GiB；之后清掉了 20 个旧 eval 缓存（可用空间 21 GB → 575 GB）。
- 单测：#71277 54 过，#71278 86 过（nightly 2ef14f90，基线 a1f96766）。pre-commit：main 新增了 `ty` 类型检查，
  #71277 的 `hasattr` 写法和 #71278 测试 mock 各报 1 处，已修；之后又和 main 在 `kernels.yaml` 同一位置各加了一行测试而冲突，两行都保留。
  最终两个 PR 19 项全过。#71125、#69616 用新规则预检也全部通过。
- 12-10：四个 PR 的描述都已更新（#71277 / #71278 写明 opt-in 和提前 return 的修复；#71125 / #69616 加上 DeepSeek-V3 交叉验证和"为什么在公共代码里"），
  #71277 / #71278 各发了一条评论说明改动。

**待办**

1. ~~#71125 冲突~~ 12-10 已解决：合入 main，`test_cudagraph_manager.py` 两边测试都保留；核对了 main 的 #71152（warmup 改为每个 regime 一次）没有改变 FULL 捕获的标记位置；单测 68 过（nightly a7969e71）、pre-commit 19 项过，push 为 `2d59f835`，描述的单测段同步更新。
2. #71277：等 Buildkite #109755 结果；确认 shen-shanshan 的 approve 在新 head 上是否仍有效。
3. #71278、#69616、#71125：找 reviewer，`/ci run` + workflow 审批。
4. #61985 再次冲突、#58710 长期不动：跟进作者；#58710 可考虑征得同意后另开 PR。
5. 镜像：#69540、#68845、Mooncake #4540 / #4541 已进上游，下次重建时去掉对应补丁。

### 11.11 #71278 第二轮 review（12-10，shen-shanshan 两条行内意见）与在新 nightly 上的复测

- 意见：① 只在 gather 真走 AITER custom AG 时才打包（RCCL 本来就把 4 个 gather 合成一次）；② 不要从 MoE 层直接取通信层的 all2all manager。两条都成立。
- 本地改动（未 push，fork16 `c0936fe0`）：新增 `GroupCoordinator.dispatch_packed(pack, num_tokens)` → `DeviceCommunicatorBase` / `All2AllManagerBase`
  （默认返回 None）→ `AgRsAll2AllManager` 用 `DeviceCommunicatorBase.all_gatherv_is_per_tensor(sizes)`（CUDA：与 `all_gatherv` 同一 AITER 判断）决定，
  不打包时不调用 pack。单测 90 过（nightly a7969e71），pre-commit 19 项过。
- GLM-5.2 复测（nightly a7969e71 = AITER v0.1.31.post1，+ #71125 + #71277 + 本改动；只差 PACK 开关；作业 38063 / 38077，第一次 R2 因
  `hipIpcGetMemHandle failed` 在 NCCL 初始化阶段失败，与改动无关，日志在 `results/pack71278-glm52/R2-failed-hipipc/`）：
  - 探针：打包组每个 DP rank 75 层在 FULL graph 捕获时打包（300/300），eager 步骤全部不打包（300/300）；对照组 0。行为符合预期。
  - decode step p50：R1 打包 52.17 / 不打包 52.08 ms（+0.2%），R2 51.54 / 51.87 ms（−0.6%），平均 −0.2%，在噪声内。
    旧 nightly 1b7ddf0e（AITER v0.1.29.post1）上是 −1.2% / −1.1%。vLLM 通信代码两版之间基本没变，推测是 AITER custom all-gather 的同步开销降低。
- ~~结论与待决定：在当前 AITER 上 #71278 已无可测收益；建议不 push 这次新增通信层 API 的重构，回复 reviewer 附数据并建议关闭或转 draft（需提交人决定）。~~
- **更正（12-11 微基准，`results/agpack-12111729/`）**：上面"AITER 升级后收益消失"是用两轮端到端噪声数据做的推测，没有隔离验证，不成立。
  同一脚本在两个 nightly 上测 gather 本身（4 卡，每卡 104 token，graph 内）：4 次 AITER gather 23.75 / 23.69 µs，打包（含 pack/unpack）15.90 / 16.07 µs
  （AITER v0.1.29.post1 / v0.1.31.post1），两版几乎一样，每个 MoE 层省约 7.7 µs，75 层约 0.57 ms，约占 52 ms decode step 的 1.1%，与旧 nightly
  上的端到端 −1.1% / −1.2% 吻合。新 nightly 上的 −0.2% 是两轮、轮间差 0.6 ms 的测量，分辨不了 1% 的差别，原因未进一步查证。
  RCCL 场景：4 卡等长时打包基本无收益（reviewer 说得对），8 卡等长、各卡不等长时 RCCL 打包仍有明显收益（eager 的 pack 开销未实测）。
  处理：按 reviewer 意见收窄到 AITER 路径；12-17 本地合入 #71277（b40f9ba7）与远端 59ed15c1，修正合并带来的 import 顺序，head 26d8ae0e，
  测试包 `upstream-validate/fork16/run_71278_tests.sh`（pre-commit + nightly 12454414 上的单测），通过后再 push 并回复 reviewer。
  recipe 镜像（de7cf7f8，旧 AITER）不受影响。

### 11.12 状态更新（12-14）

- **#69616 已合入**（12-14 02:33，shen-shanshan）。合入前 Fangzhou-Ai 在 12-11 合入了一次 main 并 `/ci run`。
- **#71277 / #71278 因 #69616 合入而冲突**（都改了 `naive_dp_ep.py` 的 `prepare`）。#71277 在 12-11 由 Fangzhou-Ai 合入 main 并 `/ci run`（head `4c0326a6`）；
  #71278 在 12-14 由 shen-shanshan 合入 main 并 `/ci run`（head `59ed15c1`，不含我们本地第二轮 review 的改动）。待处理：解决冲突（需保留 #69616 在 `prepare` 末尾的 localize）。
- **#60909 被要求修改（CHANGES_REQUESTED）**，且有冲突；#69254 12-14 有更新。
- #61985 仍是 draft 且有冲突；#72480 随之冲突；#58710 无进展；#71125 等 review。
- 原理讲解、精度地图、各依赖 PR 的说明见 `PR-EXPLAINER.zh-CN.md` 第 6、7 章。
