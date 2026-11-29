# P 端 DBO / microbatching 可行性分析（DeepSeek-V4.1-Flash，ROCm，2026-11-29）

只读代码调查，没有跑 GPU。源码：`vllm-src-9c1d45c2`（镜像内 vLLM），下文路径都相对它。
部署：P = vLLM TP1×DP2（2×MI355X），无 `--enable-expert-parallel`，`--moe-backend aiter`，a4w4（`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`），
Engram `cpu_offload`（解析结果 `dp_shared_memory=True`），DSpark，`--max-num-batched-tokens 16384`，`cudagraph_mode=FULL_AND_PIECEWISE`
（breakable cudagraph），16k 满步走 eager，运行时补丁 `instr/p_fp4_dispatch.py`、`p_fp8_combine.py`、`aux_prio.py`。

## 0. 结论

- **直接打开 vLLM DBO：不做（no-go）。** 去掉 Engram 那一处校验后，DBO 能启动，但会出两个问题：
  1. **性能大幅倒退。** microbatching 会关掉 "Decoder SWA bounded replay"（`amd/model.py:1136`）。现在 eager prefill 步里第 20 层只为所有 token
     写 KV，第 20 层其余部分和第 21–39 层只跑每个请求最后 128 个 token（日志 `model.py:744`）。关掉以后这 20 层都要跑满 16k token，
     P 满步大约慢 70–90%；DBO 最多省下约 50 ms 通信，远远补不回来。
  2. **结果错误。** Engram 的 staging buffer 是两个 ubatch 共用的，lookback 也没有按 ubatch 切；`_replay_start` 设备缓冲被第二个
     ubatch 覆盖（第 2 节）。
- **MoE 通信路径本身已经支持 DBO**（第 1 节）：ROCm 上 `MoEPrepareAndFinalizeNaiveDPEPModular.supports_dbo()` 为真，all-gather /
  reduce-scatter 在 DBO 下切到 comm 流，并在发起前让出 CPU。我们的 FP4 dispatch / FP8 combine 补丁也兼容这条路径。缺的全在模型侧，
  外加 decoder replay 的结构问题。
- **建议先做的替代方案（go）：在 MoE 层内部做 2 段（或 3 段）流水重叠**，写成 env 开关的运行时补丁 `instr/p_moe_chunk.py`（第 5 节）。
  它不动线程、ubatch 元数据、Engram、replay 或 DSpark，只包一层 `FusedMoEKernelModularImpl.apply`。预计藏住 MoE 通信的 45–55%（2 段）
  到 60–65%（3 段），P 满步 −9~−14%，吞吐 +10~+16%。DSpark draft 层的 MoE 也会自动被覆盖。
- 完整 DBO（"只对 replay 之前的层做 DBO"）作为第二阶段：理论收益更大（藏住约 75–85% 的目标模型 MoE 通信，约 +15~20%），
  但要改 6 处（第 4 节）、改动量大，还有 CPU 发射翻倍、线程死锁等风险。等 2 段流水证明重叠在引擎里确实生效、而且还需要更多收益时再做。

## 1. P 用的 MoE 路径，以及它的 DBO 挂点

| 环节 | 实际类 / 实现 | 位置 |
|---|---|---|
| all2all backend | `auto` → 不满足 one-sided 条件 → `allgather_reducescatter` | `config/parallel.py:128 _resolve_all2all_backend` |
| all2all manager | `AgRsAll2AllManager`；无 EP 时 `_get_comm_group` 返回 **DP group**，`_get_sizes` 读 `dp_metadata.get_chunk_sizes_across_dp_rank()` | `distributed/device_communicators/all2all.py:57`，`cuda_communicator.py:217` |
| prepare/finalize | `MoEPrepareAndFinalizeNaiveDPEPModular`（日志 "Falling back to AllGather+ReduceScatter"） | `fused_moe/all2all_utils.py:221`，`prepare_finalize/naive_dp_ep.py` |
| kernel 外壳 | `FusedMoEKernelModularImpl`（`_prepare`→`_fused_experts`→`_finalize`，同步路径，`supports_async()=False`） | `fused_moe/modular_kernel.py:1213/1355/1534/1612` |
| experts | AITER a4w4（`AiterMxfp4Experts`，`defer_input_quant`，FlyDSL `gemm1/2_a4w4`）；`DeepseekV4MoE` 用 `FusedMoEFactory`，不是 MegaMoE | `models/deepseek_v4/amd/model.py` |
| 集合通信 | `dp_group.all_gatherv` / `reduce_scatterv` → PyNccl（RCCL），**用当前流**（`pynccl.py:311 stream=current_stream()`） | `cuda_communicator.py:970/610` |
| shared expert | `SharedExperts` 走 `MULTI_STREAM_OVERLAPPED`，放在 `aux_stream()`（≤65536 token），输出和事件按 `dbo_current_ubatch_id()` 分槽，已兼容 DBO | `fused_moe/runner/shared_experts.py` |

DBO 挂点已经有了：`naive_dp_ep.py:145 supports_dbo()` 在 ROCm 上返回 True（注释写着 "Only validated on ROCm so far"）。`prepare()` 的
dispatch 和 `finalize()` 的 combine 都包在 `_comm_region()` 里。DBO 开启且不在 graph capture 中时，流程是：
`dbo_yield_and_switch_from_compute_to_comm()`（记录 compute 完成事件 → 让出 CPU 给另一个 ubatch → 切到 comm 流并等 compute 事件）
→ 发起集合通信 → `dbo_switch_to_compute_sync()`（compute 流等 comm 完成事件）。
推演 GPU 顺序：compute 流依次是 `[A attn][B attn][A experts][B experts]…`，comm 流依次是 `[AG_A][AG_B][RS_A][RS_B]…`。
AG_A 和 B 的 attention 重叠，AG_B 和 A 的 experts 重叠，RS_A 和 B 的 experts 重叠，RS_B 和 A 下一层的 attention 重叠，
所以每次通信都能和另一个 ubatch 的计算重叠。`dispatch-combine-overlap` 对 AgRs 有意义：它重叠的就是 AG/RS 本身。
comm 流在 ROCm 上是高优先级流（`ubatching.py dbo_comm_stream_priority()=-1`）；`platforms/rocm.py:1307 prepare_ubatch_streams` 处理了
hipBLASLt handle 在 null 流上做 memset 导致的挂起。

我们的补丁在 DBO 下：
- `p_fp4_dispatch`：量化在 `_comm_region` 之前，跑在 compute 流；反量化在 `prepare()` 返回后，也在 compute 流，此时 compute 已经
  等过 comm。`_tls` 是线程局部的，ubatch 线程之间不会串。`_tokens_ok` 读的是每个 ubatch 自己的 dp_metadata（两 rank 各 8k，合计 16k），没问题。
- `p_fp8_combine`：在 `combine_into_output` 里执行，所以整个过程（量化、send/recv、dequant-add）都落在 comm 流上；`output` 由 compute
  流分配，compute 退出 region 时会等 comm。没问题。
- 跨流的显存复用由 DBO 的事件顺序保证：comm 流先等 compute 事件，compute 流再等 comm 事件。

## 2. 为什么 Engram 被拒，其它组件在 microbatching 下会怎样

`config/vllm.py:1570` 的拒绝是一刀切的配置校验。代码里实际存在下面这些问题：

**Engram（`models/deepseek_v41/common/engram.py`，`amd/model.py:848-899`）**
1. **staging buffer 和事件被两个 ubatch 共用（正确性 bug）。** `Engram._init_staging` 每层只有一份持久的 `staged_rows`（大小
   `max_num_batched_tokens × dp_size`）和一个 `_prefetch_done`。模型 forward 一开始就调 `prepare_embeddings()`，把第 1、14 层的行
   查表写进 `staged_rows[:n]`。ROCm 上 `_engram_lookup_thresholds` 返回 `inline=None`，所以总是放到 prefetch 流上异步做。
   执行顺序是：A 写完 staging，跑到第 0 层 MoE dispatch 时让出 CPU；B 接着写同一段 `staged_rows[:n]`；A 回到第 1 层时读到的是 B 的行。
   修法：偏移改成 `dbo_current_ubatch_token_offset()`，即 `staged_rows[off:off+n]`。整个 batch（含 padding）不超过
   `max_num_batched_tokens`，所以不需要额外显存。`_ready_rows` 也加同样的偏移；`_prefetch_done` 改成每个 ubatch 一个
   （按 `dbo_current_ubatch_id()` 取），这一点只为性能，不影响正确性。
2. **lookback 没有按 ubatch 切（正确性 bug）。** `lookback_token_ids` 的形状是 [num_reqs, depth]，由 `DeepseekV41ModelState`
   为整个 batch 准备。`ubatch_utils.slice_model_inputs` 只切 `input_ids/positions/inputs_embeds/intermediate_tensors`，所以 ubatch B
   拿到的 lookback 行号对不上：它的 `query_start_loc` 已按自己的请求重新编号。另外，跨越切分点的那个请求在 B 里的 chunk 起点是
   `tok_start`，它需要的 lookback 是 `tok_start` 前面 3 个 token（这些 token 在 A 里），而不是这个 chunk 原来的 lookback。
   修法（约 25 行）：每个 ubatch 用 `lookback[req_slice]`；如果 B 的第一个请求是跨界的，用整个 batch 的 `input_ids[tok_start-depth:tok_start]`
   拼出这一行（不够长时用原 lookback 的尾部补）。`NgramHashState` 是无状态的，只要输入对就行。另一种做法是在切分前对整个 batch 算一次
   hash，再按 token 切，但那需要整个 batch 的 `query_start_loc`，而 ubatch 模式下不构建整批的 attention 元数据，改动反而更大。
3. **DP 集合通信。** 我们的配置是 `dp_shared_memory=True`，表的 `dp_size=1`：`gather_engram_hashes` 直接返回，不走 `_gather_engram_rows`，
   `EngramBatch.create` 返回 None，**Engram 没有任何 DP 集合通信**。其它配置（例如 `dp_shared_memory=False` 的 GPU 表）会在 compute 流上
   发 DP all_gather，或在 `torch.distributed` device_group 上发 all_to_all，而另一个 ubatch 的 AgRs 正在 comm 流上用同一个 DP communicator，
   有乱序 / 死锁风险，`EngramBatch` 的 `packed_rows/fp8_values` 也是共用的。这大概是上游一刀切拒绝的主要原因，但和我们无关。
   结论：对我们的配置，Engram 只要改 1 和 2，属于小补丁。

**Decoder SWA bounded replay（决定性问题）**
- `amd/model.py:1119 _decoder_replay_supported`：`use_ubatching` 为真时返回 False，并 warning "Decoder SWA bounded replay is off"。
  理由是 "the replay-layer batch shrinks per rank, which … microbatching cannot follow"。
- replay batch 由 `nvidia/model_state.py:528 _prepare_replay_batch` 在 `prepare_attn` 里为当前 batch 构建（自带 forward context 和
  dp_metadata，含 `_agree_across_dp` 这一 CPU 集合通信）。ubatch 模式下 `prepare_attn` 对每个 ubatch 调一次，最后一个 ubatch 会覆盖
  `decoder_replay_layers.replay_batch`。
- 关掉 replay = 第 20–39 层都跑满 token，这就是第 0 节说的倒退。DBO 要成立，必须保留 replay（第 4 节第 5 项）。

**SWA 前缀 replay 的 `_replay_start`（正确性 bug）**
- `model_state.py:474 _upload_replay_start` 写的是同一个设备缓冲 `self._replay_start[:num_reqs]`。`UBatchRunner.prepare` 先给两个 ubatch
  建好元数据再运行，所以 A 的 `ReplayAttnMetadata(replay_start)` 会被 B 覆盖。前缀命中率约 95%，几乎每步都会碰到。
  修法：在 ubatch prepare 期间给每个 ubatch 用独立的缓冲。

**mHC**
- `amd/mhc.py:30 supports_mhc_overlap`：ubatching 下关掉。它只在 ≤128 token（decode）时生效，对 prefill 无影响。
- `amd/model.py:337 use_mega_mhc`：ubatching 下关掉，理由是 "scratch is per stream and must exist before capture"。P 的 profile 里
  `mega_mhc_kernel` 约占 4%，退回非 mega 路径会多花一些（具体多少未知）。eager ubatch 的 compute 流就是主线程的当前流，scratch 已经存在；
  只要不 capture ubatch 化的 FULL graph（把 `--dbo-decode-token-threshold` 设得很大），就可以在 load 之后强制设 `use_mega_mhc=True`。风险中等。

**sparse MLA / indexer / compressor 元数据**
- V2 runner 每个 ubatch 有自己的 metadata builder（`attn_utils.py:292`，`AttentionGroup.get_metadata_builder(ubatch_idx)`）。
  `_slice_input_batch` 重算 `query_start_loc`、`seq_lens`；`CommonAttentionMetadata` 只用这两个，切法一致。
- 跨界请求：B 的 `seq_lens` 包含 A 那段 token。两段 attention 按层交替入同一个 compute 流，A 第 L 层先于 B 第 L 层执行，所以 B 读得到
  A 写入的 KV / 压缩 KV，设计上是对的。但 `num_computed_tokens_np` 没有对跨界请求做调整；compressor（4/128 分组）在切分点的部分组
  靠 cache 里的状态衔接。这两点没有逐一核对 builder，**必须用 gsm8k / needle 16k·128k 验证**。
- 3 条 attention aux 流：eager prefill 下 `enable_multi_stream_overlap` 返回 False（dict 元数据），不受影响。
- `sparse_attn_indexer.py:1380` 的 ubatching 判断只关 DCP 直连 top-k，与我们无关。

**DSpark**
- `config/vllm.py:3604` 的注释说 runner 只把目标模型的 decoder forward 切成 microbatch，drafting 在之后对整个 batch 跑。aux hidden states
  由 `merge_ubatch_outputs` 按 token 拼接。spec runner 在 ubatching 下设 `can_reuse_target_attn_metadata=False`，drafter 要自己重建元数据，
  多一些 CPU 开销。`needs_mtp_hidden_buffer` 对 dspark 返回 False，不存在 `_mtp_hidden_buffer` 被覆盖的问题。
- 代价：drafter 那几层 MoE 的通信不会被 DBO 重叠。

**KV connector**
- Mooncake（含 infera 子类）和 UMBP 的 `save_kv_layer` 都是空操作，按块在 step 之后保存或推送；OffloadingConnector 也一样
  （`wait_for_save` → `prepare_store_kv`）。`pre_forward` / `finish_forward` 仍然对整个 batch 调一次（`model_runner.py:2190` 附近）。
- UMBP `wait_for_layer_load` 在 ubatch 里会被调两次，它是幂等的（`umbp/worker.py:185`）。不构成阻碍。

**shared expert aux 流**
- 输出和事件已按 ubatch 分槽，没有正确性问题。
- 性能风险：`aux_prio.py` 把 aux 流设成高优先级，DBO comm 流也是高优先级（-1），两者可能被映射到同一个硬件队列，导致 AG 排在
  shared-expert GEMM 后面。需要实测 `AUX_STREAM_PRIORITY=0/1` 和 `VLLM_DISABLE_SHARED_EXPERTS_STREAM=1` 的组合。

**其它**
- DBO 不支持纯 `PIECEWISE` cudagraph；我们是 `FULL_AND_PIECEWISE`，可以。
- 默认 `dbo_decode_token_threshold=32` 会在启动时额外 capture ubatch 化的 uniform-decode FULL graph（`cudagraph_utils.py:262`），
  要设成很大的值来避免。
- workspace 会翻倍（`gpu_worker.py:607`）。
- 某个 ubatch 线程抛异常时，另一个线程会永远停在交接点上，整个 step 挂住（`ubatch_utils.py` 注释里写明了）。

## 3. DBO 对 eager prefill 和 DP2 MoE-as-TP 是否适用

- 启用 DBO 时会构建 runner：DP>1 时 `maybe_build_ubatch_runner` 生效（DP=1 时 dispatch-combine-overlap 不建 runner）。
- `dbo_schedule` 默认值：只有在 `TP>1, DP=1, 无 EP`（pure_tp）时才是 all-reduce-overlap；我们是 TP1×DP2，所以是
  **`dispatch-combine-overlap`**。这是对的，它重叠的就是 naive DP/EP 的 AG/RS。
- 每步的决策（`v1/worker/gpu/dp_utils.py:127`）：所有 rank 都允许 ubatching，且**各 rank token 数的最小值** ≥ `dbo_prefill_token_threshold`
  （默认 512）。成立时**每个 rank 都 pad 到最大 rank 的 token 数**，再在 padded 长度的中点切开；查不到 FULL graph 就退回 eager（`cg_mode=NONE`），
  16k 满步就是这种情况。所以 eager prefill 步会走 DBO，阈值没有问题。
- 代价：DP 两 rank 不均时，小的一侧要 pad 到大的一侧，padding 行也要过 dense 层和 MoE。P 满步占 82–92%，满步时影响小。可以把阈值提到
  例如 12k 来限制 padding；也可以改成不 pad、按各 rank 实际长度切（AgRs 本身支持不等长），这需要改 `_make_forward_contexts` 和 dp 同步。
- 每个 ubatch 的 forward context 自带 `DPMetadata(num_tokens=ubatch 长度)`，`AgRsAll2AllManager._get_sizes` 读到的就是每个 ubatch 的大小，对得上。

## 4. 完整 DBO 的最小补丁方案（第二阶段，`instr/p_dbo.py`，开关 `VPD_P_DBO=1`）

启动参数（只加在 P 上）：`--enable-dbo --dbo-prefill-token-threshold 8192 --dbo-decode-token-threshold 1000000`。
补丁按项目里的 MetaPathFinder 风格写：

1. **放开校验**：替换 `VllmConfig._resolve_and_verify_engram_config`，复制原实现，去掉 use_ubatching 那个分支；只在 dp_shared_memory 时放行，
   否则仍然 raise。
2. **Engram staging 偏移**：包 `Engram.prepare_embeddings` / `_ready_rows`，在 `dbo_enabled()` 时用 `staged_rows[off:off+n]`；
   `_prefetch_done` 改成两个，按 `dbo_current_ubatch_id()` 取。
3. **lookback 按 ubatch 切**：包 `UBatchRunner.begin_capturable_run`。它手上有 `ubatch_state.slices` 和整批 `model_inputs`，在启动线程前
   给每个 ubatch 生成自己的 `lookback_token_ids`（跨界请求按第 2 节修正），塞进各自的 inputs（需要复制 `slice_model_inputs` 那几行）。
4. **`_replay_start` 分缓冲**：包 `UBatchRunner.prepare`，期间设线程局部变量 `ubatch_prepare_idx=i`；包
   `DeepseekV41ModelState._upload_replay_start`，按 i 写到独立的预分配缓冲。
5. **保留 decoder replay（最大的一项，约 150 行）**：
   - 包 `_decoder_replay_supported`，忽略 use_ubatching。
   - 在 `UBatchRunner.prepare` 里：对每个 ubatch 调 `prepare_attn` 时临时把 `model_state.decoder_replay_layers` 置为 None，跳过按 ubatch 建
     replay batch；全部做完后，用整个 batch 的 `input_batch / block_tables / slot_mappings` 和整批 replay_start 调一次 `_prepare_replay_batch`。
   - 包 `DecoderReplayLayers.__call__`：在 ubatch 线程里（`dbo_enabled()` 且 `replay_batch` 不为空）只做 `write_batch_kv(...)`，此时用的是
     ubatch 自己的 forward context 和 slot mapping，切分点那一层仍为本段所有行写 KV；然后把输入 `(hidden_states, pre_mix, post_mix,
     res_mix, residual)` 存到线程局部，返回形状正确的占位张量，让 forward 的尾部空跑（ubatch 输出丢弃）。
   - 包 `UBatchRunner.run`：`finish()` 之后按 token 拼接两段存下的输入，得到整批张量；在主线程、在 `replay_batch.forward_context` 下调
     `decoder_replay_layers._run(...)`；再执行 forward 的尾部（`mono_flush` → `hc_collapse_triton(h, pre_mix)` → `norm`）；
     aux 是"早期 aux（取自各 ubatch 输出、拼接）"加上"late aux（来自 replay）"。replay 层那几百个 token 不切 ubatch，跟现在一样。
6. **mega mHC**：load 之后把各层 `use_mega_mhc` 恢复为原判定（不考虑 ubatching）。可选。

风险：
- 改动面大（模型 forward 的尾部要在补丁里复制一份，绑定镜像版本）。
- 线程交接时出错会挂住整个 step（`hang_watch.sh` 能兜底）。
- **CPU 发射翻倍**：eager 的 16k 步拆成 2×8k，Python 线程在每个 MoE 处交接，如果每层的 CPU 发射时间超过 8k 段的 GPU 时间（约 3 ms/层），
  就会变成 CPU 受限。要先用 vpd_steplog 或 py-spy 量 eager 步的 CPU 时间。
- ROCm 上"event wait 偶发挂起"的历史问题（`rocm.py:1291` 注释）。
- comm 流和 aux 流可能共用硬件队列。
- 跨界请求的 compressor / indexer 正确性需要验证。
- DP padding。

预期：目标模型 20 层 MoE 的通信大部分能藏住，每步只暴露第一个 AG 和最后一个 RS，drafter 部分藏不住；扣掉 8k GEMM 效率下降、
mega-mHC 和 padding 的代价，净收益约 +15~20%。前提是 replay 保住、并且不变成 CPU 受限。

如何确认 DBO 生效：
- 日志 `Dual batch overlap is enabled.`（`ubatch_utils.py:629`）；
- 补丁自己的 `[p_dbo] step ubatched: sizes …`（前 N 次）；
- 不能出现 "Decoder SWA bounded replay is off"；
- profile 里 compute 流有两段交错的层序列，`ncclDevKernel_Generic_*` 在另一个硬件队列上，与 `gemm1/2_a4w4` 时间重叠。

## 5. 推荐方案：MoE 层内 2 段（或 3 段）流水（`instr/p_moe_chunk.py`，开关 `VPD_P_MOE_CHUNKS=2`）

思路：16k 步的 MoE 在层内把每个 rank 的 token 切成 K 段，comm 走一个高优先级 comm 流，用事件排序，不用线程：

```
compute: q1 q2 | [wait AG1] dq1 E1 W1 | [wait AG2] dq2 E2 W2 | [wait RS2]
comm   :       AG1 AG2              RS1                  RS2
```
其中 AG2 和 E1 重叠，RS1 和 E2 重叠；AG1 由 aux 流上的 shared expert 部分填充；只有 RS2 完全暴露。

实现要点（包 `FusedMoEKernelModularImpl.apply`，约 150–200 行）：
- **进入条件**（两个 rank 必须得出相同结论）：`VPD_P_MOE_CHUNKS≥2`，不在 capture 中，`not dbo_enabled()`，`prepare_finalize` 是
  `MoEPrepareAndFinalizeNaiveDPEPModular`，没有 LoRA，`apply_router_weight_on_input=False`，`expert_map is None`，DP group world=2，
  两 rank token 总数 ≥ `VPD_P_MOE_CHUNK_MIN_TOKENS`（默认 4096）。不满足就走原来的 `apply`。
- **每段大小**：rank r 的第 k 段为 `n_r*(k+1)//K - n_r*k//K`。每次 dispatch/combine 前临时改 `dp_metadata.local_sizes`
  （`AgRsAll2AllManager._get_sizes` 和 `p_fp8_combine` 都读它），用完恢复。
- **dispatch**：在 compute 流上做 FP4 量化（复用 `aiter dynamic_mxfp4_quant`，和 p_fp4_dispatch 一致），记录事件 →
  `with torch.cuda.stream(comm)`：等事件，`get_ep_group().dispatch(q, topk_w, topk_ids, extra_tensors=[scale])`，记录 `ag_k` 事件。
  所有段的 AG 先全部发出去。
- **每段计算**：compute 流等 `ag_k` → `mxfp4_to_bf16` → `self._fused_experts(..., output_alias=None)` → weight/reduce
  （复制 `naive_dp_ep.finalize` 前半段）→ 记录 `ex_k` 事件 → `with torch.cuda.stream(comm)`：等 `ex_k`，
  `get_ep_group().combine_into_output(out_k, output[rows_k])`（p_fp8_combine 的 FP8 交换会自动生效）。
- 最后 compute 流等最后一个 RS 完成；之后调用一次 `_maybe_apply_shared_experts`，保持原语义。
- **必须避开 scratch 复用竞争**：
  - `_allocate_buffers` 里 `fused_out` 默认是共享 workspace13，或者 symm scratch（`allocate_combine_input`，按 ubatch id 作为 key）。
    第 2 段的 experts 会覆盖第 1 段 `fused_out`，而此时 RS1 还在 comm 流上读它。补丁在分段模式下让 `allocate_fused_expert_output`
    （以及 `_allocate_combine_input`）为每段返回新的 `torch.empty`。
  - 每段临时张量一直持有到最后一次等待之后，避免主流过早复用；comm 流上分配的 AG 输出在下一次 comm 使用前已经通过事件排在主流使用之后。
- **profile run 也要走分段**：profile run 是 eager，token 数到阈值就会进入分段模式，额外的 `fused_out` 显存会被计入，避免 KV 预算被高估。
- **加载**：`p_moe_chunk.pth` 里写 `import p_moe_chunk`，MetaPathFinder 挂在 `vllm.model_executor.layers.fused_moe.modular_kernel` 上；
  与 p_fp4_dispatch / p_fp8_combine 并存：分段模式不调 `prepare()`，所以 FP4 量化由本模块自己做；FP8 combine 仍走被补丁过的
  `combine_into_output`。
- **日志**：
  - 补丁成功：`[p_moe_chunk] patched FusedMoEKernelModularImpl.apply in pid … (K=2, min 4096)`；
  - 前 3 次进入分段：`[p_moe_chunk] pid … rank r: chunks [[a0,a1],[b0,b1]] gathered … comm stream 0x… prio …`；
  - 每 1000 次打印一次分段 / 未分段的计数。

估算（以当前每层 AG(FP4) ≈ 0.9 ms、RS(FP8) ≈ 1.65 ms、topk AG ≈ 0.1 ms 计；约 20 层目标模型 MoE 跑满 token，加 DSpark draft 层）：
- 现在每层暴露约 2.65 ms（shared expert 已经藏在 AG 下）。
- K=2：暴露约 AG/2（部分被 shared expert 填掉）+ RS/2 + 2×约 30 µs 启动延迟 ≈ 1.0–1.3 ms/层，每层省约 1.3–1.6 ms，
  每个 16k 步省约 28–34 ms（275 ms 的 −10~12%）；扣掉半长 a4w4 GEMM 效率下降（MoE GEMM 约占 17–26%，按变慢 3–5% 计约 +1%），
  **净 −9~−11%，吞吐 +10~+12%**。如果通信实际占比按 25–35% 算，收益相应上调到 +13~16%。
- K=3：暴露约 (AG+RS)/3 ≈ 0.85 ms/层，再多省约 8 ms，但 GEMM 效率下降更明显。K=2 和 K=3 都测。
- 依据：`rccl_overlap_test.py`（EXPERIMENT 5.x）在 P 的真实尺寸下，副流上的 GEMM 能被 all-gather 完全藏住，all-gather 本身不变慢。
  说明 MI355X 上 RCCL（xGMI 受限）和计算可以真正并行。

风险：
- comm 流和 aux 流都是高优先级，可能落在同一个硬件队列，导致 AG1 排在 shared-expert GEMM 后面。实测三种组合：
  {comm 高, aux 高}、{comm 高, `AUX_STREAM_PRIORITY=0`}、{comm 普通}。
- 同一个 DP communicator 在不同步之间分别从主流和 comm 流使用。分段步结束前主流等了最后一个 RS，所以是串行的；
  分段步内所有 DP 设备集合通信都在 comm 流上，两 rank 的发起顺序一致。
- 显存：每段多一个 `fused_out`（约 168 MB，16k gathered × 5120 bf16），profile run 会计入。

验证：
1. **正确性**：gsm8k、needle 16k / 128k（现有门禁），并和 `VPD_P_MOE_CHUNKS=0` 逐 token 对比 logits / 首 token。
2. **是否真的重叠**：smoke 跑完后抓一次 profile（`PROFILE_SMOKE=1`）。看 `ncclDevKernel_Generic_*` 所在的硬件队列号是否不同于
   `gemm1_a4w4` / `gemm2_a4w4`，以及时间上是否重叠。指标：重叠时间 / 通信总时间，K=2 目标 ≥45%；GPU busy 内"通信 + 计算"之和
   大于窗口长度，说明有重叠（之前的 profile 里两者之和正好等于忙碌时间，即完全没重叠）。
3. **收益**：vpd_steplog 的 P 满步均值（当前约 269–280 ms），以及 c768 / c832 的端到端吞吐。

## 6. 其它备选

- **AITER MegaMoeTP（FlyDSL 单 kernel 把 AG+GEMM1+act+GEMM2+RS 融在一起）**：源码在 `kopt-20261109/src/aiter/aiter/ops/flydsl/mega_moe_tp.py`
  （也有 `src/megatp/`），镜像里的 vLLM 没有引用它（grep 无结果）。它是持久化 kernel，要求独占整张 GPU（"Do not run it concurrently with
  other kernels"），这和 aux 流上的 shared expert / Engram prefetch 冲突。已有测试只到 GLM5、约 832 token（decode 量级）；tp4 那组 256–416 token
  比 RCCL 版快约 15–18%。16k×2 的 prefill 尺寸和 DSV4.1 形状都没验证过，接入要写新的 experts 类。属于长期方向，不适合短期做。
- **EP2 + aiter_mega_moe**：已测，P 满步慢 35%（README / EXPERIMENT R2）。
- **继续压通信字节数**（例如 combine 改 FP4）：和分段流水可以叠加，但精度风险更大。

## 7. 关键文件与行号

- 拒绝点：`vllm/config/vllm.py:1570`；DBO 支持特性检查：`vllm/config/vllm.py:2263, 3601`；
  schedule 和阈值：`vllm/config/parallel.py:391-407, 1381-1405`。
- 运行器：`vllm/v1/worker/gpu/ubatch_utils.py`（`UBatchRunner.prepare/_make_forward_contexts/begin_capturable_run`，
  `slice_model_inputs`，`maybe_build_ubatch_runner`）；`vllm/v1/worker/ubatching.py`；`vllm/v1/worker/gpu/dp_utils.py:127-176`；
  `vllm/v1/worker/gpu/model_runner.py:1935, 2044, 2195`。
- MoE：`fused_moe/prepare_finalize/naive_dp_ep.py:145-174`；`fused_moe/modular_kernel.py:1270-1340`（`_allocate_buffers`）、`1355-1612`；
  `distributed/device_communicators/all2all.py:57-200`；`cuda_communicator.py:735-760`（symm scratch 按 ubatch 分 key）。
- 模型：`models/deepseek_v41/amd/model.py:333-338`（mega mHC）、`717-756`（replay 构建）、`848-899`（Engram hash + prepare）、
  `1119-1155`（replay 判定）；`amd/mhc.py:22-31`；`common/engram.py:79-92`（ROCm 不 inline）、`704-723`、`1844-1905`；
  `nvidia/model_state.py:377-478`（prepare_attn、`_upload_replay_start`）、`528-700`（`_prepare_replay_batch`）；
  `decoder_replay_layers.py`。

## 8. phase 1 实现与测试（11-29）

**实现**：`w/instr/p_moe_chunk.py` + `p_moe_chunk.pth`，开关 `VPD_P_MOE_CHUNKS`（未设/0/1 关，2 或 3 为段数），
`VPD_P_MOE_CHUNK_MIN_TOKENS`（默认 4096，两 rank 合计）。MetaPathFinder 挂在 `fused_moe.modular_kernel` 上，包
`FusedMoEKernelModularImpl.apply`；第一次调用时再给 `MoEPrepareAndFinalizeNaiveDPEPModular` 的 `allocate_fused_expert_output` /
`_allocate_combine_input` / `_comm_region` 加分段模式分支（不另挂 naive_dp_ep 的 finder：两个 finder 挂同一模块会互相递归）。
和第 5 节方案的差别：
- **调用而不是绕开 p_fp4_dispatch / p_fp8_combine**：每段调用一次（被补丁过的）`prepare()` 和 `finalize()`，期间把
  `dp_metadata.local_sizes` 换成该段各 rank 的大小（AgRs、p_fp4、p_fp8 都读它），结束后恢复。
- `prepare()` 整个放在 comm 流上（FP4 量化 + AG + 反量化）。p_fp4 的反量化在 `prepare()` 内部紧跟 AG，如果放在 compute 流，
  第 k+1 段的反量化就会排在第 k 段 experts 前面，AG 无法和 experts 重叠。
- `finalize()` 在 compute 流上执行（weight/reduce），只有 `_comm_region` 内的 combine（含 p_fp8 的 send/recv）切到 comm 流：
  comm 先等 compute 事件，compute 不等 comm，直到最后一段 RS 之后才等一次。
- 每段 experts 输出用新的 `torch.empty`（不再用共享 workspace13 / symm scratch）；comm 流产出、compute 流使用的张量
  `record_stream(compute)`，RS 读的 experts 输出 `record_stream(comm)`；`apply` 返回前 compute 等最后一个 RS。
- 进入条件（两 rank 结论一致）：非 capture、DBO 关、naive DP prepare/finalize（无 SP、无 LoRA、非 async）、AgRs manager、
  DP 组 2 rank、`expert_map is None`、`apply_router_weight_on_input=False`、合计 token ≥ 阈值。每个 rank 都发 K 次 AG + K 次 RS，
  token 少于 K（含 0，即 dummy 步）的 rank 发空段。
- comm 流默认高优先级（`VPD_P_MOE_CHUNK_COMM_PRIO=normal` 可改）；`VPD_P_MOE_CHUNK_BIND_COMM=1` 给 comm 流单独的 RCCL
  communicator（同 DBO 的 `bind_stream`），默认共用（comm 流上的集合通信都排在 compute 流的前后，不会并发）。
- 日志：`[p_moe_chunk] patched ...`、comm 流句柄与优先级、前 3 次分段的 `K / sizes / chunks`、每 1000 次调用打印分段 / 未分段计数及原因。
- arm：`w/arms/c3-pmoechunk.sh`（`PARENT` 默认 c2-pnograph，加 `P_ENV_X+=(VPD_P_MOE_CHUNKS=2)`），EXTRA_INSTR 需要加 `p_moe_chunk`。

**测试**：`w/scripts/moe_chunk_test.py`（`moe_chunk_test.sh` 启动，aus-n04-29 GPU 6/7，镜像 9c1d45c2，日志 `w/logs/mchunk/`）。
用 vLLM 真实的 DP2 初始化（external_launcher，`allgather_reducescatter` → `AgRsAll2AllManager`）、真实的
`MoEPrepareAndFinalizeNaiveDPEPModular` + `FusedMoEKernelModularImpl`、DPMetadata forward context，以及 P 上的补丁
（QUANT=1：p_fp4_dispatch + mxfp4_dequant + p_fp8_combine；QUANT=0：bf16 AG/RS）。只有 experts 是替身：真实的
`AiterMxfp4Experts` 需要模型 MXFP4 权重经量化方法加载时 shuffle 后的格式，这里造不出来。
- **精确性**：替身 "row"（逐 token 的逐元素运算）和 "rowslow"（先往输出写垃圾值，再跑 GEMM 规模的计算，最后写逐 token 结果），
  token 数 (6000,5000)、(8192,8192)、(4100,1)、(2,4200)、(4500,0)、(0,4500)、(5003,4097)，K=2、3 对比 K=1：
  QUANT=1 / QUANT=0 / BIND_COMM=1 都是 **28/28 bit-exact**，重跑也一致。说明 MXFP4（1×32）和 FP8（1×128）都是逐 token 的块，
  按 token 切段不改变任何块；空段和 0 token 的 rank 都正确。
  反例对照：把 experts 输出改回共享 workspace，rowslow 在 K=2/3 都出现 DIFF，说明这个测试能抓到"RS 读的内存被下一段 experts 覆盖"。
- "gemm" 替身（bf16 hipBLASLt）分段后与不分段相差约 1e-4~8e-3（相对 max|ref|），每次运行结果确定。原因是 GEMM 按 M 选不同
  kernel，与流水无关。真实 a4w4 FlyDSL kernel 如果按 token 数选 tile，也会有同样量级的差别。上线时仍以 gsm8k / needle 门禁为准。
- **性能**（16384 token/rank，hidden 5120，每层 = 分段 MoE；experts 替身调到 32k gathered token 约 2.0 ms（bf16）或 3.0 ms（fp8 a8w8）；
  "暴露通信" = 每层时间 − experts 单独时间；aux = 共享专家替身（16k×5120→4608→5120 bf16 GEMM）放在 aux 流）：

  | experts 替身 | aux | K=1 ms/层 | K=2 | K=3 | 暴露通信减少 K=2 / K=3 |
  |---|---|---|---|---|---|
  | bf16 | 无 | 4.83 | 4.20 | 3.81 | −22% / −36% |
  | bf16 | 高优先级 | 5.37 | 5.14 | 4.63 | −7% / −22% |
  | fp8 a8w8 | 无 | 5.98 | 4.97 | 4.63 | −34% / −46% |
  | fp8 a8w8 | 高优先级 | 6.54 | 5.98 | 5.59 | −16% / −27% |

  profiler trace（`w/logs/mchunk/trace*/`，rank 0，4 层）：RCCL kernel 在 comm 流（stream 6），GEMM 在 stream 2 / 4；RCCL 时间中
  与计算 kernel 重叠的比例从 K=1 的 33%（只有共享专家）升到 K=2 的 60–70%、K=3 的 80–81%。
- **重叠没有换来同等节省的原因**（trace 分解）：(1) GEMM 和 RCCL 同时跑时 GEMM 变慢约 35–45%（RCCL 用 CU 搬 xGMI 数据，
  抢占 CU）；`NCCL_MAX_NCHANNELS=8/4` 会让通信本身慢 0.5–1.7 ms，得不偿失。(2) comm 流上的 FP4 量化 / 反量化和 FP8 量化 kernel
  与 GEMM 同时跑时慢 3–4 倍，拉长了 comm 流。(3) 半长 AG 的耗时明显超过整段的一半（8k 的 AG 约 0.45–0.8 ms，16k 约 1.1 ms）。
  另外 aux 流上的共享专家在 K=1 已经藏住了第一段 AG 的大部分，所以加了 aux 以后 K=2 的边际收益最小。
- **流优先级**：comm 高 + aux 高与 comm 普通 + aux 高差别不大（默认 4 个 HW 队列）；但 `GPU_MAX_HW_QUEUES=8` 时 comm 普通 + aux 高，
  K=2/3 每层反而**慢 1.9 ms**（普通优先级的 comm 流和主流排进同一个队列），所以 comm 流必须保持高优先级（默认值）。aux=普通时
  各次结果波动大，有时比 K=1 还慢；生产配置是 aux 高（AUX_STREAM_PRIORITY=1），没有这个问题。
  注意：镜像里的 queue-intercept 层会打印 "priority and CU-mask from the descriptor are not preserved"，高优先级流可能只起到
  "单独的队列池"作用，而不是真正的硬件优先级。

**预期与风险**：按 aux 高的结果，每层省 0.2–0.6 ms（K=2）/ 0.75–0.95 ms（K=3），约 23 个满 token MoE 层合计每个 16k 步省
5–14 ms / 17–22 ms（约 −2~5% / −6~8%），明显低于第 5 节的估算（−9~−14%）。真实 a4w4 kernel 和 RCCL 同时跑时会慢多少，
只能在引擎里测：**c3 先用 K=2（按要求），建议同时排一组 K=3**。其它风险：每层多占约一份 gathered fused_out 的显存
（16k+16k×5120×2 B ≈ 335 MB 峰值，profile run 会计入）；comm 流与主流共用一个 RCCL communicator（事件已保证串行，出问题可用
`VPD_P_MOE_CHUNK_BIND_COMM=1`）；experts 一旦返回 UnfinalizedMoEOutput 会直接报错（aiter a4w4 不会返回）。
