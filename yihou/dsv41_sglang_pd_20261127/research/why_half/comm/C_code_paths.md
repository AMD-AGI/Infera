# Lens C - communication code paths and switches, SGLang P vs vLLM P (DSv4.1-Flash, MI355X), 2026-11-29

Tags: [FH] = I read the code line / trace / log (pointer given). [2H] = inference, arithmetic, or second-hand source.
S = `yihou/dsv41_sglang_pd_20261127/debug/sglang_6be0d75/python/sglang/srt` (sglang 6be0d75, = image v0.5.23-rocm10-mi35x-20261111).
V = `yihou/dsv41_vllm_pd_20261119/source/vllm/vllm` (vLLM 7a62ca0).
Scripts (read-only on traces): `comm/c_seq.py` (per-call durations, one rank), `comm/c_xrank.py` (per-call min/max over the 4
SGLang ranks), `comm/c_vseq.py` (vLLM per-call durations).

Side finding to pass to main (user rule: HiCache is mandatory on SGLang): the profiled SGLang P run
`s9-v3190-base2-c768f` has `'enable_hierarchical_cache': False` in its server_args [FH NFS
`/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s9-v3190-base2-c768f/p0/server.log`, server_args line]. Not a comm item.

---

## 0. Bottom line (each line tagged)

1. In SGLang P (TP4 + DPA4 + EP4, `moe_a2a_backend=none`, attn_tp=1) the only GPU collectives on the forward path are the
   MoE dispatch (all_gatherv) and combine (reduce_scatterv) per layer, plus 1-2 tiny int gathers of token ids. No attention
   all-reduce, no mHC collective, no Engram collective, no embedding / lm_head collective [FH, section 1].
2. All of them go through pynccl (RCCL via ctypes). The aiter custom all-gather / reduce-scatter, aiter custom all-reduce and
   quick-reduce are NOT on the prefill path: gatherv/reduce_scatterv call `require_pynccl_comm` unconditionally [FH
   S/distributed/parallel_state.py:1281-1311, 1465-1530].
3. Trace: 82 RCCL calls per full 16k step = 1 ids gather + 20 encoder layers x (AG + RS) of ~3.1-3.3 ms (min over ranks) +
   40 decoder-tail calls (~0.05 ms) + 1 small [FH traces_v3190, c_xrank.py]. vLLM: 80 calls = 20 x (AG + RS) at ~3.0 ms + 40
   tail calls [FH vllm trace dp0, c_vseq.py].
4. Bytes per link per op are the same in both engines: each rank's own 16,384 x 5120 x bf16 = 167.8 MB goes to each peer.
   vLLM: 1 peer on 1 xGMI link, 3.00 ms -> ~56 GB/s; SGLang AG: 3 peers on 3 links concurrently, 3.12-3.17 ms min -> ~53 GB/s
   per link [2H arithmetic on FH durations]. Group size 4 vs 2 does NOT make SGLang's transfer slower per own token: the
   transfer floor is 128.6 ms/step (sum of per-call min over ranks) vs vLLM ~120 ms [FH/2H].
5. The rest of SGLang's comm bucket (rank-0 175.5 ms vs floor 128.6) is waiting inside the collective for the slowest rank:
   AG of layers 2, 8, 14 reach 16.3-16.7 ms max (min 3.1), RS of most layers reach 5-7.5 ms max (min 3.2-3.3) [FH c_xrank.py].
   Layers 2/8/14 are the indexer full-scan layers [FH L5_model.md section 1], and the RS waits follow the MoE, where EP4 gives
   each rank a different expert load (vLLM MoE-TP2 gives every rank half of every expert) [2H mechanism; FH positions].
   So "why vLLM comm is cheaper" = skew, not bytes. The attribution AG/RS by call order is an inference (no names in trace) [2H].
6. Levers ranked by what is settled: (a) FP8 / MXFP8 gather (halves AG bytes; env exists, accuracy-gated) [FH env, 2H effect];
   (b) remove rank skew (indexer-layer imbalance, EP4 expert imbalance) - not a comm library change [2H]; (c) equal-size
   reduce_scatterv -> ncclReduceScatter instead of 4 grouped ncclReduce (vLLM already does this) [FH code diff, effect
   unmeasured]; (d) a2a backends (MoRI-EP etc.) are blocked by bounded replay on HIP in this commit [FH] and are a user decision.

---

## 1. SGLang 6be0d75 P forward: every collective (TP4, `--enable-dp-attention`, attn_dp 4, EP4, a2a none)

Config of the profiled run [FH NFS run dir `p0/server.log` server_args and the run's own copy `s3_pd_lib.sh:94-98`]:
`tp_size 4, attn_dp_size 4, ep_size 4, moe_a2a_backend 'none', enable_dp_lm_head True,
enable_dp_attention_local_control_broadcast True, disable_custom_all_reduce False, enable_symm_mem False,
enable_torch_symm_mem False, enable_mscclpp False, enable_aiter_allreduce_fusion False, enable_two_batch_overlap False,
enable_single_batch_overlap False, cuda_graph_backend_prefill 'disabled', enable_decoder_swa_bounded_replay True,
speculative_algorithm DSPARK, engram_config {placement cpu, replication per_node, lookup auto}`; env
`SGLANG_DP_USE_GATHERV=1 SGLANG_DP_USE_REDUCE_SCATTER=1 SGLANG_SHARED_EXPERT_TP1=1 SGLANG_DP_SHARED_EXPERT_LOCAL=1
SGLANG_AITER_CAPTURE_COPY_IN=1 ROCM_QUICK_REDUCE_QUANTIZATION=INT8 SGLANG_USE_AITER=1`. Log: `[AR] Using
AiterCustomAllreduce (AMD default)` on all 4 ranks [FH p0/server.log].

Derived group sizes: attn_tp = tp / attn_dp = 1 [2H from args]; MoE group = tp_group (4 ranks), EP4 -> 96 local experts/rank
[FH L5 K3/K4].

V4.1 forward path on ROCm: `DeepseekV4PlatformDecoderLayer` (S/models/deepseek_v4.py:3882-3887) and, because
`configs/deepseek_v41.py:47` sets `hc_pre_from_prev_sublayer = True`, the layer loop is `_forward_layers_hc_pre_from_prev`
(S/models/deepseek_v4.py:4645-4659) -> `NonCudaDecoderMixin.forward_hc_pre_from_prev` (S/models/deepseek_v4_platform_stage.py:
133-215): `run_attn_hc` then `run_ffn_hc` -> `_run_moe_ffn_dp_sync` -> `MoeRowTransport` [FH].

| # | where in the forward | collective | file:line [FH] | communicator [FH] | per full 16k step |
|---|---|---|---|---|---|
| C0 | before layer 0: hash-routing ids | `dp_gather_replicate(input_ids_global)` -> `_dp_gather` -> `_dp_gather_via_all_gatherv` -> `tp_group.all_gatherv` (int ids, 4 ranks) | deepseek_v4.py:4591-4603; dp_attention.py:983-1031, 928-967 | pynccl `all_gather` (ncclAllGather if sizes equal, else grouped ncclBroadcast) parallel_state.py:1465-1530, pynccl.py:199-241 | 1 call, 0.02 ms min, up to 0.5 ms (start-of-step skew) [FH c_xrank call 0] |
| C1 | embedding | none: `VocabParallelEmbedding(enable_tp=not is_dp_attention_enabled())` -> replicated | deepseek_v4.py:3912-3917 | - | 0 |
| C2 | attention o-proj (`wo_b`) | all-reduce over attn_tp group only if attn_tp > 1 (`_project_wo_b` -> `attn_tp_all_reduce`); attn_tp = 1 -> no-op | deepseek_v4.py:3165-3187; dp_attention.py:1288-1289 | (would be aiter CA / QR / RCCL via GroupCoordinator.all_reduce) | 0 [2H: attn_tp=1] |
| C3 | attn-side mHC fused all-reduce | `_can_fuse_attn_mhc` requires `tp_size == attn_tp_size == 4` -> False under DPA4 | deepseek_v4_platform_stage.py:123-130 | - | 0 |
| C4 | Engram (L1, L14) | none: `_shared` (per_node host table) branch returns before the DP all-reduce branch, although the log says `Engram lookup auto -> all_reduce` | engram.py:1227-1240 (shared), 1253-1254 (DP path), 985-1012 (auto) | - | 0 (consistent with 82 calls) |
| C5 | MoE dispatch (attention -> MLP), every layer | `MoeRowTransport.__init__`: `_use_tp_moe_gather` (attn_dp>1, a2a none) -> `dp_gather_replicate(global_buffer, local)` -> `is_dp_gatherv_active()` (GATHERV env, attn_tp 1, tp == attn_dp, SUM_LEN in extend) -> `tp_group.all_gatherv(local_real, sizes, output=global_tokens)`. bf16 unless `SGLANG_ENABLE_DP_GATHER_FP8=1` (then 2 gatherv: fp8 payload + scales, then dequant) | moe_transport.py:115-125, 183-196; dp_attention.py:166-190 (SUM_LEN for extend), 892-910, 954-967, 855-890 (fp8) | pynccl; when all per-rank sizes equal, `all_gatherv` drops sizes -> one ncclAllGather (parallel_state.py:1490-1495), else 4 grouped ncclBroadcast (pynccl.py:216-231) | 20 big (encoder L0-19, 16k rows/rank, 3.12-3.17 ms min, up to 16.7 ms) + 20 tail calls [FH] |
| C6 | shared expert | `SGLANG_DP_SHARED_EXPERT_LOCAL=1` + `SGLANG_SHARED_EXPERT_TP1=1`: shared expert runs on local rows before the gather, added after the scatter -> no collective of its own | moe_transport.py:37-44, 184-186, 270-272 | - | 0 |
| C7 | MoE output all-reduce inside the MoE block | skipped: `mlp_reduce_scatter` is published by the transport (`scope()`), `should_skip_post_experts_all_reduce` -> True | moe_transport.py:151-156, 287-295; layers/moe/utils.py:843-899; deepseek_v2.py:1341, 1354 | - | 0 |
| C8 | MoE combine (MLP -> attention), every layer | `MoeRowTransport.return_output`: `should_use_dp_reduce_scatterv()` (a2a none, DPA, tp == attn_dp == ep) -> `tp_group.reduce_scatterv(global, output=local, sizes=get_dp_global_num_tokens())`, bf16 | moe_transport.py:256-272; layers/moe/utils.py:821-840 | pynccl `reduce_scatter` with sizes: **always** 4 grouped `ncclReduce` (one per root), no equal-size collapse (parallel_state.py:1281-1311; pynccl.py:243-279) | 20 big (3.20-3.33 ms min, up to 7.5 ms) + 20 tail [FH] |
| C9 | decoder tail entry (layer 20) | `_gather_late_layer_ids` (only if `late_layer_vl_routing`: V4.1 with vision layers and not `language_model_only`; SGLang run has `language_model_only False`, vLLM ran `--language-model-only`) | deepseek_v4.py:3636-3642, 4321-4330, 4048-4052 | pynccl gatherv (int) | likely the 1 extra small call (0.04-0.25 ms) [2H] |
| C10 | lm_head / logits | `ParallelLMHead(use_attn_tp_group=enable_dp_lm_head)` -> attn_tp = 1 -> `do_tensor_parallel_all_gather = False`, `..._dp_attn = False` | deepseek_v4.py:4866-4872; logits_processor.py:552-571 | - | 0 |
| C11 | CPU control plane | MLP-sync gather+broadcast (gloo), late-layer row all_gather (gloo), `--enable-dp-attention-local-control-broadcast` (request receiver / DP controller, CPU) | L3_sglang_code.md B1/B2; managers/scheduler_components/request_receiver.py:210, data_parallel_controller.py:250 | gloo / ZMQ, not GPU | GPU idle in step 2.5-3 ms [FH L6b] |

Count check: C0 (1) + C5/C8 encoder (40) + C5/C8 tail (40) + C9 (1) = 82 = trace [FH trace, 2H mapping].

Dead branches in this config (would activate if a knob changes) [FH]:
- `SGLANG_DP_USE_GATHERV` unset: extend uses SUM_LEN -> `_dp_gather_via_all_reduce` = zero-fill a 4x16k-row buffer + a full
  all-reduce of it (`tensor_model_parallel_all_reduce`: aiter CA / quick-reduce / RCCL by size) (dp_attention.py:662-709,
  1032-1039). Strictly more bytes than gatherv [2H].
- `SGLANG_DP_USE_REDUCE_SCATTER=1` equal-chunk path (`dp_reduce_scatter_tensor` -> `_maybe_aiter_reduce_scatter`) needs MAX_LEN
  padding; extend selects SUM_LEN, and the reduce_scatterv branch takes precedence (moe_transport.py:137-152). aiter custom RS
  also requires `should_custom_ar(input)` (size-bounded, parallel_state.py:1187-1227) - the prefill input is 4 x 167.8 MB.
- aiter custom all-gather (`SGLANG_USE_AITER_AG`, default True, environ.py:1062) is only inside `_all_gather_into_tensor`
  (MAX_LEN gathers), size-bounded by `should_custom_ag` (parallel_state.py:1313-1349); not used by gatherv.

### 1.1 Switches (server args / env) and status for DeepSeekV4 on ROCm in 6be0d75

| switch | what it changes | status for V4.1 P on ROCm (this commit) |
|---|---|---|
| `--moe-a2a-backend` none / deepep / deepep_v2 / mori / mooncake / nixl / pplx / megamoe / flashinfer_* / ascend_* (layers/moe/utils.py:37-50) | replaces C5/C8 by token all-to-all (send each token only to ranks owning its top-k experts) | **Blocked with bounded replay**: `--enable-decoder-swa-bounded-replay` raises unless, on HIP, `attn_dp == tp`, `attn_cp == 1` and `moe_a2a_backend == "none"` [FH arg_groups/deepseek_v4_hook.py:478-500]. MoRI-EP code exists with fp8/mxfp8 dispatch and fp8 combine (`SGLANG_MORI_DISPATCH_DTYPE`, `SGLANG_MORI_COMBINE_DTYPE`, token_dispatcher/moriep.py:129-152, 948-969, 1440-1453) [FH]. User decision (see section 4). |
| `SGLANG_DP_USE_GATHERV` (default off, dp_attention.py:757) | C5/C8 as gatherv + reduce_scatterv | ON in our runs [FH] |
| `SGLANG_ENABLE_DP_GATHER_FP8` (default False, environ.py:1081-1088) | C5 payload fp8-e4m3 per-token-group-128 + scales; combine stays bf16 ("NCCL SUM cannot run on fp8") | available, prefill gatherv only; accuracy not checked by us. Note: V4.1 MoE consumes MXFP8 activations (`fp8_activations`, deepseek_v4.py:3270-3272), so this path is fp8 -> dequant bf16 -> re-quant MXFP8 (double rounding) [FH code, 2H accuracy concern] |
| `SGLANG_DP_USE_REDUCE_SCATTER` (default True on HIP, environ.py:1080) | equal-chunk RS / aiter RS under MAX_LEN | no effect on extend (section 1) |
| `SGLANG_DP_SHARED_EXPERT_LOCAL`, `SGLANG_SHARED_EXPERT_TP1` | shared expert off the gathered buffer | ON [FH] |
| `--disable-custom-all-reduce`, `SGLANG_USE_AITER_AR` (default true), `SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2`, `SGLANG_USE_1STAGE_ALLREDUCE` | which all-reduce class (aiter CA default on ROCm) | irrelevant to P: no all-reduce on the prefill path [FH custom_all_reduce.py:380-440] |
| quick reduce (`ROCM_QUICK_REDUCE_QUANTIZATION`, `ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB`, `SGLANG_ROCM_QUICK_ALL_REDUCE_JIT`) | quantized all-reduce | all-reduce only (parallel_state.py:999-1001, 1066-1075); not on P path |
| `--enable-two-batch-overlap` | overlap per-ubatch gather/combine with compute (`op_gather_a/b`, `op_combine_a/b`, comm stream) | **not usable for V4.1**: `assert not run_tbo, "two-batch overlap is not wired for this hc scheme"` when `hc_pre_from_prev_sublayer` (V4.1 = True), and `run_tbo = ... and not capture_dspark` (DSpark P captures) [FH deepseek_v4.py:4629, 4645-4646] |
| `--enable-single-batch-overlap` | not traced further for V4 | unknown |
| `--enable-dp-lm-head` | lm_head over attn_tp group (no gather when attn_tp 1) | ON; prefill computes last-token logits only |
| `--enable-symm-mem`, `--enable-torch-symm-mem`, `--enable-mscclpp`, `--enable-aiter-allreduce-fusion`, `--enable-fused-moe-sum-all-reduce`, `--enable-quant-communications` (NPU only, validation_hook.py:474-477) | all-reduce / NCCL-buffer variants | all False in the run; none touches gatherv/reduce_scatterv except symmetric memory (pynccl allocator), not evaluated |

## 2. vLLM 7a62ca0 P (DP2 x TP1, MoE TP2 via AG/RS): every collective

Command [FH `comm/vllm_traces/prefill.cmd`]: `--tensor-parallel-size 1 --data-parallel-size 2 --moe-backend aiter
--max-num-batched-tokens 16384 --language-model-only --engram-config {"cpu_offload":true}`, env `VLLM_ROCM_USE_AITER=1
VLLM_ROCM_USE_AITER_MOE=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`; no `--enable-dbo`,
no `--enable-expert-parallel`, no `--all2all-backend`.

| # | collective | file:line [FH] | communicator [FH] |
|---|---|---|---|
| V0 | attention / o-proj: TP1 -> none; sequence parallel hard-off on ROCm (`_use_sequence_parallel` returns False) | V/models/deepseek_v41/amd/model.py:219-221, 531-543 | - |
| V1 | MoE parallel layout: no EP -> `FusedMoEParallelConfig.make` flattens TP across DP -> MoE tp_size 2, each rank holds half of every expert's intermediate dim | V/model_executor/layers/fused_moe/config.py:1169-1177, 1261-1290 | - |
| V2 | all2all backend: `auto` -> `allgather_reducescatter` unless one-sided NVLink (CUDA, EP) | V/config/parallel.py:128-167 | `AgRsAll2AllManager` V/distributed/device_communicators/all2all.py:57-170 |
| V3 | MoE dispatch: `MoEPrepareAndFinalizeNaiveDPEPModular.prepare` -> optional input quant (`_quantize_and_setup_dispatch`, deferred when the kernel quantizes) -> `get_ep_group().dispatch` -> `dp_group.all_gatherv([hidden, topk_weights, topk_ids (+scales)], sizes)` | naive_dp_ep.py:173-226, 20-62; all2all.py:66-75, 118-155 | `CudaCommunicator.all_gatherv`: equal sizes -> sizes=None (cuda_communicator.py:952-955); aiter custom AG only if `_can_use_aiter_ag_rs` = uniform batch AND FULL cudagraph (883-908) -> not in eager prefill; else pynccl grouped all_gather (981-1008) |
| V4 | MoE combine: `get_ep_group().combine` -> `dp_group.reduce_scatterv` | all2all.py:157-166 | `_reduce_scatterv`: equal sizes -> sizes=None -> ncclReduceScatter (cuda_communicator.py:620-624); aiter custom RS only under FULL cudagraph (655-666); NCCL symm mem only if `VLLM_USE_NCCL_SYMM_MEM` (envs.py:322, default False; all_reduce_utils.py:159-168) |
| V5 | shared expert: fused shared expert disabled under DP without EP | V/models/deepseek_v4/amd/model.py:726-743 | (where the unfused shared expert runs relative to dispatch: not traced) |
| V6 | Engram: ROCm Engram all-gather only for TP>1 or SP | V/models/deepseek_v41/amd/engram.py:192, 251 | none at TP1 [2H] |
| V7 | DP batch coordination: `coordinate_batch_across_dp` all_reduce | L3 table [FH vllm/v1/worker/dp_utils.py:57-75, 150-188 per L3]; trace has 18 `c10d::allreduce_` cpu ops [FH c_vseq.py] | gloo/CPU (not GPU kernels) |
| V8 | DBO (dual-batch overlap of dispatch/combine on a comm stream, eager prefill only) | naive_dp_ep.py:152-171 | off (`--enable-dbo` not passed) [FH cmd] |

Comm backends/env in vLLM on ROCm [FH cuda_communicator.py:59-88, 151-208]: custom AR = aiter (`AiterCustomAllreduce`, max
128 MB, aiter_custom_all_reduce.py:21-26) when `VLLM_ROCM_USE_AITER` + custom AR enabled; QuickAllReduce on ROCm when
custom AR is on (quantization NONE here); for groups named `dp` with world 2/4/8 `use_aiter_ag_rs = True` (170-190), but the
AG/RS fast path is FULL-cudagraph-only. With TP1 no all-reduce exists on the P path. So both engines run prefill MoE
dispatch/combine on plain RCCL via pynccl [FH both].

Trace [FH c_vseq.py on `comm/vllm_traces/dp0_*.pt.trace.json.gz`, fetched by another lens]: all comm kernels are
`ncclDevKernel_Generic_1` (1464 calls); one full-chunk step = 40 calls of 2.98-3.04 ms + 40 calls of 0.14-0.24 ms (decoder
tail) -> ~121 ms. Steps with smaller chunks show smaller calls (1.9-3.6 ms, 0.87-0.93 ms).

## 3. Structure: why vLLM's comm costs less per step

Per op, per rank, what moves [2H arithmetic; chunk 16,384 rows/rank in both, FH run args]:

| | vLLM P (2 ranks) | SGLang P (4 ranks) |
|---|---|---|
| AG: bytes received per rank | 1 x 167.8 MB (+ topk ids/weights ~0.8 MB) | 3 x 167.8 MB = 503 MB |
| AG: links used per rank | 1 xGMI link | 3 xGMI links (direct peers in the 8-GPU mesh) |
| AG: bytes per link | 167.8 MB | 167.8 MB |
| AG time (FH) | 3.00 ms -> ~56 GB/s per link | 3.12-3.17 ms min over ranks -> ~53 GB/s per link |
| RS: bytes per link (ring-equivalent) | 167.8 MB | 167.8 MB for ncclReduceScatter; grouped 4 x ncclReduce may differ (not measured) |
| RS time (FH) | ~3.0 ms | 3.20-3.33 ms min over ranks |
| MoE rows computed per rank | 32k rows x half of every expert | 64k rows x 96 of 384 experts |
| ops per step on full chunks | 40 (20 encoder layers x 2) | 40 (+1 ids gather) |
| comm per step, floor | ~120 ms | 128.6 ms (sum of per-call min over 4 ranks) |
| comm per step, rank 0 measured | ~121 ms | 175.5 ms; max-over-ranks sum 225.8 ms |

- Group size: going from 2 to 4 ranks multiplies total bytes per rank by 3 but spreads them over 3 links, so the per-op time
  is ~unchanged (3.0 vs 3.1-3.3 ms) and the comm per own token per GPU is ~equal [2H from FH durations]. vLLM does not move
  fewer bytes per link; it uses 1 link out of 7 per GPU, SGLang uses 3.
- What vLLM avoids is the wait: each SGLang collective ends when the slowest of 4 ranks arrives. AG of indexer layers 2/8/14
  (attention-side work that depends on per-rank context) shows up to 16.7 ms on the waiting ranks; RS after EP4 MoE shows
  5-7.5 ms (MoE-side work depends on per-rank expert load) [FH c_xrank; 2H mechanism]. vLLM's MoE-TP gives both ranks the
  same MoE work per token, and with 2 ranks there is one partner to wait for; its calls are flat at 3.0 ms on dp0 [FH dp0;
  cross-rank vLLM alignment not done].
- Neither engine overlaps comm with compute in the profiled configs (TBO blocked for V4.1, DBO not enabled) [FH].
- Collective implementation differences [FH]: vLLM collapses equal sizes to ncclAllGather / ncclReduceScatter; SGLang
  collapses AG only, RS is always 4 grouped ncclReduce. Whether RCCL's grouped reduce is slower than ReduceScatter at 671 MB
  is not measured; SGLang RS min (3.20-3.33) is ~0.1-0.2 ms above its AG min (3.12-3.17), i.e. <= ~4 ms/step [2H].

## 4. ROCm / aiter alternatives (status, what is settled, what to measure)

| alternative | applies to | settled facts | open / measurement |
|---|---|---|---|
| FP8 gather `SGLANG_ENABLE_DP_GATHER_FP8=1` | C5 | exists, prefill gatherv only, bf16 RS unchanged [FH environ.py:1081-1088, dp_attention.py:855-890] | AG bytes ~half -> up to ~1.6 ms x 20 = ~31 ms/step of floor [2H]; accuracy (fp8 then MXFP8 re-quant) unmeasured; A/B on one P |
| gather MXFP8 directly (the format the V4.1 MoE consumes) | C5 | no such path in 6be0d75 (gatherv fp8 is per-token-group-128 then dequant) [FH dp_attention.py:855-890] | code change; same bytes as fp8 option, one rounding |
| equal-size reduce_scatterv -> ncclReduceScatter | C8 | vLLM does it (cuda_communicator.py:620-624); SGLang does not (parallel_state.py:1281-1311) [FH] | rccl-tests / micro A/B at 4 x 167.8 MB; upper bound ~4 ms/step from trace mins [2H] |
| aiter custom AG/RS (IPC one-shot) | C5/C8 | SGLang uses it only on MAX_LEN gathers; vLLM only under FULL cudagraph [FH]. aiter AG/RS kernels exist for 2/4/8 ranks; gfx9 pool 1 GiB with AG/RS size cutoffs [2H web: ROCm/aiter PR #7149, #7433] | prefill message 168 MB/rank (AG out 671 MB) vs pool; would need eager/unregistered path and a large pool; unmeasured |
| aiter quick reduce-scatter (quantized, HIP, 4 ranks) | C8 | mentioned in ROCm/aiter PR #7444 (`csrc/kernels/quick_reduce_scatter.cu`) [2H web]; not wired in SGLang 6be0d75 (no reference found by grep) [FH] | lossy; size limits unknown; needs code + accuracy A/B |
| quick all-reduce INT8/INT4 instead of RS | C8 | QR serves all-reduce only [FH]; an all-reduce of the 671 MB buffer returns 4x the rows each rank needs [2H] | not recommended without a measurement |
| MoRI-EP / DeepEP-style a2a (send tokens only to expert owners, fp8/mxfp8 dispatch, fp8 combine) | C5/C8 | SGLang MoRI-EP dispatcher supports fp8/mxfp8 dispatch and fp8 combine [FH moriep.py]; **blocked with `--enable-decoder-swa-bounded-replay` on HIP** [FH deepseek_v4_hook.py:478-500]. Expected distinct remote ranks per token for top-6 of 384 over 4 ranks (uniform routing) ~2.29 of 3 -> bf16 bytes ~-24%, more with fp8 [2H] | different component from the KV-transfer engine (Mooncake stays). **User decision required**; would also need the bounded-replay restriction lifted |
| two-batch overlap (hide comm under compute) | C5/C8 | blocked for V4.1 (`hc_pre_from_prev_sublayer`) and with DSpark capture [FH deepseek_v4.py:4629, 4645-4646] | code work; vLLM equivalent (DBO) exists but is also off in llying's run |
| reduce rank skew | wait part of C5/C8 (~47 ms/step on rank 0) | waits concentrate on AG of L2/8/14 and RS of most encoder layers [FH c_xrank] | per-rank indexer / MoE kernel time per layer (same trace, per-rank kernel sums per layer) to confirm the mechanism; EP4 expert token counts per rank |
| fewer ranks per MoE group (TP2 DPA2 EP2, two P engines per 4 GPUs) | C5/C8 | per-op bytes per link unchanged, wait partner 1 instead of 3 [2H] | A/B on one node (L6b next-measurement 3) |

## 5. Open questions (named measurements)

1. AG vs RS labels per call: the trace has no shapes/stack; labels come from code order. Re-profile one P with
   `record_shapes` (or NCCL_DEBUG=INFO coll trace) to confirm and to see whether RS is one Generic kernel for 4 grouped reduces.
2. Is the AG spike at L2/8/14 attention skew? Sum per-rank non-comm kernel time between consecutive comm calls (same traces)
   and compare to the spike.
3. vLLM cross-rank: run c_xrank-style alignment on the 2 vLLM traces to quantify its wait share.
4. RCCL grouped ncclReduce x4 vs ncclReduceScatter at 4 x 167.8 MB bf16 on MI355X (rccl-tests or a torch micro-bench).
5. FP8 gather accuracy and step-time effect on SGLang P (one A/B).
6. Achievable xGMI per-link bandwidth on MI355X (spec not checked here); both engines measure ~53-56 GB/s per link-direction.
