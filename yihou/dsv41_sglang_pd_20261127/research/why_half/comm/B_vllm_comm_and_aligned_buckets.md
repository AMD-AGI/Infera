# Lens B - vLLM P comm decomposition + strictly aligned buckets (SGLang vs vLLM), 2026-11-29

Scope: prefill (P) engine, DeepSeek-V4.1-Flash, MI355X. vLLM = our repro of llying R4/R5 1P1D c640 a4w4p
(`pd1p1d-c640-r4-a4w4p-1124T1544`, P = DP2 x TP1, MoE TP over the 2 DP ranks via AllGather + ReduceScatter).
SGLang = v3-190 `s9-v3190-base2-c768f` (P TP4 DPA4 EP4). Tags: [FH] read in trace / code / log (pointer given),
[2H] inference or arithmetic.

## 0. Bottom line (observations only)
1. vLLM P comm = 100% MoE AG/RS, 80 `ncclDevKernel_Generic_1` per step = 40 MoE layers x (1 AG + 1 RS). No attention,
   mHC or other collective inside a step [FH, `B_vllm_comm_calls.txt`].
2. In a full 16k step, 40 of the 80 calls (encoder layers 0-19, eager) carry ~all the time: ~3.0 ms each,
   118-121 ms/step. The other 40 (layers 20-39, captured graphs, tail rows only) total 0.3-7.4 ms [FH].
3. Per encoder call the full rank moves 168.6 MB (AG send) / 167.8 MB (RS recv) in 2.96-3.01 ms = **56-57 GB/s per
   direction**. This rate is the same whatever the partner's size (P = 0, 1,840, 4,032 ... 11,036 tokens) [FH bytes from
   code + trace durations; rate = arithmetic 2H]. It matches llying's 53-54 GB/s single-xGMI-link figure (second-hand).
4. On the full rank, comm is almost pure transfer: own - min(own, peer) = 0.7-2.7 ms per step (one outlier 13.3 ms with a
   partner of 11,036 tokens). The rank with fewer tokens absorbs the wait (its AG calls last 5.6-12 ms) [FH].
5. Under the same regexes, SGLang comm is 163-208 ms per rank-step (mean 181). The per-call minimum across the 4 ranks
   adds up to 130.6 ms/step. The rest (33-77 ms per rank) is wait for the slowest rank [FH, `B_sglang_comm_calls.txt`].
6. The two engines move data at about the same speed. Summed over the encoder calls of a step, the minimum transfer
   time is ~118-126 ms in vLLM and ~131 ms in SGLang. The **comm gap (+57 ms/step mean) is mostly rank-skew wait**
   [FH totals; the decomposition is 2H].
7. In SGLang, a rank's comm time plus its indexer time is nearly constant across ranks: r0 175.5+31.3, r1 163.0+46.7,
   r2 178.6+23.1, r3 205.3+3.0, all 202-210 ms [FH buckets step 2]. The indexer cost varies by rank because each
   rank's context differs (c_sk from 21k to 630k) [FH trace step names]. That the wait is caused by this indexer
   imbalance is 2H; it is not proven.
8. Aligned bucket deltas, SGLang minus vLLM, per 16k rank-step (mean ms): comm +56.9, MoE routed +44.4 (+15.5 quant,
   most of it launched inside aiter::fused_moe_), sparse MLA +49.3, indexer +19.9 (context-dependent, contexts not
   matched), mHC +14.8, dense GEMM +0.7, everything else +1. Total kernel sum 512.3 vs 310.4 [FH table section 4].
9. Neither engine overlaps comm with compute. Kernel-sum equals the busy union (vLLM 310.4 vs 310.3, SGLang
   512.3 vs 512.3) and everything runs on one stream [FH].

## 1. Data and method
- Traces: `vllm_traces/dp{0,1}_*.pt.trace.json.gz`, streamed from crusoe NFS
  `/shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544/trace-p/`. Sizes match the
  source (6,807,287 / 6,667,482 B; gzip -t OK). `prefill.cmd` and `profile.log` were copied alongside. Torch profiler
  settings: no stack, no shapes [FH prefill.log `profiler_config`].
- Step = CPU `user_annotation` `execute_context_N(T)_generation_0(0)` on the worker main thread. A kernel belongs to a
  step if its launching runtime call (matched by correlation id) falls inside that CPU range. The GPU-side annotations
  are split per stream into several pieces, so they are not used [FH]. The SGLang buckets use the same rule with
  `step[EXTEND ...]`. Loader: `B_scripts/load.py`.
- Full 16k step: T >= 16,000 on that rank. Profile window: 18 steps per rank. Full steps are rank0 {0,2,3} and rank1
  {8..17}, 13 rank-steps. **No step has 16,384 tokens on both ranks**, so the uniform-size path was never exercised
  (see open questions) [FH].
- Idle-rank steps: `execute_context_0(0)` dummy runs (rank0 x2, rank1 x2). Their ~300 ms of kernels (86 nccl,
  242-248 ms of comm, i.e. waiting) are launched outside the 8.6 ms CPU annotation [FH unassigned-kernel clusters].
- Cross-rank alignment (vLLM): 1,464 nccl kernels per rank. Ordinal pairing gives end-time |diff| median 3.2 us,
  max 58 us, so the pairing is exact [FH]. min(dur) estimates transfer; max - min is skew. Caveat: if the full rank
  arrives last, the peer's kernel can be shorter than the true transfer (e.g. rank1 step 8 layer 2: 2.36 ms, which
  implies 71 GB/s). Treat min as an approximate lower bound.
- SGLang alignment: the TP-3 profile window starts one step earlier than ranks 0-2 (its step i matches rank0 step
  i-1 by time). Matching steps by start time gives an end-time spread median of 9-12 us, max 72-82 us [FH]. A first
  version that paired calls by ordinal across the whole trace was wrong for TP-3 and was fixed in
  `B_scripts/sglang_comm.py`.

## 2. vLLM P comm, per full step (`B_scripts/vllm_comm.py` -> `B_vllm_comm_calls.txt`, every call listed there)

| rank step | T | partner T | GPU span | busy | comm own | sum min | own-min | encoder AG+RS | decoder (graph) |
|---|---|---|---|---|---|---|---|---|---|
| r0 s0 | 16384 | 8157 | 368.8 | 340.5 | 126.8 | 125.0 | 1.7 | 120.3 | 6.5 |
| r0 s2 | 16384 | 1840 | 308.2 | 307.9 | 123.4 | 122.5 | 1.0 | 119.6 | 3.9 |
| r0 s3 | 16384 | 0 (dummy) | 350.8 | 299.9 | 121.8 | 121.2 | 0.7 | 118.2 | 3.7 |
| r1 s8 | 16384 | 11036 | 370.0 | 326.8 | 135.7 | 122.5 | 13.3 | 130.1 | 5.6 |
| r1 s9 | 16384 | 4032 | 292.9 | 292.5 | 121.4 | 120.2 | 1.1 | 119.6 | 1.8 |
| r1 s10 | 16384 | 7295 | 314.4 | 314.1 | 127.6 | 125.0 | 2.7 | 120.2 | 7.4 |
| r1 s11 | 16384 | 3940 | 297.5 | 297.1 | 121.5 | 120.3 | 1.2 | 119.8 | 1.8 |
| r1 s12 | 16384 | 0 (dummy) | 308.9 | 284.1 | 118.4 | 117.6 | 0.8 | 118.1 | 0.3 |
| r1 s13 | 16384 | 2748 | 298.4 | 298.1 | 120.8 | 119.6 | 1.2 | 119.0 | 1.8 |
| r1 s14 | 16384 | 0 (dummy) | 303.8 | 287.4 | 118.4 | 117.6 | 0.9 | 118.1 | 0.3 |
| r1 s15 | 16384 | 6750 | 320.2 | 320.0 | 126.3 | 123.6 | 2.7 | 120.0 | 6.3 |
| r1 s16 | 16384 | 8768 | 330.1 | 329.8 | 128.5 | 125.8 | 2.7 | 121.4 | 7.1 |
| r1 s17 | 16384 | 10286 | 335.8 | 335.5 | 126.7 | 125.1 | 1.6 | 120.9 | 5.9 |
(all ms) [FH]

Per-call pattern in every full step [FH]:
- L0-19, AG: `hipModuleLaunchKernel` inside cpu op `vllm::moe_forward_shared`. Kernel order:
  shared-expert flydsl k5120 -> silu -> k2304 -> router GEMM (Cijk MT16x16x1024) -> `topkGatingSoftplusSqrt` ->
  **nccl (AG)** -> aiter moe sorting -> fp4 per-group quant -> gemm1_a4w4 -> gemm2_a4w4 -> **nccl (RS)** -> add -> mHC
  post. Own time 2.95-3.04 ms on the full rank.
- L0-19, RS: same launch path, 2.94-3.05 ms. RS skew is always small (14-82 us) because the RS comes right after the
  MoE GEMMs, whose work is identical on both ranks under MoE-TP [2H].
- L20-39: AG and RS launched by `hipGraphLaunch` (breakable / piecewise cudagraph, prefill capture sizes up to 1024
  tokens [FH prefill.log compilation_config]), 36-240 us each. MoE GEMM tiles bm16/bm32 show these layers run on
  a few tail rows (decoder bounded replay) [FH kernel names; "tail rows" reading 2H].
- Shared-expert GEMMs run before the AG on the same stream. Nothing overlaps the nccl kernels [FH order + busy = sum].

### 2a. Code path and bytes per call (vLLM 7a62ca0, `../dsv41_vllm_pd_20261119/source/vllm`)
- Selection [FH prefill.log]: `Using AgRsAll2AllManager all2all manager`; `Detected DP deployment with no
  --enable-expert-parallel. Falling back to AllGather+ReduceScatter dispatch/combine`
  (`model_executor/layers/fused_moe/all2all_utils.py:219-231`); all-reduce backends for group `dp:0` = `['PYNCCL']`
  only. Communicator = DP group (`distributed/device_communicators/all2all.py:66-77`, dp_world_size > 1 and no EP).
- Dispatch (AG) [FH code]: `prepare_finalize/naive_dp_ep.py:219` `get_ep_group().dispatch(a1q, topk_weights, topk_ids)`
  (monolithic variant: `prepare_routed` :366) -> `all2all.py:118-151` `all_gatherv([hidden, topk_w, topk_ids], sizes)` ->
  `cuda_communicator.py:942`. With non-uniform sizes this skips the aiter custom AG (`_can_use_aiter_ag_rs`, :883,
  requires sizes None + FULL cudagraph) and the NCCL symmetric-memory path (uniform sizes only) -> `pynccl.py:347-380`:
  `ncclGroupStart` + one `ncclBroadcast` per root + `ncclGroupEnd`, which appears as one Generic kernel.
  The trace order (topk gating before the nccl kernel) excludes `dispatch_router_logits` (:333 / moe_runner.py:888)
  [FH order; which of the two `naive_dp_ep` variants runs is not settled, but both have the same bytes].
- Combine (RS) [FH code]: `naive_dp_ep.py:280` `combine_into_output` (monolithic :386 `combine`) -> `all2all.py:183` ->
  `cuda_communicator.py:596/605 _reduce_scatterv` -> non-uniform -> `pynccl.py:410-445` (group of one `ncclReduce`
  per root) at `cuda_communicator.py:711`.
- Bytes per encoder call. Hidden stays bf16 on the wire: the fp4 quant kernel runs after the AG [FH order].
  topk_ids are int32 and weights fp32 [FH kernel template `topkGatingSoftplusSqrt<...,int,int,float>`].
  Per row: AG 5120x2 + 6x4 + 6x4 = 10,288 B; RS 10,240 B.
  For own T and partner P: AG sends T rows and receives P rows; RS sends P rows and receives T rows [2H from
  broadcast/reduce semantics]. T = 16,384 gives 168.6 MB (AG send) and 167.8 MB (RS recv) per call; per step,
  20 x 2 x ~168 MB ~= 6.7 GB in the larger direction [2H].
- Effective rate: max-direction bytes / min duration = 56.0-57.1 GB/s for every call in all 13 full steps
  (one outlier noted in section 1) [2H arithmetic on FH durations]. Time does not depend on P, i.e. it follows the
  larger direction: with P = 0, the min sum is 117.6 ms versus 120-126 ms with P > 0.

## 3. SGLang P comm, aligned the same way (`B_scripts/sglang_comm.py` -> `B_sglang_comm_calls.txt`)
82 calls per step [FH]:
- call 0: tiny (min 21 us).
- calls 1-40: 20 encoder layers x 2. Per-call min 3.12-3.35 ms. Calls 1-18 launch under `scheduler.run_batch`,
  the rest from a thread with no cpu op recorded.
- calls 41-81: decoder tail, 40-140 us each.

| step (r0 idx) | own r0 | own r1 | own r2 | own r3 | sum of per-call min |
|---|---|---|---|---|---|
| 2 | 175.5 | 163.0 | 178.6 | 205.3 | 130.6 |
| 3 | 175.2 | 164.1 | 179.0 | 205.7 | 130.8 |
| 4 | 177.0 | 163.5 | 180.1 | 208.0 | 130.7 |
| 5 | 175.6 | 163.6 | 179.5 | 204.9 | 130.5 |
| 6 | 175.7 | 163.5 | 180.8 | 207.2 | 130.6 |
(ms) [FH]. Step 1 (r0-r2 own 455-470 ms) contains a ~300 ms wait at one call: the profiler-start transient
already noted in L6b.

The largest skews are at calls 5, 17 and 29 (one rank 8-18 ms against a min of ~3.1 ms) [FH]. With the pairing
call = 1 + 2 x layer + {0,1}, these are layers 2, 8 and 14. The vLLM log lists `layers.[2, 8, 14].attn.compressor`
as the CompressorBackend layers [FH prefill.log]. Linking the skew to those layers is 2H. In vLLM, the one large
encoder-layer skew on the full rank (r1 s8, 4.0 ms) is also at layer 2 [FH].

SGLang bytes per call are Lens A's job. Code facts [FH]: `SGLANG_ENABLE_DP_GATHER_FP8` defaults to False
(`srt/environ.py:1088`) and is not set in the sgl kit scripts (grep). If the AG wire is bf16, each rank receives
3 x 16,384 x 10,240 B = 503 MB per AG in >= 3.12 ms, which is >= 161 GB/s inbound, ~54 GB/s per peer link: the same
per-link rate as vLLM [2H; the v3190 run's env and the AG payload are not verified here].

## 4. Strictly aligned bucket table (ONE regex set, `B_scripts/buckets.py`)
Regexes, first match wins. comm `nccl|rccl|all_?gather|reduce_?scatter|cross_device_reduce|all_?reduce|quick_?reduce|
custom_ar|mori|deepep`; moe_routed `mfma_moe|a4w4_port|gemm[12]_a4w4|fused_moe|moe_sort|MoeSorting|moe_align|
topk_?gating|topkGating|topk_softmax|grouped_topk`; indexer `mqa_logits|radix_topk|topk_main_kernel|topKPerRow|
topk_transform|prefill_topk|index_q|indexer|fp4_index`; mhc `mhc|hc_|sinkhorn`; engram; sparse_mla `sparse_mla|opus_mla|
mla_v4|c2_decode|_attn|attention`; rope_kv_aux `rope|FullCache|kv_cache|k_cache|KVLayout|kv_blocks|swa_|compress|
flash_?mla`; dense_gemm `flydsl|bmm|gemm|Cijk|hgemm|matmul|wvSplitK|wv_splitk`; norm_act `rmsnorm|layernorm|silu|gelu|
act_and_mul`; quant `quant|scale_layout|mxfp8|mxfp4`; elem_copy (torch elementwise/copy/fill/index/gather/rocprim);
other. Raw output: `B_buckets_vllm.txt`, `B_buckets_sglang.txt` (per rank-step rows + top-6 members per bucket).

Mean ms per 16k rank-step [FH]:

| bucket | vLLM (13 full rank-steps) | SGLang (20 = 4 ranks x steps 2-6) | SGLang - vLLM |
|---|---|---|---|
| GPU span | 323.1 | 514.9 | +191.8 |
| busy union | 310.3 | 512.3 | +202.0 |
| kernel sum | 310.4 | 512.3 | +201.9 |
| comm | 124.4 | 181.3 | +56.9 |
| moe_routed | 51.7 | 96.1 | +44.4 |
| sparse_mla | 22.7 | 72.0 | +49.3 |
| dense_gemm | 58.5 | 59.2 | +0.7 |
| indexer | 10.6 (2.0-26.8) | 30.5 (3.0-56.4) | +19.9 |
| mhc | 18.7 | 33.5 | +14.8 |
| quant | 1.4 | 16.9 | +15.5 |
| rope_kv_aux | 8.4 | 8.6 | +0.2 |
| engram | 4.7 | 5.4 | +0.7 |
| norm_act | 1.1 | 2.4 | +1.3 |
| elem_copy | 3.7 | 5.9 | +2.2 |
| other | 4.5 | 0.5 | -4.0 |

Bucket notes [FH members lists]:
- vLLM moe_routed: gemm2_a4w4 23.3 + gemm1_a4w4 17.9 (+ bm64/bm32 variants 3.5) + sorting/gating.
  SGLang: mfma_moe1 afp8wfp4 51.3 + mfma_moe2 33.5 + sorting 3.9.
- SGLang quant: 13.1 of the 16.9 ms is `dynamic_per_group_scaled_quant` (fp8) launched inside `aiter::fused_moe_`
  [FH enclosing op], i.e. MoE input quant. vLLM's equivalent fp4 quant is 1.4 ms. MoE including its quant:
  ~109 vs ~53.
- sparse_mla: vLLM `_sparse_mla_fp8_BLOCK_H_64...` 22.5. SGLang `opus_mla_v4_prefill_a16w16` 71.0, flat across
  steps while context grows (69.9 -> 70.9 on r0).
- mhc: vLLM aiter `mega_mhc_kernel` 16.6 + small ones. SGLang `hc_boundary_prefill_kernel` 22.1 + `_rmsnorm_sinkhorn`
  8.8 + partial 1.6.
- indexer: grows with context in both engines. Context per vLLM step is not in the trace (bs=1 names give no c_sk),
  so the indexer rows are not context-matched.
- Top unbucketed, vLLM: `_kernel.kd` 2.98 ms/step, launched inside `vllm::rocm_mxfp8_block32_gemm_quant` (dense-GEMM
  input quant, so in substance "quant"); `kernel.kd` 1.18 (no cpu op); then index/topk helpers < 0.15 each.
  SGLang: page-table / CSR helpers < 0.15 each. Both leftovers are small [FH].
- Comparability limits [FH]: (a) vLLM full steps differ in partner load and context; SGLang ranks differ in context.
  (b) vLLM's comm number is measured on the full (slow) rank, SGLang's averages all ranks, including the waiting
  ones. On SGLang's least-waiting rank (r1) comm is 163.5 (+39 over vLLM). (c) Kernels launched just outside the step
  annotation are excluded in both engines: vLLM ~1-4 ms/step of post-step work (40-kernel clusters with
  `rocm_mxfp8_block32_gemm_quant` / `aten::index`).

## 5. Answers to "what does the comm consist of / why is vLLM faster" (Lens B part)
- vLLM P comm in a 16k step [FH]: 20 x bf16 AG (hidden + topk) + 20 x bf16 RS over a 2-rank NCCL group (one xGMI
  peer), each ~3.0 ms at 56 GB/s, plus 40 small decoder-tail calls. Total ~118-128 ms. Nothing overlaps it.
  The full rank barely waits.
- Transfer component vs SGLang: summed per-call minimum is 118-126 ms (vLLM) vs 130.6 ms (SGLang) [FH]. Per own token
  in a 16k chunk the two transfers take about the same time, consistent with both being bound by per-peer-link
  bandwidth (~54-57 GB/s): 2-way sends 1x the data over 1 link, 4-way sends 3x the data over 3 links [2H].
- The rest of the SGLang comm (33-77 ms per rank-step) is waiting for the slowest rank. Section 0, item 7
  (comm + indexer constant per rank) points at per-rank context/indexer imbalance [2H].
- ROCm/aiter levers, all unmeasured, decision needed. Each was located in code; none was A/B'd:
  1. SGLang fp8 AG wire `SGLANG_ENABLE_DP_GATHER_FP8` (dp_attention.py:765, :860-889) halves AG bytes; RS stays bf16.
  2. vLLM quantize-before-dispatch path (`naive_dp_ep.py:26-54`, used when `defer_input_quant` is False) would shrink
     AG bytes; in this run hidden goes over the wire as bf16.
  3. vLLM aiter custom AG/RS (`cuda_communicator.py:883-898`) only for uniform sizes + FULL cudagraph, so it never
     applies to these prefill steps.
  4. vLLM DBO comm/compute overlap (`config/parallel.py:391-401`, `enable_dbo`, prefill threshold 512) is not enabled
     in llying's cmd.
  5. MoE all-to-all libraries (MoRI-EP, DeepEP-style; vLLM has `prepare_finalize/mori.py`, `mori_epv2.py`) replace
     AG/RS with token dispatch. That is a different component from the KV-transfer engine (which stays Mooncake),
     and adopting it is the user's decision. No data here on its effect.

## 6. Open questions / measurements that would settle them
- vLLM with 16,384 tokens on both ranks (uniform path: `pynccl.all_gather` / `reduce_scatter`, possibly symm-mem):
  per-call time and skew. Not present in this profile. Needs a longer P profile, or a forced-uniform bench.
- SGLang per-call bytes and whether the AG wire is bf16 in the v3190 run: needs the run env plus a
  `record_shapes=True` trace (Lens A).
- The skew mechanism in SGLang (indexer/context imbalance at layers 2/8/14) is 2H. To settle it: per-layer per-rank
  kernel time at those layers (needs `with_stack` or layer annotations), or an A/B with context-balanced dispatch.
- Context per vLLM step, for a matched sparse-MLA / indexer comparison: vLLM steplog (`steplog-p/`) joined with trace
  step times.
- Whether the "min" lower bound underestimates transfer when the full rank arrives last (e.g. 71 GB/s once): an
  rccl-tests AG/RS microbench of 168 MB on 2 and 4 GPUs of the same node.
