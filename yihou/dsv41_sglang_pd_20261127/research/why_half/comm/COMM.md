# COMM - what SGLang P communication consists of, why vLLM's is cheaper, ROCm/aiter alternatives (DSv4.1-Flash, MI355X), 2026-11-29

This file pulls together lenses A-E in this directory: `A_sgl_comm.md`, `B_vllm_comm_and_aligned_buckets.md`, `C_code_paths.md`,
`D_alternatives.md` and `E_noncomm_gap.md`. It was revised after an independent verification pass (K1-K8, see section 5).

Tags:
- [FH]: a lens or a verifier read the trace, code line or log; a pointer is given.
- [2H]: arithmetic, inference or second-hand text.

Path prefixes:
- S = `debug/sglang_6be0d75/python/sglang/srt` (image v0.5.23-rocm10-mi35x-20261111).
- V = `../dsv41_vllm_pd_20261119/source/vllm/vllm` (7a62ca0).

The pre-revision text is kept as `COMM.pre_verdict.md.txt`.

Inputs:
- SGLang P: run `s9-v3190-base2-c768f`. TP4 + DPA4 + EP4, moe a2a none, bounded replay ON, 16,384 tok/rank/step.
  Traces are in `../traces_v3190/`; we use steady steps 2-6 on 4 ranks. Rank 3's window starts one step early, so it is aligned by time.
- vLLM P: our repro of llying R4/R5 c640 a4w4p. DP2 x TP1, MoE-TP2 via AG/RS. Traces are `vllm_traces/dp{0,1}_*`; we use
  13 rank-steps that each have 16k tokens.

**HiCache caveat (user rule: HiCache must be ON for SGLang).** The profiled SGLang P run had HiCache off [FH K8]:
- `p0/server.log` server_args show `enable_hierarchical_cache: False` and `hicache_storage_backend: None`.
- All 4 DP ranks log `hicache_attached=False`.
- The profile id 1795940093.4972203 in that same log matches the trace files.

Every SGLang number below therefore comes from a config the user does not accept as a baseline. All recommendations keep HiCache
ON. Before any A/B is judged against this decomposition, it must be re-captured on a P with HiCache on. How much each bucket moves
with HiCache on is unknown (open question 1).

---

## 1. Direct answer

### 1.1 SGLang P communication (per full 16k step; mean over 4 ranks, steps 2-6)

All comm is 82 `ncclDevKernel_Generic_1` kernels per step, on every rank and in every step [FH K1, verify_k1/v.py]:
- It is 100% RCCL, called through pynccl (ctypes).
- It runs on a single stream, with about 0 overlap with compute (0.02-0.34 ms/step) [FH A §0, a_overlap.out].
- A kernel-name search for nccl, rccl, allreduce, quick, cross_device, custom_ar, all_gather, reduce_scatter, mori, a2a, dispatch
  and combine finds only these nccl kernels. There is no aiter custom-AR, quick-reduce or MoRI kernel [FH K1].

| # | collective (RCCL primitive) | count/step | ms/step mean-over-ranks | transfer (sum of per-call min over ranks) | skew wait (mean - min) | bytes per call | code |
|---|---|---|---|---|---|---|---|
| 1 | encoder MoE dispatch: `tp_group.all_gatherv`; equal sizes, so sizes are dropped and one `ncclAllGather` runs | 20 (L0-19) | 86.3 | 62.8 (3.12-3.17 ms/call) | 23.5 (20.8 of it at L2/L8/L14) | own 16,384x5,120 bf16 = 167.8 MB to each of 3 peers; receive 503 MB [2H; bf16 wire assumed, run env not checked] | `S/models/deepseek_common/moe_transport.py:174-187` -> `S/distributed/parallel_state.py:1490-1495` -> `pynccl.py:233-241` [FH K1] |
| 2 | encoder MoE combine: `tp_group.reduce_scatterv` = `ncclGroupStart` + 4 x `ncclReduce` + `ncclGroupEnd` (no equal-size collapse) | 20 | 92.0 | 65.7 (3.20-3.33 ms/call) | 26.3 (max-min 48.1, spread over all layers) | in 671 MB bf16, out 167.8 MB [2H] | `moe_transport.py:257-267` -> `parallel_state.py:1281-1310` -> `pynccl.py:261-278` [FH K1] |
| 3 | decoder-tail MoE AG + RSv (bounded-replay tail rows, L20-39) | 40 | 2.6 | 2.0 | 0.6 | rows not recorded; latency-bound, 0.04-0.28 ms/call | same as 1/2 [FH K1] |
| 4 | input-ids gather (pre-forward, call 0) + call 41 (likely the late-layer ids gather; grid=1 vs 46-48 for MoE calls) | 2 | 0.3 | 0.03 | 0.3 | ~131 kB if int64 (dtype not checked) | `S/models/deepseek_v4.py:4592-4606, 3636-3641` [FH A §1; call-41 identity 2H, C C9] |
| | **total** | **82** | **181.3** (r0 175.5, r1 163.6, r2 179.6, r3 ~206) | **130.6** | **50.7** (steps 2-6; ~85 if steps 0-1 are included) | | [FH K1, K2: verify_k1, verify_k2/k2.py, a_align.out] |

How the 82 calls are labelled [2H, K1]:
- The kernel name is the same for AG and RS. Calls 1, 3, ..., 39 are labelled AG and calls 2, 4, ..., 40 RS based on code order:
  each layer gathers before it combines, and the 20-layer pattern repeats.
- Shapes would settle it (open question 2).

Not present at P [FH C §1 C1-C4, C6, C7, C10; the verifier did not re-read these branch lines]:
- attention o-proj all-reduce (attn_tp = 1);
- attn-mHC fused all-reduce (`_can_fuse_attn_mhc` needs tp == attn_tp == 4);
- Engram collective (the per_node shared table branch returns first);
- embedding / lm_head collectives;
- a separate shared-expert collective (with `SGLANG_DP_SHARED_EXPERT_LOCAL=1` the shared expert runs on local rows before the gather);
- MoE post-experts all-reduce (skipped via reduce_scatterv).

The CPU control plane (gloo / ZMQ) costs 2.5-3 ms of GPU idle per step. That is not GPU comm [FH C C11, L6b].

Why the per-call min over ranks is taken as the transfer floor:
- Steps are aligned by absolute end time. Ranks 1-2 pair at offset 0, with median end-time difference 3.7 / 6.3 us. Rank 3 pairs at +82.
- After alignment, collective ends agree across ranks. Averaged over steps 2-6 per call index, the spread is <= 0.07 ms. Single raw
  instances spread up to 0.082 ms [FH K2].
- So a rank that arrives early waits inside the kernel, and the shortest of the 4 kernels approximates the transfer.
- This assumes the fastest rank never waits. The trace cannot show that, because the wait and the transfer are in one kernel [2H].
  The min can under-estimate the transfer: B §1 saw one ~71 GB/s case in vLLM.
- Settle with rccl-tests at these sizes (open question 5).

Link rate [2H arithmetic]:
- AG: 167.8 MB per peer link in 3.13 ms = 53.6 GB/s per link per direction (busbw 161 GB/s).
- RSv: ~51 GB/s.
- llying's rccl-bench on one MI355X xGMI link measured 53.9 / 52.9 GB/s [2H, `research/llying_latest.md:103-104`].
- This assumes GPUs 0-3 are pairwise directly linked. The topology was not read [2H].

Where the 50.7 ms skew comes from [positions FH K4, a_segments.out / a_align.out reproduced byte for byte; mechanisms 2H]:
- Attention side (previous RSv end -> AG start):
  - On 17 of 20 layers the ranks are equal (max-min 0.15-0.48 ms).
  - At L2 / L8 / L14, max-min is 15.00 / 14.75 / 14.56 ms. These are the KV-source / index-source layers per `L5_model.md:51`;
    config.json was not re-read.
  - The rank order is r1 > r0 > r2 > r3 every time. At L2 the per-rank times are 26.6 / 21.4 / 18.7 / 11.6 ms.
  - This follows per-rank context in every steady step: c_sk r1 335-401k, r0 230-296k, r2 169-234k, r3 22-87k.
  - The AG mean-min at those 3 calls is 7.04 + 6.99 + 6.80 = 20.8 ms, out of 23.5.
  - Corroboration: per-rank comm + indexer is about constant (201.7-209.7 ms), and r3 has the lowest indexer time (3.0 ms) and
    the highest comm [FH K5].
  - The mechanism (indexer/compressor work scales with context) is [2H].
- MoE side (AG end -> RSv start):
  - Per-rank MoE totals are nearly equal: 109.4 / 105.6 / 111.6 / 108.3 ms.
  - But the per-layer max-min sums to 47.5 ms, and the slowest rank changes from layer to layer.
  - This is consistent with per-layer EP4 expert-load imbalance [2H]. Expert counts were not recorded
    (expert_distribution_recorder off).

### 1.2 vLLM P communication (per 16k step on the rank that has 16k tokens)

| # | collective | count/step | ms/step | transfer vs skew | bytes per call | code |
|---|---|---|---|---|---|---|
| 1 | encoder MoE dispatch: `dp_group.all_gatherv([hidden bf16, topk_w fp32, topk_ids int32], sizes)`; non-uniform sizes -> grouped `ncclBroadcast` per root | 20 | ~59-60 (2.91-3.10 ms/call) | the full rank waits little; the partner rank with fewer tokens absorbs the wait (its AG calls 5.6-12 ms) | full rank sends T = 16,384 rows x 10,288 B = 168.6 MB and receives the partner's P rows (P = 0-11,036 tokens in the window) | `V/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:219` -> `V/distributed/device_communicators/all2all.py:118-151` -> `cuda_communicator.py:942` -> `pynccl.py:347-380` [FH B §2a] |
| 2 | encoder MoE combine: `dp_group.reduce_scatterv`; non-uniform -> grouped `ncclReduce`; uniform -> `ncclReduceScatter` | 20 | ~59-60 | RS skew 14-82 us (MoE-TP gives both ranks identical MoE work) | reverse direction: full rank receives ~167.8 MB | `naive_dp_ep.py:280` -> `all2all.py:183` -> `cuda_communicator.py:596-713` -> `pynccl.py:410-445` [FH B §2a, C V4] |
| 3 | decoder-tail AG + RS (hipGraphLaunch, piecewise graphs) | 40 | 0.3-7.4 | | tail rows | same [FH B §2] |
| | **total** | **80** (40 > 1 ms) | **118.4-135.7, mean 124.4** | sum of per-call min over 2 ranks 117.6-125.8, mean 122.0 | | [FH K3] |

Other vLLM facts:
- No attention / mHC / Engram GPU collective: TP1, and sequence parallel is hard-off on ROCm. DP batch coordination is gloo/CPU
  [FH C §2 V0-V7].
- aiter custom AG/RS for the `dp` group only fires with uniform sizes under FULL cudagraph, so never on eager prefill.
  DBO is not enabled in llying's command [FH C V3/V8, `vllm_traces/prefill.cmd`].
- The hidden state goes over the wire in bf16: the fp4 quant kernel runs after the AG in kernel order [FH B §2a].
- About 56 GB/s per direction (167.8 MB / 3.0 ms) [2H].
- "Two P GPUs share one xGMI link" comes from llying's notes, not from the trace [2H].

Limits of the vLLM numbers [2H, K3]:
- They are the full rank's own comm. The partner rank absorbs up to ~228 ms/step of comm waiting, which is excluded by construction.
- No step in the window has 16,384 tokens on both ranks, so a balanced vLLM floor is unmeasured.

### 1.3 Why vLLM's comm is cheaper (structural, with numbers)

1. **Not link speed; similar bytes on the busiest link direction.**
   - SGLang AG: each rank sends its own 167.8 MB to each of 3 peers over 3 links in parallel, 3.12-3.33 ms/call.
   - vLLM: one link. On its heavier direction about 168 MB moves per call (full rank -> partner for AG, the reverse for RS),
     2.91-3.10 ms/call.
   - So bytes and rate per link-direction are comparable [2H on FH durations]. Note that the vLLM partner does not send 168 MB.
   - Transfer floor: SGLang 130.6 ms/step vs vLLM 122.0 (117.6-125.8) -> floor gap ~9 ms [FH K2/K3 sums; difference 2H].
   - Of that ~9 ms [2H]:
     - ~3 ms is RSv (grouped ncclReduce) being ~5% slower than AG at the floor (65.7 vs 62.8 ms);
     - ~2 ms is the extra decoder-tail/ids calls.
2. **Most of the gap is waiting for the slowest of 4 ranks.**
   - SGLang mean comm: 181.3 = floor 130.6 + skew 50.7.
   - vLLM full rank: comm 124.4 = floor 122.0 + ~2.4.
   - Of the +56.9 ms mean comm gap, ~48 ms is skew and ~9 ms is floor [2H on FH, K3].
   - The skew figure depends on the step window: 50.7 for steps 2-6, ~85 if steps 0-1 are included [FH K2].
3. **Why vLLM has almost no skew on the full rank** [2H; positions FH]:
   - (a) MoE-TP2 gives each rank half of every expert, so MoE work per token is identical on both ranks -> RS skew 14-82 us.
     SGLang EP4 gives each rank 96 experts with per-layer load variance -> 26.3 ms RSv skew.
   - (b) vLLM's waiting rank is the partner with fewer tokens; the full rank that sets the step barely waits.
     SGLang runs 4 full ranks with context 22k-401k, and context-dependent work at L2/8/14 makes the other 3 wait ~15 ms each time
     -> 20.8 ms of AG skew.
   - (c) max-of-2 vs max-of-4.
4. **Neither engine overlaps comm with compute** [FH B §4]:
   - Kernel sum = busy union: vLLM 310.4/310.3, SGLang 512.3/512.3.
   - SGLang TBO is blocked for V4.1: `assert not run_tbo` when `hc_pre_from_prev_sublayer` (`S/models/deepseek_v4.py:4629,
     4645-4646`; validator `S/arg_groups/deepseek_v4_hook.py:428`).
   - vLLM DBO exists but is off [FH C, D C2/C4].
5. **Critical-path view; comm is the minority of the gap** [2H]:
   - All SGLang ranks end each collective together, so step wall = floor + compute of whichever rank is slowest per segment.
   - On the least-waiting rank r1, comm is 163.6 ms and compute 348.3 ms; 163.6 + 348.3 = 511.8 = step [FH E §1].
   - Against vLLM's full rank, r1 is comm +39, compute +162.
   - The load mismatch below also inflates the compute delta. Even so, comm is roughly 20-30% of the gap [2H, K5].
   - Part of what shows as "comm" on the other ranks is r1's longer indexer. The comm and indexer deltas are not independent [FH K5].

---

## 2. Aligned per-bucket step table (one regex set: `B_scripts/buckets.py`; mean ms per 16k rank-step)

Sources and agreement:
- 13 vLLM rank-steps that each have 16k tokens; 20 SGLang rank-steps (4 ranks x 5 steady steps).
- An independent re-derivation from the raw traces (`V_K5/k5.py`, `V_K5/k5.out`) reproduces every number [FH K5].
- E's separate regex set (`E_scripts/ebucket.py`) agrees within a few ms [FH E §1].

**Load mismatch, read before the delta column** [FH K5]. vLLM's MoE is tensor-parallel over the 2 ranks, so each rank's MoE and
AG/RS cover the tokens of both ranks. In all 13 vLLM rank-steps the peer rank ran fewer tokens at the same time:
- peer tokens 0-11,036, mean 4.99k;
- SGLang runs 16,384 on all 4 ranks every step.

vLLM time rises with peer tokens:
- MoE: 36.7 ms at peer 0, 66.0 ms at peer 11,036;
- linear fit: MoE +2.35 ms, comm +1.08 ms, kernel sum +4.18 ms per 1k peer tokens [FH data, fit 2H].

Extrapolated to 16k + 16k, outside the measured range, so [2H] only:
- vLLM kernel sum ~358, MoE ~78.5, comm ~137;
- gaps become about total ~154, MoE ~+18, comm ~+45.

The "delta" column below is therefore an upper bound for the MoE and total lines.

| bucket | vLLM (measured, peer mean 5k tok) | SGLang | delta measured | delta at matched load [2H extrap.] | main kernels / cause [FH unless tagged] |
|---|---|---|---|---|---|
| GPU span (wall) | 323.1 | 514.9 | +191.8 | | |
| kernel sum | 310.4 | 512.3 | +201.9 | ~+154 | |
| comm | 124.4 | 181.3 | +56.9 | ~+45 | ~48 skew + ~9 floor at measured load (section 1.3); coupled with the indexer line [FH K5] |
| moe_routed | 51.7 | 96.1 | +44.4 | ~+18 | Kernels: SGLang a8w4 `mfma_moe1_..._afp8_wfp4_bf16_t64` 2.59 + `mfma_moe2_..._afp8_wfp4` 1.68 ms/layer (aiter untuned token=32768 tier -> default kernel); vLLM a4w4 `gemm1/2_a4w4_port` ~2.0 ms/layer at its partial load. The earlier "equal FLOPs -> ~2x per FLOP" reading is withdrawn: the vLLM routed load was not equal [K5]. Cause of a8w4: `S/models/deepseek_v4.py:3270-3272` forces MXFP8 activations for V4.1 [E §2] |
| quant | 1.4 | 16.9 | +15.5 (~+12.5 if vLLM's 2.98 ms `_kernel.kd` in `rocm_mxfp8_block32_gemm_quant` is counted as quant) | | 13.1 of it = `dynamic_per_group_scaled_quant` (fp8) inside `aiter::fused_moe_` (default stage 1 writes bf16, forcing a separate quant) [B §4, E §2, K5] |
| sparse_mla | 22.7 | 72.0 | +49.3 | (context not matched) | SGLang OPUS `opus_mla_v4_prefill_a16w16` 3.52-3.58 ms x 20, after bf16 dequant of packed fp8 KV + a separate inverse RoPE. vLLM aiter Gluon `_sparse_mla_fp8` 0.93 ms x 20-24 on plain fp8 KV, with fp8 dots and inverse RoPE + MXFP8 out fused (~3.8x per call) [E §3] |
| indexer | 10.6 (2.0-26.8) | 30.5 (3.0-56.4) | +19.9 | (context not matched) | context-confounded; anti-correlated with comm per rank [K5]; no kernel-speed claim [E §5] |
| mhc | 18.7 | 33.5 | +14.8 | | SGLang `hc_boundary_prefill_kernel` + `_rmsnorm_sinkhorn` + partial (165 launches); vLLM aiter `mega_mhc_kernel` (one launch/seam, emits MXFP8). SGLang mega path gated on `is_sm100` (`S/models/deepseek_v4_mhc.py:705-710`) [E §4] |
| dense_gemm | 58.5 | 59.2 | +0.7 | | parity |
| rope_kv_aux | 8.4 | 8.6 | +0.2 | | parity |
| engram | 4.7 | 5.4 | +0.7 | | |
| norm_act + elem_copy + other | 9.3 | 8.8 | -0.5 | | vLLM "other" includes the 2.98 ms `_kernel.kd` |

Comparability limits [FH B §4, K3, K5]:
- vLLM comm is the full rank's own; SGLang averages all 4 ranks, including the waiting ones.
- vLLM peer load is partial.
- Contexts are not matched (indexer, sparse MLA).
- One capture each.
- SGLang ran with HiCache OFF.

---

## 3. Alternatives, ranked by expected ms/step (all expectations are [2H] hypotheses; nothing below has been A/B'd)

Fixed constraints for every A/B:
- HiCache stays ON.
- The KV-transfer engine stays Mooncake. No item changes it.
- The MoE a2a libraries in items 7-8 are a different component; they need a user decision.

### 3a. Communication levers

| rank | lever | targets | expected saving ms/step [2H] | in our image? | risk / gate | A/B that tests it |
|---|---|---|---|---|---|---|
| 1 | Balance per-rank context across the 4 DP ranks (router / bootstrap-room assignment) so the L2/8/14 work is equal | AG skew at L2/8/14 | up to ~21 (20.8 ms mean-min at those 3 calls) | config/router logic (`follow_bootstrap_room` decides the rank [FH A §5]) | mechanism 2H; depends on request mix | same P: per-rank c_sk spread vs L2/8/14 AG skew over >= 50 steps; then a balanced-dispatch A/B on step time |
| 2 | Smaller MoE group: two TP2/DPA2/EP2 P engines per 4 GPUs (vLLM-like DP2; DeepSeek official guidance and IX GB300 N x DEP2 prefill [2H]) | skew (max-of-2), MoE load balance | part of the ~48 skew; floor per call unchanged on a full mesh | config only | per-GPU expert weights double -> less device KV/HiCache room; **HiCache must stay on -> capacity check first** | 1-node shape A/B at c768, HiCache on, same chunk; record step time + per-call min/mean |
| 3 | MoE-TP over 4 ranks (`--ep-size 1`) or EPLB / redundant experts | RSv skew 26.3 (max-min 48.1) | up to ~26 | config; EPLB support for V4.1 on HIP not checked | aiter fp4 MoE tuning at N/4 unknown; LMSYS H20 TP-MoE +5.9% vs EP4 (Hopper) [D B3, 2H] | first turn on the expert distribution recorder to confirm imbalance; then an `--ep-size 1` A/B |
| 4 | fp8 / MXFP8 gather. Option A: `SGLANG_ENABLE_DP_GATHER_FP8=1`. It is off by default (`environ.py:1088`), and on HIP it reaches the CUDA-only `per_token_group_quant` (imported only under `_is_cuda`, `fp8_kernel.py:42-48,629`), the NameError that open PR #51209 fixes. Option B (better): port open PR #51269, routed MXFP8 gather (fp8 rows + e8m0 scales + top-k in one gatherv) | AG floor 62.8 | <= ~31 minus quant/dequant. #51269 body: DEP2 2xMI355X 16k step 375.0 -> 365.8 ms, agentic c256 +4.5%/+1.3% [FH K7] | env present but crashes on HIP (code read; crash not observed in our image); #51269 not in image | lossy; the #51209 path rounds twice (fp8 -> bf16 -> MXFP8) | one-P A/B with the patch; perf-phase rule: bench directly |
| 5 | Shared expert on a high-priority side stream, overlapped with the gather (llying R15-R19 for vLLM: 0.62 ms GEMM fully hidden under a 3.07 ms AG microbench [2H]) | hides compute under comm | ~12 (0.6 ms x 20 MoE layers) | code change at `moe_transport.py:178-180` | HIP stream-to-queue mapping needs high priority (llying `AUX_STREAM_PRIORITY=1`) [D C1] | per-op microbench, then e2e |
| 6 | Equal-size `reduce_scatterv` -> `ncclReduceScatter` (vLLM behaviour; ~3-line patch at `S/distributed/parallel_state.py:1294-1305`; today pynccl does no equal-size collapse, `pynccl.py:261-278` [FH K1]) | RSv floor | <= ~3 (RSv floor 65.7 vs AG floor 62.8) | patch | low | rccl-tests 4-GPU 671 MB bf16: grouped ncclReduce x4 vs ncclReduceScatter; then one-P A/B |
| 7 | **MoRI-EP all-to-all** (`--moe-a2a-backend mori`, fp8/mxfp8 dispatch, fp8/fp4 combine). **This is a MoE a2a library, a different component from the KV-transfer engine. USER DECISION.** | floor (tokens go only to the owners of their experts) | 384 routed experts, top-6, EP4, uniform routing: P(a remote rank is hit) = 1 - C(288,6)/C(384,6) = 0.824 -> 2.47 of 3 remote ranks -> ~0.82x the bf16 bytes (~-23 ms floor); ~0.41x with fp8 dispatch. Skew unchanged or worse | dispatcher present [`S/layers/moe/token_dispatcher/moriep.py:129-152,250-261`] | Two gates [FH K6]: (i) on HIP with DPA, MoRI and bounded replay are mutually exclusive: explicit `--enable-decoder-swa-bounded-replay` requires `moe_a2a_backend == "none"` (`S/arg_groups/deepseek_v4_hook.py:478-500`; our kit sets it at `s3_pd_lib.sh:167`). Dropping replay would allow MoRI. (ii) V4.1 with vision layers (checkpoint `vision_config.num_hidden_layers=32`) accepts only `none`/CUDA MegaMoE unless `--language-model-only` is set (`S/models/deepseek_v4.py:4834-4850`). Our launch script passes no `--language-model-only`, and sibling logs show False; the v3190 log itself was not checked for this. Chunk 16k needs `SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK>=16384`; dispatch buffer HBM competes with HiCache | only after the user decides: lift the gates, one-P A/B |
| 8 | MegaMoE on HIP (`--moe-a2a-backend megamoe`, aiter MegaMoEv2: dispatch + GEMM + combine fused). **MoE a2a component, USER DECISION** | floor + MoE compute | unknown | the hook accepts HIP; V4.1 + vision allows megamoe only on CUDA (`deepseek_v4.py:4843-4849`) | unvalidated | same gating as 7 |
| 9 | Two-batch overlap (SGLang TBO; transport code exists at `moe_transport.py:301-460`) | hide comm | up to most of the floor, in principle | blocked for V4.1 and with DSpark capture | code work in the V4.1 hc scheme | n/a until unblocked |
| - | Do not apply at P at these sizes [D §2D, 2H] | | | | | |

Why the items in the last row do not apply at P:
- aiter custom AR/AG/RS and fused AR+RMSNorm: there is no TP all-reduce at P, gatherv bypasses aiter, and the messages are
  168-671 MB vs the 16 MB HIP custom cap.
- QuickReduce all-reduce: there is no all-reduce at P.
- torch symm-mem: only in the CUDA cc 9/10 table.
- MSCCL++: bypassed by gatherv.
- RCCL env tuning: the floor is already about the single-link rccl-bench rate x 3 links.
- Quantized combine via QuickReduce or aiter quick reduce-scatter (ROCm/aiter PR #7444, 2H web) is not wired, is lossy, and is
  unmeasured.

Discrepancy resolved [2H arithmetic, K6]. D's MoRI estimate (2.29 remote ranks, 0.76x) subtracts the own rank as if it were
always hit. The per-remote-rank form gives 2.47 remote ranks, 0.82x.

### 3b. Non-comm levers (they may be larger than any comm lever, and the slow rank sets the step, so they also shrink skew)

| rank | lever | expected ms/step [2H] | status | A/B |
|---|---|---|---|---|
| 1 | Routed MoE a4w4 (stop forcing `fp8_activations` for V4.1; tuned expert=96 rows ship), or a tuned a8w4 token=32768 row with fused-quant stage 1 | ~18 (matched-load MoE gap, extrapolated) to ~44 (measured, unmatched), plus up to ~13 MoE quant. The earlier "~57" assumed equal vLLM load [K5] | code/config; a4w4 is a numerics change the user should know about | per-op aiter fused_moe at M=65,536, E=96, inter 2304, topk 6: default a8w4 vs tuned a8w4 vs a4w4; then e2e |
| 2 | Sparse MLA fp8 prefill: aiter `mla_sparse_prefill_v4` (OPUS a8w8, reads the existing V4 record) / `mla_sparse_prefill_v41` (a8w4), or try `SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=false`. Gluon fp8 needs a plain-fp8 KV pool, which changes the record Mooncake moves -> user discussion | up to ~49 + 6 (inverse RoPE); context not matched | presence of these ops in the SGLang image's aiter not checked | per-op bench at 16,384 q, top-k 512 + SWA 128 |
| 3 | aiter `mega_mhc` on gfx950 (the SGLang mega path is sm100-only) | up to ~15 + ~3 quant | `import aiter.ops.mega_mhc` in the SGLang image not checked | per-op, then e2e |
| 4 | Indexer | unknown until a matched-context bench | | FlyDSL fp4 prefill + sglang topk vs Triton mxfp4 + radix_topk at equal context |

---

## 4. Open questions and the measurement for each

1. HiCache-on baseline. Re-capture the same 4-rank P trace (profile_by_stage, CPU+GPU, same chunk and concurrency) on a SGLang P
   with HiCache on. Then re-run `scripts/a_align.py` and `B_scripts/buckets.py`. This is required before any decision (user rule).
2. Labels and dtype. The AG vs RS label per call and call 41's identity are inferred from code order. Get one P profile with
   `record_shapes=True`, or `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL`. It would also show:
   - whether the 4 grouped ncclReduce run as one Generic kernel;
   - the AG payload dtype (`SGLANG_ENABLE_DP_GATHER_FP8` is unset in the kit scripts; the run env was not checked).
3. Mechanism of the L2/8/14 AG skew. Measure per-rank indexer/compressor kernel time at L2/8/14 against c_sk over more steps, or run
   a context-balanced dispatch A/B.
4. Mechanism of the MoE-side skew. Record per-rank, per-layer routed-token counts (`--expert-distribution-recorder-mode`) on the
   same capture.
5. Transfer floor and RS cost. Run rccl-tests on one MI355X node: 168 MB/rank, 2 vs 4 GPUs, ncclAllGather, ncclReduceScatter and
   grouped ncclReduce x4. Also collect:
   - `NCCL_DEBUG=INFO` for the image's RCCL version and algorithm;
   - `rocm-smi --showtopo` for GPUs 0-3.
   This also tests whether the per-call min is a pure transfer.
6. Matched-load vLLM. No profiled vLLM step had 16,384 tokens on both ranks, so the balanced floor, MoE and kernel sum are
   extrapolated. Use a longer P profile or a forced-uniform bench. This settles the K5 decomposition.
7. Pure transfer vs barrier wait in SGLang comm. Measure per-collective time on the last-arriving rank.
8. vLLM per-step context, to context-match indexer and sparse MLA. Join vLLM `steplog-p/` with the trace step times.
9. `--language-model-only` in the v3190 P. The launch script does not pass it, and sibling logs show False; read the v3190 server_args
   to confirm. It gates MoRI-EP / MegaMoE and the late-layer ids gather.
10. HiCache budget. Do TP2/DPA2/EP2 P engines leave enough device KV + HiCache budget with HiCache on? Check the memory log of a
    DPA2 P boot.
11. fp8 / MXFP8 gather. Measure net time and accuracy (#51209 fix or #51269 port) in a one-P A/B. The HIP crash with
    `SGLANG_ENABLE_DP_GATHER_FP8=1` is from a code read, not observed.
12. aiter op presence. Check by python import inside the SGLang image whether its aiter has `mega_mhc`, `mla_sparse_prefill_v4`
    and `mla_sparse_prefill_v41`.
13. Public ROCm numbers for QuickReduce / MoRI-EP / MSCCL++ at 168 MB: not verified, because WebSearch failed with an org-policy
    error in lenses A and D.

---

## 5. Verification verdicts applied (2026-11-29)

| id | claim | verdict | change made |
|---|---|---|---|
| K1 | 82 RCCL calls/step, split 86.3 / 92.0 / 2.6 / 0.3, grouped ncclReduce RSv, single ncclAllGather AG | confirmed (verify_k1) | AG/RS labelling and call-41 identity marked [2H] |
| K2 | floor 130.6, skew 50.7, ends aligned | confirmed (verify_k2) | skew is window-dependent (~85 with steps 0-1); "<=0.07 ms" is step-averaged, raw instances up to 0.082 |
| K3 | vLLM comm 124.4, floor ~122, gap = ~48 skew + ~9 floor | partially | per-call 2.91-3.10 ms; "one xGMI link" -> [2H llying]; "same 167.8 MB per peer" reworded to the heavier direction; partner wait excluded; balanced floor unmeasured |
| K4 | L2/8/14 attention skew follows context; MoE per-layer skew | confirmed | r3 context 22-87k (was "~22k"); layers 0.15-0.48 ms |
| K5 | per-bucket gap +201.9 split | partially | vLLM peer load mean 5k tokens; matched-load extrapolation added (total ~154, MoE ~+18, comm ~+45, 2H); "~2x per FLOP" withdrawn; comm/indexer coupling; quant ~+12.5 |
| K6 | MoRI gates, 0.82x bytes | confirmed | gate (i) restated as mutual exclusion with bounded replay; exact 0.824; v3190 log not read for language_model_only |
| K7 | DP_GATHER_FP8 crashes on HIP; #51269 not in image; quoted numbers | confirmed | crash marked code-read-only |
| K8 | profiled P had HiCache OFF | confirmed | profile id match added |

## P2 overlay result (2026-11-29 14:45Z, first-hand trace, e2e score pending)
- s12-v3248b-rsv (overlay parallel_state.py md5 9d9edf6a mounted, SGLANG_RSV_EQUAL_COLLAPSE=1 present in the P container) vs
  same-job s12-v3248b-base, 8 x 16,384-token steps each (scripts/analysis/ncclcmp.py, moecmp.py):
  NCCL kernels 82.0 calls/step in both (all `ncclDevKernel_Generic_1`); comm ms/step TP0 172.9 -> 158.1, TP1 177.5 -> 187.4;
  step ms TP0 491.2 -> 500.5. No consistent change.
- RCCL names every collective `ncclDevKernel_Generic_1` and a grouped send of 4 ncclReduce is one launch, so the trace cannot
  show whether the collapsed branch executed. OPEN: verify the branch ran (one-line log or py-spy on reduce_scatterv) and that
  per-rank sizes are equal at 16,384-token steps; until then P2 is "no measurable effect", not "refuted".
