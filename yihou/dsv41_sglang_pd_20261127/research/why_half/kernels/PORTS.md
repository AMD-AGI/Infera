# PORTS: bringing vLLM's faster DSv4.1-Flash prefill kernels into SGLang (MI355X, P leg), 2026-11-29

Synthesis of the six lens files in this directory: `comm.md`, `moe.md`, `sparse_mla.md`, `dense_gemm.md`, `mhc.md`,
`quant_indexer_other.md`. Revised after a verification pass (claims C1-C10; verdict noted inline as
"(verify: confirmed/partial)"). Pre-revision copy: `PORTS.pre_verdict.md.bak`.
Tags: [FH] = code line / trace / doc read first-hand (pointer given); [2H] = arithmetic, fit, extrapolation, or a
statement taken from a PR body. Every "expected ms" is a hypothesis until the named microbench / e2e A/B is run.
Savings are NOT additive (shared items; comm skew depends on compute balance, sec. 5).

Caveat on every timing (verify C10: confirmed): all SGLang timings come from one profile, `traces_v3190`
(profile id 1795940093.4972203), and that run had HiCache OFF [FH crusoe
`/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s9-v3190-base2-c768f/p0/server.log`: `enable_hierarchical_cache': False`,
`hicache_attached=True` 0 times]. HiCache must stay ON. So step 0b below (a HiCache-ON profile) comes first. Some
non-timing facts, such as the aiter tuned-CSV rows, come from source reads instead [FH research/aiter_read/out1.txt].

## 0. Bottom line

- Matched-load gap per 16k step: ~+154 ms [2H; COMM.md:175 kernel-sum slope fit, +4.18 ms per 1k peer tokens,
  extrapolated outside the measured peer range]. Per-category figures (below) are NOT a decomposition of that 154.
  COMM K5's own buckets add up to ~161-164, and the lens totals use different indexer/router accounting (sec. 1,
  accounting note).
- Per category (lens view, de-duplicated so the router sits in MoE only):
  - sparse MLA ~+47-49 measured, unmatched raw traces [FH, re-run of `scripts/layer_groups.py`]; up to ~+55 counting
    inverse-rope quant [2H].
  - comm ~+45 matched [2H extrapolation], measured +56.9 unmatched [FH COMM.md:134].
  - routed MoE ~+30-40 [2H moe.md; includes MoE quant ~11, sort ~3-4, router ~3]. COMM K5 gives MoE ~+18 with quant
    kept separate.
  - mHC ~+15 [FH trace sums; saving estimate 2H].
  - quant/indexer/other ~+7 net of the MoE overlap [2H]. Indexer at matched context is ~+1-2.3 ms (~+0.95 at E 46k,
    ~+2.1 at E 62.6k, ~+2.3 at E 79k [FH raw per-step rows]).
  - dense GEMM: parity. ~+0.7 including the router GEMM (+2.69), ~-2.0 without it [FH shapes files].
- vLLM has no faster comm kernel (verify C4: confirmed at kernel identity). Both engines' only GPU comm kernel is RCCL
  `ncclDevKernel_Generic_1`. vLLM dp0 has 1464 calls / 2771.6 ms; SGLang has 656 per rank. A kernel-name scan finds
  no custom-allreduce, quick-reduce or MoRI kernel in vLLM [FH]. Per-link GB/s is [2H]: it was not recomputed, and
  bytes per call are unknown. So comm "porting" means changing order, bytes or balance.
- Three big kernel ports. The kernel already ships in some aiter; whether it is in the SGLang image's aiter is
  unverified for 2 and 3.
  1. Routed MoE (verify C1: partial). The a8w4 path runs untuned kernels. Option: a4w4 via
     `SGLANG_USE_AITER_MOE_GU_ITLV=0`, or add a tuned a8w4 32768 row. Hours of work. ~30-50 ms is an untested
     hypothesis.
  2. Sparse MLA (verify C3: partial). Replace OPUS a16w16 (3.76-3.82 ms/call L2-19) with aiter Gluon
     `_sparse_mla_fp8` (vLLM, 1.17 ms/call L2-19), or with OPUS a8w8 v4. ~1-2 days. Up to ~48 ms, minus an
     unmeasured gather cost.
  3. mHC (verify C5: confirmed). Replace SGLang's 2-launch seam (580 + 204 us) with aiter `mega_mhc` (one launch,
     ~428 us in vLLM). 1-2 days. Up to ~14.6 ms [2H].
- Blocking unknown for 2, 3 and several small items: whether SGLang image aiter 285579b62 exports these ops. Neither
  local aiter clone contains 285579b62, and no probe output mentions mega_mhc or sparse_mla [FH]. One import probe in
  the image settles it (step 0a). It was not run here (no compute node in this workflow).

## 1. Per-category table

| category | vLLM implementation [FH] | SGLang 6be0d75 implementation [FH] | gap ms/step | best port option | expected ms saved [2H] | effort | risk |
|---|---|---|---|---|---|---|---|
| comm (MoE AG + RS) | RCCL via pynccl, DP2 x MoE-TP2. Dispatch: one `all_gatherv` [bf16 hidden + topk w/ids] -> ncclAllGather. Combine: `_reduce_scatterv` sets sizes=None when all are equal (`cuda_communicator.py:620-624`) -> `pynccl_comm.reduce_scatter` = ncclReduceScatter (`:712-713`). Router/top-k and shared expert run on local rows BEFORE the AG. 80 calls/step, 124.4 ms at peer ~5k tok | RCCL via pynccl, TP4+DPA4+EP4. Dispatch: `dp_gather_replicate` all_gatherv bf16 (`parallel_state.py:1465-1495`). Combine: `moe_transport.py:262-267` always passes sizes; `reduce_scatterv` (`parallel_state.py:1281-1311`) has no equal-size check, so `pynccl.py:261-278` issues grouped 4x ncclReduce (verify C2: mechanism confirmed). The trace cannot show which collective ran: all RCCL kernels are `Generic_1`. Router/top-k after the AG on 4x rows; shared expert serial. 82 calls, 181.3 ms | ~+45 matched [2H, COMM.md:171-175 slope]; +56.9 measured unmatched [FH]. The unmatched gap is ~+48-51 skew (steps 2-6; ~85 with steps 0-1) + ~9 floor [2H]. At matched load the floor term may shrink toward ~-3, but the balanced vLLM floor is unmeasured (COMM.md:118) | P4 shared expert on prio side stream overlapping AG; P2 RS equal-size collapse; P3 #51266+#51269 routed MXFP8 gather; P1 context-balanced DP assignment (not a kernel) | P4 ~11.5 if fully hidden; P2 unknown (the earlier "<=3" compared against the all-gather floor, which does not bound a reduce-scatter); P3 ~9 (PR body, DEP2) to ~37 (byte arithmetic); P1 up to ~21 | P2 tiny (~3 lines); P4 small; P3/P1 medium | P4 HW-queue mapping (GPU_MAX_HW_QUEUES=5); P3 interacts with the a4w4 choice; P1 may cost prefix locality |
| routed MoE | a4w4 (`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`, P only): aiter "MXFP4 a4w4 FlyDSL port" `gemm1_a4w4_port_..._i1152` + `gemm2_a4w4_port_...`, MoE-TP2 (384 experts, inter 1152), one fp4 input quant, no intermediate quant | a8w4 forced: `deepseek_v4.py:3272` `fp8_activations = model_type=="deepseek_v41"` -> `fp8.py:3618`. INTERLEAVE: the FP4 load path (`fp8.py:2038-2166`) never sets `_aiter_gate_up_interleaved`, so gate_mode = env `SGLANG_USE_AITER_MOE_GU_ITLV` (default True, `environ.py:1094`) + `config.gate_up_interleaved` (default True, `moe_runner/base.py:70`); `aiter.py:316-326` forces fp8 activations only under INTERLEAVE. EP4 (96 local, inter 2304), M=65,536. Image aiter 285579b62 `dsv41_fp8_tuned_fmoe.csv` (96,6,fp8) covers tokens 1..16384 only. Trace TP-0: 160x untuned `mfma_moe1_silu_mul_afp8_wfp4_bf16_t64x128x256` p50 2679 us + 160x `mfma_moe2_afp8_wfp4_bf16` p50 1757 us; `dynamic_per_group_scaled_quant` bimodal, ~160 at ~210 us + ~160 at 400-459 us (the intermediate quant) (verify C1: confirmed) | ~+30-40 [2H moe.md: GEMM +18..26, quant +11, sort +3..4, router +3, tail -2..-4]; COMM K5 says ~+18 excluding quant | O1 `SGLANG_USE_AITER_MOE_GU_ITLV=0` on P. This is consistent end to end: load shuffles with `gu_intv`, the runtime selects SEPARATED (`aiter.py:243-246`), the fp8 override is skipped, and aiter `resolve_activation_dtype` returns fp4x2 for Silu+SEPARATED. The (96,6,fp4x2) rows cover tokens 1..32768 [FH out2/out9]. Fallback O2: add a tuned or copied a8w4 token=32768 row | O1 ~45-50, O2 ~30-35: untested hypotheses | O1 hours; O2(b) minutes, O2(a) one tuning run | O1: numerics change a8w4->a4w4; end-to-end run and correctness unverified (swiglu_limit clamp on `flydsl_moe1_afp4`, w1 `gate_up_interleave` attr, JIT warm-up). Not read: the "2stage default" boot line and the M->32768-tier mapping (trace names agree). O2 low |
| sparse MLA (full layers) | aiter Gluon `_sparse_mla_fp8_BLOCK_H_64_...`: `rocm.py:184-226` `_plain_fp8_sparse_mla` -> `rocm_aiter_ops.triton_sparse_mla_fwd` (`_aiter_ops.py:4059`) with dot_precision="fp8", qk_rope_head_dim=0, inverse RoPE + MXFP8 out. In the vLLM-image aiter, `sparse_mla.py:15` imports `_sparse_mla_fp8` from `_gluon_kernels/gfx950/attention/sparse_mla_fp8.py`. Unit-scale e4m3 512-wide KV with RoPE in the row. L0-1 523 us, L2-19 mean 1173 us (1033-1277), 22.3-23.2 ms/step (verify C3: confirmed) | aiter OPUS `opus_mla_v4_prefill_a16w16` (`SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true`) after bf16 dequant of the V4 packed record; separate `aiter::inverse_rope_group_quant` 6.1 ms. L2-19 3755-3784 us/call, 70.4-71.6 ms/step [FH re-run]. (E_noncomm_gap.md:85-89 quotes 3.52-3.58 ms/call, likely a 20-call mean incl. L0-1 [2H].) 6be0d75 does not call aiter's Triton/Gluon `sparse_mla_fwd` (its own Triton path is `dsa_backend.py:2561`) | ~+47-49 measured (up to ~+55 with inverse-rope quant [2H]) | P3 Gluon `sparse_mla_fwd` on an e4m3 workspace gathered from the V4 record; P2 OPUS a8w8 v4 (`pa_sparse_prefill_fp8_opus`) via repack, closest numerics; P0 env A/B first | P3 up to ~48 minus an unmeasured gather cost (+<=6 with MXFP8 out); P2 0-35 unanchored; P0 unknown | P3 ~1 day; P2 1-2 days; P0 none | P3: Gluon `sparse_mla_fp8` presence in 285579b62 unverified. "No KV pool / Mooncake / HiCache change" is a design argument only. Gather cost, fp8-dot numerics and per-call time are unmeasured. P2: q-quant only |
| dense GEMM | `RocmDotScaledMxfp8LinearKernel` -> aiter `gemm_a8w8_blockscale_bpreshuffle` (FlyDSL `flydsl_mxpsh_*`), CSV-tuned. Router hipBLASLt Cijk on 16,384 local rows before the AG (top-k grid 4096 = 16384 rows, `topk_softplus_sqrt_kernels.cuh:680-683`) | `--fp8-gemm-backend aiter`; M>=2048 in-tree FlyDSL `mxfp8_flydsl_gfx95.py` (bm256) + per-call `_scale_layout_kernel`; preshuffle off. wq_b grid 8192 -> M=16,384. Router Cijk on 65,536 gathered rows (topk_gating grid 65536) | Bucket 58.7-59.5 vs 58.0-59.0 (parity). Matched rows +0.69: wq_b +2.09, router +2.69 (location, not kernel), wo_a/wo_b/shared negative (verify C6: confirmed). vLLM non-router GEMM row counts come from the step annotation (trace grids are 0) | O1 aiter preshuffle for wq_b only (shape allowlist); O1b block_m=128. The router fix is route-before-gather (item 7), not a kernel swap | ~2.1 (wq_b) | ~30 LOC | low; aiter gate `aiter.ops.flydsl.batched_gemm_a8w8` presence unverified. Decoder-tail GEMMs (1.9 vs 1.6 ms) not load-matched |
| mHC | stock aiter `mega_mhc_kernel<5120,var=11,...>` grid 1024, one launch per seam (post + gate GEMM + Sinkhorn + collapse + RMSNorm + MXFP8 out): 20x p50 425.4 us + 18x 431.1 us, plus 2 seams at ~236 us; bf16 hi/lo operands, fp32 MFMA acc (aiter 0.1.29 `mega_mhc.py:412`) | per step 38x HIP JIT `hc_boundary_prefill_kernel<true>` (grid 80x16, p50 580.5 us) + 41x Triton `_rmsnorm_sinkhorn_kernel` (p50 203.9 us), alternating; the 2 Engram attention seams use `_hc_boundary_partial_kernel` (551 us) instead. IEEE fp32 mixing, gfx950 bitwise = Triton (`mhc_boundary_hip.py:23-24,588-607`). Mega path CUDA-only (`deepseek_v4_mhc.py:705-710`, `is_sm100`) (verify C5: confirmed) | ~+14.7 (+0.7 Engram) | P1 call aiter `mega_mhc` from `forward_hc_pre_from_prev_fused_boundary` for M>=1024 eager seams, env-gated; overlay only the mega_mhc files if missing | up to ~14.6 [2H, assumes vLLM's in-model time carries over] | 1-2 days | not bitwise vs current (bf16 hi/lo); no numeric comparison run; MXFP8 scale rounding equality unverified; mega_mhc presence in 285579b62 unknown; graph tail excluded at first |
| quant / indexer / other | dense quant Triton [4x512] tile 3.07 ms; silu `_silu_and_mul_mxfp8` 32x256 tile 0.95 ms; indexer Gluon `paged_mxfp4_mqa_logits` + FlyDSL `radix_topk`; metadata 1.27 ms | `_mxfp8_quant_kernel` grid (M/64,K/32) + `_scale_layout_kernel` 4.53 ms; `_silu_and_mul_clamp` row-per-program 1.66 ms; indexer FlyDSL `pa_mqa_logits_fp4_prefill` + JIT topk_v2, schedule rebuilt per chunk; metadata 3.9 ms incl. unidentified per-layer arange/ge/masked_fill_ 1.75 ms | net ~+7 excluding MoE quant+sort [2H]. Indexer at matched context (verify C7: confirmed): ~+0.95 (E 46k), ~+2.1 (E 62.6k: 10.42 vs ~8.29), ~+2.3 (E 79k: 12.46 vs ~10.14) [FH steplog-mapped contexts]; the r3-fit "+1.6 at 60k" is slightly optimistic. The earlier +27 ms was a context confound. At E~240k: ~34 measured vs ~28 extrapolated -> ~6-8 [2H]. Regex omits vLLM `k_norm_rope_mxfp4_cache` (small) | Q1 dense quant retile; Q2 silu 2D tile; Q11 find/remove masked_fill; Q3 indexer schedule reuse + upstream #50512; Q4 logits budget env | Q1 1.5-2.2; Q2 ~0.7; Q11 <=1.75; Q3 0.3-1.5; Q4 unknown | S each | low; Q1 must keep SGLang's NaN-safe scale form |

Accounting note (verify C9: partial) [2H]. The lens totals give 48 + 45 + 35 + 0.7 + 15.4 + 7 = 151.1. That ~3 ms
match with COMM K5's ~154 is a coincidence of offsetting differences, not a consistency check:
(1) The router (~3 ms) was counted in both MoE (moe.md:124) and dense (dense_gemm.md:10,88). Counting it once, the
sum is ~148.
(2) K5 includes the indexer at +19.9 measured, unmatched (COMM.md:187). The lens row carries ~1-2.3 ms at matched
context, about 18 ms less.
(3) K5's own buckets add up to ~161-164. Its 154 is a kernel-sum fit, not a per-bucket total.
Settling it needs a vLLM P profile at balanced load (both ranks 16k) and matched context, with per-bucket times.

## 2. Ranked porting plan

Ranking = expected ms per unit effort, with blockers first. "In image" means it runs on
`lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111` (SGLang 6be0d75, aiter 285579b62) with env/config or a local
SGLang patch. "aiter overlay" means files from the vLLM image's aiter 0.1.29. "PR" means an upstream SGLang PR that
is not in the image.

Common test protocol (all items):
(a) Op microbench in the SGLang image at the 16k-row shape: current kernel vs candidate (and vLLM's kernel where it
exists). Record rocprof per-kernel time and max-abs / rel-err vs a reference.
(b) Only if (a) wins: same-node single-node P-leg e2e A/B, HiCache ON, Mooncake unchanged, c768, >=2 repeats.
Report P step time from a profile plus tok/s/GPU.
No correctness gates in the perf phase. Numerics changes are listed for the user.

### Step 0 (prerequisite, minutes, no code)
- 0a. Import probe in the SGLang image (a GPU-less container is enough). Modules: `aiter.ops.mega_mhc`,
  `aiter.ops.triton.attention.sparse_mla` / `_gluon_kernels/gfx950/attention/sparse_mla_fp8`,
  `pa_sparse_prefill_fp8_opus` / `mla_sparse_prefill_v4` / `_v41`, `aiter.ops.flydsl.batched_gemm_a8w8`,
  `aiter.ops.topk.top_k_per_row_decode`, `pa_mqa_logits_mxfp4`, `custom_all_gatherv`, and `fused_moe` per_1x32
  pre-quantized input. Also run `pip show amd-aiter` in the vLLM image `infera-vllm-dsv41:054985cc1e03`. The result
  decides "in image" vs "aiter overlay" for items 2, 5, 9 and 12. The existing `research/aiter_read/probe1.sh` does not
  cover these ops [FH].
- 0b. HiCache-ON SGLang P profile at c768 (4 ranks, >=8 full steps). It replaces the HiCache-OFF baseline in every row.

### Ranked items

| rank | item (category) | expected ms [2H] | effort | where | depends on | first experiment |
|---|---|---|---|---|---|---|
| 1 | MoE: op bench O2(b) + O1 together. O2(b): copy the token=16384 a8w4 row as a 32768 row. O1: `SGLANG_USE_AITER_MOE_GU_ITLV=0` on P (a4w4 E=96 tuned rows) | O2 ~30-35; O1 ~45-50 (untested) | hours | in image (env / CSV via in-tree `srt/utils/aiter_tuned_configs/fmoe/` or `AITER_CONFIG_FMOE`) | 0b; a4w4 numerics = user note | `aiter.fused_moe` M=65,536 x 5120 bf16, expert_mask 96/384, topk 6, real swiglu_limit: default vs O2(b) vs O1. Confirm the O1 kernel names (`flydsl_moe1_afp4_*`) and rel-err vs a bf16 reference; then e2e A/B |
| 2 | Sparse MLA: P0 env A/B, then P3 Gluon `sparse_mla_fwd` on an e4m3 workspace (fallback P2 OPUS a8w8) | P0 unknown; P3 up to ~48 minus gather (+<=6) | P0 none; P3 ~1 day | P0 in image; P3 in image or aiter overlay (0a) | 0a | 16k q rows, top-k 512 + SWA 128. Compare OPUS a16w16, aiter_sparse, gather + Gluon fp8 (target ~0.52 ms L0-1, ~1.17 ms L2-19, plus gather) and OPUS a8w8; then e2e A/B |
| 3 | Comm P4: shared expert on a priority side stream overlapping the AG (`moe_transport.py:179-180`) | ~11.5 if fully hidden | small (~20 lines) | SGLang patch | none | microbench ag + shexp prio-1 vs prio0 vs serial. The e2e profile must show the GEMMs on another HW queue overlapping RCCL |
| 4 | Comm P2: equal-size reduce_scatterv -> ncclReduceScatter. Add `if sizes and all(s==sizes[0] for s in sizes): sizes=None` before the pynccl call in `parallel_state.py` (chunk/output shape stay valid) | unknown, not bounded | tiny | SGLang patch; no upstream PR seen | none | `comm_scripts/comm_microbench.py` (draft, not run) or rccl-tests: 4x MI355X, 671 MB bf16 (167.8 MB/rank), grouped 4x ncclReduce vs ncclReduceScatter, NCCL_DEBUG=INFO; then one-P A/B. Equal sizes per call are [2H] (inferred from the AG collapse) |
| 5 | mHC P1: aiter `mega_mhc` for eager M>=1024 seams, env-gated | up to ~14.6 | 1-2 days | in image, or overlay of mega_mhc only (0a) | 0a | T=16384, H=5120, hc=4, real weights: current pair vs mega_mhc bf16/mxfp8, with/without post; SNR of residual_out/post/comb/next_pre; 0-row case; then e2e A/B with `scripts/mhc_calls.py` |
| 6 | Quant Q1 dense MXFP8 quant retile + Q2 silu 2D tile | ~2.2 + ~0.7 | S | SGLang Triton patch (or cherry-pick open #53023 for quant + FlyDSL SwiGLU) | none | op bench [16384,8192]/[16384,1024]/[16384,5120] byte-exact vs current; M=16384 D=2304 silu |
| 7 | Route-before-gather (comm P3 + dense router + MoE O4 + quant Q9): cherry-pick #51266 + #51269 (route + MXFP8 quant on local rows, one grouped gatherv) | ~9 (PR body, DEP2) up to ~37 comm + ~3-4 router/top-k | medium | PR, OPEN, not in image | Read the PR diff first (only the body is cached). Check the PR's preconditions in our P launch: `shared_expert_runs_locally` needs SHARED_EXPERT_LOCAL + `moe._shared_expert_tp1` (`moe_transport.py:36-43`, `deepseek_v2.py:937`). Decide after item 1: fp8 input to a4w4 SEPARATED fused_moe is untested | op test: fused_moe with MXFP8 e8m0 input under SEPARATED a4w4; microbench ag_mxfp8 vs ag_bf16; the trace should show router/topk with 16,384-row grids before the gatherv; e2e A/B |
| 8 | Quant Q11: locate per-layer arange/ge/masked_fill_ (1.75 ms) | <=1.75 | S once found | SGLang patch | 2-step `with_stack` profile | per-step metadata time |
| 9 | Dense O1/O1b: wq_b on aiter `flydsl_mxpsh` (shape allowlist) or block_m=128 | ~2.1 | ~5-30 LOC | in image (gate unverified, 0a) | 0a | M=16384 wq_b real weights: in-tree bm256 vs bm128 vs aiter preshuffle; port only for a >50 us/call win |
| 10 | Indexer Q3 schedule reuse + upstream #50512; Q4 logits budget 2048->512 | ~1-2 at E 46-79k [FH gap], more at long context [2H]; Q4 unknown | S-M / XS | SGLang patch / env | 0b (context mix with HiCache ON) | per-step indexer aux at E 60k/240k |
| 11 | Comm P1: context-balanced DP-rank assignment (not a kernel; the largest single comm item) | up to ~21 | medium | router/scheduler code | 0b | per-rank c_sk vs L2/8/14 AG skew over >=50 steps HiCache ON, then a dispatch A/B |
| 12 | Smaller items: comm P7 aiter custom gather for tail calls (<=2); mHC P2 boundary tuning (<=9, superseded if P1 works); Q5 radix top-k (0.3-1.3); Q10 MoE sort; Engram P5 (~0.7) | each <=2 except mHC P2 | S-M | mixed | 0a | per-op benches as in the lens files |

P2 moved from rank 3 to rank 4: its saving is now unbounded/unknown. It is still cheap, so it can be benched
alongside P4.

Not recommended now:
- MoE O3. vLLM's exact port kernels need MoE-TP4; the CSV suggests ~4.7 vs ~2.5 ms/layer for EP4 a4w4 [2H].
- Dense O3 global preshuffle. SGLang's in-tree kernel already wins on wo_b/shared/engram [FH dense_gemm.md].

## 3. Cannot be ported freely / needs the user's decision

1. MoE all-to-all libraries: MoRI-EP and aiter MegaMoE (comm P8, MoE O6). The dispatchers are in the image but gated
   off: they need `--language-model-only` and drop bounded replay on HIP+DPA (`deepseek_v4_hook.py:478-500`
   [FH comm.md]). llying measured vLLM EP2 + MegaMoE P at +35% step time [2H]. Listed only.
2. Anything that changes the KV bytes Mooncake moves or the HiCache host layout: sparse-MLA P4 (uniform fp8 KV pool),
   P5 via `SGLANG_DSV4_KV_LAYOUT=v41`, and indexer Q6 (preshuffled index-K pool for vLLM's Gluon logits). P3/P2 aim to
   avoid this by gathering into a workspace. That is a design intent, not yet implemented or measured.
3. Numerics changes the user should know about (no gates in the perf phase):
   - MoE a8w4 -> a4w4 (O1).
   - Unit-scale e4m3 KV including RoPE, with fp8 dots (sparse P3).
   - q fp8 quant (sparse P2).
   - mega_mhc bf16 hi/lo vs the bitwise fp32 boundary (keep the old path for batch-invariant mode).
   - MXFP8 gather payload (item 7).
   - INT4 quantized reduce-scatter (comm P6).
4. aiter source bump: comm P6 needs ROCm/aiter #7444 (open). Any op that step 0a finds missing in 285579b62 becomes a
   partial overlay from aiter 0.1.29. Prefer overlaying single modules over a full bump.
5. Engine shape: comm P5 (2x TP2/DPA2 P engines per 4 GPUs) doubles expert weights per GPU vs EP4 and reduces HBM
   for KV/HiCache. It needs a capacity check and user agreement.
6. The KV transfer engine stays Mooncake. No item above touches MoRI (KV).

## 4. Open questions and the measurement for each

| # | question | measurement |
|---|---|---|
| 1 | Which candidate ops exist in SGLang image aiter 285579b62; which aiter the vLLM image ran | step 0a import probe + `pip show amd-aiter` in both images |
| 2 | How comm skew and per-category times move with HiCache ON | step 0b HiCache-ON P profile at c768 |
| 3 | Does O1 run end to end as a4w4 with correct output (swiglu clamp on `flydsl_moe1_afp4`, w1 `gate_up_interleave`, JIT warm-up); its masked-EP time | item-1 op bench rel-err vs bf16 reference + kernel names in profile |
| 4 | vLLM per-bucket times at truly matched load (both DP ranks 16k, matched context); split of the matched comm gap into skew vs floor | balanced vLLM P profile; rccl-tests at 168 MB/rank for the per-link rate |
| 5 | Real 16k-shape times for sparse P0/P1/P2/P3/P5, including gather-to-e4m3 cost | item-2 op bench |
| 6 | Whether SGLang's wo_a fp8 path can take Gluon kernel MXFP8 output (removes 6.1 ms inverse_rope_group_quant) | read SGLang wo_a input contract + op bench |
| 7 | ncclReduceScatter vs 4x grouped ncclReduce at 671 MB/4 ranks; RCCL version in image | `comm_microbench.py` / rccl-tests with NCCL_DEBUG=INFO |
| 8 | #51269 implementation (diff unread); why its -9.2 ms is ~1/3 of the byte arithmetic; behaviour with a4w4 | PR diff + ag_mxfp8 microbench + profile on the PR branch |
| 9 | Does the shared-expert side stream hide under a 4-rank AG with GPU_MAX_HW_QUEUES=5 | item-3 e2e profile (queue ids) |
| 10 | Source of SGLang's per-layer arange/ge/masked_fill_ | 2-step `with_stack` profile |
| 11 | Indexer gap above E=126k (vLLM not measured there) | op bench at matched (rows, width) E=30/60/120/240k |
| 12 | Live state of #51209/#51266/#51269/#53023/#53097/aiter #7444 and any newer DSv4 ROCm work after 2026-11-20 | check with gh outside the workflow |

## 5. Interactions (why savings do not add)

- Router/top-k-before-gather appears in four lenses (comm P3, MoE O4, dense router, quant Q9). Count it once (item 7).
  Only comm P3 and the dense lens cite #51266/#51269. MoE O4 is a hand-written variant [FH moe.md:187-193].
- MoE quant+sort (~12 ms) appears in both the MoE and quant rows. Count it once.
- a4w4 (item 1, O1) and #51269's MXFP8 gather payload (item 7) interact. Workarounds exist: gather fp4, or dequant
  then requant. Picking the MoE precision first is ordering advice, not a proven incompatibility [2H].
- Comm skew is time spent waiting for the slowest rank. Shrinking per-rank compute (items 1, 2, 5) may shrink or
  shift it. Only an e2e profile after each change shows the net [2H].

## Step 0 result: aiter contents of the SGLang image (probe 2026-11-29 ~09:43Z) [FH]
Image lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111, aiter at /sgl-workspace/aiter (version attr not set), probed by `import aiter`
inside a running P container on v3-168 (script /tmp/claude-100882/probe_aiter.py):
- top-level attributes: mhc_pre/mhc_post True; gemm_a4w4 True; mega_mhc, sparse_mla_fp8, mla_sparse_prefill(_v4), quick_allreduce,
  custom_all_reduce, fused_moe_a4w4 False (not exported at top level).
- modules present: ops/flydsl/mega_mhc_kernels.py, ops/flydsl/kernels/mega_mhc.py, ops/flydsl/kernels/mhc_res_layout.py;
  ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py, ops/triton/attention/sparse_mla.py, ops/mla_sparse_prefill.py;
  ops/quick_all_reduce.py, ops/quick_reduce_scatter.py, ops/flydsl/quick_allreduce_int4(.py,_ipc.py), dist/device_communicators/quick_all_reduce.py;
  ops/flydsl/kernels/flydsl_dispatch_combine_intranode_{kernel,op}.py; flydsl package installed (/opt/venv/lib/python3.12/site-packages/flydsl).
=> The mega_mhc, Gluon sparse MLA and quick-reduce ports likely need no aiter overlay (import paths differ from vLLM's; function
   signatures not yet compared).

## P2 overlay ready (2026-11-29 ~10:55Z)
`overlays/rsv_equal/parallel_state.py` (+ .diff) = image's 6be0d75 parallel_state.py with one env-gated block in
GroupCoordinator.reduce_scatterv: if SGLANG_RSV_EQUAL_COLLAPSE=1 and all sizes equal -> sizes=None -> pynccl.reduce_scatter issues one
ncclReduceScatter (pynccl.py:278-285) instead of world_size grouped ncclReduce (pynccl.py:261-277). NFS copy:
/shared_nfs/yihou/dsv41_vllm_pd_20261119/overlays/rsv_equal/parallel_state.py. Mount via
PD_VOLS="<nfs path>:/sgl-workspace/sglang/python/sglang/srt/distributed/parallel_state.py" + PD_P_ENV SGLANG_RSV_EQUAL_COLLAPSE=1.
Not yet run. Whether the MoE combine sizes are equal per step in serving (variable DP rank token counts) decides how often it applies.

## Image aiter sources read (2026-11-29 ~11:45Z) [FH]
Copied from the running image (aiter commit 285579b6211b0da30f35b91a890c29c823597cd1, 2026-10-17) to
research/why_half/kernels/aiter_img_src/ (sparse_mla Gluon/Triton, mla_sparse_prefill, mega_mhc, mhc).
- `aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd(q, kv_buffer, kv_indptr, kv_indices, softmax_scale, *, kv_scale, ..., dot_precision,
  extra_kv/extra_indptr/extra_indices, attn_sink, out_mxfp8, ...)` (ops/triton/attention/sparse_mla.py:457) supports KV formats bf16,
  fp8_scalar, fp8_g64, fp8_dsv32_mla and **fp8_dsv4_mla = [nb, block, 584] uint8 (vLLM fp8_ds_mla: 448 fp8 | 64 bf16 rope + 8 B UE8M0
  per block)**; the `extra_kv` second segment is the SWA-window + top-k two-loop DSv4 needs; bf16 dots work on fp8_dsv4_mla, fp8 dots
  only on fp8_scalar (gfx950). -> The vLLM path is available in the SGLang image; what an SGLang port needs is a KV view or gather into
  fp8_dsv4_mla (SGLang V4 record ~1632.5 B/token vs vLLM ~1450 B, MS lens) and index streams in the kernel's indptr/indices form.
- `ops/mla_sparse_prefill.py`: mla_sparse_prefill_fp8_asm (asm fp8 prefill) also present.
Next: read SGLang's DeepseekV4HipRadixBackend KV layout vs fp8_dsv4_mla byte layout to size the gather; op bench at 16k rows on a node.
