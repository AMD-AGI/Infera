# Dense GEMM: vLLM vs SGLang on DSv4.1-Flash prefill (MI355X gfx950), 2026-11-29

Tags: [FH] = I read the trace / code line / file at the pointer; [2H] = arithmetic, inference, or a PR body / CSV claim
not re-measured. Scope: wq_a+wkv (fused), wq_b, wo_a (batched), wo_b, shared expert, router gate, engram projection,
index/compressor projections, decoder-tail GEMMs, lm_head. Constraints carried: HiCache ON, Mooncake KV, no MoRI, no
a2a-library change; nothing below touches them.

## 0. Bottom line
- Dense GEMM is at parity per 16k step: SGLang 58.7-59.5 ms vs vLLM 58.0-59.0 ms (E_noncomm_gap.md table) [FH buckets.txt].
  Per shape it is not parity: SGLang loses on **wq_b (+2.1 ms)** and the **router gate (+2.7 ms)**, and wins on wo_a
  (-1.75), wo_b (-1.44), shared expert (-0.74) [FH, table §3].
- So "port vLLM's dense GEMMs" as a blanket switch is expected to be net ~0 or negative [2H]. The two items worth porting:
  1. wq_b (N=32768, K=1280) to aiter's FlyDSL preshuffled MXFP8 GEMM (`flydsl_mxpsh_128x256x128`), the kernel vLLM runs:
     up to ~2.1 ms/step [2H].
  2. Router gate (+top-k) on local 16,384 rows before the DP all-gather, as vLLM does (SGLang runs it on the 65,536 gathered
     rows): ~2.7 ms GEMM + ~1.1 ms top-k per step [2H]; open upstream PR #51269 implements it (also shrinks the AG, counted
     under comm).
- Together ~4.8 ms/step of ~510 (~1%) [2H]. Adjacent non-GEMM items on the dense path (wo_b input MXFP8 quant +1.6 ms,
  activation `_scale_layout_kernel` +0.6 ms, SwiGLU-MXFP8 +0.7 ms) belong to the quant/other category; listed in §4.5.

## 1. Inputs, matching
- SGLang P: `traces_v3190/*TP-{0..3}*` (TP4 DPA4 EP4, bounded replay ON, `step[EXTEND bs=1 toks=16384 ...]`), steps 1-6
  after skip 1 [FH]. vLLM P: `comm/vllm_traces/dp{0,1}*` (llying R4 repro, DP2 x MoE-TP2), steps
  `execute_context_N(16384)_generation_0(0)` dur>100 ms: DP1 10 steps, DP0 3 steps [FH].
- Matching: every dense projection except the router runs on the rank's **local** rows in both engines, M = 16,384 per
  full step (layers L0-19); the decoder layers L20-39 run on 128-token tails (bounded replay) [FH: SGLang grids, e.g. wq_b
  grid 8192 = (16384/256) x (32768/256); vLLM step annotation (16384)]. So per-call times are directly comparable; the
  "vLLM peer rank had ~5k tokens" caveat affects only gathered ops (MoE), not these GEMMs. vLLM DP0 and DP1 agree within 1%
  on every dense kernel [FH vllm_dp{0,1}_shapes.txt]. SGLang ranks 0-3 agree within ~2% [FH sgl_tp{0..3}_shapes.txt].
- Scripts (new, this dir): `scripts/gemm_shapes.py` (per kernel+grid ms/step), `scripts/gemm_seq.py` (GEMM launch order in a
  step), `scripts/layer_seq.py` (all kernels in a time window). Outputs `scripts/*_shapes.txt`, `scripts/*_seq.txt`.
  Shape identification = launch order inside a layer + grid arithmetic + config (hidden 5120, q_lora 1280, 64 heads x 512,
  o_groups 8, o_lora 1024, moe_inter 2304) [FH config.json; 2H mapping].

## 2. Implementations

### 2.1 vLLM (7a62ca0 source, llying image nightly 9c1d45c21)
- Linear kernel: `RocmDotScaledMxfp8LinearKernel` (`vllm/model_executor/kernels/linear/mxfp8/rocm_native.py:464-620`) [FH].
  For 32x32 block-scaled weights with `rocm_aiter_ops.is_linear_enabled()` (VLLM_ROCM_USE_AITER=1, VLLM_ROCM_USE_AITER_LINEAR
  default True, `vllm/envs.py:147,1378`) and an aiter tuned row for (N, K) at M in {1, 8192}
  (`_aiter_ops.py:4871-4893`, `get_mxscale_bpreshuffle_config(.., "32x32")` / `lookup_mxscale_bmm_config`), the weight is
  (16,16)-preshuffled at load (`rocm_native.py:534-549`) and every M calls `aiter.gemm_a8w8_blockscale_bpreshuffle` with e8m0
  scales (`rocm_block32_gemm.py:883-914`) [FH]. aiter picks the kernel from its tuned CSV; in the trace these are
  `flydsl_mxpsh_*` and `flydsl_bpreshuffle_mxfp8_8w_256x256x128_*` [FH].
- Tuned rows (vLLM image aiter, dump at `dsv41_kf_20261120/decode_top4/source/.../aiter/configs/model_configs/
  dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv`, M=16384, cu 256) [FH CSV; us values are aiter-tuner 2H]:
  (32768,1280) `flydsl_mxpsh_128x256x128_..._w0_x4_sk1` 698.9 us; (5120,8192) `flydsl_mxfp8_8w_..._2x8` 506.7; (4608,5120)
  `..._4x4` 324.4; (1792,5120) `..._1x4` 135.5; (5120,2304) `..._3x4` 171.8; (4096,1280) `flydsl_mxpsh_..._w2_x4` 102.8;
  (25600,6144) `..._3x8` 1933.6.
- wo_a: aiter `batched_gemm_a8w8_mxscale(_bpreshuffle)` -> `bmm_a8w8_mxscale_t256x256x128_w1x4_nb2_sk1_bd1_xcd_b8_s32_32x32`
  (`vllm/models/deepseek_v4/amd/rocm.py:1220,1464-1481`) [FH].
- Router: bf16 hipBLASLt `Cijk_..._BSS_..._MT192x128x64` (fp32 out) + `vllm::moe::topkGatingSoftplusSqrt` on the local
  16,384 rows, launched **before** the MoE all-gather (trace order: Cijk -> shared expert -> topkGating -> nccl) [FH
  layer_seq on DP1 step 3, 54.60-55.33 ms]; topkGating grid 4096 = 16384/4 [FH grid; 2H reading]. Code: MoE forward passes
  `router_logits=hidden_states` into `self.experts` (`vllm/models/deepseek_v4/amd/model.py:850-866`); the FusedMoE router
  internals were not traced (open).
- Producers emit MXFP8 so most GEMM inputs need no separate quant: `_silu_and_mul_mxfp8_kernel`, mega_mhc seam MXFP8
  (`deepseek_v41/amd/model.py:365-376`, E_noncomm_gap §4) [FH E doc]; wo_b input is a ~68 us Triton `_kernel` [FH trace].

### 2.2 SGLang (6be0d75, image lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111, aiter 285579b62)
- Launch: `--fp8-gemm-backend aiter` [FH scripts/s3_pd_lib.sh:129]; `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE` not set (default
  False, `srt/environ.py:2084-2086`) [FH]. `SGLANG_OPT_HIP_FLYDSL_MXFP8=1` is set (s3_pd_lib.sh:96) but has no reader in the
  tree (`grep` over sgl6be: none) [FH].
- Route (`srt/layers/quantization/fp8_hip.py`) [FH]: gfx950 aiter route. With preshuffle off, `_prepare_flydsl_mxfp8` keeps
  the plain [N,K] weight with per-row FlyDSL scales (:165-183); `apply_dense` sends M >= 2048 (`_FLYDSL_MXFP8_MIN_M`, :36) to
  the **in-tree** FlyDSL kernel `sglang/kernels/ops/gemm/mxfp8_flydsl_gfx95.py` (`mxfp8_gemm`, 8 waves, block_n 256,
  block_m 128/256 from `_default_block_m`, :123-132, :491) -> trace names `flydsl_mxfp8_gemm_256x256_x4_k*`; M < 2048 (decode,
  128-row tails) goes to `aiter_mxfp8_blockscaled_linear` -> `aiter.gemm_a8w8_blockscale` (`mxfp8_aiter_gfx95.py:35-62`) ->
  Triton `_gemm_afp8wfp8_kernel_*` in the trace. Each in-tree call also launches `_scale_layout_kernel` for the activation
  scales (`_apply_flydsl_mxfp8`, :186-200) [FH].
- With `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1` and aiter having `aiter.ops.flydsl.batched_gemm_a8w8` (ROCm/aiter#5896),
  every layer with N%16==0, K%32==0 is shuffled and **all M** go to `gemm_a8w8_blockscale(isBpreshuffled=True)`, i.e. the
  aiter FlyDSL family vLLM uses (`fp8_hip.py:61-69`, `mxfp8_aiter_gfx95.py:19-32`) [FH].
- wo_a: aiter `batched_gemm_a8w8_mxscale_bpreshuffle` + fused `inverse_rope_group_quant` producer
  (`srt/models/deepseek_common/amd/deepseek_v4_wo_a_fp8.py:61-127`) [FH] - same aiter op family as vLLM.
- Router: `DeepseekV2MoE.forward_normal` -> `_hip_moe.forward_gate` -> `MoEGate.forward` -> `aiter_dsv3_router_gemm`
  (`srt/models/deepseek_v2.py:1406-1412, 563-600`; `srt/models/deepseek_common/amd/deepseek_v2_hip_moe.py:45-54`) on the
  hidden states handed to the MoE, which under DPA + a2a `none` is the gathered buffer: Cijk `BBS_MT384x128x64` and
  `aiter::topk_gating_kernel_opt` (grid 65536) run **after** the all-gather [FH layer_seq SGLang step 2, 92.43 nccl -> 95.86
  Cijk -> 96.07 topk]. Shared expert runs on local rows (`SGLANG_DP_SHARED_EXPERT_LOCAL=1`, s3_pd_lib.sh:98; gate_up grid
  1152 = 64 x 18 -> M=16384, N=4608) [FH].

## 3. Per-shape times, ms per full 16k step (SGLang rank 0, vLLM DP1; per-call us in brackets) [FH *_shapes.txt]

| GEMM (N x K, M=16384) | SGLang kernel | SGLang | vLLM kernel | vLLM | gap |
|---|---|---|---|---|---|
| wq_b 32768x1280 | in-tree flydsl bm256 | 15.64 (782) | aiter `flydsl_mxpsh_128x256x128` | 13.55 (678) | **+2.09** |
| router 384x5120 (SGL on 65,536 rows) | hipBLASLt BBS MT384x128x64 | 4.24 (212) | hipBLASLt BSS MT192x128x64 (16,384 rows) | 1.55 (77) | **+2.69** |
| wo_a bmm 8x(1024x4096) | `bmm_a8w8_mxscale_t256x256x128` | 10.22 (511) | same family | 11.97 (599) | -1.75 |
| wo_b 5120x8192 | in-tree flydsl | 9.38 (469) | `flydsl_bpreshuffle_..._2x8` | 10.82 (541) | -1.44 |
| shared gate_up 4608x5120 | in-tree flydsl | 6.41 (320) | `..._4x4` | 6.85 (343) | -0.44 |
| shared down 5120x2304 | in-tree flydsl | 3.31 (165) | `..._3x4` | 3.61 (181) | -0.30 |
| wq_a+wkv 1792x5120 | in-tree flydsl | 2.71 (136) | `..._1x4` | 2.69 (128, 21 calls) | 0 |
| engram 25600x6144 (2/step) | in-tree flydsl | 3.71 (1854) | `..._3x8` | 3.87 (1934) | -0.16 |
| L2/8/14 index/compressor (3/step) | Cijk BSS 256x256 + flydsl k1280 + hgemm | 0.87 | same pattern | 0.85 | 0 |
| decoder tails L20-39 (128 rows) | Triton `_gemm_afp8wfp8` x5 + bmm + hgemm | ~1.9 | flydsl_mxpsh small + bmm + Cijk | ~1.6 (1-4 req/step) | not matched |
| lm_head (1/step) | Cijk BBS MT256x16x128 | 0.20 | none in step window | 0 | +0.20 |

Matched-row sum (first 8 rows) = +0.7 ms, consistent with E's +1 ms bucket gap [2H]. The tail row is not load-matched: vLLM
DP1 steps carry 1-4 requests, so its tail work scales with request count [FH step names `execute_context_{1..4}`].
SGLang's top-k on gathered rows adds 1.52 ms/step (76 us) vs vLLM 1.10 ms (55 us) [FH] - bucketed under moe_aux in E.

Per-call efficiency [2H]: wq_b 1.37 TFLOP -> SGLang 1.76, vLLM 2.03 PFLOP/s; wo_b 1.37 TFLOP -> SGLang 2.93, vLLM 2.54;
wo_a 1.10 TFLOP -> SGLang 2.15, vLLM 1.84. Router: SGLang does 4x the rows; per row it is 53 us-equivalent vs 77 [2H].

## 4. Port options

| # | option | how | aiter availability | expected | effort | risk |
|---|---|---|---|---|---|---|
| O1 | wq_b on aiter `flydsl_mxpsh` (vLLM's kernel), per shape | add a (N,K) allowlist to `aiter_preshuffle_supported` (`kernels/ops/gemm/mxfp8_aiter_gfx95.py:25-32`), e.g. env `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE_SHAPES=32768x1280`; then `process_dense_weights` (`fp8_hip.py:61-69`) shuffles only that layer and `apply_dense` routes it to `gemm_a8w8_blockscale(isBpreshuffled=True)`; all other layers stay on the in-tree kernel | SGLang image aiter 285579b62 ships `model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv` [FH aiter_read/out1.txt:210]; its (16384,32768,1280) row and the presence of `aiter.ops.flydsl.batched_gemm_a8w8` (the gate) NOT checked. vLLM image has the row (698.9 us) [FH] | <= 2.1 ms/step [2H] | ~30 LOC | numerics: both MXFP8 32x32 e8m0, fp32 accumulate, order differs; the shuffled layer's 128-row tail calls also move to aiter (small M), check tail time; HiCache/bounded replay: no interaction [2H] |
| O1b | keep in-tree kernel, force block_m=128 for wq_b | `mxfp8_gemm(..., block_m=128)` for (N=32768,K=1280) in `_apply_flydsl_mxfp8` | n/a | unknown (bm128 = vLLM's tile M) | ~5 LOC | none beyond O1 |
| O2 | router + top-k on local rows before the gather | cherry-pick open PRs #51266 + #51269 (`SGLANG_HIP_DP_ROUTED_MXFP8_GATHER_PREFILL=1`): each rank routes and MXFP8-quantizes its 16,384 rows; one grouped all_gatherv carries fp8 rows + e8m0 scales + top-k ids/weights; fused_moe takes the pre-quantized input [FH PR body `debug/sglpr/51269.json`; not in image, not on origin/main 2026-11-20 (`git log 6be0d75ae..origin/main` shows no such commit) FH] | PR states its aiter deps are in pin 285579b62 [2H] | router GEMM ~2.7 + top-k ~1.1 ms/step on this category [2H: 212->~53-77 us, 76->~19-55 us x20]; plus AG bytes (comm, see COMM.md K-item 11 / D_alternatives A2) and MoE quant (MoE category). PR reports 16k prefill step 375.0 -> 365.8 ms on DEP2 [2H] | medium (2 stacked PRs on 6be0d75; conflicts unknown) | accuracy: PR reports GSM8K 0.903 [2H]; routing logits bf16 local vs gathered - same math; interaction with bounded-replay tail gather and pad rows (#51266) to verify; not MoRI, NCCL/aiter all-gather only |
| O3 | blanket `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1` | env only | gate unverified (as O1) | net ~0 or negative [2H: loses wo_b/shared/engram ~-2 ms, gains wq_b ~+2 ms if SGLang image's CSV matches vLLM's] | env | use only as a data-collection run to get per-shape aiter times in our image |
| O4 | nothing for wo_a / wo_b / shared | SGLang is already faster per call | - | - | - | - |

### 4.5 Adjacent (not dense GEMM; for the quant/other owner) [FH trace, 2H gap]
- wo_b input MXFP8 quant: SGLang `_mxfp8_quant_kernel` grid [256,256] 148 us x20 = 2.96 ms vs vLLM ~68 us -> ~1.6 ms. Open
  PR #53023 retiles `mxfp8_amd_gfx95.py` quant ([16384,8192] 183 -> 97 us, bit-equal, no env) [2H PR body
  `debug/sglpr/53023.json`].
- `_scale_layout_kernel` 0.6 ms/step exists only on the in-tree FlyDSL route (activation scale relayout).
- Shared SwiGLU: SGLang `_silu_and_mul_clamp_kernel` 78 us vs vLLM `_silu_and_mul_mxfp8_kernel` 43 us -> 0.7 ms; #53023 adds a
  FlyDSL SwiGLU-MXFP8 (73.8 -> 37.2 us, env `SGLANG_HIP_SILU_MXFP8_FLYDSL`) [2H].
- Token-parallel prefill #53097 (open) also routes on local rows but changes the parallel layout (pure TP); not a drop-in for
  DPA4 [2H PR body].

## 5. Tests (in order)
1. Op microbench in the SGLang image, M=16384, real DSv4.1 weights for wq_b (N=32768,K=1280): in-tree `mxfp8_gemm` bm256 vs
   bm128 vs `aiter.gemm_a8w8_blockscale(isBpreshuffled=True)`; same in the vLLM image with
   `gemm_a8w8_blockscale_bpreshuffle`. Also print aiter's chosen kernel/row for that shape in our image. Also the router:
   hipBLASLt bf16 [16384 x 5120] x [5120 x 384] vs [65536 x ...]. Pass bar: O1 only if aiter < in-tree by > 50 us/call.
2. Single-node e2e A/B, same node, same P config (HiCache ON, Mooncake), P-only profile of 8 steps: per-shape ms/step via
   `scripts/gemm_shapes.py` + step wall; then c768 throughput per the dsv41-sglang-pd-tune-at-c768 rule.
3. O2: after cherry-pick, check the trace shows Cijk/topk with grid for 16,384 rows before the gatherv, and run the same A/B.

## 6. Open questions
- SGLang image aiter: does `aiter.ops.flydsl.batched_gemm_a8w8` exist (gate of the preshuffle route) and what is its tuned
  row for (16384, 32768, 1280)? -> `python -c` in a GPU-less container of the image.
- Does in-tree FlyDSL with block_m=128 match `flydsl_mxpsh` on wq_b? -> microbench 5.1.
- Why SGLang's `bmm_a8w8_mxscale` (511 us) beats vLLM's same-tile kernel (599 us): kernel-name field order differs
  (`..._b8_s32_32x32_bd1_xcd` vs `..._bd1_xcd_b8_s32_32x32`), i.e. different aiter builds - not needed for our goal.
- vLLM FusedMoE router placement read only from trace order and grids; the code path inside `self.experts` (prepare/dispatch)
  was not traced.
- vLLM's `_kernel.kd` / `kernel.kd` Triton kernels around wq_b and wo_b are unnamed in the trace; their roles (q-norm quant,
  wo_b input quant) are inferred from position -> a vLLM trace with record_shapes or with_stack.
- Whether SGLang P needs the 1-row lm_head (0.2 ms/step) in PD prefill.
- WebSearch was unavailable in this agent (org policy error), so upstream ROCm/aiter#5896 and newer SGLang DSv4.1 ROCm PRs
  beyond the local `debug/sglpr*` snapshots were not checked.
