# Infera workset campaign: dsv41_moe_experts_decode

Optimize `moe_decode.py` with the `flydsl` backend inside the isolated engine
workspace. The operator's Definition, Workloads and invocation specification
remain authoritative. Do not change the protected driver, correctness/performance
harness, cases, baseline or acceptance gates. Run every declared case. Forge's
graph-search score is not an independent workset or serving-speedup claim.

## Required external knowledge consultation

Before editing in each round, you MUST explicitly read the resolved external
AKLR KB entry and relevant maintained pages with your file-reading tools. Locate
the actual KB root from the external skill-directory paths supplied in your
prompt (`--skill-dir`, also `AKLR_KB_ROOT` when available). Read that root's
`SKILL.md`, the supplied language entry, and follow their routes for this
operator, regime and GPU to the relevant pages. Inlined entry text and path
delivery alone do not prove that you consulted those pages.

Record the actual page/section references and the decision they informed in the
round's notes: `KB: matched <page> <section>`, the question, what changed in your
plan, and the source/test evidence used to check it. If lookup finds no relevant
answer, record `KB: no-match <precise question>` and which entry/routes you
actually inspected. Do not invent consultation or infer it from a timing gain.
Keep the KB external: reference its pages without copying their contents into
the kernel, workset, notes or handoff. If the selected KB cannot be read, report
that missing dependency before making kernel edits.

## Operator brief (dsv41 decode, written by the workset owner)

Goal: the routed MoE experts of the DSv4.1-Flash decode step on MI355X (gfx950, 256 CUs, ~8 TB/s HBM) as close to
the weight-bandwidth floor as possible on every declared case (all graph buckets of both bins: global rows R = 24 x
bucket, 24..960; bin S = buckets 1-20, bin M = 21-40). Per-bin target: >= 2x where the floor allows; in bin M the
incumbent already reads weights at ~80-85% of peak (moe1 ~85%, moe2 ~79% at bs37), so there the target is >= 1.15x.
40 calls per decode step (~35% of the step).

Shape: EP4, 96 local experts of 384, top-6; A8W4 = MXFP8 activations (per-1x32 ue8m0) x MXFP4 weights (per-1x32
ue8m0); w1 [96, 4608, 5120] gate/up interleaved (a16w4 shuffle), SiLU(min(gate,10)) * clamp(up, +-10), w2
[96, 5120, 2304]; output bf16 [R, 5120] = sum over the row's local experts of weight x expert(row). Routing is the
model's own (captured per bucket): experts touched per call decide the bytes (18.8 MB per touched expert).
Today per call: opus_moe_sorting x2, fused_mx_quant_moe_sort, FlyDSL mfma_moe1_silu_mul_afp8_wfp4 (tile t32x128 at
small R, t64x256 at large R), mxfp4_moe_sort, FlyDSL gemm2_a4w4_port / mfma_moe2 - in-model 100-320 us per call.
Ideas: fewer launches (sorting + quant folded), every CU streaming weights at small R (split the N/K of touched
experts across all CUs, XCD-aware), larger loads in flight, stage-1 -> stage-2 without the HBM round trip of the
intermediate where it pays, skip experts with no rows early.

Contract: edit `moe_decode.py` (entry; dispatch by R belongs here) and the aiter files in this checkout
(aiter/fused_moe.py host dispatch, FlyDSL kernels mixed_moe_gemm_2stage(_common).py and mxfp4_gemm2.py). Keep
`entry(hidden, w1, w2, topk_weight, topk_ids, expert_mask, w1_scale, w2_scale)` and the weight/scale layouts (fixed by
the model loader), bf16 output, deterministic (fixed reduction order), graph-capture safe, no host sync, no state
across calls. Correctness: SNR vs the fp32 reference >= the sealed gate on every case. The driver rotates cold weight
copies (the model reads 40 layers' experts between two calls).

Start with the KB (kernel-optimization-book): moe/ (fused MoE at any token count, expert grouped GEMM, order under
token skew), flydsl/SKILL.md and flydsl's MoE card, patterns/memory_bound.md, patterns/low_cu_utilization.md,
patterns/launch_floor_small_m.md; cases/INDEX.md and pitfalls/INDEX.md for MoE.
