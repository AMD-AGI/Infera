# ws_baseline: per-call baseline of the KF candidate ops at every graph bucket (tool2, 2026-12-02, v3-200)

Source: tool2 MTP per-op pass (dsv41/profile_decode.py), runs t2wsc1-4_l4k: ISL 4096, CONC 4..160 = B per rank
1-8, 10..32 step 2, 40 (all graph buckets of both bins), TP4 attn-DP4 EP4, DSPARK block 5, accept 3.51, balanced routing,
REPS 20, `--disable-radix-cache --max-running-requests 1024`. The reports are in
results/node_v3200_final/t2/t2wsc*_l4k/*.md (NFS: /shared_nfs/yihou/dsv41_decode_kf/node_v3200_final/t2/).

Files:
- `op_rows_ms_per_step.csv`: graph-replay time of every per-op row (ms per step = per-layer cost x layer count), per B.
- `kernel_per_call.csv`: every kernel under every row with calls/step, Kineto ms/step (calibrated to graph time by tool2)
  and us/call. Verify rows T = 6B; draft kernels (5B rows) are under the `draft model` row when attributed.
- `candidates_us_per_call.md`: us per call of the candidate kernels (moe1, moe2, sparse MLA + reduce, hc_boundary,
  rmsnorm_sinkhorn, rmsnorm_fake_quant, wo_a bmm, inverse_rope_group_quant, the 5 dense FP8 GEMMs), max over matching kernels.

Real call args (shapes/dtypes/strides, scalars) of the same runs:
- dispatcher/aiter APIs (all dense FP8 GEMMs incl. draft and engram, fused_moe_, mhc_post, wo_a, router, collectives):
  AKLR-style shape export, results/node_v3200_final/t2/t2x_l4k (B 1-14) + t2xr1-5_l4k (B 16-40), `aklr_export/rank*/calls.*.jsonl`.
- call sites tool2's export cannot see (Triton/gluon kernels launched inside sglang functions): `cap_l4k/cap.pid*.jsonl` from
  measure/capture/sitecustomize.py, which wraps `hip_flash_mla.aiter_sparse_decode_fwd`,
  `deepseek_v4_fused_mhc.hc_boundary_fused_deferred` and `deepseek_v4_gfx95_dense.rmsnorm_with_sinkhorn` /
  `rmsnorm_fake_quant_fp8`. It covers every verify T (6B) and draft T (5B) of the buckets, plus prefill-bootstrap rows (>=256).
  Sparse MLA args at decode: q [T,1,64,512] bf16, SWA indices [T,1,128], compressed `extra_indices_in_kvcache` [T,1,512],
  fp8 KV records of 584 B, softmax_scale 0.0442, attn_sink [64]. These 128 + 512 slots are what the code fixes for any L >= ~4k.

Caveats: graph replay of each op alone with rotated weights (tool2 "cold" scheme), not in-model; balanced routing makes
moe1/moe2 read every local expert at every B (in-model with the real router, small-B MoE is cheaper: HOT_OPS sec. 6);
ISL 4096 uses the unfiltered indexer graph (L <= 16384), so indexer rows here are not the long-L ones (HOT_OPS sec. 2 has L-scaling
from tool3). Collective rows are inside `layer.<rest>`.
