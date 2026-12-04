# k33 (12-04, crusoe) = k24 + decode MoE expert-GEMM variant override (instr/d_moe_variant.py, d-step-breakdown #3,
# analysis/d-moe-variants.zh-CN.md). Re-runs aiter's own tuned-row lookup (get_2stage_cfgs config_file=) with the kernels /
# block_m of the spec for the decode routed MoE only (E384 top6 5120x1152 fp8 act; DSpark draft MoE E128 top3 and the prefill
# a4w4 rows untouched). Decided at graph capture, no per-replay Python. Numerics: atomic-order level -> gate (gsm8k).
# TEMPLATE: fill DMOE_SPEC from dmv2's SUMMARY lines (bucket 4096 covers 2049..4096 gathered rows = the >341 req/rank steps,
# 2048 covers 1025..2048); spec format "<bucket>:<bm>|<kernelName1>|<kernelName2>[;...]", '-' = keep the row's value,
# GEMM2 'L:'/'N:' prefixes as in the bench ids. The arm refuses to run until the placeholder is replaced.
# Check: decode.log "[d_moe_variant] ... patched" once per process, then "bucket 4096 (E384 top6 ...): stage1 A -> B, stage2 C -> D"
# per bucket; no "override failed" / "keeping default" lines. Judge: steplog-d decode-only fit intercept vs k24 on the same node.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k24-k23-k2.sh
DMOE_SPEC=${DMOE_SPEC:-__FILL_FROM_DMV2__}   # e.g. "4096:-|t64x256x256_w3_bnt0_gui_fp8|L:t64x256x128_atomic_nt_sbm64_sp201"
[[ $DMOE_SPEC == *__FILL* ]] && { echo "k33: DMOE_SPEC placeholder not filled (see analysis/d-moe-variants.zh-CN.md)" >&2; exit 1; }
D_ENV_X+=("VPD_D_MOE_VARIANT=$DMOE_SPEC")
[[ " ${EXTRA_INSTR:-} " == *" d_moe_variant "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} d_moe_variant"
