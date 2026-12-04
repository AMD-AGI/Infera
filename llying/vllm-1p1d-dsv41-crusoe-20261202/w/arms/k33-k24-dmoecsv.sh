# k33 (12-04, crusoe) = k24 + decode-only aiter MoE tuned table (AITER_CONFIG_FMOE, env + file, no Python patch).
# dmv2 (analysis/d-moe-variants.zh-CN.md): at 2048 gathered rows the 2048-bucket row (bf16-output GEMM1 t64x128x256_w3_bnt0_gui
# + non-layout GEMM2 t64x128x128_atomic) costs 511+305 us/layer, while at 2070 the 4096-bucket row (fp8-output GEMM1
# w4_gui_fp8 + layout GEMM2) costs 583+307 us: +72 us/layer (~3 ms/step) once a step crosses 2048 gathered tokens
# (>341 req/rank at k=2). The table in tune/dmoe/$DMOE_TAG (scripts/make_dmoe_csv.sh, e.g. --map 4096=2048) replaces the
# decode routed-MoE (E384 top6 5120x1152 fp8-act) 4096 [/8192] rows by the best row of the dmv3 trow sweep; every other shape,
# incl. the DSpark draft MoE (E128 top3), stays identical (make_dmoe_csv verifies it: RESULT PASS in tune/dmoe/<tag>/make.log).
# D leg only. Numerics: different GEMM1 intermediate (bf16 vs fp8) -> gate (gsm8k).
# Check: decode.log "[aiter] [fused_moe] using 2stage (kernelName1=...)" lines for token 4096 show the new kernels; no merge
# error. Judge: steplog-d decode-only fit vs k24 on the same node (expect slope/intercept drop on steps > 2048 gathered rows).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k24-k23-k2.sh
DMOE_TAG=${DMOE_TAG:-__FILL_FROM_DMV3__}   # e.g. map4096to2048 (made with: GPU=0 bash scripts/make_dmoe_csv.sh map4096to2048 --map 4096=2048)
_dmoe=/shared_nfs/liyingli/vllm-pd-dpsk/w/tune/dmoe/$DMOE_TAG
[[ $DMOE_TAG != *__FILL* && -r $_dmoe/tuned_fmoe.csv ]] && grep -q "^RESULT PASS" "$_dmoe/make.log" 2>/dev/null || {
    echo "k33: DMOE_TAG=$DMOE_TAG: $_dmoe/tuned_fmoe.csv missing or not verified (RESULT PASS in make.log)" >&2; exit 1; }
[[ " ${EXTRA_MOUNTS:-} " == *" $_dmoe:"* ]] || EXTRA_MOUNTS="${EXTRA_MOUNTS:-} $_dmoe:$_dmoe:ro"
D_ENV_X+=("AITER_CONFIG_FMOE=$_dmoe/tuned_fmoe.csv")
