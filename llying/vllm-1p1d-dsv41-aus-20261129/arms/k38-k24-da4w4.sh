# k38 (12-04, crusoe) = k24 + decode MoE on aiter's a4w4 experts with an MXFP4 all-gather passthrough (d-step-breakdown #4
# option B; instr/d_a4w4_dispatch.py). Decode leg: VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 (whole D engine: target MoE E384 top6
# AND DSpark draft MoE E128 top3 load SEPARATED a4w4 weights; aiter has tuned a4w4 rows for both) + VPD_D_A4W4_DISPATCH=1
# (local rows -> MXFP4 (mxfp4_quant_rt), AG fp4x2 + E8M0 = 2,768 B/token, handed to the experts as is, also in FULL graphs;
# < 513 gathered tokens: stock bf16 AG + aiter inline quant). d_fp8_dispatch / d_fp4_dispatch are removed from the D env
# (they would switch themselves off for a4w4 experts anyway); fp8_combine_g stays.
# fp4d1 (scripts/d_fp4_dispatch_test.py, burst 383073), one MoE layer quant + AG + experts, graph: a8w4/fp8 658 / 885 / 869
# us vs a4w4/fp4 623 / 707 / 857 at gathered M 1024 / 2048 / 2560 -> expected -1.5..-7.6 ms/step depending on the bucket the
# steps land in (2048 bucket best; 4096 bucket only -11 us/layer with the stock a4w4 row: see the row sweep).
# Decode a4w4 table (default a4map4096to2048s, see below): DMOE_A4_TAG=<tag> from `GPU=0 bash scripts/make_dmoe_csv.sh <tag> --act fp4 --map B=S` (the
# winning row per bucket from scripts/d_a4w4_dispatch_test.sh's "RESULT bucket" lines) -> AITER_CONFIG_FMOE on D.
# NUMERICS CHANGE (decode MoE GEMM1 + GEMM2 activations MXFP4, as on P; draft MoE too -> acceptance may move): GATE=1 forced.
# Check: decode.log "[d_a4w4_dispatch] ... patched", "moe_problem_size (fp4x2 K x2)", "sizes [..] ... capturing True",
# counters with fp4 passthrough > 0; aiter "using 2stage" lines show flydsl_mxmoe_g1_a4w4_* / moe1_afp4 kernels; no
# "staying off" / "patch ... failed"; no a8w4 (afp8) kernels for E384. Judge: steplog-d decode-only fit vs k24, same node.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k24-k23-k2.sh
_d=(); for _e in "${D_ENV_X[@]}"; do
    [[ $_e == VPD_D_FP8_DISPATCH=* || $_e == VPD_D_FP4_DISPATCH=* || $_e == VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=* ]] || _d+=("$_e")
done; D_ENV_X=("${_d[@]}")
D_ENV_X+=(VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 VPD_D_A4W4_DISPATCH=1 VPD_D_A4W4_MIN_TOKENS=513 VPD_D_A4W4_QUANT=triton)
for _m in mxfp4_quant_rt d_a4w4_dispatch; do
    [[ " ${EXTRA_INSTR:-} " == *" $_m "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} $_m"
done
# Default table a4map4096to2048s (make_dmoe_csv --act fp4 --map 4096=2048,512=256,8=2): the 4096 bucket runs the 2048 row
# (-187 us/layer in da4w4-1) and the stock 512 / 8 a4w4 rows (suspect in da4w4-1: M 512 reduce_nt row inf / graph != eager,
# M 6 rel 0.85 vs a8w4) are replaced by verified neighbours. DMOE_A4_TAG=none runs aiter's stock a4w4 rows.
DMOE_A4_TAG=${DMOE_A4_TAG:-a4map4096to2048s}
if [[ $DMOE_A4_TAG != none ]]; then
    _dmoe=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/tune/dmoe/$DMOE_A4_TAG
    [[ -r $_dmoe/tuned_fmoe.csv ]] && grep "^RESULT" "$_dmoe/make.log" 2>/dev/null | tail -1 | grep -q PASS && grep -q -- "--act fp4" "$_dmoe/README" || {
        echo "k38: DMOE_A4_TAG=$DMOE_A4_TAG: $_dmoe not a verified --act fp4 table (tuned_fmoe.csv, RESULT PASS, README)" >&2; exit 1; }
    [[ " ${EXTRA_MOUNTS:-} " == *" $_dmoe:"* ]] || EXTRA_MOUNTS="${EXTRA_MOUNTS:-} $_dmoe:$_dmoe:ro"
    _d=(); for _e in "${D_ENV_X[@]}"; do [[ $_e == AITER_CONFIG_FMOE=* ]] || _d+=("$_e"); done; D_ENV_X=("${_d[@]}")
    D_ENV_X+=("AITER_CONFIG_FMOE=$_dmoe/tuned_fmoe.csv")
fi
if [[ ${GATE:-1} != 1 ]]; then
    echo "k38: numerics change (a4w4 decode MoE) -> forcing GATE=1 (was GATE=$GATE)" >&2
    GATE=1
fi
