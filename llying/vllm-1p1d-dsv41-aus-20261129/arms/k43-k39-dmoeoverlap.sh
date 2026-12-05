# k43 (12-05, crusoe) = k39 + decode MoE FP8 combine overlapped with GEMM2 split by output columns (analysis/k39-step-breakdown
# #1; instr/d_moe_overlap.py). k95 decode trace: combine 125 us/layer fully exposed after a4w4 GEMM2 (250 us). GEMM2 runs as
# K=2 column parts (hidden 5120 -> 2 x 2560, each part reads half of w2: no extra weight traffic; w2 + scale rearranged in
# place on the first eager call of each E384 layer); part 1's FP8 combine (fp8_combine_g kernels, PyNccl send/recv) runs
# on a high-priority comm stream while part 2 computes, "kick" order (part 2 is issued after part 1's quant). Gathered
# M >= 1024 (DMO_MIN); below: split GEMM2 + stock combine. Expected -50..-70 us/layer = -2..-3 ms per decode step.
# Gate first: GPUS=a,b bash scripts/d_moe_overlap_test.sh <name> (RESULT PASS, "RESULT timing" saved >= 40 us/layer at
# M 2048 / 2560). NUMERICS: only the GEMM2 top-k atomic order changes (combine numerics = fp8_combine_g) -> GATE=1 forced.
# Check: decode.log "[d_moe_overlap] ... patched", "rearranged w2 ... into 2 column parts", "overlap: sizes [..] ...
# capturing True", counters with overlap > 0 and layers rearranged 43 per DP rank; no "stays stock" for E384, no
# "patch ... failed" / RuntimeError. Judge: steplog-d decode-only step fit vs k39 on the same node (-2 ms at 320/360/400 req).
# Needs DMOE_A4_TAG (see k38). Knobs: DMO_K (2), DMO_MIN (1024), DMO_KICK (1).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k39-k38-k27p.sh
_fc=0; for _e in "${D_ENV_X[@]}"; do [[ $_e == VPD_FP8_COMBINE_G=1 ]] && _fc=1; done
((_fc)) || { echo "k43: parent D_ENV_X lacks VPD_FP8_COMBINE_G=1 (d_moe_overlap needs fp8_combine_g)" >&2; exit 1; }
_d=(); for _e in "${D_ENV_X[@]}"; do [[ $_e == VPD_D_MOE_OVERLAP*=* ]] || _d+=("$_e"); done; D_ENV_X=("${_d[@]}")
D_ENV_X+=(VPD_D_MOE_OVERLAP=1 VPD_D_MOE_OVERLAP_K=${DMO_K:-2} VPD_D_MOE_OVERLAP_MIN_TOKENS=${DMO_MIN:-1024}
          VPD_D_MOE_OVERLAP_KICK=${DMO_KICK:-1})
for _m in fp8_combine_g d_moe_overlap; do
    [[ " ${EXTRA_INSTR:-} " == *" $_m "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} $_m"
done
export EXTRA_INSTR
if [[ ${GATE:-1} != 1 ]]; then
    echo "k43: numerics change (GEMM2 atomic order, decode MoE combine path) -> forcing GATE=1 (was GATE=$GATE)" >&2
    GATE=1
fi
