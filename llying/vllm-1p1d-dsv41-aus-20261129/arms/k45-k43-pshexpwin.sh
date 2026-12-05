# k45 (12-05, crusoe) = k43 + prefill shared-expert window (instr/p_moe_chunk3 with VPD_P_MOE_SHEXP_WINDOW=1, equal chunk split):
# analysis/k39-step-breakdown #5 -- at 32k steps the shared expert (1.33 ms/layer) sits on the aux stream that shares a HW queue
# with the comm stream, ahead of the first all-gather (~1.05 ms of the ~2.0 ms lead wait per full MoE layer, x20 layers).
# The window runs gate_up+act on the main stream during AG1 and down_proj during the last RS. Bit-exact. Expected P -8..-15 ms/step.
# (At 16k the unit test was +0.71 ms worse, but the shared expert was half its current size.) Needs DMOE_A4_TAG; GATE=1 via k38.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k43-k39-dmoeoverlap.sh
_x=""
for _m in ${EXTRA_INSTR:-}; do
    [[ $_m == p_moe_chunk2 ]] && _m=p_moe_chunk3
    [[ " $_x " == *" $_m "* ]] || _x+=" $_m"
done
[[ " $_x " == *" p_moe_chunk3 "* ]] || _x+=" p_moe_chunk3"
EXTRA_INSTR="${_x# }"; export EXTRA_INSTR
[[ " ${P_ENV_X[*]:-} " == *" VPD_P_MOE_CHUNKS="* ]] || P_ENV_X+=(VPD_P_MOE_CHUNKS=3)
P_ENV_X+=(VPD_P_MOE_CHUNK3=1 VPD_P_MOE_SHEXP_WINDOW=1)
