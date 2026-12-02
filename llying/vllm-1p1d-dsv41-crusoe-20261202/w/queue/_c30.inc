# Current best (AUS e06b, 685,292 tok/s/GPU): c30 + UMBP 800 GB @ c896. Shared by queue entries; an entry sources this
# and changes ONE variable.
ARM=arms/c30-dmnbt-np.sh CONC=896 GATE=0 UMBP_GB=800 SESSION_AFFINITY=off
EXTRA_INSTR="p_fp4_passthrough mxfp4_quant_rt p_fp8_combine fp8_combine_g d_fp8_dispatch p_moe_chunk2"
AUX_PRIO=1 PROFILE_AT=0 STEPLOG=1 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
export ARM CONC GATE UMBP_GB SESSION_AFFINITY EXTRA_INSTR AUX_PRIO PROFILE_AT STEPLOG DP_NEVER_PAUSE HOSTALLOC_LOG
