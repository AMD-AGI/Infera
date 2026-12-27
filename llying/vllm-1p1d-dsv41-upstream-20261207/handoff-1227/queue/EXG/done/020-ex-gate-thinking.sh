# EXG 020 (12-18 08:4x): the bring-up check again with the router's --kv-default-thinking (kit-ex 325251701): EXG 010 passed
# smoke and accuracy but the kv-aware two-turn probe found 0 hits (router rendered non-thinking, vLLM renders thinking).
QL_PIPELINE=pipeline_ex.sh EXPECT_IMAGE=infera-vllm-dsv41:6457dfdf433a-n44d15cc4-m44d15cc4-p44d1ff7c
ARM=arms/ex.sh CONC=1152 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off EST_MIN=60 STOP_AFTER_GATE=1
EXTRA_INSTR="" AUX_PRIO=0 PROFILE_AT=0 STEPLOG=1 ROUTER_BACKLOG_SHIM=0
THP_OFF=0 UVA_VMM=0 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
export QL_PIPELINE EXPECT_IMAGE ARM CONC GATE UMBP_GB SESSION_AFFINITY EST_MIN STOP_AFTER_GATE EXTRA_INSTR AUX_PRIO PROFILE_AT STEPLOG \
    ROUTER_BACKLOG_SHIM THP_OFF UVA_VMM DP_NEVER_PAUSE HOSTALLOC_LOG
# rc=1 node=crsuse2-m2m-v3-033 job=440041 run=cr-EXG-020-ex-gate-thinking-1218T0846 start=2026-12-18T08:46:39Z min=15
