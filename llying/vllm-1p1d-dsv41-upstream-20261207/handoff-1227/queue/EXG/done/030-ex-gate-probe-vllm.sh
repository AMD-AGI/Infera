# EXG 030 (12-18 09:2x): the bring-up check on the image with the router probing vLLM workers (kit-ex 265a27ab5): EXG 020 still
# found 0 hits because the router hashes DeepSeek-V4.1 only for workers its render probe confirmed, and it probed SGLang only.
QL_PIPELINE=pipeline_ex.sh EXPECT_IMAGE=infera-vllm-dsv41:265a27ab5f87-n44d15cc4-m44d15cc4-p44d1ff7c
ARM=arms/ex-265a.sh CONC=1152 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off EST_MIN=60 STOP_AFTER_GATE=1
EXTRA_INSTR="" AUX_PRIO=0 PROFILE_AT=0 STEPLOG=1 ROUTER_BACKLOG_SHIM=0
THP_OFF=0 UVA_VMM=0 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
export QL_PIPELINE EXPECT_IMAGE ARM CONC GATE UMBP_GB SESSION_AFFINITY EST_MIN STOP_AFTER_GATE EXTRA_INSTR AUX_PRIO PROFILE_AT STEPLOG \
    ROUTER_BACKLOG_SHIM THP_OFF UVA_VMM DP_NEVER_PAUSE HOSTALLOC_LOG
# rc=1 node=crsuse2-m2m-v3-202 job=440232 run=cr-EXG-030-ex-gate-probe-vllm-1218T0927 start=2026-12-18T09:27:41Z min=20
