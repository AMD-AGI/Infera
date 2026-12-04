# Screen: k37 (k33 + decode MXFP4 dispatch) @ c960 vs E/180 (k33) on v3-030, GATE=1. ONLY if burst unit test fp4d1 passes
# (w/logs/d-fp4-dispatch-test/fp4d1.log RESULT PASS and a per-layer saving); otherwise delete this entry.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_TAG=map4096to2048; export DMOE_TAG
ARM=arms/k37-k33-dfp4disp.sh CONC=960 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
