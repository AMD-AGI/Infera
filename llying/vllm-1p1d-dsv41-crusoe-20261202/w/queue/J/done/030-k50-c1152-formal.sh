# FORMAL k50 (k45 + P long-prefill-token-threshold 8192, from InferenceX PR #5195) @ c1152 vs J/020.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k50-k45-plpt8k.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-073 job=389544 run=cr-J-030-k50-c1152-formal-1207T0830 start=2026-12-07T08:30:13Z min=118
