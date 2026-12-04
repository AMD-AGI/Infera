# FORMAL k33 @ c1024 vs F/020 (k33 @ c960): concurrency push on the new best, only if F/020 confirms k33. Rationale: A/230's
# c1024 loss coincided with most decode steps crossing the 2048-gathered-token MoE bucket (+4 ms/step), which k33 removes.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_TAG=map4096to2048; export DMOE_TAG
ARM=arms/k33-k24-dmoecsv.sh CONC=1024 GATE=0 EST_MIN=190; export ARM CONC GATE
# rc=143 node=crsuse2-m2m-v3-160 job=382750 run=cr-F-030-k33-c1024-formal-1204T1102 start=2026-12-04T11:02:31Z min=0
