# FORMAL (3600 s) k11 @ c992 on v3-059 (WITHOUT k15). A/160 (k18 = k11 + k15 @ c992) lost decode to
# hipErrorLaunchOutOfResources 46 min into the AgentX warmup; k15 @ c960 (E/040) and k11 @ c960 (A/150) ran clean. This round
# separates the two changes: if k11 @ c992 runs clean, k15 eats decode runtime headroom at high concurrency; if it also dies,
# c992 itself is past decode's memory limit. Compare throughput with A/150 (k11 @ c960, 730,276).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k11-k10-k3.sh CONC=992 EST_MIN=180; export ARM CONC
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-170-k11-c992-formal-1203T1317 start=2026-12-03T13:17:17Z min=111
