# FORMAL (3600 s) concurrency push on the best base: k23 @ c1024 on v3-059 vs A/210 (k23 @ c960, 735,064) and A/200 (k23 @ c992,
# 729,436 under 6x KFD evictions). k23's D KV p90 at c992 was 0.917 (k11 0.993) -> room for more requests. If A/220 (k24) is
# clearly better than A/210, switch ARM to arms/k24-k23-k2.sh before this entry starts.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k23-k11-dmns512-cushion.sh CONC=1024 GATE=0 EST_MIN=190; export ARM CONC GATE
# rc=143 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-230-k23-c1024-formal-1204T0015 start=2026-12-04T00:15:28Z min=2
