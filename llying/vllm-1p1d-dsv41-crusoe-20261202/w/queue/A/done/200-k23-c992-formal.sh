# FORMAL (3600 s) k23 (k11 + decode max-num-seqs 512 + 6 GiB allocator cushion + decode GMU 0.945; decode KV +9.2%) @ c992 on
# v3-059. One variable vs A/170 (k11 @ c992, 725,696): at c992 decode KV was full (p90 0.993). Re-plan before it starts if E/080
# (k23 @ c960) shows the reserved growth / OOM again.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k23-k11-dmns512-cushion.sh CONC=992 EST_MIN=180; export ARM CONC
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-200-k23-c992-formal-1203T1844 start=2026-12-03T18:44:21Z min=109
