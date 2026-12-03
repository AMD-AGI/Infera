# FORMAL (3600 s) k18 (k11 + k15 decode max-num-seqs 512) @ c992 on v3-059: push concurrency on the current best config.
# k15 is the decode KV headroom for >c960 (E/040: decode KV p90 0.99 -> 0.91 at c960 with no other change). Compare with
# A/150 (k11 @ c960) and A/140 (k11 @ c928). Re-plan if A/150 shows the peak at c928.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k18-k11-dmns512.sh CONC=992 EST_MIN=180; export ARM CONC
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-160-k18-c992-formal-1203T1129 start=2026-12-03T11:29:53Z min=107
