# FORMAL (3600 s) k18 (k11 + k15 decode max-num-seqs 512) @ c992 on v3-059: push concurrency on the current best config.
# k15 is the decode KV headroom for >c960 (E/040: decode KV p90 0.99 -> 0.91 at c960 with no other change). Compare with
# A/150 (k11 @ c960) and A/140 (k11 @ c928). Re-plan if A/150 shows the peak at c928.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k18-k11-dmns512.sh CONC=992 EST_MIN=180; export ARM CONC
