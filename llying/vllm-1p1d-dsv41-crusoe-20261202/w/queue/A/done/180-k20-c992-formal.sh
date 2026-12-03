# FORMAL (3600 s) k20 (k11 + decode max-num-seqs 512 + max-num-batched-tokens 2048 + graph cap 2048) @ c992 on v3-059: the fix
# for A/160's decode OOM, run in the scenario that failed. Compare with A/170 (k11 @ c992, no k15). Re-plan before it starts if
# A/170 also OOMs (then c992 itself is past decode's memory limit).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k20-k11-dmns512-t2048.sh CONC=992 EST_MIN=180; export ARM CONC
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-180-k20-c992-formal-1203T1509 start=2026-12-03T15:09:08Z min=106
