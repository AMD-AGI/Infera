# FORMAL (3600 s) k11 @ c960 on v3-059 again (replicate of A/150, 730,276) with VLLM_DEBUG_WORKSPACE=1 on decode: memory-safe
# while the k15 / k20 decode OOM is investigated; gives (1) the decode workspace log of a healthy config to compare with E/080,
# (2) the run-to-run spread of the current best config for the final number.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k11-k10-k3.sh CONC=960 EST_MIN=180; export ARM CONC
D_DIAG_ENV="VLLM_DEBUG_WORKSPACE=1"; export D_DIAG_ENV
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-190-k11-c960-formal-rep-1203T1655 start=2026-12-03T16:55:48Z min=108
