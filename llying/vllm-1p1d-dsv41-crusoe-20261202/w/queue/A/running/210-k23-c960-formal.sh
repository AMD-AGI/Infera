# FORMAL (3600 s) k23 @ c960 on v3-059: one variable vs A/190 (k11 @ c960 replicate, 734,003). A/200 showed k23 @ c992 only +0.5%
# over k11 @ c992 (prefill limits there), so measure k23 at the peak concurrency instead of pushing to c1024.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k23-k11-dmns512-cushion.sh CONC=960 EST_MIN=180; export ARM CONC
