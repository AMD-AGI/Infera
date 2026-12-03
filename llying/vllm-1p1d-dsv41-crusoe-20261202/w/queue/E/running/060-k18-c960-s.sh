# Node reference on the new base: k18 (k11 + k15) @ c960. Later candidates on this node are k18 + one change, compared with this
# round (one reference per node per base config).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k18-k11-dmns512.sh CONC=960; export ARM CONC
