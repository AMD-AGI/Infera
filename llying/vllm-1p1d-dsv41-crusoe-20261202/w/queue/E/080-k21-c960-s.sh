# Screen: k21 (k20 with DSpark k=2, golden AL 2.43) @ c960 vs E/070 (k20 @ c960) on this node. Re-plan before it starts if E/070
# shows k20 itself failing.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k21-k20-k2.sh CONC=960 GATE=1; export ARM CONC GATE
