# FORMAL (3600 s) k24 @ c960 on a fresh node: the same-node head for formal checks of screened decode candidates (k33 if E/180
# passes). Container node_prime runs before it (run_queue.sbatch), so the first round is not a cold-cache round.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k24-k23-k2.sh CONC=960 GATE=0 EST_MIN=190; export ARM CONC GATE
