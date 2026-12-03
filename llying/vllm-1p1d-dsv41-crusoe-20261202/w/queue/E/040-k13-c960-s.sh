# Screen on the current best config / concurrency: k13 (k10 + decode GMU 0.96) @ c960 vs E/030 (k10 @ c960) on this node.
# Decode KV is the next limit at k10 @ c960 (p90 0.97). Watch decode OOM over the whole run.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k13-k10-dgmu96.sh CONC=960; export ARM CONC
