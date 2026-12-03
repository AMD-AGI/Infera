# Screen: k17 (k18 + DSpark k=2, golden AL 2.43) @ c960 vs E/060 (k18 @ c960). Judge on the decode per-token time and the window.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k17-k18-k2.sh CONC=960 GATE=1; export ARM CONC GATE
