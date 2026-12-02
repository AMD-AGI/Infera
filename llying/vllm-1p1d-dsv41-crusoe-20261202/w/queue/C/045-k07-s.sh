# Screen: k07 = c30 + c32 (D single-kernel top-k) + c33 (D FlyDSL sparse MLA) vs 010 / 050; judge on the D fit.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k07-dtopk-smla.sh GATE=1; export ARM GATE
