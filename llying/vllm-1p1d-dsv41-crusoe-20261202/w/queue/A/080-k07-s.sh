# Screen: k07 = c30 + c32 (D single-kernel top-k) + c33 (D FlyDSL sparse MLA) vs A/040 (formal base re-run, components re-cut to 1200-2400 s) and A/090; judge on the D fit.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k07-dtopk-smla.sh GATE=1; export ARM GATE
