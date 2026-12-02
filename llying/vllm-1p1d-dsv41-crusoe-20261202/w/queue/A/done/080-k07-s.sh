# Screen: k07 = c30 + c32 (D single-kernel top-k) + c33 (D FlyDSL sparse MLA) vs A/040 (formal base re-run, components re-cut to 1200-2400 s) and A/090; judge on the D fit.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k07-dtopk-smla.sh GATE=1; export ARM GATE
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-080-k07-s-1202T2201 start=2026-12-02T22:01:06Z min=89
