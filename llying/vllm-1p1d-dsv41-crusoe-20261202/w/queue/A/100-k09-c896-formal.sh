# FORMAL (3600 s) confirmation of k09 = k05 (k01 SPF + lookahead, k02 fused Q RoPE) + k07 (c32 top-k, c33 FlyDSL sparse MLA) @ c896
# on v3-059; compare with A/040 (formal c30 base re-run, 686,536; steady window 711,203). GATE=1 (first scored run of k09).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k09-k05-k07.sh GATE=1 EST_MIN=190; export ARM GATE
