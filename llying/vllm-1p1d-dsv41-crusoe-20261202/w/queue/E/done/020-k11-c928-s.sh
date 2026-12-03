# Screen: k11 (k10 + DSpark k=3, golden AL 2.90) @ c928 vs 010 / 050. Check decode.log num_speculative_tokens 3, synthetic_acceptance_length 2.90.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k11-k10-k3.sh CONC=928 GATE=1; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-020-k11-c928-s-1203T0548 start=2026-12-03T05:48:42Z min=93
