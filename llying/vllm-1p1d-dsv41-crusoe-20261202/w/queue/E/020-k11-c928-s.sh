# Screen: k11 (k10 + DSpark k=3, golden AL 2.90) @ c928 vs 010 / 050. Check decode.log num_speculative_tokens 3, synthetic_acceptance_length 2.90.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k11-k10-k3.sh CONC=928 GATE=1; export ARM CONC GATE
