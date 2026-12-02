# Screen: k07 (c32 + c33 decode kernels) @ c928 vs 010 / 050. This node is decode-compute bound at c928 (~350 reqs/rank,
# k06 showed KV is not the limit) -> the clearest place to see a decode per-step saving; judge on the D fit + window.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k07-dtopk-smla.sh CONC=928 GATE=1; export ARM CONC GATE
