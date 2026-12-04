# Screen: k24 @ c960 on v3-030 -- head of the next sandwich (new base k24 = k23 + k=2) for the decode candidates that come out
# of the k93 decode step breakdown (A/240). Also the same-node reference for k28 (E/140, on k23) is E/120.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k24-k23-k2.sh CONC=960 AX_RETRY_S=99999; export ARM CONC AX_RETRY_S
