# Screen on the current best config / concurrency: k14 (k10 + prefill 32k-token steps) @ c960 vs E/030 on this node.
# Watch prefill OOM, the P full-step time per token, P queue / TTFT.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k14-k10-pmnbt32k.sh CONC=960; export ARM CONC
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-050-k14-c960-s-1203T1020 start=2026-12-03T10:20:25Z min=136
