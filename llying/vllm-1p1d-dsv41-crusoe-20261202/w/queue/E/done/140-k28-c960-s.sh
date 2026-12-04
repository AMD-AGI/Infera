# Screen: k28 (k23 + prefill max-num-batched-tokens 24576 + prefill GMU 0.94) @ c960 vs E/120 (k23) on this node; fallback /
# middle point of k27 (E/130). Replace with other work if k27 settles the step-size question.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k28-k23-pmnbt24k-pgmu94.sh CONC=960 AX_RETRY_S=99999; export ARM CONC AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-140-k28-c960-s-1204T0105 start=2026-12-04T01:05:51Z min=86
