# Screen: k30 (k24 + decode MoE sorting dispatch policy 1) @ c960 vs E/150 (k24 @ c960) on v3-030, GATE=1 (sorting may change
# accumulation order). Also collects the [d_agrs_probe] lines (aiter AG/RS decision) for d-step-breakdown candidate #1.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k30-k24-dsort1.sh CONC=960 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
