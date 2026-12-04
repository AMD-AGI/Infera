# Screen: k27 (k23 + prefill max-num-batched-tokens 32768 + prefill GMU 0.93) @ c960 vs E/080 / E/120 (k23 @ c960) on this node.
# Judge on steplog-p per-token full-step time, P free memory (M lines), P queue / TTFT, cache sources. No numerics change -> no gate.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k27-k23-pmnbt32k-pgmu93.sh CONC=960 AX_RETRY_S=99999; export ARM CONC AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-130-k27-c960-s-1203T2340 start=2026-12-03T23:40:00Z min=85
