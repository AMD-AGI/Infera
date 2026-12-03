# Sandwich tail for E/080..E/110 (all k23-based @ c960): k23 @ c960 again. E's window throughput rose 768k -> 773k -> 781k over
# E/080 -> E/090 (k24) -> E/100 (k25) while the P / D component fits stayed flat (k25: P intercept unchanged) -> node drift; this
# round lets E/090..E/110 be drift-corrected.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k23-k11-dmns512-cushion.sh CONC=960 AX_RETRY_S=99999; export ARM CONC AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-120-k23-c960-tail-s-1203T2212 start=2026-12-03T22:12:01Z min=87
