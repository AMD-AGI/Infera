# Diagnostic: k94 (k24 + AG/RS probe) up to the smoke test only; read decode.log "[d_agrs_probe]" capture-time lines.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k94-agrs-probe.sh CONC=960 GATE=0 STOP_AFTER_SMOKE=1 EST_MIN=40 AX_RETRY_S=99999; export ARM CONC GATE STOP_AFTER_SMOKE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-115 job=382250 run=cr-burst6-001-k94-agrs-probe-smoke-1204T0424 start=2026-12-04T04:24:29Z min=8
