# Diagnostic: k94 (k24 + AG/RS probe) up to the smoke test only; read decode.log "[d_agrs_probe]" capture-time lines.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k94-agrs-probe.sh CONC=960 GATE=0 STOP_AFTER_SMOKE=1 EST_MIN=40 AX_RETRY_S=99999; export ARM CONC GATE STOP_AFTER_SMOKE AX_RETRY_S
