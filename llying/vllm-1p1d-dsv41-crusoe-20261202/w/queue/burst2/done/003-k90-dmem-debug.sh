# Diagnostic: bring c30 up with DEBUG logging, smoke, stop; read the P / D memory breakdown from the logs afterwards.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k90-dmem-debug.sh STOP_AFTER_SMOKE=1 EST_MIN=30
export ARM STOP_AFTER_SMOKE
# rc=0 node=crsuse2-m2m-v3-117 job=377454 run=cr-burst2-003-k90-dmem-debug-1202T1012 start=2026-12-02T10:12:04Z min=6
